# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Checks of the beam formulation tests: the Timoshenko element, and the components and fields of a beam. Builds no mesh and no simulation."""

import numpy as np

from easyfea.fem import FeArray, MatrixType


TIMOSHENKO_STRAINS = {
    1: [[(0, "dN", 1.0)]],
    2: [[(0, "dN", 1.0)], [(2, "dN", 1.0)], [(1, "dN", 1.0), (2, "N", -1.0)]],
    3: [
        [(0, "dN", 1.0)],
        [(3, "dN", 1.0)],
        [(4, "dN", -1.0)],
        [(5, "dN", 1.0)],
        [(1, "dN", 1.0), (5, "N", -1.0)],
        [(2, "dN", 1.0), (4, "N", 1.0)],
    ],
}
"""Timoshenko strains as (unknown, N or dN, sign) terms: 1D [u'], 2D [u', rz', v' - rz], 3D [u', rx', -ry', rz', v' - rz, w' + ry]."""


def integrate_bt_db(group_elem, B_e_q, D: np.ndarray, matrix_type) -> np.ndarray:
    """``∫ Bᵀ D B`` at `matrix_type`'s points, (ne, n, n)."""
    wj_e_q = group_elem.get_weighted_jacobian(matrix_type)
    ne, nq = wj_e_q.shape
    D_e_q = FeArray.broadcast(D, ne, nq, tensor_shape=D.shape)
    return (wj_e_q * (B_e_q.T @ D_e_q @ B_e_q)).integrate()


def selective_reduced_k_e(group_elem, D: np.ndarray, space_dim: int) -> np.ndarray:
    """Local Timoshenko K with the strains taken straight from N and dN: bending rows at ``MatrixType.BEAM``, shear rows at ``MatrixType.BEAM_SHEAR``."""
    strains = TIMOSHENKO_STRAINS[space_dim]
    dpn = len(strains)
    num_bending = {1: 1, 2: 2, 3: 4}[space_dim]
    parts = {
        MatrixType.BEAM: list(range(num_bending)),
        MatrixType.BEAM_SHEAR: list(range(num_bending, dpn)),
    }
    size = dpn * group_elem.num_nodes_per_element
    k_e = np.zeros((group_elem.num_elements, size, size))
    for matrix_type, rows in parts.items():
        if not rows:
            continue
        values = {
            "N": group_elem.get_shape_functions(matrix_type)[np.newaxis, :, 0],
            "dN": np.asarray(group_elem.get_shape_derivatives(matrix_type, 1))[:, :, 0],
        }
        nq = values["dN"].shape[1]
        B_e_q = np.zeros((group_elem.num_elements, nq, len(rows), k_e.shape[-1]))
        for r, row in enumerate(rows):
            for unknown, name, sign in strains[row]:
                B_e_q[:, :, r, unknown::dpn] += sign * values[name]
        B_e_q = FeArray.asfearray(B_e_q)
        k_e += integrate_bt_db(group_elem, B_e_q, D[np.ix_(rows, rows)], matrix_type)
    return k_e


BEAM_COMPONENTS = {1: ["x"], 2: ["x", "y", "rz"], 3: ["x", "y", "z", "rx", "ry", "rz"]}


def beam_fields(space_dim: int) -> list[tuple[str, int | None, dict]]:
    """(name, strained row or None, {unknown: function of x}) of each rigid body motion and constant strain state."""
    if space_dim == 1:
        return [
            ("x translation", None, {"x": np.ones_like}),
            ("constant ux'", 0, {"x": lambda x: x}),
        ]
    elif space_dim == 2:
        return [
            ("x translation", None, {"x": np.ones_like}),
            ("y translation", None, {"y": np.ones_like}),
            ("z rotation", None, {"y": lambda x: x, "rz": np.ones_like}),
            ("constant ux'", 0, {"x": lambda x: x}),
            ("constant rz'", 1, {"y": lambda x: x**2 / 2, "rz": lambda x: x}),
            ("constant gy", 2, {"y": lambda x: x}),
        ]
    return [
        ("x translation", None, {"x": np.ones_like}),
        ("y translation", None, {"y": np.ones_like}),
        ("z translation", None, {"z": np.ones_like}),
        ("x rotation", None, {"rx": np.ones_like}),
        ("y rotation", None, {"z": lambda x: -x, "ry": np.ones_like}),
        ("z rotation", None, {"y": lambda x: x, "rz": np.ones_like}),
        ("constant ux'", 0, {"x": lambda x: x}),
        ("constant rx'", 1, {"rx": lambda x: x}),
        ("constant ry'", 2, {"z": lambda x: x**2 / 2, "ry": lambda x: -x}),
        ("constant rz'", 3, {"y": lambda x: x**2 / 2, "rz": lambda x: x}),
        ("constant gy", 4, {"y": lambda x: x}),
        ("constant gz", 5, {"z": lambda x: x}),
    ]

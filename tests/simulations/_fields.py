# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Meshes carrying one or several element groups, the per-group strain/stress fields the simulations return on them, and a homogeneous plane strain state in 2D and 3D."""

import numpy as np

from easyfea import ElemType, Mesh
from easyfea.geoms import Domain, Point

from tests._checks import (  # noqa: F401
    GRAD,
    STRAIN_NAMES,
    STRESS_NAMES,
    affine_u,
    assert_same_results,
    component,
    result_e,
)

L, H = 120.0, 13.0


def bar_mesh(groups: str) -> Mesh:
    """L×H bar: `TRI3` (one group), `QUAD4+TRI3` or `HEXA8+PRISM6` (two)."""
    domain = Domain(Point(), Point(L, H), H / 2)
    if groups == "TRI3":
        return domain.create_mesh_2d([], ElemType.TRI3)
    if groups == "QUAD4+TRI3":
        return domain.create_mesh_2d([], ElemType.QUAD4)
    return domain.create_mesh_extrusion(
        [],
        [0, 0, H],
        [2],
        ElemType.HEXA8,
    )


BAR_MESHES = ["TRI3", "QUAD4+TRI3", "HEXA8+PRISM6"]


# ----------------------------------------------
# A homogeneous plane strain state, in 2D and in 3D
# ----------------------------------------------


def unit_square() -> Mesh:
    """4 QUAD4."""
    domain = Domain((0, 0), (1, 1), 0.5)
    return domain.create_mesh_2d([], ElemType.QUAD4, is_organised=True)


def unit_slab() -> Mesh:
    """`unit_square` extruded by one HEXA8 layer."""
    domain = Domain((0, 0), (1, 1), 0.5)
    return domain.create_mesh_extrusion(
        [],
        [0, 0, 1],
        [1],
        ElemType.HEXA8,
        is_organised=True,
    )


def inject_affine(simu, problem_type, grad: np.ndarray = GRAD) -> None:
    """`affine_u` set as the `problem_type` solution, never solved."""
    coord = simu.mesh._get_function_space(problem_type).get_mesh().coord
    simu._set_dofs_values(problem_type, affine_u(coord, simu.mesh.dim, grad))

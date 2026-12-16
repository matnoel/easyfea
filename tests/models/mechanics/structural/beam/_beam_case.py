# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""A straight beam on a plain group, its fields, energies and closed forms, shared by the beam formulation tests."""

import functools

import numpy as np

from easyfea import models
from easyfea.fem import ElemType, FeArray, MatrixType, Mesher
from easyfea.fem._structural import get_frame
from easyfea.geoms import Domain, Line
from easyfea.models.mechanics.structural.beam import (
    _BeamFormulation,
    EulerBernoulli,
    Timoshenko,
)

from tests._numerics import quadratic_form

L = 2.0
E, v = 210.0, 0.3


class Beam:
    """A straight beam of length L at `angle` degrees from x, in the xy plane, on a plain `elem_type` group."""

    def __init__(
        self,
        space_dim: int,
        formulation: _BeamFormulation,
        elem_type: ElemType = ElemType.SEG3,
        angle: float = 0.0,
    ):
        contour = Domain((-0.05, -0.1), (0.05, 0.1))
        section = contour.create_mesh_2d([], ElemType.QUAD4, is_organised=True)
        axis = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
        line = Line((0, 0), tuple(L * axis), L / 4)
        self.beam = models.mechanics.structural.beam.Isotropic(
            line,
            section,
            E,
            v,
            space_dim=space_dim,
            formulation=formulation,
        )
        self.beam.ky = self.beam.kz = 5 / 6
        mesh = Mesher().create_mesh_beams([self.beam], elem_type=elem_type)
        self.space_dim = space_dim
        self.groupElem = mesh.group_elem
        self.x = mesh.coord[:, :2] @ axis
        self.frame_e = get_frame(self.groupElem, self.beam.y_axis)

    def k_e(self) -> np.ndarray:
        formulation = self.beam.formulation
        return formulation.compute_element_stiffness(
            self.groupElem, self.beam.get_stiffness_matrix(), self.frame_e
        )

    def m_e(self, rho: float) -> np.ndarray:
        formulation = self.beam.formulation
        M = self.beam.get_mass_matrix()
        return formulation.compute_element_mass(self.groupElem, M, self.frame_e, rho)

    def field(self, **components) -> np.ndarray:
        """Nodal dofs, each named component in the beam's frame a function of the abscissa x."""
        names = {
            1: ["u"],
            2: ["u", "v", "rz"],
            3: ["u", "v", "w", "rx", "ry", "rz"],
        }
        names = names[self.space_dim]
        values = np.zeros((self.x.size, len(names)))
        for name, func in components.items():
            values[:, names.index(name)] = func(self.x)
        if self.space_dim > 1:
            frame = self.frame_e[0]
            values = (values.reshape(self.x.size, -1, 3) @ frame.T).reshape(
                values.shape
            )
        return values.ravel()

    def energy(self, k_e: np.ndarray, u: np.ndarray) -> float:
        return quadratic_form(self.groupElem, k_e, u)


BEAMS = {
    "1D": (1, EulerBernoulli()),
    "2D Euler-Bernoulli": (2, EulerBernoulli()),
    "2D Timoshenko": (2, Timoshenko()),
    "3D Euler-Bernoulli": (3, EulerBernoulli()),
    "3D Timoshenko": (3, Timoshenko()),
}


@functools.cache
def _beam(name: str) -> Beam:
    return Beam(*BEAMS[name])


def _forces(
    beam: Beam, u: np.ndarray, matrix_type: MatrixType = MatrixType.BEAM
) -> np.ndarray:
    """The formulation's internal forces (ne, nq, dpn) of the nodal field `u`, at `matrix_type`'s rule."""
    group_elem = beam.groupElem
    nq = group_elem.get_quadrature(matrix_type).num_quadrature_points
    u_e_q = FeArray.from_element_values(
        group_elem.locate_sol(u, len(_BeamFormulation.UNKNOWNS[beam.space_dim])), nq
    )
    forces = beam.beam.formulation.compute_internal_forces(
        group_elem, beam.beam.get_stiffness_matrix(), beam.frame_e, u_e_q, matrix_type
    )
    return np.asarray(forces)


def _bending(
    beam: Beam, a: float = 0.01, kappa: float = 0.02
) -> tuple[np.ndarray, float]:
    """Stretch u = a x and uniform curvature v = κx²/2, rz = κx, shear free: its energy EA a² L + EI κ² L."""
    model = beam.beam
    if beam.space_dim == 1:
        return beam.field(u=lambda x: a * x), E * model.area * a**2 * L
    u = beam.field(
        u=lambda x: a * x, v=lambda x: kappa * x**2 / 2, rz=lambda x: kappa * x
    )
    return u, (E * model.area * a**2 + E * model.Iz * kappa**2) * L


_TIMOSHENKO_STRAINS = {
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


def _integrate_bt_db(group_elem, B_e_q, D: np.ndarray, matrix_type) -> np.ndarray:
    """``∫ Bᵀ D B`` at `matrix_type`'s points, (ne, n, n)."""
    wj_e_q = group_elem.get_weighted_jacobian(matrix_type)
    ne, nq = wj_e_q.shape
    D_e_q = FeArray.broadcast(D, ne, nq, tensor_shape=D.shape)
    return (wj_e_q * (B_e_q.T @ D_e_q @ B_e_q)).integrate()


def _get_selective_reduced_k_e(
    group_elem, D: np.ndarray, space_dim: int
) -> np.ndarray:
    """Local Timoshenko K with the strains taken straight from N and dN: bending rows at ``MatrixType.BEAM``, shear rows at ``MatrixType.BEAM_SHEAR``."""
    strains = _TIMOSHENKO_STRAINS[space_dim]
    dof_n = len(strains)
    num_bending = {1: 1, 2: 2, 3: 4}[space_dim]
    parts = {
        MatrixType.BEAM: list(range(num_bending)),
        MatrixType.BEAM_SHEAR: list(range(num_bending, dof_n)),
    }
    k_e = np.zeros(
        (
            group_elem.num_elements,
            dof_n * group_elem.num_nodes_per_element,
            dof_n * group_elem.num_nodes_per_element,
        )
    )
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
                B_e_q[:, :, r, unknown::dof_n] += sign * values[name]
        B_e_q = FeArray.asfearray(B_e_q)
        k_e += _integrate_bt_db(group_elem, B_e_q, D[np.ix_(rows, rows)], matrix_type)
    return k_e


@functools.cache
def _timoshenko(space_dim: int, elem_type: ElemType) -> Beam:
    return Beam(space_dim, Timoshenko(), elem_type)


UNKNOWNS = {1: ["x"], 2: ["x", "y", "rz"], 3: ["x", "y", "z", "rx", "ry", "rz"]}


def _fields(space_dim: int) -> list[tuple[str, int | None, dict]]:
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


@functools.cache
def _two_elements(elem_type: ElemType):
    """(group_elem, x): two elements along x, of lengths 1 and 2.5, so that a hard-coded length shows."""
    contour = Domain((-0.05, -0.1), (0.05, 0.1))
    section = contour.create_mesh_2d([], ElemType.QUAD4, is_organised=True)
    lines = [Line((0, 0), (1, 0), 1.0), Line((1, 0), (3.5, 0), 2.5)]
    list_beam = [
        models.mechanics.structural.beam.Isotropic(
            line, section, E, v, space_dim=1, formulation=EulerBernoulli()
        )
        for line in lines
    ]
    mesh = Mesher().create_mesh_beams(list_beam, elem_type=elem_type)
    assert mesh.num_elements == 2
    return mesh.group_elem, mesh.coord[:, 0]

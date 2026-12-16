# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Groups, fields and forms of the operator tests."""

from types import SimpleNamespace
from typing import Callable

import numpy as np
import pytest

from easyfea import ElemType, Mesh, simulations
from easyfea.fem import FeArray, MatrixType, _GroupElem
from easyfea.fem.operators import bilinear, linear
from easyfea.geoms import Circle

# the operators integrate a hyperelastic law, and laws live in models (rule 7 exception)
from easyfea.models.mechanics.hyperelastic import NeoHookean

from tests._checks import nearest_rows, node_dofs

HYPERELASTIC = simulations.mechanics.Hyperelastic.problem_type
PRESSURE = simulations.ProblemType("pressure")
FIBER = (1.0, 2.0, 2.0)
"""The fiber direction of the active stress."""


# --- groups and fields ---


@pytest.fixture
def fields(
    construct_mesh: Callable[..., Mesh],
) -> Callable[..., tuple[_GroupElem, np.ndarray, np.ndarray]]:
    """`fields(elem_type, seed=0)` is (group_elem, u_n, u_{n+1}): two random configurations of the unit cell a small step apart."""

    def make(elem_type: ElemType, seed: int = 0):
        mesh = construct_mesh(elem_type)
        dim = mesh.dim
        rng = np.random.default_rng(seed)
        u_n = rng.standard_normal(mesh.num_nodes * dim) * 0.02
        u_np1 = u_n + rng.standard_normal(mesh.num_nodes * dim) * 0.02
        return mesh.group_elem, u_n, u_np1

    return make


@pytest.fixture
def material() -> Callable[..., NeoHookean]:
    """`material(group_elem, eta=0, tau=0)` is Neo-Hookean, viscous under `eta`, active along `FIBER` under `tau`."""

    def make(group_elem: _GroupElem, eta: float = 0.0, tau: float = 0.0):
        material = NeoHookean(K=1.0)
        material.eta = eta
        if tau:
            nq = group_elem.get_quadrature(MatrixType.RIGI).num_quadrature_points
            fiber_e_q = np.broadcast_to(FIBER, (group_elem.num_elements, nq, 3))
            material.set_active_stress_vec(FeArray.asfearray(fiber_e_q))
            material.active_stress = tau
        return material

    return make


@pytest.fixture
def faces(
    construct_mesh: Callable[..., Mesh],
) -> tuple[_GroupElem, np.ndarray, np.ndarray]:
    """Surface group of a 2-cell TETRA4 cube, a displacement of it, and its z = 2 face elements."""
    mesh = construct_mesh(ElemType.TETRA4, num_cells=2)
    group_elem = mesh.get_list_group_elem(2)[0]
    top = group_elem.get_elements_nodes(mesh.get_nodes_where(lambda x, y, z: z == 2))
    u = np.random.default_rng(4).standard_normal(mesh.num_nodes * 3) * 0.02
    return group_elem, u, top


@pytest.fixture
def curved_faces() -> tuple[_GroupElem, np.ndarray]:
    """Surface group of a TETRA10 cylinder (curved TRI6 faces) and a displacement of it."""
    mesh = Circle((0, 0), 2.0, 0.6).create_mesh_extrusion(
        [], (0, 0, 0.5), [2], ElemType.TETRA10
    )
    u = np.random.default_rng(4).standard_normal(mesh.num_nodes * 3) * 0.02
    return mesh.get_list_group_elem(2)[0], u


@pytest.fixture
def edges(construct_mesh: Callable[..., Mesh]) -> tuple[_GroupElem, np.ndarray]:
    """Edge group of a 2-cell TRI3 square and a small displacement of it."""
    mesh = construct_mesh(ElemType.TRI3, num_cells=2)
    u = np.random.default_rng(8).standard_normal(mesh.num_nodes * 2) * 1e-3
    return mesh.get_list_group_elem(1)[0], u


@pytest.fixture
def p2_faces(
    construct_mesh: Callable[..., Mesh],
) -> tuple[_GroupElem, _GroupElem, np.ndarray]:
    """Surface group of P2 u on a 2-cell TETRA4 cube (TRI6 over the space's points), that of the straight TETRA10 cube, and the DOF (dpn = 3) of the second at each DOF of the first."""
    mesh = construct_mesh(ElemType.TETRA4, num_cells=2)
    mesh_p2 = mesh._with_function_space(HYPERELASTIC, 2)
    space = mesh_p2._get_function_space(HYPERELASTIC)
    faces = space.get_list_group_elem(2)[0]
    iso = construct_mesh(ElemType.TETRA10, num_cells=2)
    rows = nearest_rows(space.coord, iso.coord)
    return faces, iso.get_list_group_elem(2)[0], node_dofs(rows, 3)


@pytest.fixture
def up_groups(
    construct_mesh: Callable[..., Mesh],
) -> Callable[..., tuple[_GroupElem, _GroupElem, np.ndarray, np.ndarray]]:
    """`up_groups(elem_type, order=None)` is u's and p's groups on one organised element mesh, and their DOFs (dpn = dim, 1): Taylor–Hood, p on the vertices of `elem_type`, or, given `order`, u at that order over a linear `elem_type` and p on its nodes."""

    def make(elem_type: ElemType, order: int | None = None):
        mesh = construct_mesh(elem_type)
        dim = mesh.dim
        if order is None:
            mesh = mesh._with_function_space(PRESSURE, 1)
        else:
            mesh = mesh._with_function_space(HYPERELASTIC, order)
        group_elem = mesh.group_elem
        space_u = mesh._get_function_space(HYPERELASTIC)
        space_p = mesh._get_function_space(PRESSURE)
        return (
            space_u.get_list_group_elem()[0],
            space_p.get_list_group_elem()[0],
            space_u.get_assembly(group_elem, dim),
            space_p.get_assembly(group_elem, 1),
        )

    return make


@pytest.fixture
def form_group(construct_mesh: Callable[..., Mesh]) -> Callable[..., _GroupElem]:
    """`form_group(order=None)` is the group of u on the 2 × 2 TRI3 square, over its space of that order."""

    def make(order: int | None = None) -> _GroupElem:
        mesh = construct_mesh(ElemType.TRI3, num_cells=2)
        if order is not None:
            mesh = mesh._with_function_space(HYPERELASTIC, order)
        return mesh._get_function_space(HYPERELASTIC).get_list_group_elem()[0]

    return make


# --- decorated forms ---
# module-level, because a decorated form pickles by the name of its function


@bilinear.form
def grad_dot_grad(u, v, *, k=1.0):
    # the full contraction: dot for a scalar field, ddot for a vector one
    grad = u.grad * v.grad
    return k * grad.sum(axis=tuple(range(2, grad.ndim)))


@bilinear.form
def uv(u, v):
    return u.dot(v)


@linear.form
def f_dot_v(v, *, f):
    return v.dot(f)


def double(v):
    return 2.0 * v


@pytest.fixture
def forms() -> SimpleNamespace:
    """The decorated forms `grad_dot_grad`, `uv` and `f_dot_v`, and the plain function `double`."""
    return SimpleNamespace(
        grad_dot_grad=grad_dot_grad, uv=uv, f_dot_v=f_dot_v, double=double
    )

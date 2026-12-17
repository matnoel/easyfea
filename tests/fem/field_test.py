# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import operator
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from easyfea.fem import (
    ElemType,
    FeArray,
    Field,
    MatrixType,
    _FieldOnGroupElem,
    sym_grad,
    trace,
)

from tests._checks import affine, rel_error
from tests.fem._checks import active_shape_function

G = np.array([[0.1, 0.2], [-0.3, 0.4]])
"""gradient of the affine vector field x ↦ G x"""

OPERATORS = {
    "*": operator.mul,
    "+": operator.add,
    "-": operator.sub,
    "/": operator.truediv,
}


def test_Field(subtests):
    U = "U"
    field = Field(U, 2, order=2)

    with subtests.test("is equal by value and hashable"):
        assert field.name == U
        assert field.num_dofs_per_node == 2
        assert field.order == 2
        assert field == Field(U, 2, order=2)
        assert hash(field) == hash(Field(U, 2, order=2))
        assert field != Field(U, 2)
        assert field != Field(U, 1, order=2)
    with subtests.test("takes order keyword only"):
        with pytest.raises(TypeError):
            Field(U, 2, 3)  # type: ignore [call-arg]
    with subtests.test("is immutable"):
        with pytest.raises(FrozenInstanceError):
            field.order = 1  # type: ignore [misc]
    with subtests.test("checks its values"):
        with pytest.raises(ValueError, match="num_dofs_per_node"):
            Field(U, 0)
        with pytest.raises(ValueError, match="order"):
            Field(U, 1, order=0)
    with subtests.test("has no per-group API"):
        # the form API is a type-checking aid on Field, never on a declaration at runtime
        assert not hasattr(field, "grad")
        assert not hasattr(field, "div")


def test__FieldOnGroupElem(construct_mesh, subtests):
    mesh = construct_mesh(ElemType.TRI6, num_cells=(2, 1))
    group_elem = mesh.group_elem

    with subtests.test("needs a group and a dpn within its dimension"):
        with pytest.raises(AssertionError):
            _FieldOnGroupElem(mesh, 1)  # type: ignore [arg-type]
        with pytest.raises(AssertionError):
            _FieldOnGroupElem(group_elem, 3)
    for dpn in (1, 2):
        with subtests.test(
            "value is the active shape function on the active dof", dpn=dpn
        ):
            field = _FieldOnGroupElem(group_elem, dpn)
            field._set_current_active_node(2)
            field._set_current_active_dof(dpn - 1)

            values = np.asarray(field())

            N = active_shape_function(field)
            assert values.shape == (*N.shape, dpn)
            assert np.array_equal(values[..., dpn - 1], N)
            assert not np.any(values[..., : dpn - 1])
    for name, op in OPERATORS.items():
        with subtests.test("arithmetic acts on its value in either order", op=name):
            field = _FieldOnGroupElem(group_elem, 1)
            N = np.asarray(field())

            assert rel_error(op(field, 2.0), op(N, 2.0)) < 1e-12
            assert rel_error(op(2.0, field), op(2.0, N)) < 1e-12
    with subtests.test("matmul acts on its value in either order"):
        field = _FieldOnGroupElem(group_elem, 2)
        field._set_current_active_dof(1)
        A = np.array([[1.0, 2.0], [3.0, 4.0]])
        value = np.asarray(field())

        assert rel_error(field @ A, value @ A, scale=1.0) < 1e-12
        assert rel_error(A @ field, value @ A.T, scale=1.0) < 1e-12


def test__FieldOnGroupElem_group_elem(construct_mesh):
    group_elem = construct_mesh(ElemType.TRI6, num_cells=(2, 1)).group_elem

    assert _FieldOnGroupElem(group_elem, 1).group_elem is group_elem


def test__FieldOnGroupElem_num_dofs_per_node(construct_mesh):
    group_elem = construct_mesh(ElemType.TRI6, num_cells=(2, 1)).group_elem

    assert _FieldOnGroupElem(group_elem, 2).num_dofs_per_node == 2


def test__FieldOnGroupElem_matrix_type(construct_mesh):
    group_elem = construct_mesh(ElemType.TRI6, num_cells=(2, 1)).group_elem

    rigi = _FieldOnGroupElem(group_elem, 1, MatrixType.RIGI)
    mass = _FieldOnGroupElem(group_elem, 1)

    assert rigi.matrix_type == MatrixType.RIGI and mass.matrix_type == MatrixType.MASS
    assert rigi().shape[1] < mass().shape[1], "fewer quadrature points"


def test__FieldOnGroupElem_get_coords(construct_mesh):
    group_elem = construct_mesh(ElemType.TRI6, num_cells=(2, 1)).group_elem
    field = _FieldOnGroupElem(group_elem, 1)
    expected = np.asarray(group_elem.get_quadrature_coordinates(MatrixType.MASS))

    x, y, z = field.get_coords()

    assert np.array_equal(np.asarray(field.get_coords(concatenate=True)), expected)
    assert np.array_equal(np.stack([x, y, z], -1), expected)


def test__FieldOnGroupElem_copy(construct_mesh):
    field = _FieldOnGroupElem(
        construct_mesh(ElemType.TRI6, num_cells=(2, 1)).group_elem, 1
    )

    copied = field.copy()
    copied._set_current_active_node(1)
    copied._get_dofs_values()[:] = 1

    assert field._get_current_active_node() == 0
    assert not np.any(field._get_dofs_values()), "independent"


def test__FieldOnGroupElem__get_current_active_node(construct_mesh):
    group_elem = construct_mesh(ElemType.TRI6, num_cells=(2, 1)).group_elem

    assert _FieldOnGroupElem(group_elem, 1)._get_current_active_node() == 0


def test__FieldOnGroupElem__set_current_active_node(construct_mesh):
    field = _FieldOnGroupElem(
        construct_mesh(ElemType.TRI6, num_cells=(2, 1)).group_elem, 1
    )

    field._set_current_active_node(5)

    assert field._get_current_active_node() == 5
    with pytest.raises(AssertionError):
        field._set_current_active_node(6)  # TRI6 has nodes 0 to 5


def test__FieldOnGroupElem__get_current_active_dof(construct_mesh):
    group_elem = construct_mesh(ElemType.TRI6, num_cells=(2, 1)).group_elem

    assert _FieldOnGroupElem(group_elem, 2)._get_current_active_dof() == 0


def test__FieldOnGroupElem__set_current_active_dof(construct_mesh):
    field = _FieldOnGroupElem(
        construct_mesh(ElemType.TRI6, num_cells=(2, 1)).group_elem, 2
    )

    field._set_current_active_dof(1)

    assert field._get_current_active_dof() == 1
    with pytest.raises(AssertionError):
        field._set_current_active_dof(2)


def test__FieldOnGroupElem__get_dofs_values(construct_mesh):
    mesh = construct_mesh(ElemType.TRI6, num_cells=(2, 1))

    values = _FieldOnGroupElem(mesh.group_elem, 2)._get_dofs_values()

    assert values.shape == (2 * mesh.num_nodes,) and not np.any(values)


def test__FieldOnGroupElem__set_dofs_values(construct_mesh):
    mesh = construct_mesh(ElemType.TRI6, num_cells=(2, 1))
    field = _FieldOnGroupElem(mesh.group_elem, 2)

    field._set_dofs_values(np.ones(2 * mesh.num_nodes))

    assert np.all(field._get_dofs_values() == 1)
    with pytest.raises(AssertionError):
        field._set_dofs_values(np.ones(mesh.num_nodes))  # one value per dof


def test__FieldOnGroupElem_dot(construct_mesh):
    group_elem = construct_mesh(ElemType.TRI6, num_cells=(2, 1)).group_elem
    u, v = _FieldOnGroupElem(group_elem, 2), _FieldOnGroupElem(group_elem, 2)
    v._set_current_active_dof(1)

    assert rel_error(u.dot(u), active_shape_function(u) ** 2) < 1e-12
    assert not np.any(u.dot(v))


def test__FieldOnGroupElem_ddot(construct_mesh):
    group_elem = construct_mesh(ElemType.TRI6, num_cells=(2, 1)).group_elem
    u = _FieldOnGroupElem(group_elem, 2)
    dN = np.asarray(group_elem.get_shape_derivatives(MatrixType.MASS, 1))[..., 0]

    assert rel_error(u.grad.ddot(u.grad), (dN**2).sum(-1)) < 1e-12
    with pytest.raises(ValueError):
        u.ddot(u)


def test__FieldOnGroupElem_div(construct_mesh, subtests):
    for elem_type in (ElemType.TRI3, ElemType.TRI6):
        mesh = construct_mesh(elem_type, num_cells=(2, 1))
        field = _FieldOnGroupElem(mesh.group_elem, 2)
        x_e_q = np.asarray(field.get_coords(concatenate=True))[..., :2]
        if elem_type == ElemType.TRI3:
            # affine field: a constant divergence
            values = affine(mesh.coord, G)
            expected = np.broadcast_to(np.trace(G), x_e_q.shape[:2])
        else:
            # quadratic field (x², y²): div = 2x + 2y
            values = np.stack([mesh.coord[:, 0] ** 2, mesh.coord[:, 1] ** 2], 1).ravel()
            expected = 2 * x_e_q[..., 0] + 2 * x_e_q[..., 1]

        with subtests.test("is the trace of the gradient", elem_type=str(elem_type)):
            div_e_q = field.evaluate_at_elements(
                lambda u: u.div, values, return_mean_values=False
            )

            assert rel_error(div_e_q, expected) < 1e-10
    with subtests.test("needs a vector field"):
        scalar = _FieldOnGroupElem(mesh.group_elem, 1)

        with pytest.raises(ValueError, match="div"):
            scalar.evaluate_at_elements(lambda u: u.div, np.zeros(mesh.num_nodes))


def test__FieldOnGroupElem_grad(construct_mesh, subtests):
    mesh = construct_mesh(ElemType.TRI6, num_cells=(2, 1))
    group_elem = mesh.group_elem
    for dpn in (1, 2):
        with subtests.test(
            "of the shape functions reproduces the coordinates", dpn=dpn
        ):
            # Σₙ xₙ ⊗ ∇Nₙ = I: the gradient of x is the identity
            field = _FieldOnGroupElem(group_elem, dpn)
            total = 0.0
            for node in range(group_elem.num_nodes_per_element):
                field._set_current_active_node(node)
                grad = np.asarray(field.grad)
                if dpn == 2:
                    grad = grad[..., field._get_current_active_dof()]
                total += np.einsum(
                    "ei,eqj->eqij", mesh.coord[group_elem.connect[:, node], :2], grad
                )

            identity = np.broadcast_to(np.eye(2), total.shape)
            assert rel_error(total, identity, scale=1.0) < 1e-10
    with subtests.test("while evaluated is the field gradient"):
        field = _FieldOnGroupElem(group_elem, 2)

        grad_e = field.evaluate_at_elements(lambda u: u.grad, affine(mesh.coord, G))

        assert rel_error(grad_e, np.broadcast_to(G, grad_e.shape)) < 1e-10


def test__FieldOnGroupElem_evaluate_at_elements(construct_mesh, subtests):
    mesh = construct_mesh(ElemType.TRI6, num_cells=(2, 1))
    field = _FieldOnGroupElem(mesh.group_elem, 2)
    x_e_q = np.asarray(field.get_coords(concatenate=True))[..., :2]

    with subtests.test("gives element means or quadrature values"):
        values_e = field.evaluate_at_elements(
            lambda u: u() * 1.0, affine(mesh.coord, G)
        )
        values_e_q = field.evaluate_at_elements(
            lambda u: u() * 1.0, affine(mesh.coord, G), False
        )

        assert rel_error(values_e_q, x_e_q @ G.T) < 1e-12
        assert rel_error(values_e, (x_e_q @ G.T).mean(1)) < 1e-12
    with subtests.test("needs a FeArray"):
        with pytest.raises(AssertionError):
            field.evaluate_at_elements(lambda u: 1.0, np.zeros(2 * mesh.num_nodes))  # type: ignore [arg-type, return-value]


def test__FieldOnGroupElem_evaluate_at_nodes(construct_mesh):
    mesh = construct_mesh(ElemType.TRI6, num_cells=(2, 1))
    field = _FieldOnGroupElem(mesh.group_elem, 2)

    values_n = field.evaluate_at_nodes(lambda u: trace(u.grad), affine(mesh.coord, G))

    assert values_n.shape == (mesh.num_nodes,)
    assert rel_error(values_n, np.trace(G)) < 1e-10


def test__FieldOnGroupElem_interpolate(construct_mesh, subtests):
    mesh = construct_mesh(ElemType.TRI6, num_cells=(2, 1))
    field = _FieldOnGroupElem(mesh.group_elem, 1)
    x_e_q = np.asarray(field.get_coords(concatenate=True))[..., :2]
    for dpn in (1, 2):
        with subtests.test("is exact on an affine field", dpn=dpn):
            values = affine(mesh.coord, G).reshape(-1, 2)[:, :dpn].ravel()

            values_e_q = field.interpolate(values)

            assert isinstance(values_e_q, FeArray)
            assert rel_error(values_e_q, (x_e_q @ G.T)[..., :dpn]) < 1e-12


def test_sym_grad(construct_mesh):
    mesh = construct_mesh(ElemType.TRI6, num_cells=(2, 1))
    field = _FieldOnGroupElem(mesh.group_elem, 2)

    strain_e = field.evaluate_at_elements(sym_grad, affine(mesh.coord, G))

    expected = (G + G.T) / 2
    assert rel_error(strain_e, np.broadcast_to(expected, strain_e.shape)) < 1e-10

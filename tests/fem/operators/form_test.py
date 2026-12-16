# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""A decorated form runs the same dof-pair loop as the built-in operator it writes."""

import pickle

import pytest
import numpy as np

from easyfea.fem import ElemType, MatrixType, _Field, _GroupElem, operators
from easyfea.fem.operators import bilinear, linear

from tests._builders import element_mesh
from tests._numerics import affine, rel_error
from .._reference import MEASURES, MeshOf
from ._reference import HYPERELASTIC, assembled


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


def _group(order: int | None = None) -> "_GroupElem":
    mesh = element_mesh(2, ElemType.TRI3)
    if order is not None:
        mesh = mesh._with_function_space(HYPERELASTIC, order)
    return mesh._get_function_space(HYPERELASTIC).get_list_group_elem()[0]


# ----------------------------------------------------------------------------
# the operator
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("order", [None, 2])
@pytest.mark.parametrize("dpn", [1, 2])
def test_decorated_bilinear_forms_equal_the_builtin_operators(order, dpn):
    group = _group(order)
    u = _Field(group, dpn, MatrixType.RIGI)
    v = _Field(group, dpn, MatrixType.RIGI)

    K_e = grad_dot_grad(group, u=u, v=v, k=1.0)
    expected = operators.bilinear.grad_u_grad_v(
        group, num_dofs_per_node=dpn, matrix_type=MatrixType.RIGI
    )
    assert rel_error(K_e, expected) < 1e-12

    u_mass = _Field(group, dpn)
    v_mass = _Field(group, dpn)
    M_e = uv(group, u=u_mass, v=v_mass)
    expected = operators.bilinear.uv(group, num_dofs_per_node=dpn)
    assert rel_error(M_e, expected) < 1e-12


@pytest.mark.parametrize("order", [None, 2])
@pytest.mark.parametrize("dpn", [1, 2])
def test_decorated_linear_forms_equal_the_builtin_operators(order, dpn):
    group = _group(order)
    v = _Field(group, dpn)

    F_e = f_dot_v(group, v=v, f=np.ones(dpn))
    expected = operators.linear.v(group, num_dofs_per_node=dpn)
    assert rel_error(F_e, expected) < 1e-12


def test_decorated_form_is_restricted_to_elements():
    group = _group()
    v = _Field(group, 1)
    elements = np.array([0, group.num_elements - 1])

    full = uv(group, u=v, v=_Field(group, 1))
    restricted = uv(group, u=_Field(group, 1), v=_Field(group, 1), elements=elements)

    assert rel_error(restricted[elements], full[elements]) < 1e-14
    assert not np.any(np.delete(restricted, elements, axis=0))


def test_decorated_form_runs_on_two_groups():
    """A mixed block: the trial on a P2 group, the test on a P1 one."""
    group_p1 = _group()
    group_p2 = _group(2)
    u = _Field(group_p2, 1, MatrixType.RIGI)
    v = _Field(group_p1, 1, MatrixType.RIGI)

    K_e = grad_dot_grad(group_p1, group_p2, u=u, v=v)

    assert K_e.shape == (
        group_p1.num_elements,
        group_p1.num_nodes_per_element,
        group_p2.num_nodes_per_element,
    )


# ----------------------------------------------------------------------------
# patch tests
# ----------------------------------------------------------------------------


def test_mass_and_load_sum_to_the_area(mesh_of: MeshOf):
    mesh = mesh_of(ElemType.TRI3)
    group = mesh.group_elem
    area = MEASURES[2]

    assert (
        rel_error(uv(group, u=_Field(group, 1), v=_Field(group, 1)).sum(), area) < 1e-12
    )
    assert (
        rel_error(f_dot_v(group, v=_Field(group, 1), f=np.ones(1)).sum(), area) < 1e-12
    )


def test_stiffness_of_an_affine_field_is_exact(mesh_of: MeshOf):
    """fᵀ K f = ∫ |∇f|² = |a|² · area for f = a · x."""
    mesh = mesh_of(ElemType.TRI3)
    group = mesh.group_elem
    a = np.array([1.0, -2.0])
    f = affine(mesh.coord, a)

    K_e = grad_dot_grad(group, u=_Field(group, 1), v=_Field(group, 1), k=1.0)
    K = assembled(group, K_e, mesh.num_nodes)

    assert rel_error(f @ K @ f, a @ a * MEASURES[2]) < 1e-10
    assert np.abs(K @ np.ones(mesh.num_nodes)).max() < 1e-10


# ----------------------------------------------------------------------------
# decorators and pickling
# ----------------------------------------------------------------------------


def test_form_works_as_a_plain_call():
    assert bilinear.form(lambda u, v: u + v)(1, 2) == 3
    assert linear.form(lambda v: 2 * v)(3) == 6


def test_form_accepts_keyword_only_coefficients():
    form = bilinear.form(lambda u, v, *, k: k * u.dot(v))

    assert form.field_names == ("u", "v")


def test_form_matrix_type_is_mass_by_default_and_settable():
    assert bilinear.form(lambda u, v: u + v).matrix_type is MatrixType.MASS
    assert (
        bilinear.form(lambda u, v: u + v, matrix_type=MatrixType.RIGI).matrix_type
        is MatrixType.RIGI
    )
    assert linear.form(lambda v: v).matrix_type is MatrixType.MASS
    assert (
        linear.form(lambda v: v, matrix_type=MatrixType.RIGI).matrix_type
        is MatrixType.RIGI
    )


@pytest.mark.parametrize(
    "fn",
    [
        lambda u: u,
        lambda u, v, k: u,
        lambda u, v, *args: u,
        lambda u, v, **kwargs: u,
    ],
)
def test_bilinear_form_rejects_a_wrong_arity(fn):
    with pytest.raises(TypeError, match="form"):
        bilinear.form(fn)


@pytest.mark.parametrize(
    "fn",
    [
        lambda v, k: v,
        lambda *args: 0,
        lambda v, **kwargs: v,
    ],
)
def test_linear_form_rejects_a_wrong_arity(fn):
    with pytest.raises(TypeError, match="form"):
        linear.form(fn)


def test_decorated_form_pickles_as_itself():
    assert pickle.loads(pickle.dumps(grad_dot_grad)) is grad_dot_grad


def _plain(v):
    return 2.0 * v


def test_form_of_a_named_function_pickles_by_value():
    form = linear.form(_plain)

    copy = pickle.loads(pickle.dumps(form))

    assert copy is not form
    x = np.ones(3)
    assert np.array_equal(copy(x), form(x))

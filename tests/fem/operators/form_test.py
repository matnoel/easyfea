# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""A decorated form runs the same dof-pair loop as the built-in operator it writes."""

import pickle

import numpy as np

from easyfea.fem import ElemType, MatrixType, _FieldOnGroupElem, operators
from easyfea.fem.operators import bilinear, linear

from tests._checks import affine, rel_error
from tests.fem.operators._checks import assembled


def test__FormOperator_matrix_type(forms, subtests):
    with subtests.test("is mass by default"):
        assert forms.uv.matrix_type is MatrixType.MASS
        assert forms.f_dot_v.matrix_type is MatrixType.MASS
    with subtests.test("is settable"):
        form = bilinear.form(lambda u, v: u + v, matrix_type=MatrixType.RIGI)
        assert form.matrix_type is MatrixType.RIGI


def test__FormOperator_field_names(forms, subtests):
    with subtests.test("are the positional parameters, in order"):
        assert forms.uv.field_names == ("u", "v")
        assert forms.f_dot_v.field_names == ("v",)


def test__FormOperator___call__(construct_mesh, form_group, forms, subtests):
    for order in [None, 2]:
        for dpn in [1, 2]:
            group = form_group(order)
            with subtests.test(
                "bilinear equals the built-in operators", order=order, dpn=dpn
            ):
                u = _FieldOnGroupElem(group, dpn, MatrixType.RIGI)
                v = _FieldOnGroupElem(group, dpn, MatrixType.RIGI)

                K_e = forms.grad_dot_grad(group, u=u, v=v, k=1.0)
                expected = operators.bilinear.grad_u_grad_v(
                    group, num_dofs_per_node=dpn, matrix_type=MatrixType.RIGI
                )
                assert rel_error(K_e, expected) < 1e-12

                M_e = forms.uv(
                    group,
                    u=_FieldOnGroupElem(group, dpn),
                    v=_FieldOnGroupElem(group, dpn),
                )
                expected = operators.bilinear.uv(group, num_dofs_per_node=dpn)
                assert rel_error(M_e, expected) < 1e-12
            with subtests.test(
                "linear equals the built-in operators", order=order, dpn=dpn
            ):
                F_e = forms.f_dot_v(
                    group, v=_FieldOnGroupElem(group, dpn), f=np.ones(dpn)
                )
                expected = operators.linear.v(group, num_dofs_per_node=dpn)
                assert rel_error(F_e, expected) < 1e-12

    group = form_group()
    with subtests.test("is restricted to elements"):
        elements = np.array([0, group.num_elements - 1])

        full = forms.uv(
            group, u=_FieldOnGroupElem(group, 1), v=_FieldOnGroupElem(group, 1)
        )
        restricted = forms.uv(
            group,
            u=_FieldOnGroupElem(group, 1),
            v=_FieldOnGroupElem(group, 1),
            elements=elements,
        )

        assert rel_error(restricted[elements], full[elements]) < 1e-14
        assert not np.any(np.delete(restricted, elements, axis=0))

    with subtests.test("runs on two groups: the trial on a P2 group, the test on P1"):
        group_p2 = form_group(2)
        u = _FieldOnGroupElem(group_p2, 1, MatrixType.RIGI)
        v = _FieldOnGroupElem(group, 1, MatrixType.RIGI)

        K_e = forms.grad_dot_grad(group, group_p2, u=u, v=v)

        assert K_e.shape == (
            group.num_elements,
            group.num_nodes_per_element,
            group_p2.num_nodes_per_element,
        )

    mesh = construct_mesh(ElemType.TRI3, num_cells=2)
    group = mesh.group_elem
    with subtests.test("mass and load sum to the area"):
        mass = forms.uv(
            group, u=_FieldOnGroupElem(group, 1), v=_FieldOnGroupElem(group, 1)
        )
        load = forms.f_dot_v(group, v=_FieldOnGroupElem(group, 1), f=np.ones(1))
        assert rel_error(mass.sum(), 4.0) < 1e-12
        assert rel_error(load.sum(), 4.0) < 1e-12
    with subtests.test("stiffness of an affine field is exact: fᵀ K f = |a|² area"):
        a = np.array([1.0, -2.0])
        f = affine(mesh.coord, a)

        K_e = forms.grad_dot_grad(
            group, u=_FieldOnGroupElem(group, 1), v=_FieldOnGroupElem(group, 1), k=1.0
        )
        K = assembled(group, K_e, mesh.num_nodes)

        assert rel_error(f @ K @ f, a @ a * 4.0) < 1e-10
        assert np.abs(K @ np.ones(mesh.num_nodes)).max() < 1e-10


def test__FormOperator___reduce_ex__(forms, subtests):
    with subtests.test("a decorated form pickles as itself"):
        assert pickle.loads(pickle.dumps(forms.grad_dot_grad)) is forms.grad_dot_grad
    with subtests.test("the form of a named function pickles by value"):
        form = linear.form(forms.double)

        copy = pickle.loads(pickle.dumps(form))

        assert copy is not form
        x = np.ones(3)
        assert np.array_equal(copy(x), form(x))

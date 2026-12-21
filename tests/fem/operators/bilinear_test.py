# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Energies of affine fields are exact: uᵀ K u = measure · (closed-form energy density)."""

import functools

import numpy as np
import pytest

from easyfea.fem import ElemType, MatrixType, operators

from tests._checks import affine, isotropic_stiffness, mandel, quadratic_form, rel_error
from tests.fem._checks import G3
from tests.fem.operators._checks import assembled, assert_restricts

Bilinear = operators.bilinear

TYPES = [ElemType.TRI3, ElemType.TETRA4]


def test_form(subtests):
    with subtests.test("works as a plain call"):
        assert Bilinear.form(lambda u, v: u + v)(1, 2) == 3
    with subtests.test("accepts keyword-only coefficients"):
        form = Bilinear.form(lambda u, v, *, k: k * u.dot(v))

        assert form.field_names == ("u", "v")
    with subtests.test("matrix type is mass by default and settable"):
        assert Bilinear.form(lambda u, v: u + v).matrix_type is MatrixType.MASS
        form = Bilinear.form(lambda u, v: u + v, matrix_type=MatrixType.RIGI)
        assert form.matrix_type is MatrixType.RIGI
    for fn in [
        lambda u: u,
        lambda u, v, k: u,
        lambda u, v, *args: u,
        lambda u, v, **kwargs: u,
    ]:
        with subtests.test("rejects a wrong arity"):
            with pytest.raises(TypeError, match="form"):
                Bilinear.form(fn)


def test_grad_u_grad_v(construct_mesh, subtests):
    for elem_type in TYPES:
        mesh = construct_mesh(elem_type, num_cells=2)
        group_elem = mesh.group_elem
        with subtests.test(
            "energy of an affine field: fᵀ K f = coef |a|² measure, constants in the "
            "kernel",
            elem_type=str(elem_type),
        ):
            a = np.array([1.0, -2.0, 0.5])[: group_elem.dim]

            K_e = Bilinear.grad_u_grad_v(group_elem, 3.0)

            f = affine(mesh.coord, a)
            expected = 3.0 * a @ a * 2.0**group_elem.dim
            assert rel_error(quadratic_form(group_elem, K_e, f), expected) < 1e-10
            assert np.abs(K_e.sum(-1)).max() < 1e-10 * np.abs(K_e).max()
        with subtests.test("restricted to elements", elem_type=str(elem_type)):
            elements = np.array([0, group_elem.num_elements - 1])

            assert_restricts(
                lambda e: Bilinear.grad_u_grad_v(group_elem, elements=e), elements
            )
    with subtests.test("dpn = 3 repeats the scalar block, zero between components"):
        group_elem = construct_mesh(ElemType.TETRA4, num_cells=2).group_elem
        scalar = Bilinear.grad_u_grad_v(group_elem)
        vector = Bilinear.grad_u_grad_v(group_elem, num_dofs_per_node=3)
        for c in range(3):
            for d in range(3):
                expected = scalar if c == d else np.zeros_like(scalar)
                assert np.array_equal(vector[:, c::3, d::3], expected)


def test_uv(construct_mesh, p2_faces, subtests):
    for elem_type in TYPES:
        group_elem = construct_mesh(elem_type, num_cells=2).group_elem
        for dpn in [1, 3]:
            with subtests.test(
                "mass sums to ndpn times the measure",
                elem_type=str(elem_type),
                num_dofs_per_node=dpn,
            ):
                M_e = Bilinear.uv(group_elem, 2.0, dpn)

                assert M_e.shape[-1] == group_elem.num_nodes_per_element * dpn
                expected = 2.0 * dpn * 2.0**group_elem.dim
                assert rel_error(M_e.sum(), expected) < 1e-12
        with subtests.test(
            "per element coefficient and restriction", elem_type=str(elem_type)
        ):
            coef_e = np.arange(group_elem.num_elements, dtype=float)
            elements = np.arange(0, group_elem.num_elements, 3)

            M_e = Bilinear.uv(group_elem, coef_e, elements=elements)

            element_volumes = group_elem.integrate_over_elements()
            expected = coef_e[elements] * element_volumes[elements]
            assert rel_error(M_e.sum((1, 2))[elements], expected) < 1e-12
            assert not np.any(np.delete(M_e, elements, axis=0))
    with subtests.test("dpn = 3 repeats the scalar block, zero between components"):
        group_elem = construct_mesh(ElemType.TETRA4, num_cells=2).group_elem
        scalar = Bilinear.uv(group_elem)
        vector = Bilinear.uv(group_elem, num_dofs_per_node=3)
        for c in range(3):
            for d in range(3):
                expected = scalar if c == d else np.zeros_like(scalar)
                assert np.array_equal(vector[:, c::3, d::3], expected)
    for elem_type in [ElemType.TETRA10, ElemType.HEXA27, ElemType.PRISM18]:
        with subtests.test(
            "mass of an affine field on quadratic elements: fᵀ M f = ∫ f² dΩ",
            elem_type=str(elem_type),
        ):
            mesh = construct_mesh(elem_type, num_cells=2)
            group_elem = mesh.group_elem
            f = affine(mesh.coord, [1.0, -2.0, 0.5])

            M_e = Bilinear.uv(group_elem)

            expected = group_elem.integrate_over_elements(
                lambda x, y, z: (x - 2 * y + 0.5 * z) ** 2
            ).sum()
            assert rel_error(quadratic_form(group_elem, M_e, f), expected) < 1e-12
    with subtests.test("with P2 u on TRI3 is the straight TRI6"):
        group_elem, iso_elem, dofs = p2_faces
        size = iso_elem.num_nodes * 3
        operator = functools.partial(Bilinear.uv, coef=3.0, num_dofs_per_node=3)

        K = assembled(group_elem, operator(group_elem), size)
        K_iso = assembled(iso_elem, operator(iso_elem), size)[dofs][:, dofs]
        assert rel_error(K, K_iso) < 1e-12


def test_linearized_elasticity(construct_mesh, subtests):
    for elem_type in TYPES:
        mesh = construct_mesh(elem_type, num_cells=2)
        group_elem = mesh.group_elem
        dim = group_elem.dim
        C = isotropic_stiffness(dim)
        with subtests.test(
            "energy of an affine displacement: uᵀ K u = measure ε : C : ε",
            elem_type=str(elem_type),
        ):
            G = G3[:dim, :dim]
            u = affine(mesh.coord, G)

            K_e = Bilinear.linearized_elasticity(group_elem, C)

            eps = mandel(G)
            energy = quadratic_form(group_elem, K_e, u)
            assert rel_error(energy, 2.0**dim * eps @ C @ eps) < 1e-10
        with subtests.test("restricted to elements", elem_type=str(elem_type)):
            assert_restricts(
                lambda e: Bilinear.linearized_elasticity(group_elem, C, e),
                np.array([0]),
            )


def test_mass_along_normal(construct_mesh, p2_faces, subtests):
    with subtests.test("weighs only the normal component"):
        # a flat face in the xy plane: u = e_z carries the area, u = e_x nothing
        mesh = construct_mesh(ElemType.TRI3, num_cells=(2, 1))
        group_elem = mesh.group_elem
        ez = np.tile([0.0, 0, 1], mesh.num_nodes)
        ex = np.tile([1.0, 0, 0], mesh.num_nodes)

        K_e = Bilinear.mass_along_normal(group_elem, 3.0)

        assert rel_error(quadratic_form(group_elem, K_e, ez), 3.0 * 2.0) < 1e-12
        assert quadratic_form(group_elem, K_e, ex) == 0
        assert_restricts(
            lambda e: Bilinear.mass_along_normal(group_elem, 3.0, e), np.array([0])
        )
    with subtests.test("with P2 u on TRI3 is the straight TRI6"):
        group_elem, iso_elem, dofs = p2_faces
        size = iso_elem.num_nodes * 3
        operator = functools.partial(Bilinear.mass_along_normal, coef=3.0)

        K = assembled(group_elem, operator(group_elem), size)
        K_iso = assembled(iso_elem, operator(iso_elem), size)[dofs][:, dofs]
        assert rel_error(K, K_iso) < 1e-12


def test_grad_u_a_grad_v(construct_mesh, subtests):
    A3 = np.array([[2.0, 0.5, 0.1], [0.5, 1.0, 0.2], [0.1, 0.2, 3.0]])
    for elem_type in TYPES:
        with subtests.test(
            "energy of an affine field: fᵀ K f = coef aᵀ A a measure",
            elem_type=str(elem_type),
        ):
            mesh = construct_mesh(elem_type, num_cells=2)
            group_elem = mesh.group_elem
            dim = group_elem.dim
            a = np.array([1.0, -2.0, 0.5])[:dim]
            A = A3[:dim, :dim]

            K_e = Bilinear.grad_u_a_grad_v(group_elem, A, 2.0)

            f = affine(mesh.coord, a)
            expected = 2.0 * a @ A @ a * 2.0**dim
            assert rel_error(quadratic_form(group_elem, K_e, f), expected) < 1e-10

    mesh = construct_mesh(TYPES[0], num_cells=2)
    group_elem = mesh.group_elem
    dim = group_elem.dim
    A = np.diag(np.arange(1.0, dim + 1))
    K_e = Bilinear.grad_u_a_grad_v(group_elem, A)

    with subtests.test("num_dofs_per_node: the scalar block on each component"):
        K_vec_e = Bilinear.grad_u_a_grad_v(group_elem, A, num_dofs_per_node=dim)
        npe = group_elem.num_nodes_per_element
        assert K_vec_e.shape == (group_elem.num_elements, npe * dim, npe * dim)
        assert np.allclose(K_vec_e[:, ::dim, ::dim], K_e)
        assert np.allclose(K_vec_e[:, ::dim, 1::dim], 0.0)

    with subtests.test("elements: exact zero outside"):
        K_sub_e = Bilinear.grad_u_a_grad_v(group_elem, A, elements=np.array([0]))
        assert np.allclose(K_sub_e[0], K_e[0])
        assert np.allclose(K_sub_e[1:], 0.0)

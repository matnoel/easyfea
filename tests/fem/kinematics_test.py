# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Every strain measure of an affine displacement u = G x is exact at every quadrature point: F = I + G."""

import pytest
import numpy as np

from easyfea.fem import ElemType, MatrixType, Kinematics

from tests._checks import (
    G3,
    H3,
    affine,
    cofactor,
    in_dim,
    mandel,
    mandel_matrix,
    pad,
)

T1 = np.array([1.0, 2.0, 2.0]) / 3
T2 = np.array([2.0, -2.0, 1.0]) / 3

FLAT_SIZE = {1: 1, 2: 3, 3: 6}
"""Kelvin–Mandel components per dimension."""


def test_Kinematics(construct_mesh, subtests):
    mesh = construct_mesh(ElemType.QUAD8, num_cells=(2, 1))

    with subtests.test("rejects a displacement of the wrong size"):
        with pytest.raises(AssertionError):
            Kinematics(mesh.group_elem, np.zeros(2 * mesh.num_nodes + 1))

    # values per node: beams on lines, 2 or 3 on a face, 3 in a volume
    for elem_type, num_cells, accepted, refused in (
        (ElemType.SEG3, 2, (1, 2, 3, 6), (4, 5)),
        (ElemType.QUAD8, (2, 1), (2, 3), (1, 4, 6)),
        (ElemType.HEXA20, (2, 1, 1), (3,), (1, 2, 4, 6)),
    ):
        group_elem = construct_mesh(elem_type, num_cells=num_cells).group_elem
        for dpn in accepted:
            with subtests.test(
                "accepts a size a displacement has", elem_type=str(elem_type), dpn=dpn
            ):
                Kinematics(group_elem, np.zeros(group_elem.num_nodes * dpn))
        for dpn in refused:
            with subtests.test(
                "refuses a size no displacement has", elem_type=str(elem_type), dpn=dpn
            ):
                with pytest.raises(AssertionError, match="displacement field"):
                    Kinematics(group_elem, np.zeros(group_elem.num_nodes * dpn))


def test_Kinematics__check_format(construct_mesh, subtests):
    with subtests.test("needs a group of elements"):
        mesh = construct_mesh(ElemType.QUAD8, num_cells=(2, 1))

        Kinematics._check_format(mesh.group_elem, np.zeros(2 * mesh.num_nodes))
        with pytest.raises(AssertionError):
            Kinematics._check_format(mesh, np.zeros(2 * mesh.num_nodes))  # type: ignore [arg-type]


def test_Kinematics_group_elem(cases, subtests):
    for case in cases:
        with subtests.test("is the given group", dim=case.dim):
            assert case.kinematics.group_elem is case.mesh.group_elem


def test_Kinematics_displacement(cases, subtests):
    for case in cases:
        with subtests.test("is the given field", dim=case.dim):
            assert np.array_equal(
                case.kinematics.displacement,
                affine(case.mesh.coord, G3[: case.dim, : case.dim]),
            )


def test_Kinematics_matrix_type(cases, subtests):
    for case in cases:
        with subtests.test("is read only", dim=case.dim):
            assert case.kinematics.matrix_type == MatrixType.RIGI
            with pytest.raises(AttributeError):
                case.kinematics.matrix_type = MatrixType.MASS  # type: ignore[misc]


def test_Kinematics_displacement_e_q(cases, subtests):
    for case in cases:
        with subtests.test("repeats the element dofs and is not cached", dim=case.dim):
            kinematics = case.kinematics
            group_elem = kinematics.group_elem
            nq = group_elem.get_quadrature(kinematics.matrix_type).num_quadrature_points

            u_e_q = kinematics.displacement_e_q

            assert u_e_q.shape == (
                group_elem.num_elements,
                nq,
                group_elem.num_nodes_per_element * case.dim,
            )
            u_e = kinematics.displacement[group_elem.get_assembly(case.dim)]
            assert np.array_equal(np.asarray(u_e_q)[:, -1], u_e)
            assert kinematics.displacement_e_q is not u_e_q


def test_Kinematics__get_dims(cases, subtests):
    for case in cases:
        with subtests.test("reads the displacement dimension", dim=case.dim):
            group_elem = case.mesh.group_elem
            nq = group_elem.get_quadrature(MatrixType.RIGI).num_quadrature_points

            assert case.kinematics._get_dims() == (
                group_elem.num_elements,
                nq,
                case.dim,
            )


def test_Kinematics_broadcast(cases, subtests):
    for case in cases:
        ne = case.mesh.num_elements
        nq = case.mesh.group_elem.get_quadrature(MatrixType.RIGI).num_quadrature_points
        with subtests.test("holds a constant tensor at the points", dim=case.dim):
            values = case.kinematics.broadcast(np.eye(3), tensor_shape=(3, 3))
            assert values.shape == (ne, nq, 3, 3)
        with subtests.test("any other shape raises", dim=case.dim):
            with pytest.raises(ValueError):
                case.kinematics.broadcast(np.zeros(ne + 1), tensor_shape=())


def test_Kinematics_broadcast_coef(cases, subtests):
    for case in cases:
        ne = case.mesh.num_elements
        nq = case.mesh.group_elem.get_quadrature(MatrixType.RIGI).num_quadrature_points
        broadcast_coef = case.kinematics.broadcast_coef
        with subtests.test("a scalar stays a float", dim=case.dim):
            assert broadcast_coef(2.0) == 2.0
            assert isinstance(broadcast_coef(2.0), float)
        with subtests.test("holds a value per element at the points", dim=case.dim):
            values = broadcast_coef(np.arange(ne, dtype=float))
            assert values.shape == (ne, nq)
            assert np.array_equal(values[:, -1], np.arange(ne))
        with subtests.test("any other shape raises", dim=case.dim):
            with pytest.raises(ValueError):
                broadcast_coef(np.zeros(ne + 1))


def test_Kinematics_dim(cases, subtests):
    for case in cases:
        with subtests.test("is the displacement dimension", dim=case.dim):
            assert case.kinematics.dim == case.dim


def test_Kinematics_compute_grad_u(construct_mesh, cases, monkeypatch, subtests):
    for case in cases:
        with subtests.test("is the gradient padded to 3x3", dim=case.dim):
            case.assert_everywhere(case.kinematics.compute_grad_u(), case.G)

    with subtests.test("is computed once"):
        mesh = construct_mesh(ElemType.QUAD8, num_cells=(2, 1))
        group_elem = mesh.group_elem
        kinematics = Kinematics(group_elem, affine(mesh.coord, G3[:2, :2]))
        calls = []
        original = group_elem.get_gradient

        def counting(*args, **kwargs):
            calls.append(1)
            return original(*args, **kwargs)

        monkeypatch.setattr(group_elem, "get_gradient", counting)

        grad_u = kinematics.compute_grad_u()
        kinematics.compute_jacobian_matrix()
        kinematics.compute_green_lagrange()

        assert kinematics.compute_grad_u() is grad_u
        assert len(calls) == 1


def test_Kinematics_compute_jacobian_matrix(cases, subtests):
    for case in cases:
        with subtests.test("is the identity plus the gradient", dim=case.dim):
            case.assert_everywhere(case.kinematics.compute_jacobian_matrix(), case.F)


def test_Kinematics_compute_jacobian(cases, subtests):
    for case in cases:
        with subtests.test("is the determinant of F", dim=case.dim):
            case.assert_everywhere(
                case.kinematics.compute_jacobian(), np.linalg.det(case.F)
            )


def test_Kinematics_compute_c(cases, subtests):
    for case in cases:
        with subtests.test("is FᵀF", dim=case.dim):
            case.assert_everywhere(case.kinematics.compute_c(), case.C)


def test_Kinematics__compute_c(cases, subtests):
    for case in cases:
        with subtests.test("lists the components row by row", dim=case.dim):
            components = case.kinematics._compute_c()

            assert len(components) == 9
            for component, expected in zip(components, case.C.ravel()):
                case.assert_everywhere(component, expected)


def test_Kinematics_compute_green_lagrange(cases, subtests):
    for case in cases:
        with subtests.test("is (C - I) / 2", dim=case.dim):
            E = case.kinematics.compute_green_lagrange()

            case.assert_everywhere(E, (case.C - np.eye(3)) / 2)


def test_Kinematics_compute_epsilon(cases, subtests):
    for case in cases[1:]:  # no B operator in 1D
        with subtests.test("is the Mandel symmetric gradient", dim=case.dim):
            epsilon = case.kinematics.compute_epsilon()

            case.assert_everywhere(epsilon, mandel(case.G, case.dim))
            assert case.kinematics.compute_epsilon() is epsilon


def test_Kinematics_compute_epsilon_3d(cases, subtests):
    for case in cases[1:]:
        with subtests.test("pads the strain", dim=case.dim):
            epsilon = case.kinematics.compute_epsilon_3d()

            assert epsilon.shape[-1] == 6
            case.assert_everywhere(epsilon, mandel(case.G, 3))


def test_Kinematics_compute_edot_vec(cases, subtests):
    for case in cases[1:]:  # De is 2D or 3D
        with subtests.test("is sym(Fᵀ ∇v)", dim=case.dim):
            H = pad(H3, case.dim)
            velocity = affine(case.mesh.coord, H3[: case.dim, : case.dim])

            Edot = case.kinematics.compute_edot_vec(velocity)

            case.assert_everywhere(Edot, mandel(case.F.T @ H, case.dim))


def test_Kinematics_compute_de(cases, subtests):
    for case in cases[1:]:  # De is 2D or 3D
        with subtests.test("maps a flat ∇v to sym(Fᵀ ∇v)", dim=case.dim):
            dim = case.dim
            H = pad(H3, dim)

            De = case.kinematics.compute_de()

            values = np.asarray(De) @ H[:dim, :dim].ravel()
            case.assert_everywhere(values, mandel(case.F.T @ H, dim))


def test_Kinematics_compute_deta(cases, subtests):
    for case in cases[1:]:  # Deta is 2D or 3D
        with subtests.test(
            "maps a flat ∇δu to sym(∇vᵀ ∇δu) at fixed velocity", dim=case.dim
        ):
            dim = case.dim
            H = pad(H3, dim)
            K = pad(G3.T, dim)

            Deta = case.kinematics.compute_deta(affine(case.mesh.coord, H3[:dim, :dim]))

            values = np.asarray(Deta) @ K[:dim, :dim].ravel()
            case.assert_everywhere(values, mandel(H.T @ K, dim))


def test_Kinematics_compute_I1(cases, subtests):
    for case in cases:
        with subtests.test("is the trace of C", dim=case.dim):
            case.assert_everywhere(case.kinematics.compute_I1(), np.trace(case.C))


def test_Kinematics_compute_dI1dC(cases, subtests):
    for case in cases:
        with subtests.test("is the identity", dim=case.dim):
            case.assert_everywhere(
                case.kinematics.compute_dI1dC(), mandel(np.eye(3), case.dim)
            )


def test_Kinematics_compute_d2I1dC(cases, subtests):
    for case in cases:
        with subtests.test("is zero", dim=case.dim):
            d2I1dC = case.kinematics.compute_d2I1dC()

            assert d2I1dC.shape[-1] == FLAT_SIZE[case.dim]
            assert not np.any(d2I1dC)


def test_Kinematics_compute_I2(cases, subtests):
    for case in cases:
        with subtests.test("is the second invariant", dim=case.dim):
            C = case.C
            I2 = (np.trace(C) ** 2 - np.trace(C @ C)) / 2

            case.assert_everywhere(case.kinematics.compute_I2(), I2)


def test_Kinematics_compute_dI2dC(cases, subtests):
    for case in cases:
        with subtests.test("is I1 I - C", dim=case.dim):
            C = case.C

            dI2dC = case.kinematics.compute_dI2dC()

            case.assert_everywhere(dI2dC, mandel(np.trace(C) * np.eye(3) - C, case.dim))


def test_Kinematics_compute_d2I2dC(cases, subtests):
    for case in cases:
        with subtests.test("differentiates I1 I - C", dim=case.dim):
            expected = mandel_matrix(case.dim, lambda dC: np.trace(dC) * np.eye(3) - dC)

            case.assert_everywhere(case.kinematics.compute_d2I2dC(), expected)


def test_Kinematics_compute_I3(cases, subtests):
    for case in cases:
        with subtests.test("is the determinant of C", dim=case.dim):
            case.assert_everywhere(case.kinematics.compute_I3(), np.linalg.det(case.C))


def test_Kinematics_compute_dI3dC(cases, subtests):
    for case in cases:
        with subtests.test("is the cofactor of C", dim=case.dim):
            case.assert_everywhere(
                case.kinematics.compute_dI3dC(), mandel(cofactor(case.C), case.dim)
            )


def test_Kinematics_compute_d2I3dC(cases, subtests):
    for case in cases:
        with subtests.test("differentiates the cofactor", dim=case.dim):
            # the cofactor is quadratic in C: a central difference is exact
            C, h = case.C, 1e-3

            def dcof(dC: np.ndarray) -> np.ndarray:
                return (cofactor(C + h * dC) - cofactor(C - h * dC)) / (2 * h)

            expected = mandel_matrix(case.dim, dcof)

            case.assert_everywhere(case.kinematics.compute_d2I3dC(), expected)


def test_Kinematics__get_normalized_components(cases, subtests):
    for case in cases:
        with subtests.test("zeroes the components above dim", dim=case.dim):
            components = case.kinematics._get_normalized_components(T1)

            for component, expected in zip(components, in_dim(T1, case.dim)):
                case.assert_everywhere(component, expected)


def test_Kinematics__compute_anisotropic_invariants(cases, subtests):
    for case in cases:
        with subtests.test("is t1 C t2", dim=case.dim):
            t1, t2 = in_dim(T1, case.dim), in_dim(T2, case.dim)

            value = case.kinematics._compute_anisotropic_invariants(T1, T2)

            case.assert_everywhere(value, t1 @ case.C @ t2)


def test_Kinematics__compute_anisotropic_invariants_first_derivatives(cases, subtests):
    for case in cases:
        with subtests.test("is sym(t1 ⊗ t2)", dim=case.dim):
            t1, t2 = in_dim(T1, case.dim), in_dim(T2, case.dim)

            values = case.kinematics._compute_anisotropic_invariants_first_derivatives(
                T1, T2
            )

            case.assert_everywhere(values, mandel(np.outer(t1, t2), case.dim))


def test_Kinematics_compute_I4(construct_mesh, cases, subtests):
    for case in cases:
        t = in_dim(T1, case.dim)
        with subtests.test("is t C t", dim=case.dim):
            case.assert_everywhere(case.kinematics.compute_I4(T1), t @ case.C @ t)
        with subtests.test("takes a direction per element", dim=case.dim):
            ne = case.mesh.group_elem.num_elements

            I4 = case.kinematics.compute_I4(np.tile(T1, (ne, 1)))

            case.assert_everywhere(I4, t @ case.C @ t)
    with subtests.test("rejects a direction sampled at another rule"):
        mesh = construct_mesh(ElemType.HEXA20, num_cells=(2, 1, 1))
        kinematics = Kinematics(
            mesh.group_elem, np.zeros(3 * mesh.num_nodes), MatrixType.RIGI
        )
        T = mesh.group_elem.interpolate_at_quadrature_points(
            np.tile(T1, mesh.num_nodes), MatrixType.order(1)
        )

        with pytest.raises(ValueError, match="integration rule"):
            kinematics.compute_I4(T)


def test_Kinematics_compute_dI4dC(cases, subtests):
    for case in cases:
        with subtests.test("is t ⊗ t", dim=case.dim):
            t = in_dim(T1, case.dim)

            case.assert_everywhere(
                case.kinematics.compute_dI4dC(T1), mandel(np.outer(t, t), case.dim)
            )


def test_Kinematics_compute_d2I4dC(cases, subtests):
    for case in cases:
        with subtests.test("is zero", dim=case.dim):
            assert not np.any(case.kinematics.compute_d2I4dC())


def test_Kinematics_compute_I6(cases, subtests):
    for case in cases:
        with subtests.test("is t C t", dim=case.dim):
            t = in_dim(T2, case.dim)

            case.assert_everywhere(case.kinematics.compute_I6(T2), t @ case.C @ t)


def test_Kinematics_compute_dI6dC(cases, subtests):
    for case in cases:
        with subtests.test("is t ⊗ t", dim=case.dim):
            t = in_dim(T2, case.dim)

            case.assert_everywhere(
                case.kinematics.compute_dI6dC(T2), mandel(np.outer(t, t), case.dim)
            )


def test_Kinematics_compute_d2I6dC(cases, subtests):
    for case in cases:
        with subtests.test("is zero", dim=case.dim):
            assert not np.any(case.kinematics.compute_d2I6dC())


def test_Kinematics_compute_I8(cases, subtests):
    for case in cases:
        with subtests.test("is t1 C t2", dim=case.dim):
            t1, t2 = in_dim(T1, case.dim), in_dim(T2, case.dim)

            case.assert_everywhere(case.kinematics.compute_I8(T1, T2), t1 @ case.C @ t2)


def test_Kinematics_compute_dI8dC(cases, subtests):
    for case in cases:
        with subtests.test("is sym(t1 ⊗ t2)", dim=case.dim):
            t1, t2 = in_dim(T1, case.dim), in_dim(T2, case.dim)

            dI8dC = case.kinematics.compute_dI8dC(T1, T2)

            case.assert_everywhere(dI8dC, mandel(np.outer(t1, t2), case.dim))


def test_Kinematics_compute_d2I8dC(cases, subtests):
    for case in cases:
        with subtests.test("is zero", dim=case.dim):
            assert not np.any(case.kinematics.compute_d2I8dC())

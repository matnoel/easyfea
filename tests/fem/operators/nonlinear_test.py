# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""A wrong tangent only slows Newton, never shows as a wrong answer: each one is checked against finite differences of the residual it linearizes."""

import functools

import numpy as np
import pytest

from easyfea.fem import ElemType, MatrixType, FeArray, Kinematics, operators

from tests._checks import affine, assert_tangent_matches_fd, mandel, rel_error
from tests.fem._checks import G3, H3
from tests.fem.operators._checks import (
    assembled,
    assert_operator_tangent_matches_fd,
    assert_restricts,
    element_dot,
)

NonLinear = operators.nonlinear

TYPES = [ElemType.TRI3, ElemType.TETRA4]

FIBER = np.array([1.0, 2.0, 2.0]) / 3
"""The unit fiber of `material(tau=...)`."""

NORMAL = np.array([0.1, 1.0, 0.0]) / np.linalg.norm([0.1, 1.0])
OBSTACLE = np.array([0.0, 0.05, 0.0])
"""a plane through OBSTACLE with outward normal NORMAL: the bottom edge sits in it"""

UP_PAIRS = {
    "TRI6": (ElemType.TRI6, None),
    "QUAD9": (ElemType.QUAD9, None),
    "TETRA10": (ElemType.TETRA10, None),
    "HEXA27": (ElemType.HEXA27, None),
    "PRISM18": (ElemType.PRISM18, None),
    "P2 on TETRA4": (ElemType.TETRA4, 2),
}
"""Taylor–Hood pairs, (elem_type, order of u over a linear elem_type)."""

UP_RULE = MatrixType.order(4)


def test_second_piola_kirchhoff_stress_tensor(fields, material, subtests):
    for elem_type in TYPES:
        group_elem, u, _ = fields(elem_type)
        dim = group_elem.dim
        mat = material(group_elem)

        def spk(u_):
            return NonLinear.second_piola_kirchhoff_stress_tensor(
                mat, Kinematics(group_elem, u_, MatrixType.RIGI)
            )

        with subtests.test(
            "tangent matches finite differences", elem_type=str(elem_type)
        ):
            assert_operator_tangent_matches_fd(spk, u, group_elem)

        with subtests.test(
            "tangent is symmetric: a hyperelastic tangent without follower loads",
            elem_type=str(elem_type),
        ):
            K, _ = spk(u)

            assert rel_error(K, K.transpose(0, 2, 1)) < 1e-10

        with subtests.test(
            "residual does the virtual work of S: R · δu = area S : sym(Fᵀ H)",
            elem_type=str(elem_type),
        ):
            # u = G x, δu = H x
            kinematics = Kinematics(
                group_elem,
                affine(group_elem.coord, G3[:dim, :dim]),
                MatrixType.RIGI,
            )

            _, R = NonLinear.second_piola_kirchhoff_stress_tensor(mat, kinematics)

            F = np.eye(3)
            F[:dim, :dim] += G3[:dim, :dim]
            H = np.zeros((3, 3))
            H[:dim, :dim] = H3[:dim, :dim]
            dE = mandel(F.T @ H, dim)
            S = np.asarray(mat.compute_dWde(kinematics))[0, 0]
            work = element_dot(group_elem, R, affine(group_elem.coord, H3[:dim, :dim]))
            assert rel_error(work, S @ np.asarray(dE)) < 1e-10


def test_active_stress_tensor(fields, material, construct_mesh, subtests):
    for elem_type in TYPES:
        group_elem, u, _ = fields(elem_type, seed=6)
        dim = group_elem.dim
        mat = material(group_elem, tau=0.5)

        with subtests.test(
            "tangent matches finite differences", elem_type=str(elem_type)
        ):

            def active(u_):
                return NonLinear.active_stress_tensor(
                    mat, Kinematics(group_elem, u_, MatrixType.RIGI)
                )

            assert_operator_tangent_matches_fd(active, u, group_elem)

        with subtests.test(
            "residual at rest does the fiber work: R · δu = area τ T̂ · sym(H) T̂",
            elem_type=str(elem_type),
        ):
            # u = 0, δu = H x
            kinematics = Kinematics(
                group_elem, np.zeros(group_elem.num_nodes * dim), MatrixType.RIGI
            )

            _, R = NonLinear.active_stress_tensor(mat, kinematics)

            T = FIBER.copy()
            T[dim:] = 0
            H = np.zeros((3, 3))
            H[:dim, :dim] = H3[:dim, :dim]
            work = element_dot(group_elem, R, affine(group_elem.coord, H3[:dim, :dim]))
            assert rel_error(work, 0.5 * T @ H @ T) < 1e-12

    with subtests.test("without active stress returns nothing"):
        group_elem = construct_mesh(ElemType.HEXA8).group_elem
        kinematics = Kinematics(
            group_elem, np.zeros(group_elem.num_nodes * 3), MatrixType.RIGI
        )

        assert NonLinear.active_stress_tensor(material(group_elem), kinematics) == (
            None,
            None,
        )


def test_kelvin_voigt_damping(fields, material, construct_mesh, subtests):
    for elem_type in TYPES:
        group_elem, u, v = fields(elem_type, seed=0)
        mat = material(group_elem, eta=0.7)

        def damping(u_):
            return NonLinear.kelvin_voigt_damping(
                mat, Kinematics(group_elem, u_, MatrixType.RIGI), v
            )

        with subtests.test(
            "tangent matches finite differences: Kgeo = ∂R/∂u at fixed velocity",
            elem_type=str(elem_type),
        ):
            assert_operator_tangent_matches_fd(damping, u, group_elem)

        with subtests.test(
            "damping matrix C = η ∫ BᵀB is symmetric positive", elem_type=str(elem_type)
        ):
            _, _, C = damping(u)

            assert rel_error(C, C.transpose(0, 2, 1)) < 1e-12
            assert np.linalg.eigvalsh(C).min() > -1e-9 * np.abs(C).max()

    group_elem = construct_mesh(ElemType.QUAD4).group_elem
    u = np.zeros(group_elem.num_nodes * 2)
    kinematics = Kinematics(group_elem, u, MatrixType.RIGI)
    for name, eta, v in [("no viscosity", 0.0, u.copy()), ("no velocity", 0.7, None)]:
        with subtests.test(f"returns nothing: {name}"):
            mat = material(group_elem, eta=eta)

            assert NonLinear.kelvin_voigt_damping(mat, kinematics, v) == (None,) * 3


def test_following_pressure(faces, curved_faces, p2_faces, subtests):
    group_elem, u, top = faces

    def pressure(u_):
        return NonLinear.following_pressure(group_elem, u_, 2.0)

    with subtests.test("tangent matches finite differences"):
        assert_operator_tangent_matches_fd(pressure, u, group_elem)

    with subtests.test("on a closed surface has no resultant"):
        _, R = pressure(u)

        assert (
            np.abs(R.reshape(group_elem.num_elements, -1, 3).sum((0, 1))).max() < 1e-12
        )

    with subtests.test("on a face pushes pressure times area"):
        _, R = NonLinear.following_pressure(
            group_elem, np.zeros(group_elem.num_nodes * 3), 2.0, top
        )

        resultant = R.reshape(group_elem.num_elements, -1, 3).sum((0, 1))
        assert rel_error(np.abs(resultant), np.array([0, 0, 2.0 * 4.0])) < 1e-12
        others = np.setdiff1d(np.arange(group_elem.num_elements), top)
        assert not np.any(R[others])

    with subtests.test("without pressure or elements is zero"):
        for K, R in [
            NonLinear.following_pressure(group_elem, u, 0.0),
            NonLinear.following_pressure(group_elem, u, 2.0, np.array([], dtype=int)),
        ]:
            assert not np.any(K) and not np.any(R)

    p2_group, iso_elem, dofs = p2_faces
    u_p2 = np.random.default_rng(4).standard_normal(p2_group.num_nodes * 3) * 0.02

    def pressure_p2(u_):
        return NonLinear.following_pressure(p2_group, u_, 2.0)

    with subtests.test("with P2 u on TRI3: tangent matches finite differences"):
        assert_operator_tangent_matches_fd(pressure_p2, u_p2, p2_group, tol=1e-7)

    with subtests.test("on a curved TRI6: tangent matches finite differences"):
        curved, u_curved = curved_faces

        def pressure_curved(u_):
            return NonLinear.following_pressure(curved, u_, 2.0)

        assert_operator_tangent_matches_fd(pressure_curved, u_curved, curved, tol=1e-7)

    with subtests.test("with P2 u on a closed surface has no resultant"):
        _, R = pressure_p2(u_p2)

        assert np.abs(R.reshape(p2_group.num_elements, -1, 3).sum((0, 1))).max() < 1e-12

    with subtests.test("with P2 u on TRI3 is the straight TRI6"):
        u_iso = np.random.default_rng(4).standard_normal(iso_elem.num_nodes * 3) * 0.02
        size = iso_elem.num_nodes * 3

        K, R = NonLinear.following_pressure(p2_group, u_iso[dofs], 2.0)
        K_iso, R_iso = NonLinear.following_pressure(iso_elem, u_iso, 2.0)

        R_iso = assembled(iso_elem, R_iso, size)[dofs]
        K_iso = assembled(iso_elem, K_iso, size)[dofs][:, dofs]
        assert rel_error(assembled(p2_group, R, size), R_iso) < 1e-12
        assert rel_error(assembled(p2_group, K, size), K_iso) < 1e-12


def test_penalty_contact(edges, subtests):
    group_elem, u = edges

    def gap(u_) -> tuple[FeArray, FeArray]:
        """Signed distance of the displaced quadrature points to the plane, and its normal."""
        x_e_q = np.asarray(group_elem.get_quadrature_coordinates(MatrixType.MASS))
        u_e_q = np.asarray(
            group_elem.interpolate_at_quadrature_points(u_, MatrixType.MASS)
        )
        x_e_q[..., :2] += u_e_q
        gap_e_q = (x_e_q - OBSTACLE) @ NORMAL
        normal_e_q = np.broadcast_to(NORMAL, x_e_q.shape)
        return FeArray.asfearray(gap_e_q), FeArray.asfearray(normal_e_q)

    def contact(u_, penalty=100.0, elements=None):
        return NonLinear.penalty_contact(group_elem, penalty, *gap(u_), elements)

    with subtests.test("tangent matches finite differences"):
        assert_operator_tangent_matches_fd(contact, u, group_elem)

    with subtests.test("pushes only where it penetrates"):
        gap_e_q, _ = gap(u)
        penetrating = np.any(np.asarray(gap_e_q) < 0, axis=1)

        _, R = contact(u)

        assert penetrating.any() and not penetrating.all()
        assert not np.any(R[~penetrating])
        # internal force against the outward push: each element's resultant R · n < 0
        resultants = (
            R[penetrating].reshape(-1, group_elem.num_nodes_per_element, 2).sum(1)
        )
        assert np.all(resultants @ NORMAL[:2] < 0)

    with subtests.test("without penalty or elements is zero"):
        for K, R in [
            contact(u, penalty=0.0),
            contact(u, elements=np.array([], dtype=int)),
        ]:
            assert not np.any(K) and not np.any(R)

    with subtests.test("restricted to elements"):
        _, R = contact(u)
        hit = np.flatnonzero(np.any(R, axis=1))

        assert_restricts(lambda elements: contact(u, elements=elements)[1], hit[:1])


def test_mixed_incompressibility(up_groups, subtests):
    def incompressibility(u_group, p_group, assembly_p, u, p):
        p_n = np.zeros(p_group.num_nodes)
        p_n[p_group.connect] = p[assembly_p]
        return NonLinear.mixed_incompressibility(
            Kinematics(u_group, u, UP_RULE), p_group, p_n
        )

    for name, (elem_type, order) in UP_PAIRS.items():
        with subtests.test("blocks match finite differences", pair=name):
            u_group, p_group, assembly_u, assembly_p = up_groups(elem_type, order)
            rng = np.random.default_rng(0)
            u = rng.standard_normal(assembly_u.max() + 1) * 0.02
            p = rng.standard_normal(assembly_p.max() + 1)

            evaluate = functools.partial(
                incompressibility, u_group, p_group, assembly_p
            )
            K_uu, _, K_up, K_pu, _ = evaluate(u, p)

            assert_tangent_matches_fd(
                lambda u_: evaluate(u_, p)[1], u, K_uu, assembly_u, tol=1e-7
            )
            assert_tangent_matches_fd(
                lambda p_: evaluate(u, p_)[1], p, K_up, assembly_p, tol=1e-7
            )
            assert_tangent_matches_fd(
                lambda u_: evaluate(u_, p)[4], u, K_pu, assembly_u, tol=1e-7
            )
            assert np.array_equal(K_pu, K_up.transpose(0, 2, 1))

    with subtests.test("a uniform pressure resists a dilation"):
        # at u = 0, S_p = −p I: p > 0 does −p·tr(G)·volume of work on u = G x
        u_group, p_group, assembly_u, assembly_p = up_groups(ElemType.TETRA10)
        u = np.zeros(assembly_u.max() + 1)
        p = np.full(assembly_p.max() + 1, 2.0)

        R_u = incompressibility(u_group, p_group, assembly_p, u, p)[1]

        work = element_dot(u_group, R_u, affine(u_group.coord, G3))
        assert rel_error(work, -2.0 * np.trace(G3)) < 1e-12

    with subtests.test("the residual is the volume lost"):
        u_group, p_group, assembly_u, assembly_p = up_groups(ElemType.HEXA27)
        eps = 0.01
        u = affine(u_group.coord, eps * np.eye(3))
        p = np.zeros(assembly_p.max() + 1)

        R_p = incompressibility(u_group, p_group, assembly_p, u, p)[4]

        assert rel_error(R_p.sum(), 1 - (1 + eps) ** 3) < 1e-12

    with subtests.test("rejects a rule p does not share"):
        u_group, p_group, assembly_u, _ = up_groups(ElemType.TETRA10)
        kinematics = Kinematics(
            u_group, np.zeros(assembly_u.max() + 1), MatrixType.RIGI
        )

        with pytest.raises(ValueError, match="order"):
            NonLinear.mixed_incompressibility(
                kinematics, p_group, np.zeros(p_group.num_nodes)
            )

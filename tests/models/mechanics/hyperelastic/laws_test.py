# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.


"""Each shipped potential is restated once in jax; its derivatives are checked against autodiff. The jax fixtures skip a test when jax is absent."""

import pickle

import numpy as np
import pytest

from easyfea.fem import FeArray
from easyfea.fem._kelvin_mandel import INDEX, expand_vector, reduce_vector
from easyfea.models.mechanics.hyperelastic import (
    AutoDiff,
    CiarletGeymonat,
    HolzapfelOgden,
    MooneyRivlin,
    NeoHookean,
    SaintVenantKirchhoff,
    _Hyperelastic,
    create_hyperelastic_potential,
)

from tests._checks import mandel, rel_error
from tests.models.mechanics._checks import at_every_point
from tests.models.mechanics.hyperelastic._checks import F_3D, von_mises

from .conftest import (
    F_PLANE,
    FIBER,
    HO,
    K,
    K1,
    K2,
    LMBDA,
    METHODS,
    MU,
    T1,
    T2,
    TAU,
)

# every comparison below sits between 1e-16 and 1e-14; 1e-12 leaves two orders of margin
TOL = 1e-12

E = (F_3D.T @ F_3D - np.eye(3)) / 2
I_KELVIN = mandel(np.eye(3))
C_3D = F_3D.T @ F_3D
I1 = np.trace(C_3D)
I2 = (np.trace(C_3D) ** 2 - np.trace(C_3D @ C_3D)) / 2
I3 = np.linalg.det(C_3D)
J1, J2, J = I1 * I3 ** (-1 / 3), I2 * I3 ** (-2 / 3), np.sqrt(I3)
ZZ = INDEX["zz"]


def test__Hyperelastic(every_law, laws_of_k, subtests):
    with subtests.test("starts undamped and passive"):
        material = SaintVenantKirchhoff(LMBDA, MU)
        assert (material.eta, material.active_stress) == (0.0, 0.0)
    for name, law in every_law.items():
        with subtests.test("is_plane_strain defaults to True", law=name):
            assert law().is_plane_strain is True
            assert law(is_plane_strain=True).is_plane_strain is True
        with subtests.test("plane stress raises whatever the route", law=name):
            with pytest.raises(ValueError, match="plane stress is not supported"):
                law(is_plane_strain=False)
            material = law()
            with pytest.raises(ValueError, match="plane stress is not supported"):
                material.is_plane_strain = False
            assert material.is_plane_strain is True
        with subtests.test("is_plane_strain must be a bool", law=name):
            with pytest.raises(AssertionError, match="boolean"):
                law(is_plane_strain=1)
        with subtests.test("a write of is_plane_strain requests an update", law=name):
            material = law()
            material.request_update(False)
            material.is_plane_strain = True
            assert material.needs_update
        for keyword, value in (("thickness", 2.0), ("dim", 2), ("formulation", None)):
            with subtests.test("removed keywords raise", law=name, keyword=keyword):
                with pytest.raises(TypeError):
                    law(**{keyword: value})
    with subtests.test("dim as a leading positional argument raises"):
        with pytest.raises(TypeError):
            NeoHookean(2, K)
    for name, law in laws_of_k.items():
        with subtests.test("K refuses a negative entry", law=name):
            with pytest.raises(AssertionError, match=">= 0"):
                law(np.array([1.0, -1.0]))


def test__Hyperelastic_list_available_laws():
    # every concrete law except AutoDiff, which runs a potential the user supplies
    assert _Hyperelastic.list_available_laws() == [
        NeoHookean,
        MooneyRivlin,
        CiarletGeymonat,
        SaintVenantKirchhoff,
        HolzapfelOgden,
    ]


def test__Hyperelastic_is_heterogeneous(laws_of_k, subtests):
    for name, law in laws_of_k.items():
        with subtests.test("follows K", law=name):
            assert not law(2.0).is_heterogeneous
            assert law(np.array([1.0, 2.0])).is_heterogeneous


def test__Hyperelastic_compute_strain_energy(
    laws, checks_k_field, affine_kinematics, subtests
):
    checks_k_field("compute_strain_energy")
    for name in ("NeoHookean", "MooneyRivlin", "CiarletGeymonat"):
        with subtests.test("is zero at rest", law=name):
            rest = affine_kinematics(3, scale=0.0).kinematics
            W = laws[name].make().compute_strain_energy(rest)
            assert at_every_point(W, 0.0) < TOL


def test__Hyperelastic_compute_dWde(checks_k_field, kinematics, active, subtests):
    checks_k_field("compute_dWde")
    with subtests.test("ignores the active stress"):
        assert np.array_equal(
            active(kinematics).compute_dWde(kinematics),
            SaintVenantKirchhoff(LMBDA, MU).compute_dWde(kinematics),
        )


def test__Hyperelastic_compute_d2Wde(checks_k_field):
    checks_k_field("compute_d2Wde")


def test__Hyperelastic_set_active_stress_vec(kinematics, active, subtests):
    with subtests.test("normalizes the direction"):
        # |FIBER| = 3, so T^ (x) T^ = FIBER (x) FIBER / 9
        expected = TAU * mandel(np.outer(FIBER, FIBER) / 9)
        got = active(kinematics).compute_active_stress(kinematics)
        assert at_every_point(got, expected) < TOL


def test__Hyperelastic_compute_active_stress(
    kinematics, kinematics_of, active, subtests
):
    for dim in (2, 3):
        with subtests.test("is tau T T in the solution dimension", dim=dim):
            kinematics_d = kinematics_of(dim)
            expected = TAU * mandel(np.outer(FIBER, FIBER) / 9)
            if dim == 2:
                expected = expected[[0, 1, 5]]
            got = active(kinematics_d).compute_active_stress(kinematics_d)
            assert at_every_point(got, expected) < TOL
    ne, nq = kinematics.compute_jacobian().shape
    fields = {
        "element": np.linspace(1.0, 2.0, ne),
        "point": np.linspace(1.0, 2.0, ne * nq).reshape(ne, nq),
    }
    for per, tau in fields.items():
        with subtests.test("scales by a field", per=per):
            got = np.asarray(active(kinematics, tau).compute_active_stress(kinematics))
            tau_e_q = np.broadcast_to(tau.reshape(ne, -1), (ne, nq))
            expected = tau_e_q[..., None] * mandel(np.outer(FIBER, FIBER) / 9)
            assert rel_error(got, expected) < TOL
    with subtests.test("rejects a field of another mesh"):
        material = active(kinematics, np.ones(ne + 1))
        with pytest.raises(AssertionError, match="active_stress is"):
            material.compute_active_stress(kinematics)
    with subtests.test("needs a direction"):
        material = SaintVenantKirchhoff(LMBDA, MU)
        material.active_stress = TAU
        with pytest.raises(AssertionError, match="set_active_stress_vec"):
            material.compute_active_stress(kinematics)


def test__Hyperelastic_has_sigma3d(every_law, subtests):
    for name, law in every_law.items():
        with subtests.test("always", law=name):
            assert law().has_sigma3d


def test__Hyperelastic_has_epsilon3d(every_law, subtests):
    for name, law in every_law.items():
        with subtests.test("always", law=name):
            assert law().has_epsilon3d


def test__Hyperelastic_compute_pk2(
    every_law, kinematics_of, plane_strain, active, subtests
):
    kinematics2, kinematics3 = plane_strain(2), plane_strain(3)
    kinematics = kinematics_of(2)
    for name, law in every_law.items():
        with subtests.test("is the 3D plane strain PK2", law=name):
            sigma = law().compute_pk2(kinematics2)
            assert isinstance(sigma, FeArray) and sigma.shape == (1, 4, 6)
            assert np.abs(np.asarray(sigma)[..., ZZ]).max() > 0
            expected = np.asarray(law().compute_dWde(kinematics3))[0, 0]
            assert at_every_point(sigma, expected) < TOL
        with subtests.test("in-plane parts are compute_dWde", law=name):
            material = law()
            sigma = material.compute_pk2(kinematics)
            assert (
                rel_error(reduce_vector(sigma, 2), material.compute_dWde(kinematics))
                < TOL
            )
    with subtests.test("adds the whole active stress"):
        # FIBER leaves the plane: τ·T̂z² lands in Szz, τ·T̂yT̂z and τ·T̂xT̂z in the shears
        passive = SaintVenantKirchhoff(LMBDA, MU).compute_pk2(kinematics2)
        total = active(kinematics2).compute_pk2(kinematics2)
        expected = passive + TAU * mandel(np.outer(FIBER, FIBER) / 9)
        assert rel_error(total, expected) < TOL
    with subtests.test("pressure adds -p J C^-1"):
        p = 3.0
        material = NeoHookean(K)
        pressure = material.compute_pk2(kinematics2, p) - material.compute_pk2(
            kinematics2
        )
        C = F_PLANE.T @ F_PLANE
        expected = mandel(-p * np.linalg.det(F_PLANE) * np.linalg.inv(C))
        assert at_every_point(pressure, expected) < TOL
        assert np.isclose(expected[ZZ], -p * np.linalg.det(F_PLANE))
    with subtests.test("a pure pressure has no von Mises"):
        # at rest, S = -p I: hydrostatic once Szz is kept, though (-p, -p, 0) is not
        rest, p = plane_strain(2, scale=0.0), 3.0
        ne, nq = rest.compute_jacobian().shape
        p_e_q = FeArray.asfearray(np.full((ne, nq), p))
        sigma = NeoHookean(K).compute_pk2(rest, p_e_q)
        assert at_every_point(sigma, -p * np.array([1, 1, 1, 0, 0, 0])) < TOL
        assert von_mises(sigma).max() < TOL * p
        assert von_mises(expand_vector(reduce_vector(sigma, 2), 2)).min() > 0.9 * p


def kelvin_to_matrix(vector: np.ndarray) -> np.ndarray:
    """The symmetric 3×3 matrix of a Kelvin–Mandel `[xx, yy, zz, √2 yz, √2 xz, √2 xy]`."""
    xx, yy, zz, yz, xz, xy = vector / np.array([1, 1, 1, *[np.sqrt(2)] * 3])
    return np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])


def test__Hyperelastic_compute_pk1(every_law, plane_strain, subtests):
    kinematics = plane_strain(2)
    for name, law in every_law.items():
        with subtests.test("is F S, row by row", law=name):
            material = law()
            pk1 = material.compute_pk1(kinematics)
            assert isinstance(pk1, FeArray) and pk1.shape == (1, 4, 9)
            S = kelvin_to_matrix(np.asarray(material.compute_pk2(kinematics))[0, 0])
            assert at_every_point(pk1, (F_PLANE @ S).ravel()) < TOL
    with subtests.test("passes the pressure to the PK2"):
        p = 3.0
        material = NeoHookean(K)
        pressure = material.compute_pk1(kinematics, p) - material.compute_pk1(
            kinematics
        )
        expected = -p * np.linalg.det(F_PLANE) * np.linalg.inv(F_PLANE).T
        assert at_every_point(pressure, expected.ravel()) < TOL


def test__Hyperelastic_compute_cauchy(every_law, plane_strain, subtests):
    kinematics = plane_strain(2)
    J = np.linalg.det(F_PLANE)
    for name, law in every_law.items():
        with subtests.test("is J⁻¹ F S Fᵀ", law=name):
            material = law()
            sigma = material.compute_cauchy(kinematics)
            assert isinstance(sigma, FeArray) and sigma.shape == (1, 4, 6)
            S = kelvin_to_matrix(np.asarray(material.compute_pk2(kinematics))[0, 0])
            assert at_every_point(sigma, mandel(F_PLANE @ S @ F_PLANE.T) / J) < TOL
        with subtests.test("σzz is Szz / J in plane strain", law=name):
            material = law()
            sigma = np.asarray(material.compute_cauchy(kinematics))[..., ZZ]
            S_zz = np.asarray(material.compute_pk2(kinematics))[..., ZZ]
            assert rel_error(sigma, S_zz / J) < TOL
    with subtests.test("a pressure adds -p I"):
        p = 3.0
        material = NeoHookean(K)
        pressure = material.compute_cauchy(kinematics, p) - material.compute_cauchy(
            kinematics
        )
        assert at_every_point(pressure, -p * I_KELVIN) < TOL


def test__Hyperelastic_compute_epsilon(plane_strain):
    epsilon = SaintVenantKirchhoff(LMBDA, MU).compute_epsilon(plane_strain(2))
    assert isinstance(epsilon, FeArray) and epsilon.shape == (1, 4, 6)
    assert not np.any(np.asarray(epsilon)[..., ZZ])
    expected = mandel((F_PLANE.T @ F_PLANE - np.eye(3)) / 2)
    assert at_every_point(epsilon, expected) < TOL


def test_create_hyperelastic_potential(kinematics, laws, potentials, subtests):
    potential = create_hyperelastic_potential(potentials["SaintVenantKirchhoff"])
    material = laws["SaintVenantKirchhoff"].make()
    for reference, method in zip(potential, METHODS):
        with subtests.test(
            "is the W, dW/de, d2W/de of a point potential", method=method
        ):
            assert (
                rel_error(reference(kinematics), getattr(material, method)(kinematics))
                < TOL
            )


def test_NeoHookean(subtests):
    with subtests.test("holds K"):
        assert NeoHookean(K).K == K


def test_NeoHookean_compute_strain_energy(affine3, matches_autodiff, subtests):
    matches_autodiff("NeoHookean", "compute_strain_energy")
    with subtests.test("is K (J1 - 3)"):
        W = NeoHookean(K).compute_strain_energy(affine3)
        assert at_every_point(W, K * (J1 - 3)) < TOL


def test_NeoHookean_compute_dWde(matches_autodiff):
    matches_autodiff("NeoHookean", "compute_dWde")


def test_NeoHookean_compute_d2Wde(matches_autodiff):
    matches_autodiff("NeoHookean", "compute_d2Wde")


def test_MooneyRivlin(subtests):
    with subtests.test("holds K1, K2 and K"):
        material = MooneyRivlin(K1, K2, K)
        assert (material.K1, material.K2, material.K) == (K1, K2, K)


def test_MooneyRivlin_compute_strain_energy(affine3, matches_autodiff, subtests):
    matches_autodiff("MooneyRivlin", "compute_strain_energy")
    with subtests.test("is its closed form"):
        W = K1 * (J1 - 3) + K2 * (J2 - 3) + K * (J - 1) ** 2
        got = MooneyRivlin(K1, K2, K).compute_strain_energy(affine3)
        assert at_every_point(got, W) < TOL


def test_MooneyRivlin_compute_dWde(matches_autodiff):
    matches_autodiff("MooneyRivlin", "compute_dWde")


def test_MooneyRivlin_compute_d2Wde(matches_autodiff):
    matches_autodiff("MooneyRivlin", "compute_d2Wde")


def test_CiarletGeymonat(subtests):
    with subtests.test("holds K1, K2 and K"):
        material = CiarletGeymonat(K1, K2, K)
        assert (material.K1, material.K2, material.K) == (K1, K2, K)


def test_CiarletGeymonat_compute_strain_energy(affine3, matches_autodiff, subtests):
    matches_autodiff("CiarletGeymonat", "compute_strain_energy")
    with subtests.test("is its closed form"):
        W = K1 * (J1 - 3) + K2 * (J2 - 3) + K * (J - 1 - np.log(J))
        got = CiarletGeymonat(K1, K2, K).compute_strain_energy(affine3)
        assert at_every_point(got, W) < TOL


def test_CiarletGeymonat_compute_dWde(matches_autodiff):
    matches_autodiff("CiarletGeymonat", "compute_dWde")


def test_CiarletGeymonat_compute_d2Wde(matches_autodiff):
    matches_autodiff("CiarletGeymonat", "compute_d2Wde")


def test_SaintVenantKirchhoff(subtests):
    with subtests.test("holds lmbda and mu"):
        material = SaintVenantKirchhoff(LMBDA, MU)
        assert (material.lmbda, material.mu) == (LMBDA, MU)


def test_SaintVenantKirchhoff_compute_strain_energy(
    affine3, matches_autodiff, subtests
):
    matches_autodiff("SaintVenantKirchhoff", "compute_strain_energy")
    with subtests.test("is its closed form"):
        W = LMBDA / 2 * np.trace(E) ** 2 + MU * np.trace(E @ E)
        got = SaintVenantKirchhoff(LMBDA, MU).compute_strain_energy(affine3)
        assert at_every_point(got, W) < TOL


def test_SaintVenantKirchhoff_compute_dWde(affine3, matches_autodiff, subtests):
    matches_autodiff("SaintVenantKirchhoff", "compute_dWde")
    with subtests.test("is its closed form"):
        dW = LMBDA * np.trace(E) * I_KELVIN + 2 * MU * mandel(E)
        assert (
            at_every_point(SaintVenantKirchhoff(LMBDA, MU).compute_dWde(affine3), dW)
            < TOL
        )


def test_SaintVenantKirchhoff_compute_d2Wde(affine3, matches_autodiff, subtests):
    matches_autodiff("SaintVenantKirchhoff", "compute_d2Wde")
    with subtests.test("is its closed form"):
        d2W = LMBDA * np.outer(I_KELVIN, I_KELVIN) + 2 * MU * np.eye(6)
        assert (
            at_every_point(SaintVenantKirchhoff(LMBDA, MU).compute_d2Wde(affine3), d2W)
            < TOL
        )


def test_HolzapfelOgden(kinematics, fibers, subtests):
    T1_e_q, T2_e_q = fibers(kinematics)
    with subtests.test("normalizes its fibres"):
        unit = HolzapfelOgden(T1=T1_e_q, T2=T2_e_q, **HO)
        long = HolzapfelOgden(T1=3 * T1_e_q, T2=3 * T2_e_q, **HO)
        assert rel_error(long.T1, unit.T1) < TOL and rel_error(long.T2, unit.T2) < TOL
        assert (
            rel_error(long.compute_dWde(kinematics), unit.compute_dWde(kinematics))
            < TOL
        )


def test_HolzapfelOgden_compute_strain_energy(
    kinematics, fibers, potentials, affine_kinematics, matches_autodiff, subtests
):
    matches_autodiff("HolzapfelOgden", "compute_strain_energy")
    T1_e_q, T2_e_q = fibers(kinematics)
    with subtests.test("accepts fibre fields, carried to AutoDiff as aux"):
        # the fibre directions may vary per quadrature point, as a heart mesh supplies them
        material = HolzapfelOgden(T1=T1_e_q, T2=T2_e_q, **HO)
        autodiff = AutoDiff(potentials["HolzapfelOgden"], (T1_e_q, T2_e_q))
        expected = autodiff.compute_strain_energy(kinematics)
        assert rel_error(material.compute_strain_energy(kinematics), expected) < TOL
    material = HolzapfelOgden(T1=T1, T2=T2, **HO)
    without = HolzapfelOgden(T1=T1, T2=T2, **{**HO, "C2": 0.0})
    for scale, is_stretched in [(5.0, True), (-5.0, False)]:
        with subtests.test("the fibre term switches off in compression", scale=scale):
            # chi(I4), a steep sigmoid, keeps the fibre energy only where the fibre is stretched
            stretched = affine_kinematics(3, scale=scale).kinematics
            W = material.compute_strain_energy(stretched)
            W_without = without.compute_strain_energy(stretched)
            assert (rel_error(W, W_without) > 1e-3) is is_stretched
            assert is_stretched or rel_error(W, W_without) < 1e-6


def test_HolzapfelOgden_compute_dWde(
    kinematics, fibers, potentials, matches_autodiff, subtests
):
    matches_autodiff("HolzapfelOgden", "compute_dWde")
    T1_e_q, T2_e_q = fibers(kinematics)
    with subtests.test("accepts fibre fields, carried to AutoDiff as aux"):
        material = HolzapfelOgden(T1=T1_e_q, T2=T2_e_q, **HO)
        autodiff = AutoDiff(potentials["HolzapfelOgden"], (T1_e_q, T2_e_q))
        assert (
            rel_error(
                material.compute_dWde(kinematics), autodiff.compute_dWde(kinematics)
            )
            < TOL
        )


def test_HolzapfelOgden_compute_d2Wde(
    kinematics, fibers, potentials, matches_autodiff, subtests
):
    matches_autodiff("HolzapfelOgden", "compute_d2Wde")
    T1_e_q, T2_e_q = fibers(kinematics)
    with subtests.test("accepts fibre fields, carried to AutoDiff as aux"):
        material = HolzapfelOgden(T1=T1_e_q, T2=T2_e_q, **HO)
        autodiff = AutoDiff(potentials["HolzapfelOgden"], (T1_e_q, T2_e_q))
        assert (
            rel_error(
                material.compute_d2Wde(kinematics), autodiff.compute_d2Wde(kinematics)
            )
            < TOL
        )


def test_AutoDiff(potentials, kinematics, laws, subtests):
    with subtests.test("survives a pickle round trip"):
        # `Simu.save` pickles the whole simulation, material included
        reloaded = pickle.loads(pickle.dumps(AutoDiff(potentials["CiarletGeymonat"])))
        shipped = laws["CiarletGeymonat"].make()
        for method in METHODS:
            expected = getattr(shipped, method)(kinematics)
            assert rel_error(getattr(reloaded, method)(kinematics), expected) < TOL


def test_AutoDiff_compute_strain_energy(potentials, kinematics, laws):
    expected = laws["CiarletGeymonat"].make().compute_strain_energy(kinematics)
    got = AutoDiff(potentials["CiarletGeymonat"]).compute_strain_energy(kinematics)
    assert rel_error(got, expected) < TOL


def test_AutoDiff_compute_dWde(potentials, kinematics, laws):
    expected = laws["CiarletGeymonat"].make().compute_dWde(kinematics)
    assert (
        rel_error(
            AutoDiff(potentials["CiarletGeymonat"]).compute_dWde(kinematics), expected
        )
        < TOL
    )


def test_AutoDiff_compute_d2Wde(potentials, kinematics, laws):
    expected = laws["CiarletGeymonat"].make().compute_d2Wde(kinematics)
    assert (
        rel_error(
            AutoDiff(potentials["CiarletGeymonat"]).compute_d2Wde(kinematics), expected
        )
        < TOL
    )

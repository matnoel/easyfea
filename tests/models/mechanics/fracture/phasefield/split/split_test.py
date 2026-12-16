# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""The split contract: energies, stresses and tangents against the elastic law."""

import numpy as np
import pytest

from easyfea.fem import FeArray
from easyfea.models.mechanics.elastic import Isotropic, TransverselyIsotropic
from easyfea.models.mechanics.fracture.phasefield.split import (
    SplitResponse,
    _Split,
    Amor,
    Bourdin,
    He,
    Miehe,
    MieheStress,
    SpectralStrain,
    SpectralStress,
    Zhang,
)

from tests._numerics import rel_error
from ....._reference import affine_kinematics

TOL = 1e-12
FD_TOL = 1e-5

EXACT = [
    Bourdin(),
    Amor(),
    Miehe(),
    MieheStress(),
    He(),
    Zhang(),
]
"""The splits whose 9.0.0 stiffness already is the exact tangent of their stress."""

SPECTRAL = [
    SpectralStrain(),
    SpectralStress(),
    SpectralStrain(False),
    SpectralStress(False),
]

POTENTIAL = [*EXACT[:-1], *SPECTRAL]
"""Every split whose stress is the derivative of its energy (Zhang has no potential)."""

ALL = [*EXACT, *SPECTRAL]

ISOTROPIC_ONLY = [Amor(), Miehe(), MieheStress()]

DIAGONAL = 1 / np.sqrt(2)


def _law(dim: int, plane_stress: bool = False):
    if dim == 3:
        return Isotropic(210e9, 0.3)
    return Isotropic(210e9, 0.3, is_plane_strain=not plane_stress)


def _e6(kinematics, dim: int) -> FeArray:
    e = kinematics.compute_epsilon()
    if dim == 3:
        return FeArray.asfearray(e)
    e6 = FeArray.zeros(*e.shape[:2], 6)
    e6[..., [0, 1, 5]] = e
    return e6


def _finite_difference(function, x: FeArray, component: int) -> np.ndarray:
    h = 1e-6 * max(1.0, float(np.abs(np.asarray(x)).max()))
    xp = x.copy()
    xm = x.copy()
    xp[..., component] += h
    xm[..., component] -= h
    return (np.asarray(function(xp)) - np.asarray(function(xm))) / (2 * h)


def _assert_response(response: SplitResponse, e: FeArray, C: FeArray, subtests):
    num_strains = e.shape[-1]
    with subtests.test("shapes"):
        assert response.psip.shape == e.shape[:2]
        assert response.sp.shape == e.shape
        assert response.cp.shape == (*e.shape[:2], num_strains, num_strains)
    with subtests.test("energy"):
        assert rel_error(response.psip + response.psim, 0.5 * (e @ (C @ e))) < TOL
    with subtests.test("stress"):
        assert rel_error(response.sp + response.sm, C @ e) < TOL
    with subtests.test("tangent"):
        assert rel_error(response.cp + response.cm, C) < TOL


@pytest.mark.parametrize("dim", [2, 3])
def test_split_response_is_the_elastic_split(dim: int, subtests):
    law = _law(dim)
    e = _e6(affine_kinematics(dim).kinematics, dim)
    C = FeArray.broadcast(law.get_stiffness(3), *e.shape[:2], tensor_shape=(6, 6))
    for s in ALL:
        with subtests.test(split=str(s)):
            response = s.compute_frozen(law, e)
            assert isinstance(response, SplitResponse)
            _assert_response(response, e, C, subtests)


@pytest.mark.parametrize("dim", [2, 3])
def test_split_in_plane_response_is_the_reduced_elastic_split(dim: int, subtests):
    if dim == 3:
        pytest.skip("the in-plane path is 2D only")
    for plane_stress in (False, True):
        law = _law(2, plane_stress)
        e = affine_kinematics(2).kinematics.compute_epsilon()
        C = FeArray.broadcast(law.get_stiffness(2), *e.shape[:2], tensor_shape=(3, 3))
        for s in ALL:
            with subtests.test(split=str(s), plane_stress=plane_stress):
                response = s._compute_in_plane(law, e)
                _assert_response(response, e, C, subtests)


def _random_e6(seed: int = 0) -> FeArray:
    """A Kelvin 6 strain with distinct eigenvalues: no zero-eigenvalue ambiguity in a tangent."""
    rng = np.random.default_rng(seed)
    return FeArray.asfearray(rng.standard_normal((3, 4, 6)))


def test_split_frozen_stress_is_its_stiffness_on_the_strain(subtests):
    e = _random_e6()
    for s in ALL:
        with subtests.test(split=str(s)):
            response = s.compute_frozen(_law(3), e)
            scale = max(float(np.abs(np.asarray(response.sp)).max()), 1.0)
            np.testing.assert_allclose(
                np.asarray(response.sp), np.asarray(response.cp @ e), atol=TOL * scale
            )
            scale = max(float(np.abs(np.asarray(response.sm)).max()), 1.0)
            np.testing.assert_allclose(
                np.asarray(response.sm), np.asarray(response.cm @ e), atol=TOL * scale
            )


def test_exact_split_compute_is_its_frozen_stiffness(subtests):
    e = _e6(affine_kinematics(3).kinematics, 3)
    for s in EXACT:
        with subtests.test(split=str(s)):
            compute = s.compute(_law(3), e)
            frozen = s.compute_frozen(_law(3), e)
            for a, b in zip(compute, frozen):
                assert np.array_equal(np.asarray(a), np.asarray(b))


def test_spectral_split_compute_raises():
    e = _e6(affine_kinematics(3).kinematics, 3)
    for s in SPECTRAL:
        with pytest.raises(NotImplementedError, match="compute_frozen"):
            s.compute(_law(3), e)


def test_exact_split_tangent_matches_a_finite_difference_of_its_stress(subtests):
    for dim in (2, 3):
        law = _law(dim)
        e = _random_e6(dim)
        for s in EXACT:
            response = s.compute_frozen(law, e)
            for j in range(e.shape[-1]):
                fd = _finite_difference(lambda x: s.compute_frozen(law, x).sp, e, j)
                with subtests.test(split=str(s), dim=dim, component=j):
                    assert rel_error(np.asarray(response.cp)[..., :, j], fd) < FD_TOL


def test_potential_split_stress_matches_a_finite_difference_of_its_energy(subtests):
    law = _law(3)
    e = _random_e6()
    for s in POTENTIAL:
        response = s.compute_frozen(law, e)
        for j in range(6):
            fd = _finite_difference(lambda x: s.compute_frozen(law, x).psip, e, j)
            with subtests.test(split=str(s), component=j):
                assert rel_error(np.asarray(response.sp)[..., j], fd) < FD_TOL


def test_isotropic_only_splits_check_the_law():
    isotropic = Isotropic()
    anisotropic = TransverselyIsotropic(El=11580, Et=500, Gl=450, vl=0.02, vt=0.44)
    for s in ISOTROPIC_ONLY:
        s.check(isotropic)
        with pytest.raises(TypeError, match="only implemented"):
            s.check(anisotropic)


def test_all_splits_accept_an_isotropic_law():
    for s in ALL:
        s.check(Isotropic())


def test_splits_compare_equal_by_class_and_options():
    assert Miehe() == Miehe()
    assert Miehe() != Amor()
    assert SpectralStrain() == SpectralStrain(True)
    assert SpectralStrain() != SpectralStrain(False)


def test_split_printing_shows_the_class_and_the_non_default_options():
    assert str(Miehe()) == "Miehe"
    assert str(SpectralStrain()) == "SpectralStrain"
    assert str(SpectralStrain(False)) == "SpectralStrain(degrade_cross_terms=False)"


def test_spectral_cross_terms_move_between_the_parts():
    law = _law(3)
    e = _random_e6()
    for class_ in (SpectralStrain, SpectralStress):
        degraded = class_(True).compute_frozen(law, e)
        not_degraded = class_(False).compute_frozen(law, e)
        assert (
            rel_error(degraded.cp + degraded.cm, not_degraded.cp + not_degraded.cm)
            < TOL
        )
        assert (
            rel_error(
                degraded.psip + degraded.psim, not_degraded.psip + not_degraded.psim
            )
            < TOL
        )


def test_split_is_picklable():
    import pickle

    for s in ALL:
        assert pickle.loads(pickle.dumps(s)) == s


def test_a_user_split_implements_only_compute():
    class MySplit(_Split):
        def compute(self, law, e):
            C = FeArray.broadcast(
                law.get_stiffness(3), *e.shape[:2], tensor_shape=(6, 6)
            )
            sp = C @ e
            sm = FeArray.zeros(*sp.shape)
            return SplitResponse(
                psip=0.5 * (e @ sp),
                psim=0.5 * (e @ sm),
                sp=sp,
                sm=sm,
                cp=C,
                cm=sm,
            )

    s = MySplit()
    e = _e6(affine_kinematics(3).kinematics, 3)
    frozen = s.compute_frozen(_law(3), e)
    computed = s.compute(_law(3), e)
    for a, b in zip(frozen, computed):
        assert np.array_equal(np.asarray(a), np.asarray(b))

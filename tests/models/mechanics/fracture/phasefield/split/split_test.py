# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""The split contract: energies, stresses and tangents against the elastic law."""

import numpy as np
import pytest

from easyfea.fem import FeArray
from easyfea.models.mechanics.elastic import Isotropic, TransverselyIsotropic
from easyfea.models.mechanics.fracture import phasefield

from tests._numerics import rel_error
from ....._reference import affine_kinematics

TOL = 1e-12
FD_TOL = 1e-5

EXACT = [
    phasefield.split.Bourdin(),
    phasefield.split.Amor(),
    phasefield.split.Miehe(),
    phasefield.split.MieheStress(),
    phasefield.split.He(),
    phasefield.split.Zhang(),
]
"""The splits whose 9.0.0 stiffness already is the exact tangent of their stress."""

SPECTRAL = [
    phasefield.split.SpectralStrain(),
    phasefield.split.SpectralStress(),
    phasefield.split.SpectralStrain(False),
    phasefield.split.SpectralStress(False),
]

POTENTIAL = [*EXACT[:-1], *SPECTRAL]
"""Every split whose stress is the derivative of its energy (Zhang has no potential)."""

ALL = [*EXACT, *SPECTRAL]

ISOTROPIC_ONLY = [
    phasefield.split.Amor(),
    phasefield.split.Miehe(),
    phasefield.split.MieheStress(),
]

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


def _assert_response(
    response: phasefield.split.SplitResponse, e: FeArray, C: FeArray, subtests
):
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
            response = s.compute(law, e)
            assert isinstance(response, phasefield.split.SplitResponse)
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


TRANSVERSELY_ISOTROPIC = TransverselyIsotropic(
    El=11580, Et=500, Gl=450, vl=0.02, vt=0.44
)


def _laws_of(s) -> dict[str, object]:
    """The laws the split accepts: isotropic, heterogeneous (one E per element of _random_e6) and transversely isotropic."""
    laws = {
        "isotropic": _law(3),
        "heterogeneous": Isotropic(E=np.array([1.0, 2.0, 3.0]) * 210e9, v=0.3),
        "transversely isotropic": TRANSVERSELY_ISOTROPIC,
    }
    if any(s == other for other in ISOTROPIC_ONLY):
        del laws["transversely isotropic"]
    return laws


def test_split_honours_the_contract(subtests):
    e = _random_e6()
    for s in EXACT:
        for name, law in _laws_of(s).items():
            with subtests.test(split=str(s), law=name):
                s._check_contract(law, e)


def test_spectral_split_breaks_only_the_tangent(subtests):
    """cp:e = sp holds, but cp lacks the derivative of the projectors until 9.x."""
    e = _random_e6()
    for s in SPECTRAL:
        for name, law in _laws_of(s).items():
            with subtests.test(split=str(s), law=name):
                with pytest.raises(AssertionError, match="d sp/de"):
                    s._check_contract(law, e)


class _Faulty(phasefield.split._Split):
    """Half of C:e in each part, the stress raised to ``stress_power`` in |e|, plus ``shift`` (I - e e / e.e) moved from cm to cp.

    The shift vanishes on e: cp:e = sp still holds, but cp is no longer d sp/de.
    """

    def __init__(self, stress_power: float = 1.0, shift: float = 0.0):
        self.stress_power = stress_power
        self.shift = shift

    def compute(self, law, e):
        C = self._get_stiffness(law, e, 3)
        x = np.asarray(e)
        norm = np.linalg.norm(x, axis=-1)
        sp = FeArray.asfearray(0.5 * norm[..., None] ** (self.stress_power - 1)) * (
            C @ e
        )
        sm = C @ e - sp
        normal = x[..., :, None] * x[..., None, :] / (norm**2)[..., None, None]
        orthogonal = FeArray.asfearray(np.eye(6) - normal)
        cp = 0.5 * C + self.shift * orthogonal
        return phasefield.split.SplitResponse(
            psip=0.5 * (e @ sp),
            psim=0.5 * (e @ sm),
            sp=sp,
            sm=sm,
            cp=cp,
            cm=C - cp,
        )


def test_a_split_not_homogeneous_of_degree_1_breaks_the_secant():
    with pytest.raises(AssertionError, match="cp:e = sp"):
        _Faulty(stress_power=2.0)._check_contract(_law(3), _random_e6())


def test_a_split_whose_stiffness_is_not_its_tangent_breaks_the_tangent():
    with pytest.raises(AssertionError, match="d sp/de"):
        _Faulty(shift=1e9)._check_contract(_law(3), _random_e6())


def test_a_sound_user_split_honours_the_contract():
    _Faulty()._check_contract(_law(3), _random_e6())


def test_potential_split_stress_matches_a_finite_difference_of_its_energy(subtests):
    law = _law(3)
    e = _random_e6()
    for s in POTENTIAL:
        response = s.compute(law, e)
        for j in range(6):
            fd = _finite_difference(lambda x: s.compute(law, x).psip, e, j)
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
    assert phasefield.split.Miehe() == phasefield.split.Miehe()
    assert phasefield.split.Miehe() != phasefield.split.Amor()
    assert phasefield.split.SpectralStrain() == phasefield.split.SpectralStrain(True)
    assert phasefield.split.SpectralStrain() != phasefield.split.SpectralStrain(False)


def test_split_printing_shows_the_class_and_the_non_default_options():
    assert str(phasefield.split.Miehe()) == "Miehe"
    assert str(phasefield.split.SpectralStrain()) == "SpectralStrain"
    assert (
        str(phasefield.split.SpectralStrain(False))
        == "SpectralStrain(degrade_cross_terms=False)"
    )


def test_spectral_cross_terms_move_between_the_parts():
    law = _law(3)
    e = _random_e6()
    for class_ in (phasefield.split.SpectralStrain, phasefield.split.SpectralStress):
        degraded = class_(True).compute(law, e)
        not_degraded = class_(False).compute(law, e)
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
    class MySplit(phasefield.split._Split):
        def compute(self, law, e):
            C = FeArray.broadcast(
                law.get_stiffness(3), *e.shape[:2], tensor_shape=(6, 6)
            )
            sp = C @ e
            sm = FeArray.zeros(*sp.shape)
            return phasefield.split.SplitResponse(
                psip=0.5 * (e @ sp),
                psim=0.5 * (e @ sm),
                sp=sp,
                sm=sm,
                cp=C,
                cm=FeArray.zeros(*C.shape),
            )

    MySplit()._check_contract(_law(3), _random_e6())

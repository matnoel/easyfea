# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""The split contract: two stiffnesses that sum to C and are the tangents of their stresses."""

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


def _finite_difference(function, x: FeArray, component: int) -> np.ndarray:
    h = 1e-6 * max(1.0, float(np.abs(np.asarray(x)).max()))
    xp = x.copy()
    xm = x.copy()
    xp[..., component] += h
    xm[..., component] -= h
    return (np.asarray(function(xp)) - np.asarray(function(xm))) / (2 * h)


def _assert_stiffnesses(cp: FeArray, cm: FeArray, epsilon: FeArray, C: FeArray):
    num_strains = epsilon.shape[-1]
    assert cp.shape == cm.shape == (*epsilon.shape[:2], num_strains, num_strains)
    assert rel_error(cp + cm, C) < TOL


def _psip(s: phasefield.split._Split, law, epsilon: FeArray) -> FeArray:
    cp, _ = s.compute(law, epsilon)
    return 0.5 * (epsilon @ (cp @ epsilon))


@pytest.mark.parametrize("dim, plane_stress", [(2, False), (2, True), (3, False)])
def test_split_stiffnesses_sum_to_the_stiffness_of_the_strain_dimension(
    dim: int, plane_stress: bool, subtests
):
    law = _law(dim, plane_stress)
    epsilon = affine_kinematics(dim).kinematics.compute_epsilon()
    n = epsilon.shape[-1]
    C = FeArray.broadcast(
        law.get_stiffness(dim), *epsilon.shape[:2], tensor_shape=(n, n)
    )
    for s in ALL:
        with subtests.test(split=str(s)):
            _assert_stiffnesses(*s.compute(law, epsilon), epsilon, C)


def _random_e6(seed: int = 0) -> FeArray:
    """A Kelvin 6 strain with distinct eigenvalues: no zero-eigenvalue ambiguity in a tangent."""
    return _random_strain(6, seed)


def _random_strain(num_strains: int, seed: int = 0) -> FeArray:
    """A Kelvin-Mandel 3 or 6 strain with distinct eigenvalues."""
    rng = np.random.default_rng(seed)
    return FeArray.asfearray(rng.standard_normal((3, 4, num_strains)))


HYPOTHESES = {
    "3D": (6, None),
    "plane strain": (3, True),
    "plane stress": (3, False),
}
"""The strain size and the 2D hypothesis (None in 3D) of every contract check."""


def _laws_of(s, is_plane_strain: bool | None) -> dict[str, object]:
    """The laws the split accepts: isotropic, heterogeneous (one E per element of _random_strain) and transversely isotropic."""
    plane = {} if is_plane_strain is None else {"is_plane_strain": is_plane_strain}
    laws = {
        "isotropic": Isotropic(210e9, 0.3, **plane),
        "heterogeneous": Isotropic(E=np.array([1.0, 2.0, 3.0]) * 210e9, v=0.3, **plane),
        "transversely isotropic": TransverselyIsotropic(
            El=11580, Et=500, Gl=450, vl=0.02, vt=0.44, **plane
        ),
    }
    if any(s == other for other in ISOTROPIC_ONLY):
        del laws["transversely isotropic"]
    return laws


def test_split_honours_the_contract(subtests):
    for hypothesis, (num_strains, is_plane_strain) in HYPOTHESES.items():
        epsilon = _random_strain(num_strains)
        for s in EXACT:
            for name, law in _laws_of(s, is_plane_strain).items():
                with subtests.test(split=str(s), law=name, hypothesis=hypothesis):
                    s._check_contract(law, epsilon)


def test_spectral_split_breaks_only_the_tangent(subtests):
    """cp + cm = C holds, but cp lacks the derivative of the projectors until 9.x."""
    for hypothesis, (num_strains, is_plane_strain) in HYPOTHESES.items():
        epsilon = _random_strain(num_strains)
        for s in SPECTRAL:
            for name, law in _laws_of(s, is_plane_strain).items():
                with subtests.test(split=str(s), law=name, hypothesis=hypothesis):
                    with pytest.raises(AssertionError, match="tangent of cp"):
                        s._check_contract(law, epsilon)


class _Faulty(phasefield.split._Split):
    """Half of C in each part, times (1 + ``stiffening`` |ε|) in cp, plus ``excess`` I in cp.

    The stiffening keeps cp + cm = C but cp is no longer the tangent of cp:ε; the excess
    breaks cp + cm = C.
    """

    def __init__(self, stiffening: float = 0.0, excess: float = 0.0):
        self.stiffening = stiffening
        self.excess = excess

    def compute(self, law, epsilon):
        C = self._get_stiffness(law, epsilon)
        norm = FeArray.asfearray(np.linalg.norm(np.asarray(epsilon), axis=-1))
        cp = 0.5 * (1 + self.stiffening * norm) * C
        cm = C - cp
        return cp + self.excess * np.eye(epsilon.shape[-1]), cm


def test_a_split_whose_stiffnesses_do_not_sum_to_c_breaks_the_sum():
    with pytest.raises(AssertionError, match="Faulty.*cp \\+ cm = C"):
        _Faulty(excess=1e3)._check_contract(_law(3), _random_e6())


def test_a_split_whose_stiffness_is_not_its_tangent_breaks_the_tangent():
    with pytest.raises(AssertionError, match="Faulty.*tangent of cp"):
        _Faulty(stiffening=1.0)._check_contract(_law(3), _random_e6())


def test_a_sound_user_split_honours_the_contract():
    _Faulty()._check_contract(_law(3), _random_e6())
    _Faulty()._check_contract(_law(2, plane_stress=True), _random_strain(3))


def test_potential_split_stress_matches_a_finite_difference_of_its_energy(subtests):
    law = _law(3)
    epsilon = _random_e6()
    for s in POTENTIAL:
        cp, _ = s.compute(law, epsilon)
        sp = cp @ epsilon
        for j in range(6):
            fd = _finite_difference(lambda x: _psip(s, law, x), epsilon, j)
            with subtests.test(split=str(s), component=j):
                assert rel_error(np.asarray(sp)[..., j], fd) < FD_TOL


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
    epsilon = _random_e6()
    for class_ in (phasefield.split.SpectralStrain, phasefield.split.SpectralStress):
        cp, cm = class_(True).compute(law, epsilon)
        cp_no_cross, cm_no_cross = class_(False).compute(law, epsilon)
        assert rel_error(cp + cm, cp_no_cross + cm_no_cross) < TOL
        assert rel_error(cp, cp_no_cross) > TOL


def test_split_is_picklable():
    import pickle

    for s in ALL:
        assert pickle.loads(pickle.dumps(s)) == s


def test_a_user_split_implements_only_compute():
    class MySplit(phasefield.split._Split):
        def compute(self, law, epsilon):
            C = self._get_stiffness(law, epsilon)
            return C, FeArray.zeros(*C.shape)

    MySplit()._check_contract(_law(3), _random_e6())
    MySplit()._check_contract(_law(2), _random_strain(3))

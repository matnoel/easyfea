# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.


import pickle

import numpy as np
import pytest

from easyfea.fem import FeArray
from easyfea.models.mechanics.elastic import Isotropic, TransverselyIsotropic
from easyfea.models.mechanics.fracture import phasefield

from tests._checks import rel_error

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
"""The splits whose stiffness already is the exact tangent of their stress."""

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

HYPOTHESES = {
    "3D": (6, None),
    "plane strain": (3, True),
    "plane stress": (3, False),
}
"""The strain size and the 2D hypothesis (None in 3D) of every contract check."""


def _law(dim: int, plane_stress: bool = False):
    if dim == 3:
        return Isotropic(210e9, 0.3)
    return Isotropic(210e9, 0.3, is_plane_strain=not plane_stress)


def _laws_of(split, is_plane_strain: bool | None) -> dict[str, object]:
    """The laws the split accepts: isotropic, heterogeneous (one E per element of a random strain) and transversely isotropic."""
    plane = {} if is_plane_strain is None else {"is_plane_strain": is_plane_strain}
    laws = {
        "isotropic": Isotropic(210e9, 0.3, **plane),
        "heterogeneous": Isotropic(E=np.array([1.0, 2.0, 3.0]) * 210e9, v=0.3, **plane),
        "transversely isotropic": TransverselyIsotropic(
            El=11580, Et=500, Gl=450, vl=0.02, vt=0.44, **plane
        ),
    }
    if any(split == other for other in ISOTROPIC_ONLY):
        del laws["transversely isotropic"]
    return laws


def _finite_difference(function, x: FeArray, component: int) -> np.ndarray:
    h = 1e-6 * max(1.0, float(np.abs(np.asarray(x)).max()))
    xp, xm = x.copy(), x.copy()
    xp[..., component] += h
    xm[..., component] -= h
    return (np.asarray(function(xp)) - np.asarray(function(xm))) / (2 * h)


def test__Split(faulty_split, user_split, subtests):
    with subtests.test("is abstract"):
        with pytest.raises(TypeError):
            phasefield.split._Split()  # type: ignore[abstract]
    with subtests.test("a user split implements only compute"):
        assert isinstance(user_split, phasefield.split._Split)
        user_split._check_contract(_law(3), FeArray.asfearray(np.ones((1, 1, 6))))
    with subtests.test("compares equal by class and options"):
        assert phasefield.split.Miehe() == phasefield.split.Miehe()
        assert phasefield.split.Miehe() != phasefield.split.Amor()
        spectral = phasefield.split.SpectralStrain
        assert spectral() == spectral(True)
        assert spectral() != spectral(False)
        assert hash(spectral()) == hash(spectral(True))
    with subtests.test("prints the class and the non-default options"):
        assert str(phasefield.split.Miehe()) == "Miehe"
        assert str(phasefield.split.SpectralStrain()) == "SpectralStrain"
        assert (
            str(phasefield.split.SpectralStrain(False))
            == "SpectralStrain(degrade_cross_terms=False)"
        )
    for split in ALL:
        with subtests.test("pickles", split=str(split)):
            assert pickle.loads(pickle.dumps(split)) == split


def test__Split_compute(random_strain, affine_kinematics, subtests):
    for dim, plane_stress in [(2, False), (2, True), (3, False)]:
        law = _law(dim, plane_stress)
        epsilon = affine_kinematics(dim).kinematics.compute_epsilon()
        n = epsilon.shape[-1]
        C = FeArray.broadcast(
            law.get_stiffness(dim), *epsilon.shape[:2], tensor_shape=(n, n)
        )
        for split in ALL:
            with subtests.test(
                "stiffnesses sum to that of the strain dimension",
                split=str(split),
                dim=dim,
                plane_stress=plane_stress,
            ):
                cp, cm = split.compute(law, epsilon)
                assert cp.shape == cm.shape == (*epsilon.shape[:2], n, n)
                assert rel_error(cp + cm, C) < TOL

    law, epsilon = _law(3), random_strain()
    for split in POTENTIAL:
        cp, _ = split.compute(law, epsilon)
        sp = cp @ epsilon

        def psip(x, split=split):
            cp, _ = split.compute(law, x)
            return 0.5 * (x @ (cp @ x))

        for j in range(6):
            fd = _finite_difference(psip, epsilon, j)
            with subtests.test(
                "stress is the derivative of its energy", split=str(split), j=j
            ):
                assert rel_error(np.asarray(sp)[..., j], fd) < FD_TOL

    for class_ in (phasefield.split.SpectralStrain, phasefield.split.SpectralStress):
        with subtests.test("cross terms move between the parts", split=class_.__name__):
            cp, cm = class_(True).compute(law, epsilon)
            cp_no_cross, cm_no_cross = class_(False).compute(law, epsilon)
            assert rel_error(cp + cm, cp_no_cross + cm_no_cross) < TOL
            assert rel_error(cp, cp_no_cross) > TOL


def test__Split_check(faulty_split, subtests):
    anisotropic = TransverselyIsotropic(El=11580, Et=500, Gl=450, vl=0.02, vt=0.44)
    with subtests.test("accepts any law by default"):
        assert faulty_split().check(anisotropic) is None
    for split in ALL:
        with subtests.test("accepts an isotropic law", split=str(split)):
            split.check(Isotropic())
    for split in ISOTROPIC_ONLY:
        with subtests.test(
            "isotropic-only splits refuse another law", split=str(split)
        ):
            with pytest.raises(TypeError, match="only implemented"):
                split.check(anisotropic)


def test__Split__check_contract(faulty_split, random_strain, subtests):
    for hypothesis, (num_strains, is_plane_strain) in HYPOTHESES.items():
        epsilon = random_strain(num_strains)
        for split in EXACT:
            for name, law in _laws_of(split, is_plane_strain).items():
                with subtests.test(
                    "an exact split honours it",
                    split=str(split),
                    law=name,
                    hypothesis=hypothesis,
                ):
                    split._check_contract(law, epsilon)
        for split in SPECTRAL:
            for name, law in _laws_of(split, is_plane_strain).items():
                with subtests.test(
                    "a spectral split breaks only the tangent",
                    split=str(split),
                    law=name,
                    hypothesis=hypothesis,
                ):
                    with pytest.raises(AssertionError, match="tangent of cp"):
                        split._check_contract(law, epsilon)
    with subtests.test("stiffnesses that do not sum to C break the sum"):
        with pytest.raises(AssertionError, match="Faulty.*cp \\+ cm = C"):
            faulty_split(excess=1e3)._check_contract(_law(3), random_strain())
    with subtests.test("a stiffness that is not its tangent breaks the tangent"):
        with pytest.raises(AssertionError, match="Faulty.*tangent of cp"):
            faulty_split(stiffening=1.0)._check_contract(_law(3), random_strain())
    with subtests.test("a sound user split honours it"):
        faulty_split()._check_contract(_law(3), random_strain())
        faulty_split()._check_contract(_law(2, plane_stress=True), random_strain(3))


def test__Split__has_sigma_zz(user_split, subtests):
    with subtests.test("no, unless the split overrides it"):
        assert user_split._has_sigma_zz(Isotropic()) is False


def test__Split__compute_sigma_zz(user_split, random_strain, subtests):
    epsilon = random_strain(3)
    with subtests.test("zero by default"):
        cp, cm = user_split.compute(_law(2), epsilon)
        zp, zm = user_split._compute_sigma_zz(_law(2), epsilon, cp, cm)
        assert not np.any(zp) and not np.any(zm)
        assert zp.shape == zm.shape == epsilon.shape[:2]


def test__Split__has_epsilon_zz(user_split, subtests):
    with subtests.test("no, unless the split overrides it"):
        assert user_split._has_epsilon_zz(Isotropic(is_plane_strain=False)) is False


def test__Split__compute_elastic_sigma_zz(user_split, random_strain, subtests):
    law = _law(2)
    epsilon = random_strain(3)
    with subtests.test("is the zz row of C3 on the in-plane strain"):
        C3 = law.get_stiffness(3)
        in_plane = np.zeros((*epsilon.shape[:2], 6))
        in_plane[..., [0, 1, 5]] = np.asarray(epsilon)
        expected = in_plane @ C3[2]
        sigma_zz = user_split._compute_elastic_sigma_zz(law, epsilon)
        assert rel_error(sigma_zz, expected) < TOL


def test__Split__is_z_a_symmetry_axis(subtests):
    split = phasefield.split._Split
    with subtests.test("isotropic"):
        assert split._is_z_a_symmetry_axis(Isotropic()) is True
    with subtests.test("transversely isotropic along x"):
        law = TransverselyIsotropic(El=11580, Et=500, Gl=450, vl=0.02, vt=0.44)
        assert split._is_z_a_symmetry_axis(law) is True
    with subtests.test("transversely isotropic tilted out of the plane"):
        law = TransverselyIsotropic(
            El=11580, Et=500, Gl=450, vl=0.02, vt=0.44, axis_l=(1, 0, 1)
        )
        assert split._is_z_a_symmetry_axis(law) is False


def test__Split__get_dim(random_strain, subtests):
    split = phasefield.split._Split
    with subtests.test("3 components are 2D"):
        assert split._get_dim(random_strain(3)) == 2
    with subtests.test("6 components are 3D"):
        assert split._get_dim(random_strain(6)) == 3
    with subtests.test("any other size raises"):
        with pytest.raises(ValueError, match="Kelvin-Mandel"):
            split._get_dim(random_strain(4))


def test__Split__broadcast(random_strain, subtests):
    split, epsilon = phasefield.split._Split, random_strain(3)
    with subtests.test("a scalar at every point"):
        assert split._broadcast(2.0, epsilon).shape == (3, 4)
    with subtests.test("a tensor at every point"):
        out = split._broadcast(np.eye(3), epsilon, tensor_shape=(3, 3))
        assert out.shape == (3, 4, 3, 3)


def test__Split__broadcast_coef(random_strain, subtests):
    split, epsilon = phasefield.split._Split, random_strain(3)
    with subtests.test("a uniform value stays a float"):
        assert split._broadcast_coef(2.0, epsilon) == 2.0
    with subtests.test("a heterogeneous one is (ne, nq)"):
        assert split._broadcast_coef(np.array([1.0, 2.0, 3.0]), epsilon).shape == (3, 4)


def test__Split__get_stiffness(random_strain, subtests):
    split = phasefield.split._Split
    for num_strains in (3, 6):
        epsilon = random_strain(num_strains)
        dim = 2 if num_strains == 3 else 3
        with subtests.test("is the law's at every point", dim=dim):
            C = split._get_stiffness(_law(dim), epsilon)
            assert C.shape == (3, 4, num_strains, num_strains)
            assert (
                rel_error(C, np.broadcast_to(_law(dim).get_stiffness(dim), C.shape))
                < TOL
            )


def test__Split__get_compliance(random_strain, subtests):
    split = phasefield.split._Split
    for num_strains in (3, 6):
        epsilon = random_strain(num_strains)
        with subtests.test("is the inverse of the stiffness", num_strains=num_strains):
            law = _law(2 if num_strains == 3 else 3)
            S = split._get_compliance(law, epsilon)
            C = split._get_stiffness(law, epsilon)
            assert (
                rel_error(S @ C, np.broadcast_to(np.eye(num_strains), S.shape)) < 1e-9
            )


def test__Split__get_options(subtests):
    with subtests.test("none for the defaults"):
        assert phasefield.split.Miehe()._get_options() == {}
        assert phasefield.split.SpectralStrain()._get_options() == {}
    with subtests.test("the non-default ones"):
        options = phasefield.split.SpectralStrain(False)._get_options()
        assert options == {"degrade_cross_terms": False}

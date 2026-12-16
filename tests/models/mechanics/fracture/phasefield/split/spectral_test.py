# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.


import numpy as np

from easyfea.models.mechanics.elastic import Isotropic, TransverselyIsotropic
from easyfea.models.mechanics.fracture import phasefield

from tests._checks import rel_error

TOL = 1e-12
split = phasefield.split


def test_He(subtests):
    with subtests.test("is a split"):
        assert isinstance(split.He(), split._Split)


def test_He_compute(affine_e6, transversely_isotropic, subtests):
    law = transversely_isotropic
    epsilon = affine_e6()
    with subtests.test("accepts a non-isotropic law"):
        cp, cm = split.He().compute(law, epsilon)
        assert cp.shape[-2:] == cm.shape[-2:] == (6, 6)
    with subtests.test("stiffnesses sum to C"):
        C = split.He()._get_stiffness(law, epsilon)
        assert rel_error(cp + cm, C) < TOL


def test_Zhang(subtests):
    with subtests.test("is a split"):
        assert isinstance(split.Zhang(), split._Split)


def test_Zhang_compute(affine_e6, transversely_isotropic, subtests):
    law = transversely_isotropic
    with subtests.test("accepts a non-isotropic law"):
        cp, cm = split.Zhang().compute(law, affine_e6())
        assert cp.shape[-2:] == cm.shape[-2:] == (6, 6)


def test_Zhang__has_sigma_zz(transversely_isotropic, subtests):
    tilted = TransverselyIsotropic(
        El=11580, Et=500, Gl=450, vl=0.02, vt=0.44, axis_l=(1, 0, 1)
    )
    with subtests.test("when z is a symmetry axis"):
        assert split.Zhang()._has_sigma_zz(Isotropic()) is True
        assert split.Zhang()._has_sigma_zz(transversely_isotropic) is True
    with subtests.test("not when it is not"):
        assert split.Zhang()._has_sigma_zz(tilted) is False


def test_Zhang__has_epsilon_zz(transversely_isotropic, subtests):
    tilted = TransverselyIsotropic(
        El=11580, Et=500, Gl=450, vl=0.02, vt=0.44, axis_l=(1, 0, 1)
    )
    with subtests.test("when z is a symmetry axis"):
        assert split.Zhang()._has_epsilon_zz(transversely_isotropic) is True
    with subtests.test("not when it is not"):
        assert split.Zhang()._has_epsilon_zz(tilted) is False


def test_Zhang__compute_sigma_zz(affine_kinematics, subtests):
    law = Isotropic(210e9, 0.3)
    epsilon = affine_kinematics(2).kinematics.compute_epsilon()
    zhang = split.Zhang()
    cp, cm = zhang.compute(law, epsilon)
    with subtests.test("is <σzz>±"):
        sp, sm = zhang._compute_sigma_zz(law, epsilon, cp, cm)
        zz = zhang._compute_elastic_sigma_zz(law, epsilon)
        scale = float(np.abs(zz).max())
        assert rel_error(sp, np.maximum(zz, 0), scale) < TOL
        assert rel_error(sm, np.minimum(zz, 0), scale) < TOL


def test_SpectralStrain(subtests):
    with subtests.test("cross terms are degraded by default"):
        assert split.SpectralStrain().degrade_cross_terms is True
        assert split.SpectralStrain(False).degrade_cross_terms is False


def test_SpectralStrain_compute(affine_e6, subtests):
    law = Isotropic(210e9, 0.3)
    epsilon = affine_e6()
    with subtests.test("stiffnesses sum to C"):
        cp, cm = split.SpectralStrain().compute(law, epsilon)
        assert rel_error(cp + cm, split._Split._get_stiffness(law, epsilon)) < TOL


def test_SpectralStress(subtests):
    with subtests.test("cross terms are degraded by default"):
        assert split.SpectralStress().degrade_cross_terms is True
        assert split.SpectralStress(False).degrade_cross_terms is False


def test_SpectralStress_compute(affine_e6, transversely_isotropic, subtests):
    epsilon = affine_e6()
    for law in (Isotropic(210e9, 0.3), transversely_isotropic):
        with subtests.test("stiffnesses sum to C", law=type(law).__name__):
            cp, cm = split.SpectralStress().compute(law, epsilon)
            assert rel_error(cp + cm, split._Split._get_stiffness(law, epsilon)) < TOL

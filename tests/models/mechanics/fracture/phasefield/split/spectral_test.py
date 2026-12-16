# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""The anisotropic and spectral splits: He, Zhang, SpectralStrain and SpectralStress."""

import pickle

import numpy as np
import pytest

from easyfea.fem import FeArray
from easyfea.fem._kelvin_mandel import IDX
from easyfea.models.mechanics.elastic import Isotropic, TransverselyIsotropic
from easyfea.models.mechanics.fracture.phasefield.split import (
    He,
    SpectralStrain,
    SpectralStress,
    Zhang,
)

from tests._numerics import rel_error
from ....._reference import affine_kinematics

TOL = 1e-12


def _e6(dim: int = 3) -> FeArray:
    e = affine_kinematics(dim).kinematics.compute_epsilon()
    e6 = FeArray.zeros(*e.shape[:2], 6)
    e6[..., IDX[dim]] = e
    return e6


@pytest.mark.parametrize("split", [He(), Zhang()])
def test_anisotropic_splits_accept_a_non_isotropic_law(split):
    law = TransverselyIsotropic(El=11580, Et=500, Gl=450, vl=0.02, vt=0.44)
    response = split.compute_frozen(law, _e6())
    assert response.cp.shape[-2:] == (6, 6)


@pytest.mark.parametrize("class_", [SpectralStrain, SpectralStress])
def test_spectral_split_options_compare_print_and_pickle(class_):
    default = class_()
    no_cross = class_(False)

    assert default == class_(True)
    assert default != no_cross
    assert str(default) == class_.__name__
    assert str(no_cross) == f"{class_.__name__}(degrade_cross_terms=False)"
    assert pickle.loads(pickle.dumps(no_cross)) == no_cross


@pytest.mark.parametrize("class_", [SpectralStrain, SpectralStress])
def test_spectral_split_has_no_exact_tangent_yet(class_):
    with pytest.raises(NotImplementedError, match="compute_frozen"):
        class_().compute(Isotropic(), _e6())


def test_spectral_strain_stress_matches_a_finite_difference_of_its_energy():
    law = Isotropic(210e9, 0.3)
    e = FeArray.asfearray(
        np.array([[[0.02, -0.01, 0.005, 1e-3, -2e-3, 3e-3]]], dtype=float)
    )
    h = 1e-6
    for split in (SpectralStrain(), SpectralStrain(False)):
        response = split.compute_frozen(law, e)
        for j in range(6):
            xp, xm = e.copy(), e.copy()
            xp[..., j] += h
            xm[..., j] -= h
            fd = (
                np.asarray(split.compute_frozen(law, xp).psip)
                - np.asarray(split.compute_frozen(law, xm).psip)
            ) / (2 * h)
            assert rel_error(np.asarray(response.sp)[..., j], fd) < 1e-5

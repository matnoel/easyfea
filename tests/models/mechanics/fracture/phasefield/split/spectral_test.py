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
from easyfea.models.mechanics.fracture import phasefield

from tests._numerics import rel_error
from ....._reference import affine_kinematics

TOL = 1e-12


def _e6(dim: int = 3) -> FeArray:
    e = affine_kinematics(dim).kinematics.compute_epsilon()
    e6 = FeArray.zeros(*e.shape[:2], 6)
    e6[..., IDX[dim]] = e
    return e6


@pytest.mark.parametrize("split", [phasefield.split.He(), phasefield.split.Zhang()])
def test_anisotropic_splits_accept_a_non_isotropic_law(split):
    law = TransverselyIsotropic(El=11580, Et=500, Gl=450, vl=0.02, vt=0.44)
    cp, cm = split.compute(law, _e6())
    assert cp.shape[-2:] == cm.shape[-2:] == (6, 6)


@pytest.mark.parametrize(
    "class_", [phasefield.split.SpectralStrain, phasefield.split.SpectralStress]
)
def test_spectral_split_options_compare_print_and_pickle(class_):
    default = class_()
    no_cross = class_(False)

    assert default == class_(True)
    assert default != no_cross
    assert str(default) == class_.__name__
    assert str(no_cross) == f"{class_.__name__}(degrade_cross_terms=False)"
    assert pickle.loads(pickle.dumps(no_cross)) == no_cross


def test_spectral_strain_stress_matches_a_finite_difference_of_its_energy():
    law = Isotropic(210e9, 0.3)
    epsilon = FeArray.asfearray(
        np.array([[[0.02, -0.01, 0.005, 1e-3, -2e-3, 3e-3]]], dtype=float)
    )
    h = 1e-6
    for split in (
        phasefield.split.SpectralStrain(),
        phasefield.split.SpectralStrain(False),
    ):

        def psip(x: FeArray) -> np.ndarray:
            cp, _ = split.compute(law, x)
            return np.asarray(0.5 * (x @ (cp @ x)))

        cp, _ = split.compute(law, epsilon)
        sp = np.asarray(cp @ epsilon)
        for j in range(6):
            xp, xm = epsilon.copy(), epsilon.copy()
            xp[..., j] += h
            xm[..., j] -= h
            fd = (psip(xp) - psip(xm)) / (2 * h)
            assert rel_error(sp[..., j], fd) < 1e-5

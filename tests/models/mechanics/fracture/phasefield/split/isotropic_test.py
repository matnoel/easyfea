# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""The isotropic splits: Bourdin, Amor, Miehe and MieheStress."""

import numpy as np
import pytest

from easyfea.fem import FeArray
from easyfea.fem._kelvin_mandel import IDX
from easyfea.models.mechanics.elastic import Isotropic
from easyfea.models.mechanics.fracture import phasefield

from tests._numerics import rel_error
from ....._reference import affine_kinematics

TOL = 1e-12


def _e6(dim: int = 3) -> FeArray:
    e = affine_kinematics(dim).kinematics.compute_epsilon()
    e6 = FeArray.zeros(*e.shape[:2], 6)
    e6[..., IDX[dim]] = e
    return e6


def test_bourdin_is_all_tensile():
    law = Isotropic(210e9, 0.3)
    cp, cm = phasefield.split.Bourdin().compute(law, _e6())
    assert np.all(np.asarray(cm) == 0)
    np.testing.assert_allclose(
        np.asarray(cp), np.broadcast_to(law.get_stiffness(3), cp.shape)
    )


@pytest.mark.parametrize(
    "split",
    [phasefield.split.Amor(), phasefield.split.Miehe(), phasefield.split.MieheStress()],
)
def test_trace_based_splits_reject_a_non_isotropic_law(split):
    from easyfea.models.mechanics.elastic import TransverselyIsotropic

    law = TransverselyIsotropic(El=11580, Et=500, Gl=450, vl=0.02, vt=0.44)
    with pytest.raises(TypeError, match="only implemented"):
        split.compute(law, _e6())


def test_amor_and_miehe_are_derived_from_a_potential():
    law = Isotropic(210e9, 0.3)
    epsilon = FeArray.asfearray(
        np.array([[[0.02, -0.01, 0.005, 1e-3, -2e-3, 3e-3]]], dtype=float)
    )
    h = 1e-6
    for split in (phasefield.split.Amor(), phasefield.split.Miehe()):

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

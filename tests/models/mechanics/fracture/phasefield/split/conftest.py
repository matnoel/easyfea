# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

from typing import Callable

import numpy as np
import pytest

from easyfea.fem import FeArray
from easyfea.fem._kelvin_mandel import IDX
from easyfea.models.mechanics.fracture import phasefield

from tests.models._checks import AffineKinematics


@pytest.fixture
def affine_e6(affine_kinematics: Callable[..., AffineKinematics]) -> Callable:
    """`affine_e6(dim=3)`: the Kelvin–Mandel 6 strain of the affine kinematics, zero out of plane."""

    def construct(dim: int = 3) -> FeArray:
        e = affine_kinematics(dim).kinematics.compute_epsilon()
        e6 = FeArray.zeros(*e.shape[:2], 6)
        e6[..., IDX[dim]] = e
        return e6

    return construct


@pytest.fixture
def random_strain() -> Callable[..., FeArray]:
    """`random_strain(num_strains=6, seed=0)`: a Kelvin–Mandel 3 or 6 strain with distinct eigenvalues, (3, 4, n), so no zero-eigenvalue ambiguity in a tangent."""

    def construct(num_strains: int = 6, seed: int = 0) -> FeArray:
        rng = np.random.default_rng(seed)
        return FeArray.asfearray(rng.standard_normal((3, 4, num_strains)))

    return construct


@pytest.fixture
def faulty_split() -> Callable[..., phasefield.split._Split]:
    """`faulty_split(stiffening=0.0, excess=0.0)`: half of C in each part, times (1 + `stiffening` |ε|) in cp, plus `excess` I in cp. The stiffening keeps cp + cm = C but cp is no longer the tangent of cp:ε; the excess breaks cp + cm = C."""

    class Faulty(phasefield.split._Split):
        def __init__(self, stiffening: float = 0.0, excess: float = 0.0):
            self.stiffening = stiffening
            self.excess = excess

        def compute(self, law, epsilon):
            C = self._get_stiffness(law, epsilon)
            norm = FeArray.asfearray(np.linalg.norm(np.asarray(epsilon), axis=-1))
            cp = 0.5 * (1 + self.stiffening * norm) * C
            cm = C - cp
            return cp + self.excess * np.eye(epsilon.shape[-1]), cm

    return Faulty


@pytest.fixture
def user_split() -> phasefield.split._Split:
    """A user split that implements only `compute`: all of C is tensile."""

    class MySplit(phasefield.split._Split):
        def compute(self, law, epsilon):
            C = self._get_stiffness(law, epsilon)
            return C, FeArray.zeros(*C.shape)

    return MySplit()

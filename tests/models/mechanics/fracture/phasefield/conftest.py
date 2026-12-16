# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

from typing import Callable

import numpy as np
import pytest

from easyfea.fem import FeArray
from easyfea.models.mechanics.fracture import phasefield

GC, L0 = 2.0, 0.5


@pytest.fixture
def psi() -> FeArray:
    """A (1, 3) elastic energy density: 0, 0.5 and 3."""
    return FeArray.asfearray(np.array([[0.0, 0.5, 3.0]]))


@pytest.fixture
def damage() -> FeArray:
    """A (1, 3) damage: 0, 0.25 and 1."""
    return FeArray.asfearray(np.array([[0.0, 0.25, 1.0]]))


@pytest.fixture
def phase_field() -> Callable[..., phasefield.PhaseField]:
    """`phase_field(split=Miehe(), regularization=AT2(), Gc=2, l0=0.5, A=None)`."""

    def construct(
        split: phasefield.split._Split | None = None,
        regularization: phasefield.regularization._Regularization | None = None,
        Gc=GC,
        l0=L0,
        A=None,
    ) -> phasefield.PhaseField:
        return phasefield.PhaseField(
            Gc,
            l0,
            split=split or phasefield.split.Miehe(),
            regularization=regularization or phasefield.regularization.AT2(),
            A=A,
        )

    return construct


@pytest.fixture
def bare_regularization() -> phasefield.regularization._Regularization:
    """A user regularization that defines only the abstract `cw` and `compute_crack_density`."""

    class Bare(phasefield.regularization._Regularization):
        @property
        def cw(self) -> float:
            return 1.0

        def compute_crack_density(self, d: FeArray) -> FeArray:
            return d

    return Bare()

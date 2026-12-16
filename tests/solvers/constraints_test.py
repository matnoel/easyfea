# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Constraints: resolution defaults and the Lagrange constraint."""

import numpy as np
import pytest

from easyfea.solvers._constraints import Constraints, LagrangeConstraint, ResolType


def test_ResolType():
    assert [str(r) for r in ResolType] == ["R1", "R2", "R3"]


def test_LagrangeConstraint():
    lagrange = LagrangeConstraint(np.array([0, 1]), np.array([1.0, -1.0]), 0.5)

    assert lagrange.dofs.tolist() == [0, 1]
    assert lagrange.coefs.tolist() == [1.0, -1.0]
    assert lagrange.value == 0.5


def test_Constraints(subtests):
    lagrange = LagrangeConstraint(np.array([0, 1]), np.array([1.0, -1.0]), 0.5)

    with subtests.test("resolution defaults to R1 without lagrange"):
        constraints = Constraints(np.array([0]), np.array([1.0]))
        assert constraints.resolution == ResolType.R1

    with subtests.test("resolution defaults to R2 with lagrange"):
        constraints = Constraints(np.array([0]), np.array([1.0]), (lagrange,))
        assert constraints.resolution == ResolType.R2

    with subtests.test("keeps an explicit resolution"):
        constraints = Constraints(np.array([0]), np.array([1.0]), (), ResolType.R3)
        assert constraints.resolution == ResolType.R3

    with subtests.test("rejects lagrange with another resolution"):
        with pytest.raises(NotImplementedError):
            Constraints(np.array([0]), np.array([1.0]), (lagrange,), ResolType.R3)

    with subtests.test("needs one value per known dof"):
        with pytest.raises(AssertionError):
            Constraints(np.array([0, 1]), np.array([1.0]))

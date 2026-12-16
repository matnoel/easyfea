# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import numpy as np
import pytest

from easyfea.formulations import Planar
from easyfea.formulations.mechanics import PlaneStrain, PlaneStress, _Plane

E, V = 210e3, 0.3
LAMBDA = E * V / ((1 + V) * (1 - 2 * V))
MU = E / (2 * (1 + V))

C3 = np.zeros((6, 6))
C3[:3, :3] = LAMBDA
C3 += 2 * MU * np.eye(6)
"""3D isotropic Kelvin–Mandel stiffness."""

S3 = np.zeros((6, 6))
S3[:3, :3] = -V / E
S3[np.arange(3), np.arange(3)] = 1 / E
S3[np.arange(3, 6), np.arange(3, 6)] = 1 / (2 * MU)
"""3D isotropic Kelvin–Mandel compliance."""


def test_the_fixtures_are_inverse():
    np.testing.assert_allclose(C3 @ S3, np.eye(6), atol=1e-12)


def test_a_plane_is_abstract():
    with pytest.raises(TypeError):
        _Plane()  # type: ignore[abstract]


def test_a_plane_strain_is_a_planar():
    assert isinstance(PlaneStrain(thickness=3), Planar)
    assert PlaneStrain().thickness == 1.0


def test_reduce_stiffness_is_the_plane_strain_matrix():
    expected = np.array(
        [
            [LAMBDA + 2 * MU, LAMBDA, 0],
            [LAMBDA, LAMBDA + 2 * MU, 0],
            [0, 0, 2 * MU],
        ]
    )
    np.testing.assert_allclose(PlaneStrain().reduce_stiffness(C3), expected)


def test_reduce_compliance_is_the_inverse_of_the_reduced_stiffness():
    formulation = PlaneStrain()
    reduced_C = formulation.reduce_stiffness(C3)
    reduced_S = formulation.reduce_compliance(S3)
    np.testing.assert_allclose(reduced_S, np.linalg.inv(reduced_C))


def test_plane_strain_reductions_broadcast_over_leading_axes():
    C = np.broadcast_to(C3, (4, 5, 6, 6))
    S = np.broadcast_to(S3, (4, 5, 6, 6))
    formulation = PlaneStrain()
    assert formulation.reduce_stiffness(C).shape == (4, 5, 3, 3)
    assert formulation.reduce_compliance(S).shape == (4, 5, 3, 3)


def test_a_plane_stress_is_a_planar():
    assert isinstance(PlaneStress(thickness=3), Planar)
    assert PlaneStress().thickness == 1.0


def test_reduce_compliance_is_the_plane_stress_matrix():
    expected = np.array(
        [
            [1 / E, -V / E, 0],
            [-V / E, 1 / E, 0],
            [0, 0, 1 / (2 * MU)],
        ]
    )
    np.testing.assert_allclose(PlaneStress().reduce_compliance(S3), expected)


def test_reduce_stiffness_is_the_plane_stress_matrix():
    star = E / (1 - V**2)
    expected = star * np.array(
        [
            [1, V, 0],
            [V, 1, 0],
            [0, 0, (1 - V)],
        ]
    )
    np.testing.assert_allclose(PlaneStress().reduce_stiffness(C3), expected)


def test_reduce_stiffness_is_the_inverse_of_the_reduced_compliance():
    formulation = PlaneStress()
    reduced_C = formulation.reduce_stiffness(C3)
    reduced_S = formulation.reduce_compliance(S3)
    np.testing.assert_allclose(reduced_C, np.linalg.inv(reduced_S))


def test_plane_stress_reductions_broadcast_over_leading_axes():
    C = np.broadcast_to(C3, (4, 5, 6, 6))
    S = np.broadcast_to(S3, (4, 5, 6, 6))
    formulation = PlaneStress()
    assert formulation.reduce_stiffness(C).shape == (4, 5, 3, 3)
    assert formulation.reduce_compliance(S).shape == (4, 5, 3, 3)

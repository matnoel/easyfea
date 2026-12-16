# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import numpy as np

from easyfea.formulations import Planar
from easyfea.formulations.mechanics import PlaneStrain

from tests.formulations.mechanics.plane_stress_test import LAMBDA, MU, S3, C3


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


def test_reductions_broadcast_over_leading_axes():
    C = np.broadcast_to(C3, (4, 5, 6, 6))
    S = np.broadcast_to(S3, (4, 5, 6, 6))
    formulation = PlaneStrain()
    assert formulation.reduce_stiffness(C).shape == (4, 5, 3, 3)
    assert formulation.reduce_compliance(S).shape == (4, 5, 3, 3)

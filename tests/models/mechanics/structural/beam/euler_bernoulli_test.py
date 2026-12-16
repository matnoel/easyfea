# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""The Euler-Bernoulli element: no shear strain, the shear recovered from equilibrium."""

import numpy as np
import pytest

from easyfea.fem import ElemType, MatrixType
from easyfea.models.mechanics.structural.beam import EulerBernoulli

from ._beam_case import E, L, Beam, _forces


def test_euler_bernoulli_compute_internal_forces_recovers_the_shear_by_equilibrium(
    subtests,
):
    """A tip-load deflection v = c x² (3L - x): Mz = EI v'', Ty = -dMz/dx = 6 c EI, exact on SEG2 and SEG3; likewise Tz = -dMy/dx."""
    c = 0.01
    for space_dim in (2, 3):
        for elem_type in (ElemType.SEG2, ElemType.SEG3):
            with subtests.test(space_dim=space_dim, elem_type=str(elem_type)):
                beam = Beam(space_dim, EulerBernoulli(), elem_type)
                model = beam.beam
                deflection = lambda x: c * x**2 * (3 * L - x)
                slope = lambda x: c * x * (6 * L - 3 * x)
                field = {"v": deflection, "rz": slope}
                if space_dim == 3:
                    field |= {"w": deflection, "ry": lambda x: -slope(x)}
                forces = _forces(beam, beam.field(**field))

                Ty = 6 * c * E * model.Iz
                if space_dim == 2:
                    rows = {"Mz": 1, "Ty": 2}
                else:
                    rows = {"My": 2, "Mz": 3, "Ty": 4, "Tz": 5}
                scale = 6 * c * E * model.Iz * L
                assert np.abs(forces[:, :, rows["Ty"]] - Ty).max() < 1e-9 * scale
                if space_dim == 3:
                    Tz = 6 * c * E * model.Iy
                    assert (
                        np.abs(forces[:, :, rows["Tz"]] - Tz).max() < 1e-9 * scale * 2
                    )


def test_euler_bernoulli_compute_internal_forces_refuses_a_one_point_rule(subtests):
    """The shear is -dM/dx through a fit of M at the rule's points: one point has no slope."""
    for space_dim in (2, 3):
        with subtests.test(space_dim=space_dim):
            beam = Beam(space_dim, EulerBernoulli(), ElemType.SEG2)
            u = beam.field(v=lambda x: x**2)
            with pytest.raises(ValueError, match="at least 2"):
                _forces(beam, u, MatrixType.RIGI)

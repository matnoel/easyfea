# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.


"""Section properties of a rectangle and a circle, against their closed forms."""

import numpy as np

from easyfea.models.mechanics.structural.beam import _section

from .conftest import B, H


def test_get_area(centered_rectangle):
    assert np.isclose(_section.get_area(centered_rectangle), B * H)


def test_get_second_moment_y(centered_rectangle):
    # x is the beam's z, y the beam's y
    assert np.isclose(_section.get_second_moment_y(centered_rectangle), H * B**3 / 12)


def test_get_second_moment_z(centered_rectangle):
    assert np.isclose(_section.get_second_moment_z(centered_rectangle), B * H**3 / 12)


def test_get_product_moment_yz(centered_rectangle):
    # it vanishes with a symmetry axis
    assert abs(_section.get_product_moment_yz(centered_rectangle)) < 1e-14


def test_get_torsion_constant(centered_rectangle):
    section = centered_rectangle
    polar = _section.get_second_moment_y(section) + _section.get_second_moment_z(
        section
    )
    assert np.isclose(_section.get_torsion_constant(section), polar)


def test_get_shear_correction_factors(centered_rectangle, circle, subtests):
    with subtests.test("a rectangle gives 5/6"):
        ky, kz = _section.get_shear_correction_factors(centered_rectangle)
        assert abs(ky - 5 / 6) < 5e-2 and abs(kz - 5 / 6) < 5e-2
    with subtests.test("a circle gives 6/7"):
        ky, kz = _section.get_shear_correction_factors(circle)
        assert abs(ky - 6 / 7) < 1e-2 and abs(kz - 6 / 7) < 1e-2

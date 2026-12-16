# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import pytest
import numpy as np

from easyfea.geoms import Circle, CircleArc, Contour, Line, Points

from tests.geoms._checks import assert_draws_on_curves, assert_marks_points, pad


def test_Contour(contour_loop, subtests):
    with subtests.test("shares the points between consecutive geoms"):
        contour = contour_loop(is_filled=True)

        assert len(contour.points) == 5  # bottom: 2, arc: center + midpoint + end
        assert contour.is_filled

    with subtests.test("mesh size is the mean of its geoms"):
        assert contour_loop().mesh_size == pytest.approx(2)

    with subtests.test("mixes lines, arcs and points"):
        spline = Points([(0, 0), (1, -0.5), (2, 0)])
        arc = CircleArc((2, 0), (0, 0), center=(1, 0))
        contour = Contour([spline, arc])

        assert contour.length == pytest.approx(2 * np.sqrt(1.25) + np.pi)

    for geoms in [
        [Line((0, 0), (1, 0)), Line((1, 1), (0, 1)), Line((0, 1), (0, 0))],
        [Line((0, 0), (1, 0)), Line((1, 0), (1, 1)), Line((1, 1), (0, 1))],
    ]:
        with subtests.test("rejects an open loop"):
            with pytest.raises(AssertionError, match="closed loop"):
                Contour(geoms)

    with subtests.test("rejects a circle"):
        with pytest.raises(AssertionError):
            Contour([Circle((0, 0), 1)])  # type: ignore [list-item]


def test_Contour__init_ninstance(contour_loop):
    Contour._init_ninstance()
    assert contour_loop().name == "Contour1"
    assert contour_loop().name == "Contour2"


def test_Contour_contains(contour_loop):
    contour = contour_loop()

    assert np.all(contour.contains(pad([(2, 0), (-3, 0), (0, 5)])))
    assert not np.any(contour.contains(pad([(0, 2), (3, 3), (0, 6), (0, -1)])))


def test_Contour_get_coord_for_plot(contour_loop):
    contour = contour_loop()

    assert_marks_points(contour)
    assert_draws_on_curves(contour)


def test_Contour_length(contour_loop):
    assert contour_loop().length == pytest.approx(10 + 5 * np.pi)

# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import pytest
import numpy as np

from easyfea.geoms import Line, Point

from tests.geoms._checks import assert_draws_on_curves, assert_marks_points, pad


def test_Line(subtests):
    with subtests.test("keeps mesh size and is open"):
        line = Line((0, 0), (1, 0), 1 / 3, is_open=True)

        assert line.mesh_size == 1 / 3
        assert line.is_open
        assert not line.is_filled


def test_Line__init_ninstance():
    Line._init_ninstance()
    assert Line((0, 0), (1, 0)).name == "Line1"
    assert Line((0, 0), (1, 0)).name == "Line2"


def test_Line_pt1(subtests):
    with subtests.test("is the given first point"):
        p1 = Point(1, 2)
        line = Line(p1, (3, 4))
        line.translate(1)

        assert line.pt1 is p1
        assert p1.check((2, 2))


def test_Line_pt2():
    p2 = Point(3, 4)
    line = Line((1, 2), p2)

    assert line.pt2 is p2


def test_Line_unit_vector(subtests):
    with subtests.test("points from pt1 to pt2"):
        line = Line((1, 1), (4, 5))
        assert np.allclose(line.unit_vector, (0.6, 0.8, 0))

    with subtests.test("follows a rotation"):
        line = Line((1, 1), (4, 5))
        line.rotate(90, line.pt1.coord)
        assert np.allclose(line.unit_vector, (-0.8, 0.6, 0))


def test_Line_length(subtests):
    with subtests.test("is kept by a rotation"):
        line = Line((1, 1), (4, 5))
        assert line.length == pytest.approx(5)

        line.rotate(33, direction=(1, 2, 3))
        assert line.length == pytest.approx(5)


def test_Line_get_coord_for_plot():
    line = Line((0, 0), (3, 4))

    assert_marks_points(line)
    assert_draws_on_curves(line)


def test_Line_contains():
    line = Line((0, 0), (2, 0))

    assert np.all(line.contains(pad([(0, 0), (1, 0), (2, 0)])))
    assert not np.any(line.contains(pad([(3, 0), (1, 1), (1, 0, 1)])))


def test_Line_encloses():
    line = Line((0, 0), (2, 0))

    assert np.all(line.encloses(pad([(0, 0), (1, 0), (2, 0)])))
    assert not np.any(line.encloses(pad([(3, 0), (1, 1), (1, 0, 1)])))


def test_Line_get_distance():
    assert Line.get_distance(Point(1, 2, 3), Point(3, 5, 9)) == pytest.approx(7)


def test_Line_get_unit_vector():
    unit_vector = Line.get_unit_vector(Point(1, 2, 3), Point(3, 5, 9))

    assert np.allclose(unit_vector, np.array([2, 3, 6]) / 7)

# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import numpy as np
import pytest

from easyfea.geoms import CircleArc, Line, Point, Points

from tests.geoms._checks import assert_marks_points, pad


def test_Points(subtests):
    with subtests.test("takes points or coordinates"):
        points = Points([Point(1, 2), (3, 4), [5, 6, 7]], mesh_size=0.5, is_open=True)

        assert np.array_equal(points.coord, [(1, 2, 0), (3, 4, 0), (5, 6, 7)])
        assert points.is_open
        assert points.mesh_size == 0.5

    with subtests.test("rejects a non-iterable"):
        with pytest.raises(AssertionError):
            Points(Point())  # type: ignore [arg-type]


def test_Points__init_ninstance(square):
    Points._init_ninstance()
    assert square().name == "Points1"
    assert square().name == "Points2"


def test_Points_p1(square):
    assert square().p1.check((0, 0))


def test_Points_p2(square):
    assert square().p2.check((0, 2))


def test_Points_get_contour(subtests, square):
    with subtests.test("of sharp corners is lines"):
        contour = square().get_contour()

        assert [type(geom) for geom in contour.geoms] == [Line] * 4
        assert contour.length == pytest.approx(8)

    for corner, label in [(0, "first"), (2, "inner"), (3, "last")]:
        with subtests.test("rounds a corner with its radius", corner=label):
            contour = square(r=0.5, corner=corner).get_contour()

            assert sum(isinstance(geom, CircleArc) for geom in contour.geoms) == 1
            assert contour.length == pytest.approx(8 - 2 * 0.5 + np.pi / 4)

    for r, enclosed in [(1, [True, True, False]), (-1, [True, False, False])]:
        with subtests.test("rounds outward or inward with the radius sign", r=r):
            """r > 0 rounds the corner (center inside), r < 0 cuts it with an arc centered on the corner."""
            contour = square(r=r).get_contour()

            probes = [(1.2, 1.2), (1.5, 1.5), (1.9, 1.9)]
            assert contour.encloses(probes).tolist() == enclosed

    with subtests.test("a fillet spanning whole edges ends on the corners"):
        """A quarter ring: its edges on the axes stay exactly on them."""
        a, b = 1.0, 2.0
        points = [Point(0, 0, r=-a), Point(b, 0), Point(b, b, r=b), Point(0, b)]
        contour = Points(points).get_contour()

        outer = contour.geoms[2]
        assert isinstance(outer, CircleArc)
        assert np.array_equal(outer.coord[[0, -1], :2], [(b, 0), (0, b)])

    with subtests.test("is a named copy"):
        points = square(r=0.5)
        contour = points.get_contour()
        contour.translate(10)

        assert contour.name == points.name + "_contour"
        assert points.p1.check((0, 0))


def test_Points_encloses(square):
    points = square()

    assert np.all(points.encloses(pad([(1, 0), (2, 1), (1, 1)])))
    assert not np.any(points.encloses(pad([(3, 1), (1, 1, 1)])))


def test_Points_get_coord_for_plot(square):
    assert_marks_points(square())


def test_Points_length(square):
    assert square().length == pytest.approx(6)

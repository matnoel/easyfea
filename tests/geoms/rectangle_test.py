# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import numpy as np
import pytest

from easyfea.geoms import Line, Rectangle

from tests.geoms._checks import pad, shoelace

L, H = 2.0, 1.0
S = np.sqrt(2) / 2


def test_Rectangle(subtests):
    with subtests.test("is four lines on four shared corners"):
        rectangle = Rectangle((0, 0), (L, H), mesh_size=0.5, is_filled=True)

        assert [type(geom) for geom in rectangle.geoms] == [Line] * 4
        assert np.array_equal(rectangle.coord, pad([(0, 0), (L, 0), (L, H), (0, H)]))
        for line, following in zip(rectangle.geoms, np.roll(rectangle.geoms, -1)):
            assert line.pt2 is following.pt1
        assert not rectangle.is_open
        assert rectangle.is_filled
        assert rectangle.mesh_size == 0.5

    planes = {
        "same z": ((0, 0, 1), (L, H, 1), [(0, 0, 1), (L, 0, 1), (L, H, 1), (0, H, 1)]),
        "same y": ((0, 1, 0), (L, 1, H), [(0, 1, 0), (L, 1, 0), (L, 1, H), (0, 1, H)]),
        "same x": ((1, 0, 0), (1, L, H), [(1, 0, 0), (1, L, 0), (1, L, H), (1, 0, H)]),
    }
    for plane, (p1, p2, corners) in planes.items():
        with subtests.test("lies in the plane of the shared coordinate", plane=plane):
            assert np.array_equal(Rectangle(p1, p2).coord, corners)

    with subtests.test("starts at p1 whatever the diagonal's direction"):
        rectangle = Rectangle((L, H), (0, 0))

        assert np.array_equal(rectangle.coord, pad([(L, H), (0, H), (0, 0), (L, 0)]))

    with subtests.test("raises when no coordinate is shared"):
        with pytest.raises(ValueError, match="from_axes.*extrude"):
            Rectangle((0, 0, 0), (1, 1, 1))

    for case, p2 in {"a line": (1, 0, 0), "a point": (0, 0, 0)}.items():
        with subtests.test("raises when the corners give", case=case):
            with pytest.raises(ValueError, match="exactly one coordinate"):
                Rectangle((0, 0, 0), p2)


def test_Rectangle__init_ninstance():
    Rectangle._init_ninstance()
    assert Rectangle((0, 0), (1, 1)).name == "Rectangle1"
    assert Rectangle.from_axes((0, 0), 1, 1).name == "Rectangle2"


def test_Rectangle_from_axes(subtests):
    with subtests.test("spans a and b along the normalised axes"):
        rectangle = Rectangle.from_axes((1, 0), L, H, (1, 1), (-2, 2))

        expected = [(1, 0), (1 + L * S, L * S), (1 + (L - H) * S, (L + H) * S)]
        assert np.allclose(rectangle.coord[:3], pad(expected))
        assert shoelace(rectangle.coord) == pytest.approx(L * H)

    with subtests.test("defaults to the x and y axes"):
        rectangle = Rectangle.from_axes((0, 0), L, H)

        assert np.array_equal(rectangle.coord, Rectangle((0, 0), (L, H)).coord)

    with subtests.test("raises on non-orthogonal axes"):
        with pytest.raises(ValueError, match="orthogonal"):
            Rectangle.from_axes((0, 0), L, H, (1, 0), (1, 1))

    for a, b in ((0, H), (L, -1)):
        with subtests.test("raises on a side not > 0", a=a, b=b):
            with pytest.raises(ValueError, match="> 0"):
                Rectangle.from_axes((0, 0), a, b)

    with subtests.test("raises on a zero axis"):
        with pytest.raises(ValueError, match="zero"):
            Rectangle.from_axes((0, 0), L, H, (0, 0), (0, 1))


def test_Rectangle_p1(subtests):
    rectangle = Rectangle((1, 2), (1 + L, 2 + H))

    with subtests.test("is the first corner"):
        assert rectangle.p1.check((1, 2))

    with subtests.test("is a view on points, never assigned"):
        assert rectangle.p1 is rectangle.points[0]
        with pytest.raises(AttributeError):
            rectangle.p1 = (9, 9)  # type: ignore [misc]


def test_Rectangle_p2():
    assert Rectangle((0, 0), (L, H)).p2.check((L, 0))


def test_Rectangle_p3():
    assert Rectangle((0, 0), (L, H)).p3.check((L, H))


def test_Rectangle_p4():
    assert Rectangle((0, 0), (L, H)).p4.check((0, H))


def test_Rectangle_a(subtests):
    rectangle = Rectangle((0, 0), (L, H))
    with subtests.test("is the first side"):
        assert rectangle.a == pytest.approx(L)
    with subtests.test("follows a rotation"):
        rectangle.rotate(30)
        assert rectangle.a == pytest.approx(L)


def test_Rectangle_b():
    assert Rectangle((0, 0), (L, -H)).b == pytest.approx(H)


def test_Rectangle_axis_a(subtests):
    rectangle = Rectangle((0, 0), (-L, H))
    with subtests.test("points from p1 to p2"):
        assert np.allclose(rectangle.axis_a, (-1, 0, 0))
    with subtests.test("follows a rotation"):
        rectangle.rotate(45)
        assert np.allclose(rectangle.axis_a, (-S, -S, 0))


def test_Rectangle_axis_b():
    rectangle = Rectangle((0, 0), (L, H))
    rectangle.mirror(n=(0, 1, 0))
    assert np.allclose(rectangle.axis_b, (0, -1, 0))


def test_Rectangle_get_contour():
    rectangle = Rectangle((0, 0), (L, H))
    assert rectangle.get_contour() is rectangle

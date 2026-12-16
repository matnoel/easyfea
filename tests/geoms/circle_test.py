# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import pytest
import numpy as np

from easyfea.geoms import Circle, CircleArc

from tests.geoms._checks import assert_draws_on_curves, assert_marks_points, pad

S = np.sqrt(2) / 2


def test_Circle(subtests):
    with subtests.test("rejects a negative diameter"):
        with pytest.raises(AssertionError):
            Circle((0, 0), -1)

    with subtests.test("lies in the plane normal to n"):
        circle = Circle((1, 2, 3), 2, n=(1, 1, 0))

        assert np.allclose((circle.coord - (1, 2, 3)) @ (1, 1, 0), 0)


def test_Circle__init_ninstance():
    Circle._init_ninstance()
    assert Circle((0, 0), 1).name == "Circle1"
    assert Circle((0, 0), 1).name == "Circle2"


def test_Circle_center(subtests):
    with subtests.test("is the given point"):
        assert Circle((1, 2, 3), 2).center.check((1, 2, 3))

    with subtests.test("moves with the circle"):
        circle = Circle((1, 2, 3), 2)
        circle.translate(1)
        assert circle.center.check((2, 2, 3))


def test_Circle_pt1(subtests):
    with subtests.test("is at r along the local x axis"):
        assert Circle((1, 2, 3), 2).pt1.check((2, 2, 3))

    with subtests.test("follows a rotation"):
        circle = Circle((1, 2, 3), 1)
        circle.rotate(-90, (1, 2, 3), (1, 0, 0))

        assert circle.pt1.check((1.5, 2, 3))


def test_Circle_pt2(subtests):
    with subtests.test("is at r along the local y axis"):
        assert Circle((1, 2, 3), 2).pt2.check((1, 3, 3))

    with subtests.test("follows a rotation"):
        circle = Circle((1, 2, 3), 1)
        circle.rotate(-90, (1, 2, 3), (1, 0, 0))

        assert circle.pt2.check((1, 2, 2.5))


def test_Circle_pt3():
    assert Circle((1, 2, 3), 2).pt3.check((0, 2, 3))


def test_Circle_pt4():
    assert Circle((1, 2, 3), 2).pt4.check((1, 1, 3))


def test_Circle_diam(subtests):
    with subtests.test("is kept by a rotation"):
        circle = Circle((0, 0), 3, n=(1, 1, 1))
        assert circle.diam == pytest.approx(3)

        circle.rotate(30, direction=(0, 1, 0))
        assert circle.diam == pytest.approx(3)


def test_Circle_n(subtests):
    for n in [(0, 0, 1), (1, 0, 0), (1, 1, 1)]:
        with subtests.test("is the given normal", n=n):
            assert np.allclose(
                Circle((0, 0), 1, n=n).n, np.array(n) / np.linalg.norm(n)
            )

    with subtests.test("follows a rotation"):
        circle = Circle((0, 0), 1)
        circle.rotate(-90, direction=(1, 0, 0))

        assert np.allclose(circle.n, (0, 1, 0))


def test_Circle_contains():
    circle = Circle((0, 0), 2)

    assert np.all(circle.contains(pad([(1, 0), (0, -1), (np.cos(1), np.sin(1))])))
    assert not np.any(circle.contains(pad([(0, 0), (0.5, 0), (2, 0), (0, 0, 1)])))


def test_Circle_encloses():
    circle = Circle((0, 0), 2)

    assert np.all(circle.encloses(pad([(1, 0), (0, -1), (0, 0), (0.5, 0)])))
    assert not np.any(circle.encloses(pad([(2, 0), (0, 0, 1)])))


def test_Circle_get_coord_for_plot():
    circle = Circle((1, 1), 2, mesh_size=0.1, is_filled=True)

    assert_marks_points(circle)
    assert_draws_on_curves(circle)


def test_Circle_length():
    assert Circle((0, 0), 2).length == pytest.approx(2 * np.pi)


def test_Circle_get_contour():
    circle = Circle((1, 1), 2, mesh_size=0.1, is_filled=True)
    contour = circle.get_contour()

    assert [type(geom) for geom in contour.geoms] == [CircleArc] * 4
    assert contour.length == pytest.approx(circle.length)
    assert contour.is_filled
    assert contour.mesh_size == pytest.approx(0.1)


def test_CircleArc(subtests):
    with subtests.test("center, r and p build the same arc"):
        by_center = CircleArc((3, 1), (-3, 1), center=(0, 1))
        by_radius = CircleArc((3, 1), (-3, 1), R=3)
        by_point = CircleArc((3, 1), (-3, 1), P=(0, 4))

        assert by_center.center.check(by_radius.center)
        assert by_center.center.check(by_point.center)

    with subtests.test("needs p, center or r"):
        with pytest.raises(Exception, match="must give P, center or R"):
            CircleArc((1, 0), (0, 1))

    for pt2, center in [((1, 0), (0, 0)), ((0, 1), (1, 0)), ((0, 2), (0, 0))]:
        with subtests.test("rejects a degenerate arc", pt2=pt2, center=center):
            with pytest.raises(AssertionError):
                CircleArc((1, 0), pt2, center=center)


def test_CircleArc__init_ninstance():
    CircleArc._init_ninstance()
    assert CircleArc((1, 0), (0, 1), center=(0, 0)).name == "CircleArc1"
    assert CircleArc((1, 0), (0, 1), center=(0, 0)).name == "CircleArc2"


def test_CircleArc_pt1():
    assert CircleArc((1, 0), (0, 1), center=(0, 0)).pt1.check((1, 0))


def test_CircleArc_center():
    assert CircleArc((2, 1), (1, 2), center=(1, 1)).center.check((1, 1))


def test_CircleArc_pt3(subtests):
    for pt1, pt2, P, expected in [
        ((1, 0), (-1, 0), (0, 1), (0, 1)),
        ((1, 0), (-1, 0), (0, -1), (0, -1)),
        ((1, 0), (0, 1), (S, S), (S, S)),
        ((1, 0), (0, 1), (-1, 0), (-S, -S)),
        ((3, 0), (0, 3), (3 * S, 3 * S), (3 * S, 3 * S)),
        ((3, 0), (0, 3), (-3, 0), (-3 * S, -3 * S)),
        ((1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, 1)),
        ((0, 0, 1), (0, 0, -1), (1, 0, 0), (1, 0, 0)),
    ]:
        with subtests.test("goes through p", pt3=expected):
            assert CircleArc(pt1, pt2, P=P).pt3.check(expected)

    for coef, expected in [(1, (S, S)), (-1, (-S, -S))]:
        with subtests.test("is on the bisector", coef=coef):
            arc = CircleArc((1, 0), (0, 1), center=(0, 0), coef=coef)

            assert arc.pt3.check(expected)

    with subtests.test("of a half arc is on the circle"):
        arc = CircleArc((1, 0), (-1, 0), center=(0, 0))

        assert arc.pt3.check((0, -1))


def test_CircleArc_pt2():
    assert CircleArc((1, 0), (0, 1), center=(0, 0)).pt2.check((0, 1))


def test_CircleArc_n(subtests):
    for pt1, pt2, expected in [
        ((1, 0), (0, 1), (0, 0, 1)),
        ((0, 1), (1, 0), (0, 0, -1)),
    ]:
        with subtests.test("follows the drawing direction", pt2=pt2):
            assert np.allclose(CircleArc(pt1, pt2, center=(0, 0)).n, expected)

    with subtests.test("of a half arc goes through pt3"):
        arc = CircleArc((3, 1), (-3, 1), center=(0, 1))

        assert np.allclose(arc.n, (0, 0, -1))


def test_CircleArc_angle(subtests):
    for pt2, expected in [((0, 1), np.pi / 2), ((-1, 0), np.pi), ((S, S), np.pi / 4)]:
        with subtests.test("spans the two ends", pt2=pt2):
            assert CircleArc((1, 0), pt2, center=(0, 0)).angle == pytest.approx(
                expected
            )


def test_CircleArc_r():
    assert CircleArc((3, 1), (1, 3), center=(1, 1)).r == pytest.approx(2)


def test_CircleArc_length():
    assert CircleArc((2, 0), (0, 2), center=(0, 0)).length == pytest.approx(np.pi)


def test_CircleArc_contains():
    arc = CircleArc((1, 0), (0, 1), center=(0, 0))

    assert np.all(arc.contains(pad([(1, 0), (0, 1), (np.cos(0.5), np.sin(0.5))])))
    assert not np.any(arc.contains(pad([(0, -1), (-1, 0), (0, 0), (0.5, 0.5)])))


def test_CircleArc_encloses():
    arc = CircleArc((1, 0), (0, 1), center=(0, 0))

    assert np.all(arc.encloses(pad([(1, 0), (0, 1), (np.cos(0.5), np.sin(0.5))])))
    assert not np.any(arc.encloses(pad([(0, -1), (-1, 0), (0, 0), (0.5, 0.5)])))


def test_CircleArc_get_coord_for_plot():
    arc = CircleArc((1, 0), (0, 1), center=(0, 0))

    assert_marks_points(arc)
    assert_draws_on_curves(arc)

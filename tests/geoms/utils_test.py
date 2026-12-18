# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import pytest
import numpy as np

from easyfea.geoms import (
    Circle,
    Point,
    as_coords,
    as_point,
    compute_angle_between,
    compute_circle_triangle,
    compute_jacobian_matrix,
    distance_to_polyline,
    fillet,
    find_circles_intersections,
    get_circle_coords,
    mirror,
    normalize,
    rotate,
    translate,
)

from tests.geoms._checks import POINT_ROTATIONS, POINT_SYMMETRIES

ONES = [
    pytest.param(1, id="int"),
    pytest.param(1.0, id="float"),
    pytest.param([1, 1, 1], id="list"),
    pytest.param((1, 1, 1), id="tuple"),
    pytest.param(Point(1, 1, 1), id="Point"),
]


def test_Point(subtests):
    with subtests.test("defaults to the origin, closed and sharp"):
        point = Point()

        assert point.check((0, 0, 0))
        assert not point.is_open
        assert point.r == 0

    for value in ONES:
        with subtests.test(
            "adds a scalar or vector to every component", value=value.id
        ):
            assert (Point(0, 0, 0) + value.values[0]).check((1, 1, 1))
            assert (value.values[0] + Point(0, 0, 0)).check((1, 1, 1))

    for value in ONES:
        with subtests.test(
            "subtracts a scalar or vector from every component", value=value.id
        ):
            assert (Point(1, 1, 1) - value.values[0]).check((0, 0, 0))

    for operation, expected, label in [
        (lambda p: p * 2, (4, 8, 12), "times scalar"),
        (lambda p: 2 * p, (4, 8, 12), "scalar times"),
        (lambda p: p * [1, 2, 3], (2, 8, 18), "times vector"),
        (lambda p: p / 2, (1, 2, 3), "divide"),
        (lambda p: p // 4, (0, 1, 1), "floor divide"),
    ]:
        with subtests.test("arithmetic is componentwise", operation=label):
            assert operation(Point(2, 4, 6)).check(expected)


def test_Point_x(subtests):
    with subtests.test("sets only the first component"):
        point = Point(1, 2, 3)
        point.x = 7

        assert point.x == 7
        assert point.check((7, 2, 3))

    with subtests.test("rejects a non-scalar"):
        point = Point()

        with pytest.raises(AssertionError):
            point.x = (1, 2)  # type: ignore [assignment]


def test_Point_y():
    point = Point(1, 2, 3)
    point.y = 7

    assert point.y == 7
    assert point.check((1, 7, 3))


def test_Point_z():
    point = Point(1, 2, 3)
    point.z = 7

    assert point.z == 7
    assert point.check((1, 2, 7))


def test_Point_coord(subtests):
    with subtests.test("is a copy"):
        point = Point(1, 2, 3)
        coord = point.coord
        coord[0] = 9

        assert point.check((1, 2, 3))

    with subtests.test("setter keeps is_open and r"):
        point = Point(
            1,
            1,
            1,
            is_open=True,
            r=2,
        )
        point.coord = (1, 3, 4)

        assert point.check((1, 3, 4))
        assert point.is_open
        assert point.r == 2


def test_Point_check(subtests):
    for point, other, expected, label in [
        (Point(1, 2, 3), (1, 2, 3), True, "same"),
        (Point(1, 2, 3), (1, 2, 3.1), False, "different"),
        (Point(1e6), (1e6 + 1e-7, 0, 0), True, "relative to the norm"),
        (Point(), (1e-13, 0, 0), True, "origin"),
        (Point(), (1e-6, 0, 0), False, "origin, off"),
    ]:
        with subtests.test("compares within a relative tolerance", case=label):
            assert point.check(other) == expected


def test_Point_translate(subtests):
    with subtests.test("shifts by the offset"):
        point = Point()
        point.translate(-1, 2)

        assert point.check((-1, 2, 0))

    with subtests.test("with copy returns a new point"):
        point = Point(1, 2, 3)
        moved = point.translate(-1, 2, copy=True)

        assert moved is not point
        assert point.check((1, 2, 3))
        assert not moved.check((1, 2, 3))


def test_Point_rotate(subtests):
    for start, theta, center, direction, expected in POINT_ROTATIONS:
        with subtests.test("about an axis", start=start, theta=theta):
            point = Point(*start)
            point.rotate(theta, center, direction)

            assert point.check(expected)

    with subtests.test("with copy returns a new point"):
        point = Point(1, 2, 3)
        moved = point.rotate(90, (0, 0, 0), (0, 0, 1), copy=True)

        assert moved is not point
        assert point.check((1, 2, 3))
        assert not moved.check((1, 2, 3))


def test_Point_mirror(subtests):
    for start, plane, n, expected in POINT_SYMMETRIES:
        with subtests.test("through a plane", start=start):
            point = Point(*start)
            point.mirror(plane, n)

            assert point.check(expected)

    with subtests.test("with copy returns a new point"):
        point = Point(1, 2, 3)
        moved = point.mirror((0, 0, 0), (1, 0, 0), copy=True)

        assert moved is not point
        assert point.check((1, 2, 3))
        assert not moved.check((1, 2, 3))


def test_Point_copy():
    point = Point(
        1,
        3,
        4,
        is_open=True,
        r=2,
    )
    copy = point.copy()
    copy.translate(1)

    assert copy is not point
    assert point.check((1, 3, 4))
    assert copy.is_open
    assert copy.r == 2


def test_as_point(subtests):
    with subtests.test("returns a point as is"):
        point = Point(1, 2)

        assert as_point(point) is point

    for coords in [(1, 2), [1, 2, 0], np.array([1.0, 2.0])]:
        with subtests.test("pads coordinates with zeros", coords=coords):
            assert as_point(coords).check((1, 2, 0))

    with subtests.test("rejects more than 3 coordinates"):
        with pytest.raises(AssertionError):
            as_point((1, 2, 3, 4))

    with subtests.test("rejects a scalar"):
        with pytest.raises(NotImplementedError):
            as_point(1)  # type: ignore [arg-type]


def test_as_coords(subtests):
    for value, expected, label in [
        (2, (2, 2, 2), "int"),
        (2.5, (2.5, 2.5, 2.5), "float"),
        ((1, 2), (1, 2, 0), "short tuple"),
        (Point(1, 2, 3), (1, 2, 3), "Point"),
    ]:
        with subtests.test("returns a 3d vector", case=label):
            assert np.array_equal(as_coords(value), expected)

    with subtests.test("keeps an array of vectors"):
        coords = np.arange(6.0).reshape(2, 3)

        assert np.array_equal(as_coords(coords), coords)

    with subtests.test("pads rows of 2d vectors"):
        assert np.array_equal(as_coords([(1, 2), (3, 4)]), [(1, 2, 0), (3, 4, 0)])

    for value in [(1, 2, 3, 4), np.zeros((2, 4))]:
        with subtests.test("rejects more than 3 components", value=value):
            with pytest.raises(AssertionError):
                as_coords(value)

    with subtests.test("rejects an unsupported type"):
        with pytest.raises(NotImplementedError):
            as_coords(None)  # type: ignore [arg-type]


def test_normalize(subtests):
    with subtests.test("a vector has a unit norm"):
        assert np.allclose(normalize([3, 4, 0]), (0.6, 0.8, 0))

    with subtests.test("leaves zero vectors"):
        rows = normalize(np.array([[0.0, 0, 2], [0, 0, 0]]))

        assert np.array_equal(rows, [[0, 0, 1], [0, 0, 0]])
        assert np.array_equal(normalize([0, 0, 0]), [0, 0, 0])

    with subtests.test("rejects a 3d array"):
        with pytest.raises(Exception, match="wrong size"):
            normalize(np.ones((2, 2, 3)))


def test_distance_to_polyline(subtests):
    polyline = [(0, 0, 0), (2, 0, 0), (2, 3, 0)]
    for coord, expected, label in [
        ((1, 1, 0), 1.0, "above a segment"),
        ((-3, 4, 0), 5.0, "before the start"),
        ((2, -1, 0), 1.0, "below a segment"),
        ((5, 0, 0), 3.0, "past the end"),
    ]:
        with subtests.test("is the distance to the nearest segment", case=label):
            assert distance_to_polyline(coord, polyline) == pytest.approx(expected)

    with subtests.test("of one point is the distance to it"):
        distances = distance_to_polyline([(3, 4, 0), (0, 0, 0)], [(0, 0, 0)])

        assert np.allclose(distances, [5, 0])

    with subtests.test("skips a repeated point"):
        polyline = [(0, 0, 0), (1, 0, 0), (1, 0, 0), (1, 1, 0)]

        assert distance_to_polyline((2, 0.5), polyline) == pytest.approx(1)


def test_translate():
    coord = np.array([[0.0, 0, 0], [1, 2, 3]])

    assert np.array_equal(translate(coord, 1, -1, 2), [[1, -1, 2], [2, 1, 5]])


def test_rotate(subtests):
    for start, theta, center, direction, expected in POINT_ROTATIONS:
        with subtests.test("about an axis", start=start, theta=theta):
            rotated = rotate(np.array(start, dtype=float), theta, center, direction)

            assert np.allclose(rotated, [expected])


def test_mirror(subtests):
    for start, plane, n, expected in POINT_SYMMETRIES:
        with subtests.test("through a plane", start=start):
            reflected = mirror(np.array(start, dtype=float), plane, n)

            assert np.allclose(reflected, [expected])


def test_compute_circle_triangle():
    center = np.array([1.0, 2.0, 0.5])
    angles = np.array([0.3, 2.0, 4.0])
    p1, p2, p3 = center + 3 * np.stack(
        [np.cos(angles), np.sin(angles), 0 * angles], axis=1
    )

    assert np.allclose(compute_circle_triangle(p1, p2, p3), center)


def test_get_circle_coords(subtests):
    for coord, R, n, expected, label in [
        ([(2, 0, 0), (0, 2, 0)], 2, (0, 0, 1), (0, 0, 0), "quarter"),
        ([(0, 2, 0), (2, 0, 0)], 2, (0, 0, 1), (2, 2, 0), "reversed"),
        ([(2, 0, 0), (0, 2, 0)], 2, (0, 0, -1), (2, 2, 0), "flipped normal"),
        ([(2, 0, 1), (0, 2, 1)], 2, (0, 0, 1), (0, 0, 1), "shifted plane"),
        ([(3, 1, 0), (-3, 1, 0)], 3, (0, 0, 1), (0, 1, 0), "half"),
    ]:
        with subtests.test(
            "is the center seeing the points counterclockwise", case=label
        ):
            assert np.allclose(
                get_circle_coords(np.array(coord, dtype=float), R, n), expected
            )

    with subtests.test("rejects a radius below half the chord"):
        with pytest.raises(AssertionError):
            get_circle_coords(np.array([(1.0, 0, 0), (0, 1, 0)]), 0.5, (0, 0, 1))

    with subtests.test("rejects a normal along the chord"):
        with pytest.raises(AssertionError):
            get_circle_coords(np.array([(0.0, 0, 0), (0, 0, 2)]), 2, (0, 0, 1))


def test_find_circles_intersections(subtests):
    with subtests.test("crossing circles meet twice"):
        circle1 = Circle((0, 0), 2)
        circle2 = Circle((1, 0), 2)
        points = find_circles_intersections(circle1, circle2)

        expected = [(0.5, -np.sqrt(3) / 2, 0), (0.5, np.sqrt(3) / 2, 0)]
        assert np.allclose(points, expected)

    with subtests.test("tangent circles meet once"):
        circle1 = Circle((0, 0), 2)
        circle2 = Circle((2, 0), 2)

        assert np.allclose(find_circles_intersections(circle1, circle2), [(1, 0, 0)])

    for center2, diam2, label in [
        ((5, 0), 2, "separated"),
        ((0.2, 0), 0.5, "nested"),
        ((0, 0), 2, "same"),
    ]:
        with subtests.test("without crossing is none", case=label):
            circle1 = Circle((0, 0), 2)
            circle2 = Circle(center2, diam2)

            assert find_circles_intersections(circle1, circle2) is None


def test_compute_angle_between(subtests):
    for b, expected, label in [
        ((0, 1), np.pi / 2, "perpendicular"),
        ((1, 1), np.pi / 4, "diagonal"),
        ((2, 0), 0, "same direction"),
        ((-1, 0), np.pi, "opposite"),
    ]:
        with subtests.test("between two vectors", case=label):
            assert compute_angle_between((1, 0), b) == pytest.approx(expected)

    with subtests.test("between rows of vectors"):
        b = np.array([(0.0, 1, 0), (2, 0, 0), (-1, 0, 0)])

        assert np.allclose(
            compute_angle_between(np.array([1.0, 0, 0]), b), [np.pi / 2, 0, np.pi]
        )
        assert np.allclose(compute_angle_between(b, b), 0)


def test_compute_jacobian_matrix():
    i = np.array([2.0, 0, 0])
    k = np.array([0.0, 0, 3])

    assert np.allclose(compute_jacobian_matrix(i, k), np.eye(3))

    tilted = compute_jacobian_matrix([1, 1, 0], [0, 0, 1])
    assert np.allclose(tilted.T @ tilted, np.eye(3))
    assert np.allclose(tilted[:, 0], np.array([1, 1, 0]) / np.sqrt(2))


def test_fillet(subtests):
    with subtests.test("rounds a right angle with its radius"):
        p0, p1, p2 = np.array([[0.0, 0, 0], [2, 0, 0], [0, 2, 0]])
        A, B, C = fillet(p0, p1, p2, 1)

        assert np.allclose([A, B, C], [(1, 0, 0), (0, 1, 0), (1, 1, 0)])

    with subtests.test("with a negative radius keeps the corner"):
        p0, p1, p2 = np.array([[0.0, 0, 0], [2, 0, 0], [0, 2, 0]])
        A, B, C = fillet(p0, p1, p2, -1)

        assert np.allclose([A, B, C], [(1, 0, 0), (0, 1, 0), (0, 0, 0)])

    for r in [2, -2]:
        with subtests.test("ends exactly on a neighbour it reaches", r=r):
            """tan(pi / 4) is not 1 in floating point: A and B would miss p1 and p2 by ~1e-14."""
            p0, p1, p2 = np.array([[2.0, 2, 0], [2, 0, 0], [0, 2, 0]])
            A, B, _ = fillet(p0, p1, p2, r)

            assert np.array_equal(A, p1) and np.array_equal(B, p2)

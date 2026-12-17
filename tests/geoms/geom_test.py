# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import pytest
import numpy as np

from easyfea import ElemType
from easyfea.geoms import _Geom, Domain, Line, Point, Points, Rectangle, rotate

from tests._checks import rel_error
from tests.geoms._checks import (
    assert_draws_on_curves,
    assert_matches_mesher,
    assert_marks_points,
    assert_transforms,
    pad,
    shoelace,
)

L, H = 2.0, 1.0

OBLIQUE = np.array([0, np.cos(np.pi / 6), np.sin(np.pi / 6)])

# exact curves: every plotted point lies on the geometry
CURVES = ["Line", "Circle", "CircleArc", "Contour"]

INVALID_ATTRIBUTES = [
    ("mesh_size", -1.0),
    ("name", 1),
    ("is_filled", "yes"),
    ("is_open", 1.0),
]


def test__Geom(geoms, subtests):
    with subtests.test("rejects an empty point list"):
        with pytest.raises(AssertionError, match="non-empty"):
            Points([])

    for name, make in geoms.items():
        for attribute, value in INVALID_ATTRIBUTES:
            with subtests.test(
                "rejects an invalid attribute", geom=name, attribute=attribute
            ):
                geom = make()
                with pytest.raises(AssertionError):
                    setattr(geom, attribute, value)


def test__Geom__init_ninstance():
    assert _Geom._init_ninstance() is None


def test__Geom_points(subtests):
    for cls in (Line, Domain):
        with subtests.test(geom=cls.__name__):
            p1, p2 = Point(), Point(1, 1)
            geom = cls(p1, p2)

            assert geom.points[0] is p1
            assert geom.points[1] is p2

    with subtests.test(geom="Points"):
        corners = [Point(), Point(1), Point(1, 1)]

        assert all(a is b for a, b in zip(Points(corners).points, corners))


def test__Geom_coord(subtests, geoms):
    for name, make in geoms.items():
        with subtests.test(geom=name):
            geom = make()
            expected = np.array([point.coord for point in geom.points])

            assert geom.coord.shape == (len(geom.points), 3)
            assert np.array_equal(geom.coord, expected)


def test__Geom_get_coord_for_plot(subtests, geoms):
    for name, make in geoms.items():
        with subtests.test("marks the points", geom=name):
            assert_marks_points(make())

    for name in CURVES:
        with subtests.test("draws on the curves", geom=name):
            assert_draws_on_curves(geoms[name]())


def test__Geom_contains(subtests, regions):
    for name, (make, on_curve, inside, outside) in regions.items():
        with subtests.test(geom=name):
            geom = make()

            assert np.all(geom.contains(pad(on_curve)))
            assert not np.any(geom.contains(pad(inside + outside)))


def test__Geom_encloses(subtests, regions):
    for name, (make, on_curve, inside, outside) in regions.items():
        with subtests.test(geom=name):
            geom = make()

            assert np.all(geom.encloses(pad(on_curve + inside)))
            assert not np.any(geom.encloses(pad(outside)))

    with subtests.test("in a rotated rectangle's own axes"):
        probes = pad([(1, 0.5), (0, 0), (L, H), (3, 0.5), (1, -0.1), (1, 0.5, 1)])
        rectangle = Rectangle((0, 0), (L, H))
        rectangle.rotate(30, center=(1, 2, 0))

        is_in = rectangle.encloses(rotate(probes, 30, (1, 2, 0)))
        assert list(is_in) == [True, True, True, False, False, False]

    with subtests.test("through the thickness of a domain"):
        domain = Domain((0, 0, 0), (2, 2, 2))

        assert domain.encloses((1, 1, 1))
        assert not domain.contains((1, 0, 1))


def test__Geom_copy(subtests, geoms):
    for name, make in geoms.items():
        with subtests.test(geom=name):
            geom = make()
            copy = geom.copy()
            copy.translate(1, 2, 3)

            assert copy.name == geom.name + "_copy"
            assert rel_error(copy.coord, geom.coord + (1, 2, 3)) < 1e-12


def test__Geom_translate(subtests, geoms):
    assert_transforms(
        subtests,
        geoms,
        {"offset": (dict(dx=1, dy=2, dz=3), lambda c: c + (1, 2, 3))},
        _Geom.translate,
    )


ROTATIONS = {
    "about z": (
        dict(theta=90),
        lambda c: np.stack([-c[:, 1], c[:, 0], c[:, 2]], axis=1),
    ),
    "about a shifted x axis": (
        dict(theta=90, center=(0, 1, 0), direction=(1, 0, 0)),
        lambda c: np.stack([c[:, 0], 1 - c[:, 2], c[:, 1] - 1], axis=1),
    ),
}


def test__Geom_rotate(subtests, geoms):
    assert_transforms(subtests, geoms, ROTATIONS, _Geom.rotate)

    for theta in (90, 180, -90, 270):
        with subtests.test("by quarter turns keeps a domain area", theta=theta):
            """A quarter turn about a coordinate axis maps an axis-aligned domain onto another one."""
            domain = Domain((0, 0), (L, H))
            domain.rotate(theta)

            assert shoelace(domain.get_contour().coord) == pytest.approx(L * H)

    with subtests.test("obliquely turns a domain into the box its corners span"):
        """Only pt1 and pt2 are rotated: the documented Domain behaviour, not the rotated rectangle."""
        domain = Domain((0, 0), (L, H))
        domain.rotate(45)

        S = np.sqrt(2) / 2
        assert domain.pt2.check((S * (L - H), S * (L + H)))
        assert shoelace(domain.get_contour().coord) == pytest.approx((L**2 - H**2) / 2)

    with subtests.test("keeps the area of a rectangle"):
        """Unlike Domain, Rectangle stores its four corners, so it rotates exactly."""
        rectangle = Rectangle((0, 0), (L, H))
        rectangle.rotate(45)

        assert shoelace(rectangle.coord) == pytest.approx(L * H)
        assert rectangle.a == pytest.approx(L)

    with subtests.test("keeps the area of points"):
        """Unlike Domain, Points stores every corner, so it rotates exactly."""
        corners = Points([(0, 0), (L, 0), (L, H), (0, H)])
        corners.rotate(45)

        assert shoelace(corners.coord) == pytest.approx(L * H)


SYMMETRIES = {
    "default": (dict(), lambda c: c * (-1, 1, 1)),
    "oblique plane": (
        dict(n=OBLIQUE),
        lambda c: c - 2 * np.outer(c @ OBLIQUE, OBLIQUE),
    ),
    "xy": (dict(n=(0, 0, 1)), lambda c: c * (1, 1, -1)),
    "x = 1": (dict(point=(1, 0, 0), n=(1, 0, 0)), lambda c: c * (-1, 1, 1) + (2, 0, 0)),
}


def test__Geom_mirror(subtests, geoms):
    assert_transforms(subtests, geoms, SYMMETRIES, _Geom.mirror)

    with subtests.test("through an oblique plane keeps the area of a rectangle"):
        rectangle = Rectangle((0, 0), (L, H))
        rectangle.mirror(n=(1, 1, 0))

        assert np.allclose(rectangle.p3.coord, (-H, -L, 0))
        assert shoelace(rectangle.coord) == pytest.approx(L * H)


def test__Geom_create_mesh_1d(subtests):
    with subtests.test("takes the mesher arguments"):
        assert_matches_mesher("create_mesh_1d")

    with subtests.test("meshes the length"):
        line = Line((0, 0), (2, 0), mesh_size=0.5)
        mesh = line.create_mesh_1d(ElemType.SEG3)

        assert mesh.length == pytest.approx(2)
        assert mesh.num_elements == 4


def test__Geom_create_mesh_2d(subtests):
    with subtests.test("takes the mesher arguments"):
        assert_matches_mesher("create_mesh_2d")

    with subtests.test("meshes the area"):
        domain = Domain((0, 0), (2, 1), mesh_size=0.5)
        mesh = domain.create_mesh_2d([], ElemType.QUAD4, is_organised=True)

        assert mesh.area == pytest.approx(2)
        assert mesh.num_elements == 8

    with subtests.test("refines inside a domain"):
        """refine_geoms goes through Domain, which is what maps to gmsh's Box field."""
        contour = Domain((0, 0), (4, 4), mesh_size=1.0)
        refine_zone = Domain((0, 0), (1, 1), 0.25)
        refined = contour.create_mesh_2d([], ElemType.TRI3, refine_geoms=[refine_zone])
        coarse = contour.create_mesh_2d([], ElemType.TRI3)

        assert refined.num_elements > coarse.num_elements
        assert refined.area == pytest.approx(16)


def test__Geom_create_mesh_extrusion(subtests):
    with subtests.test("takes the mesher arguments"):
        assert_matches_mesher("create_mesh_extrusion")

    with subtests.test("meshes the volume"):
        domain = Domain((0, 0), (2, 1), mesh_size=0.5)
        mesh = domain.create_mesh_extrusion(
            [],
            (0, 0, 3),
            [3],
            ElemType.HEXA8,
            is_organised=True,
        )

        assert mesh.volume == pytest.approx(6)
        assert mesh.num_elements == 24


def test__Geom_create_mesh_revolution(subtests):
    with subtests.test("takes the mesher arguments"):
        assert_matches_mesher("create_mesh_revolution")

    with subtests.test("meshes the prism over a regular polygon"):
        """Linear elements over n layers: the revolved rectangle becomes a prism over a regular n-gon."""
        R, H, n = 1.0, 2.0, 8
        rectangle = Points([(0, 0), (R, 0), (R, H), (0, H)], mesh_size=0.5)
        mesh = rectangle.create_mesh_revolution(
            [],
            (0, 0),
            (0, 1),
            360,
            [n],
            ElemType.TETRA4,
        )

        assert mesh.volume == pytest.approx(H * n / 2 * R**2 * np.sin(2 * np.pi / n))

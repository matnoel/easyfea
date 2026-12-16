# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Plain computations and assertions shared by the geometry tests: transforms checked in closed form, plotted coordinates, the mesher signatures, and the rounded-corners shape."""

import inspect
from typing import Callable

import numpy as np

from easyfea import Mesher
from easyfea.geoms import Point, Points, _Geom

from tests._checks import rel_error


def rounded_corners() -> Points:
    """A 5 × 5 square, one corner filleted (r = 2), one chamfered (r = -3)."""
    return Points([(0, 0), (5, 0), Point(5, 5, r=2), Point(0, 5, r=-3)])


def pad(coords: list) -> np.ndarray:
    return np.array([(*c, 0)[:3] for c in coords], dtype=float).reshape(-1, 3)


def shoelace(coord: np.ndarray) -> float:
    x, y = coord[:, 0], coord[:, 1]
    return abs(x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2


def assert_marks_points(geom: _Geom) -> None:
    """The plotted points mark the geometry's own points."""
    lines, points = geom.get_coord_for_plot()
    assert lines.ndim == 2 and lines.shape[1] == 3
    gaps = np.linalg.norm(points[:, None] - geom.coord[None], axis=2)
    assert np.all(gaps.min(axis=1) < 1e-12)


def assert_draws_on_curves(geom: _Geom) -> None:
    """Every plotted point lies on the geometry (exact curves only)."""
    lines, _ = geom.get_coord_for_plot()
    assert np.all(geom.contains(lines, tol=1e-9))


def assert_transforms(subtests, geoms: dict, table: dict, method: Callable) -> None:
    """Every geom × table entry, as a copy and in place."""
    for name, make in geoms.items():
        for case, (kwargs, closed_form) in table.items():
            for copy in (True, False):
                with subtests.test(geom=name, case=case, copy=copy):
                    geom = make()
                    before = geom.coord.copy()
                    moved = method(geom, **kwargs, copy=copy)
                    expected = closed_form(before)

                    if copy:
                        assert moved is not None
                        assert np.array_equal(geom.coord, before)
                        assert rel_error(moved.coord, expected) < 1e-12
                    else:
                        assert moved is None
                        assert rel_error(geom.coord, expected) < 1e-12


def assert_matches_mesher(name: str) -> None:
    """The geom-side meshing methods restate the Mesher signature so that editors can see the arguments; this pins the two copies together."""
    # drop self, and on the Mesher side the leading geometry argument that the geom provides
    geom_params = list(inspect.signature(getattr(_Geom, name)).parameters.values())[1:]
    mesher_params = list(inspect.signature(getattr(Mesher, name)).parameters.values())[
        2:
    ]

    assert [(p.name, p.kind) for p in geom_params] == [
        (p.name, p.kind) for p in mesher_params
    ], f"_Geom.{name} and Mesher.{name} no longer take the same arguments."

    doc = getattr(_Geom, name).__doc__
    for param in geom_params:
        assert f"{param.name} :" in doc, (
            f"_Geom.{name}: '{param.name}' is undocumented."
        )


# (start, theta [deg], center, direction, expected), for `Point.rotate` and the `rotate` function
POINT_ROTATIONS = [
    ((1, 0, 0), 90, (0, 0, 0), (0, 0, 1), (0, 1, 0)),
    ((0, 1, 0), -90, (0, 0, 0), (0, 0, 1), (1, 0, 0)),
    ((1, 0, 0), 180, (0, 0, 0), (0, 0, 1), (-1, 0, 0)),
    ((1, 0, 0), 90, (0, 0, 0), (0, -1, 0), (0, 0, 1)),
    ((0, 0, 1), 90, (0, 0, 0), (1, 0, 0), (0, -1, 0)),
    ((1, 0, 0), 180, (0, 0, 0), (1, 0, 1), (0, 0, 1)),
    ((1, 0, 0), 90, (-1, 0, 0), (0, -1, 0), (-1, 0, 2)),
]

# (start, point on the plane, normal, expected), for `Point.mirror` and the `mirror` function
POINT_SYMMETRIES = [
    ((1, 1, 0), (0, 0, 0), (0, 1, 0), (1, -1, 0)),
    ((1, 1, 0), (0, 0, 0), (-1, 0, 0), (-1, 1, 0)),
    ((-1, -1, 0), (0, 0, 0), (1, 1, 0), (1, 1, 0)),
    ((3, 1, 0), (1, 0, 0), (1, 0, 0), (-1, 1, 0)),
]

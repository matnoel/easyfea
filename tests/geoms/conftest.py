# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Factories of the geometries the tests loop over, each call a fresh geometry."""

from typing import Callable, NamedTuple

import numpy as np
import pytest

from easyfea.geoms import Circle, CircleArc, Contour, Domain, Line, Point, Points, _Geom

from tests.geoms._checks import rounded_corners


def _sine() -> Points:
    x = np.linspace(0, 5, 10)
    return Points(list(zip(x, np.sin(x))))


def _arc_contour() -> Contour:
    bottom = Line((0, 0), (5, 0))
    arc = CircleArc((5, 0), (-5, 0), P=(0, 5))
    back = Line((-5, 0), (0, 0))
    return Contour([bottom, arc, back])


def _two_lines() -> Contour:
    there = Line((0, 0), (1, 0))
    back = Line((1, 0), (0, 0))
    return Contour([there, back])


def _square(r: float = 0.0, corner: int = 2) -> Points:
    corners: list = [(0, 0), (2, 0), (2, 2), (0, 2)]
    x, y = corners[corner]
    corners[corner] = Point(x, y, r=r)
    return Points(corners, mesh_size=0.2)


@pytest.fixture
def geoms() -> dict[str, Callable[[], _Geom]]:
    """One fresh geometry of each class, by name."""
    return {
        "Line": lambda: Line((0, 0), (5, 1)),
        "Points": _sine,
        "Domain": lambda: Domain((0, 0), (1, 1, 1)),
        "Circle": lambda: Circle((0, 0), 5, n=(1, 1, 1)),
        "CircleArc": lambda: CircleArc((3, 1, 3), (-3, 1, 3), center=(0, 1)),
        "Contour": _arc_contour,
        "rounded Points": rounded_corners,
        "rounded Contour": lambda: rounded_corners().get_contour(),
    }


@pytest.fixture
def one_per_class() -> dict[str, Callable[[], _Geom]]:
    """A minimal fresh geometry of each class, by name."""
    return {
        "Domain": lambda: Domain((0, 0), (1, 1)),
        "Circle": lambda: Circle((0, 0), 1),
        "CircleArc": lambda: CircleArc((1, 0), (0, 1), center=(0, 0)),
        "Contour": _two_lines,
        "Line": lambda: Line((0, 0), (1, 0)),
        "Points": lambda: Points([(0, 0), (1, 0)]),
    }


class Region(NamedTuple):
    make: Callable[[], _Geom]
    on_curve: list
    inside: list
    """enclosed but not on the curves"""
    outside: list


@pytest.fixture
def regions() -> dict[str, Region]:
    """Probe points on the curves, inside and outside each geometry, by name."""
    return {
        "Line": Region(
            lambda: Line((0, 0), (2, 0)),
            [(0, 0), (1, 0), (2, 0)],
            [],
            [(3, 0), (1, 1), (1, 0, 1)],
        ),
        "Points": Region(
            lambda: Points([(0, 0), (2, 0), (2, 2), (0, 2)]),
            [(1, 0), (2, 1)],
            [(1, 1)],
            [(3, 1), (1, 1, 1)],
        ),
        "Domain": Region(
            lambda: Domain((0, 0), (2, 2)),
            [(1, 0), (0, 1), (2, 2)],
            [(1, 1)],
            [(3, 1), (1, -1), (1, 1, 1)],
        ),
        "Circle": Region(
            lambda: Circle((0, 0), 2),
            [(1, 0), (0, -1), (np.cos(1), np.sin(1))],
            [(0, 0), (0.5, 0)],
            [(2, 0), (0, 0, 1)],
        ),
        "CircleArc": Region(
            lambda: CircleArc((1, 0), (0, 1), center=(0, 0)),
            [(1, 0), (0, 1), (np.cos(0.5), np.sin(0.5))],
            [],
            [(0, -1), (-1, 0), (0, 0), (0.5, 0.5)],
        ),
        "Contour": Region(
            _arc_contour,
            [(2, 0), (-3, 0), (0, 5), (5 * np.cos(1), 5 * np.sin(1))],
            [(0, 2), (3, 3)],
            [(0, 6), (0, -1), (0, 2, 1)],
        ),
    }


@pytest.fixture
def contour_loop() -> Callable[..., Contour]:
    """A closed loop: a bottom line, an arc over the top and a back line, mesh sizes 1, 2, 3."""

    def make(is_filled=False) -> Contour:
        bottom = Line((0, 0), (5, 0), mesh_size=1)
        arc = CircleArc(bottom.pt2, (-5, 0), P=(0, 5), mesh_size=2)
        back = Line(arc.pt2, bottom.pt1, mesh_size=3)
        return Contour([bottom, arc, back], is_filled=is_filled)

    return make


@pytest.fixture
def square() -> Callable[..., Points]:
    """A 2 × 2 square of `Points`, one corner carrying radius `r`."""
    return _square

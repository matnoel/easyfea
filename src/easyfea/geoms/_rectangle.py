# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Module containing the Rectangle class."""

import numpy as np

from ..utilities import _types

from ._utils import Point, as_point, as_coords
from ._line import Line
from ._contour import Contour, ContourCompatible

_TOL = 1e-12


class Rectangle(Contour):
    """Rectangle class: a `Contour` of 4 `Line` objects sharing their 4 corner `Point` objects.

    The corners are `p1`, `p1 + a·axis_a`, `p1 + a·axis_a + b·axis_b` and `p1 + b·axis_b`. Every transform moves the four corners, so `rotate` and `mirror` give the exact rectangle; the properties are read from the corners and follow them. For a box, extrude a rectangle.
    """

    __NInstance = 0

    @staticmethod
    def _init_ninstance():
        Rectangle.__NInstance = 0

    def __init__(
        self,
        p1: Point.PointALike,
        p2: Point.PointALike,
        mesh_size: _types.Number = 0.0,
        is_filled: bool = False,
    ):
        """Creates an axis-aligned rectangle from two opposite corners.

        Parameters
        ----------
        p1 : Point | Coords
            first corner, the property `p1`
        p2 : Point | Coords
            opposite corner, the property `p3`, sharing exactly one coordinate with `p1`, which fixes the plane: same z gives edges along x and y, same y along x and z, same x along y and z
        mesh_size : float, optional
            mesh size that will be used to create the mesh >= 0, by default 0.0
        is_filled : bool, optional
            the enclosed region is filled (solid inclusion), by default False
        """
        coord1, coord2 = as_point(p1).coord, as_point(p2).coord
        diff = coord2 - coord1
        is_shared = diff == 0
        if not is_shared.any():
            raise ValueError(
                f"The corners {coord1} and {coord2} share no coordinate: infinitely many rectangles have this diagonal. Use Rectangle.from_axes for a rectangle out of the coordinate planes, or extrude a rectangle for a box."
            )
        if is_shared.sum() > 1:
            raise ValueError(
                f"The corners {coord1} and {coord2} must share exactly one coordinate: they give a line or a point."
            )
        i, j = np.flatnonzero(~is_shared)
        axis_a, axis_b = np.zeros(3), np.zeros(3)
        axis_a[i], axis_b[j] = np.sign(diff[i]), np.sign(diff[j])

        self.__build(
            coord1,
            abs(diff[i]),
            abs(diff[j]),
            axis_a,
            axis_b,
            mesh_size,
            is_filled,
        )

    @classmethod
    def from_axes(
        cls,
        p: Point.PointALike,
        a: float,
        b: float,
        axis_a: _types.Coords = (1, 0, 0),
        axis_b: _types.Coords = (0, 1, 0),
        mesh_size: _types.Number = 0.0,
        is_filled: bool = False,
    ) -> "Rectangle":
        """Creates a rectangle from a corner, its two sides and their directions.

        Parameters
        ----------
        p : Point | Coords
            first corner, the property `p1`
        a : float
            length (> 0) of the side along `axis_a`
        b : float
            length (> 0) of the side along `axis_b`
        axis_a : Coords, optional
            direction of the first side, normalised, by default (1, 0, 0)
        axis_b : Coords, optional
            direction of the second side, normalised and orthogonal to `axis_a`, by default (0, 1, 0)
        mesh_size : float, optional
            mesh size that will be used to create the mesh >= 0, by default 0.0
        is_filled : bool, optional
            the enclosed region is filled (solid inclusion), by default False
        """
        if not (a > 0 and b > 0):
            raise ValueError(f"The sides must be > 0, not a = {a} and b = {b}.")
        axes = [as_coords(axis) for axis in (axis_a, axis_b)]
        norms = [float(np.linalg.norm(axis)) for axis in axes]
        if min(norms) == 0:
            raise ValueError("The axes must not be zero vectors.")
        e_a, e_b = (axis / norm for axis, norm in zip(axes, norms))
        if abs(e_a @ e_b) > _TOL:
            raise ValueError(
                f"The axes {axes[0]} and {axes[1]} must be orthogonal; a parallelogram is Points with its four corners."
            )

        rectangle = cls.__new__(cls)
        rectangle.__build(as_point(p).coord, a, b, e_a, e_b, mesh_size, is_filled)
        return rectangle

    def __build(
        self,
        coord0: _types.FloatArray,
        a: float,
        b: float,
        e_a: _types.FloatArray,
        e_b: _types.FloatArray,
        mesh_size: _types.Number,
        is_filled: bool,
    ) -> None:
        """Builds the 4 lines on the 4 shared corners."""
        corners = [
            Point(*coord)
            for coord in (
                coord0,
                coord0 + a * e_a,
                coord0 + a * e_a + b * e_b,
                coord0 + b * e_b,
            )
        ]
        lines: list[ContourCompatible] = [
            Line(start, end, mesh_size)
            for start, end in zip(corners, corners[1:] + corners[:1])
        ]
        Contour.__init__(self, lines, is_filled, False)

        Rectangle.__NInstance += 1
        self.name = f"Rectangle{Rectangle.__NInstance}"

    # the corners are views on `points`, so they cannot desync from it
    @property
    def p1(self) -> Point:
        """first corner"""
        return self.points[0]

    @property
    def p2(self) -> Point:
        """second corner, `p1 + a·axis_a`"""
        return self.points[1]

    @property
    def p3(self) -> Point:
        """third corner, opposite `p1`"""
        return self.points[2]

    @property
    def p4(self) -> Point:
        """fourth corner, `p1 + b·axis_b`"""
        return self.points[3]

    @property
    def a(self) -> float:
        """length of the side `p1`-`p2`"""
        return float(np.linalg.norm(self.p2.coord - self.p1.coord))

    @property
    def b(self) -> float:
        """length of the side `p1`-`p4`"""
        return float(np.linalg.norm(self.p4.coord - self.p1.coord))

    @property
    def axis_a(self) -> _types.FloatArray:
        """unit vector from `p1` to `p2`"""
        return (self.p2.coord - self.p1.coord) / self.a

    @property
    def axis_b(self) -> _types.FloatArray:
        """unit vector from `p1` to `p4`"""
        return (self.p4.coord - self.p1.coord) / self.b

    def get_contour(self) -> "Rectangle":
        """Returns the rectangle itself, already a contour."""
        return self

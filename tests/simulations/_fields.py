# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Meshes carrying one or several element groups, the per-group strain/stress fields the simulations return on them, and a homogeneous plane strain state in 2D and 3D."""

from easyfea import ElemType, Mesh
from easyfea.geoms import Domain, Point

L, H = 120.0, 13.0


def bar_mesh(groups: str) -> Mesh:
    """L×H bar: `TRI3` (one group), `QUAD4+TRI3` or `HEXA8+PRISM6` (two)."""
    domain = Domain(Point(), Point(L, H), H / 2)
    if groups == "TRI3":
        return domain.create_mesh_2d([], ElemType.TRI3)
    if groups == "QUAD4+TRI3":
        return domain.create_mesh_2d([], ElemType.QUAD4)
    return domain.create_mesh_extrusion(
        [],
        [0, 0, H],
        [2],
        ElemType.HEXA8,
    )


def unit_square() -> Mesh:
    """4 QUAD4."""
    domain = Domain((0, 0), (1, 1), 0.5)
    return domain.create_mesh_2d([], ElemType.QUAD4, is_organised=True)

# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
mesh4_3d
========

Meshing a 3D bracket.
"""

# sphinx_gallery_thumbnail_number = 2

from easyfea import terminal, viz, ElemType
from easyfea.geoms import Point, Points

if __name__ == "__main__":
    terminal.clear()

    L = 120
    h = L * 0.3

    p1 = Point(is_open=True, r=-10)
    p2 = Point(x=L)
    p3 = Point(x=L, y=h)
    p4 = Point(x=h, y=h, r=10)
    p5 = Point(x=h, y=L)
    p6 = Point(y=L)

    mesh_size = h / 8
    contour = Points([p1, p2, p3, p4, p5, p6], mesh_size).get_contour()
    viz.pyvista.plot_geoms(contour).show()

    # "TETRA4", "TETRA10", "HEXA8", "HEXA20", "HEXA27", "PRISM6", "PRISM15", "PRISM18"
    elem_type = ElemType.PRISM15
    mesh = contour.create_mesh_extrusion([], [0, 0, -h], [h // mesh_size], elem_type)
    viz.pyvista.plot_mesh(mesh).show()

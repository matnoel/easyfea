# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
mesh6_3d
========

Refined 3D mesh in zones.
"""

# sphinx_gallery_thumbnail_number = 2

from easyfea import terminal, viz, ElemType
from easyfea.geoms import Circle, Rectangle

if __name__ == "__main__":
    terminal.clear()

    L = 1
    mesh_size = L / 4

    contour = Rectangle((0, 0), (L, L), mesh_size)
    circle = Circle((L / 2, L / 2), L / 3, mesh_size)
    inclusions = [circle]

    refine1 = Rectangle((0, L), (L, L * 0.8), mesh_size / 10)
    refine2 = Circle(circle.center, L / 2, mesh_size / 15)
    refine3 = Circle((0, 0), L / 2, mesh_size / 20)
    refine_geoms = [refine1, refine2, refine3]

    viz.pyvista.plot_geoms([contour, circle, *refine_geoms]).show()

    mesh = contour.create_mesh_extrusion(
        inclusions,
        [0, 0, -L],
        [L // mesh_size],
        ElemType.PRISM15,
        refine_geoms=refine_geoms,
    )
    viz.pyvista.plot_mesh(mesh).show()

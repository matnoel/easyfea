# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
mesh5_2d
========

Mesh of a 2D cracked part.
"""

# sphinx_gallery_thumbnail_number = 3

from easyfea import terminal, models, simulations, viz, ElemType
from easyfea.geoms import Rectangle, Line, Point, Points

if __name__ == "__main__":
    terminal.clear()

    L = 1
    open_crack = True

    contour = Rectangle((0, 0), (L, L))

    # ----------------------------------------------
    # CRACK
    # ----------------------------------------------

    crack1 = Line((L / 4, L / 2), (3 * L / 4, L / 2), is_open=open_crack)
    crack2 = Line(
        Point(0, L / 3, is_open=open_crack),
        Point(L / 2, L / 3),
        is_open=open_crack,
    )
    crack3 = Line(
        Point(0, 2 * L / 3, is_open=open_crack),
        Point(L / 2, 2 * L / 3),
        is_open=open_crack,
    )
    crack4 = Line((0, 4 * L / 5), (L, 4 * L / 5), is_open=False)
    crack5 = Points(
        [
            Point(L / 2, L / 5),
            Point(2 * L / 3, L / 5),
            Point(L, L / 10, is_open=True),
        ],
        is_open=True,
    )

    cracks = [crack1, crack2, crack3, crack4, crack5]

    viz.pyvista.plot_geoms([contour, *cracks]).show()

    mesh = contour.create_mesh_2d([], ElemType.TRI6, cracks)

    viz.pyvista.plot_tags(mesh).show()

    # ----------------------------------------------
    # SIMU
    # ----------------------------------------------

    material = models.mechanics.elastic.Isotropic(is_plane_strain=False)
    simu = simulations.mechanics.Elastic(mesh, material)

    simu.add_dirichlet(
        mesh.get_nodes_where(lambda x, y, z: y == 0),
        [0] * 2,
        simu.get_field_components(),
    )
    simu.add_dirichlet(mesh.get_nodes_where(lambda x, y, z: y == L), [L * 0.05], ["y"])
    simu.solve()
    viz.pyvista.plot(simu, "uy", 1, plot_mesh=True).show()

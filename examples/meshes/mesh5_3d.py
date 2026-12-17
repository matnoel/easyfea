# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
mesh5_3d
========

Mesh of a 3D cracked part.
"""

# sphinx_gallery_thumbnail_number = 3

from easyfea import terminal, models, simulations, viz, ElemType
from easyfea.geoms import Contour, Rectangle, Line, Point, Points

if __name__ == "__main__":
    terminal.clear()

    L = 1
    open_crack = True

    contour = Rectangle(Point(), Point(L, L))

    # ----------------------------------------------
    # CRACK
    # ----------------------------------------------

    line1 = Line(Point(L / 4, L / 2), Point(3 * L / 4, L / 2), is_open=open_crack)
    line2 = Line(line1.p2, line1.p2 + [0, 0.25, L])
    line3 = Line(line2.p2, line1.p1 + [0, 0.25, L], is_open=open_crack)
    line4 = Line(line3.p2, line1.p1)
    crack1 = Points(
        [
            Point(L / 2, L / 5, L),
            Point(2 * L / 3, L / 5, L),
            Point(L, L / 2, L, is_open=True),
        ],
        is_open=True,
    )

    cracks = [Contour([line1, line2, line3, line4], is_open=open_crack), crack1]

    viz.pyvista.plot_geoms([contour, *cracks]).show()

    # WARNING:
    # only works with TETRA4 and TETRA10
    # only works with nLayers = []
    mesh = contour.create_mesh_extrusion(
        [],
        [0, 0, L],
        [],
        ElemType.TETRA4,
        cracks,
    )

    viz.pyvista.plot_tags(mesh).show()

    # ----------------------------------------------
    # SIMU
    # ----------------------------------------------

    material = models.mechanics.elastic.Isotropic()
    simu = simulations.mechanics.Elastic(mesh, material)

    simu.add_dirichlet(
        mesh.get_nodes_where(lambda x, y, z: y == 0),
        [0] * 3,
        simu.get_field_components(),
    )
    simu.add_dirichlet(mesh.get_nodes_where(lambda x, y, z: y == L), [L * 0.05], ["y"])
    simu.solve()
    viz.pyvista.plot(simu, "uy", 1, plot_mesh=True).show()

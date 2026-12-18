# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
elas7
=====

Control lever for a molding machine used to blow plastic bottles.

References
----------

This example comes from:

* A French research article: `MMC et RDM comparées sur un cas de dimensionnement de levier <https://www.researchgate.net/publication/274440971_MMC_et_RDM_comparees_sur_un_cas_de_dimensionnement_de_levier>`_
* The book: `Mécanique des systèmes et des milieux déformables <https://www.editions-ellipses.fr/accueil/15577-29372-mecanique-des-systemes-et-des-milieux-deformables-cours-exercices-et-problemes-corriges-3e-edition-9782340096851.html>`_ (3rd edition)
"""

import numpy as np

from easyfea import paths, terminal, models, simulations, io, viz, ElemType
from easyfea.geoms import Circle, Point, Points

if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Configuration
    # ----------------------------------------------

    # outputs
    folder = paths.get_results_dir()
    make_movie = False
    make_paraview = True

    # geom
    dim = 3
    thickness = 25

    # sinusoidal load
    F = 13000  # N
    area = np.pi * 25 / 2 * thickness
    coefs = np.linspace(0, 1, 5)
    loads = F * np.sin(np.pi / 2 * coefs)

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------
    mesh_size = 42 / 5

    # get the contour
    p1 = Point(0, 80)
    p2 = Point(-245, 21)
    p3 = Point(-245, -21)
    p4 = Point(0, -80)
    p5 = Point(114, -80)
    p6 = Point(114 + 13, -80 + 13)
    p7 = Point(114 + 13, -67 / 2)
    p8 = Point(114 + 13 + 25, -67 / 2)
    p9 = Point(114 + 13 + 25, -34 / 2)
    p10 = Point(114 + 13, -34 / 2, r=10)
    p11 = p10.mirror(n=(0, 1), copy=True)
    p12 = p9.mirror(n=(0, 1), copy=True)
    p13 = p8.mirror(n=(0, 1), copy=True)
    p14 = p7.mirror(n=(0, 1), copy=True)
    p15 = p6.mirror(n=(0, 1), copy=True)
    p16 = p5.mirror(n=(0, 1), copy=True)

    # fmt: off
    contour = Points([
            p1, p2, p3, p4, p5, p6, p7, p8, p9, p10,
            p11, p12, p13, p14, p15, p16,
        ],
        mesh_size,
    )
    # fmt: on

    # get circles
    circle1 = Circle(Point(-220), 25, mesh_size)
    circle2 = Circle(Point(), 25, mesh_size)
    circle3 = Circle(Point(114 + 13 - 25, 80 - 25), 25, mesh_size)
    circle4 = Circle(Point(114 + 13 - 25, -80 + 25), 25, mesh_size)
    circle5 = Circle(Point(67), 84, mesh_size)

    inclusions = [circle1, circle2, circle3, circle4, circle5]

    # get the mesh
    if dim == 2:
        mesh = contour.create_mesh_2d(inclusions, ElemType.TRI3)
    else:
        mesh = contour.create_mesh_extrusion(
            inclusions,
            [0, 0, thickness],
            [thickness // mesh_size],
            ElemType.PRISM6,
        )

    # get loading nodes
    nodes_load = mesh.get_nodes_cylinder(circle1)
    nodes_load = nodes_load[mesh.coord[nodes_load, 1] <= 0]

    # get fixed nodes
    nodes_circle2 = mesh.get_nodes_cylinder(circle2)
    nodes_circle3 = mesh.get_nodes_cylinder(circle3)
    nodes_circle4 = mesh.get_nodes_cylinder(circle4)
    fixed_nodes = np.concat((nodes_circle2, nodes_circle3, nodes_circle4))

    # viz.pyvista.plot_mesh(mesh).show()

    # ----------------------------------------------
    # Simulation
    # ----------------------------------------------

    material = models.mechanics.elastic.Isotropic(
        E=210000, v=0.25, is_plane_strain=False
    )

    simu = simulations.mechanics.Elastic(mesh, material, thickness=thickness)

    fixed = [0] * dim
    components = simu.get_field_components()

    # loop over the load
    for load in loads:
        # Apply boundary conditions
        simu.reset_bc()
        simu.add_dirichlet(fixed_nodes, fixed, components)
        simu.add_surface_load(nodes_load, [-load / area], ["y"])

        # Solve the simulation
        simu.solve()

        # Save the iteration results
        simu.save_iter()

    # ----------------------------------------------
    # Results
    # ----------------------------------------------

    print(simu)

    viz.pyvista.plot_boundary_conditions(simu).show()

    viz.pyvista.plot(
        simu,
        "Svm",
        deform_factor=200,
        plot_mesh=True,
        at_nodes=False,
    ).show()

    if make_movie:
        viz.pyvista.create_movie_simu(
            simu,
            "Svm",
            folder,
            "Svm.gif",
            deform_factor=200,
            at_nodes=False,
            plot_mesh=True,
        )

    if make_paraview:
        io.paraview.save_simu(
            simu,
            folder,
            element_fields=["Svm", "stress", "strain", "strain_energy_e"],
        )

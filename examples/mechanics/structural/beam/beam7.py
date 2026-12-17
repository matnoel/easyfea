# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
beam7
=====

Frame with two beams, in dynamics.
"""

import matplotlib.pyplot as plt

from easyfea import paths, terminal, simulations, io, viz, ElemType, Mesher
from easyfea.geoms import Circle, Line
from easyfea.models.mechanics import structural

if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Configuration
    # ----------------------------------------------

    # outputs
    folder = paths.get_results_dir()
    make_paraview = False
    make_movie = True
    result = "uy"

    # geom
    L = 120
    h = 13
    b = 13

    # model
    E = 210000
    v = 0.3
    rho = 7850 * 1e-9

    # load
    load = 800

    # time
    tmax = 1 / 4
    N = 50
    dt = tmax / N

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------

    # Create a section object for the beam mesh
    mesher = Mesher()
    section = mesher.create_mesh_2d(Circle((0, 0), h), elem_type=ElemType.TRI6)

    p1 = (0, 0)
    p2 = (0, L)
    p3 = (L / 2, L)
    line1 = Line(p1, p2, L / 9)
    line2 = Line(p2, p3, L / 9)
    beam1 = structural.beam.Isotropic(line1, section, E, v, space_dim=3)
    beam2 = structural.beam.Isotropic(line2, section, E, v, space_dim=3)
    list_beam = [beam1, beam2]

    mesh = mesher.create_mesh_beams(list_beam)

    # ----------------------------------------------
    # Simulation
    # ----------------------------------------------

    simu = simulations.mechanics.structural.Beam(mesh, list_beam)
    components = simu.get_field_components()
    simu.rho = rho
    dof_n = simu.get_num_dofs_per_node()

    # Apply boundary conditions
    simu.add_dirichlet(mesh.get_nodes_point(p1), [0] * dof_n, components)
    simu.add_point_load(mesh.get_nodes_point(p3), [-load, load], ["y", "z"])
    simu.add_connection_fixed(mesh.get_nodes_point(p2))

    # Solve the beam problem and get displacement results
    sol = simu.solve()
    simu.save_iter()

    simu.set_solver_hyperbolic_algorithm(dt)
    simu.reset_bc()
    simu.add_dirichlet(mesh.get_nodes_point(p1), [0] * dof_n, components)
    simu.add_connection_fixed(mesh.get_nodes_point(p2))

    for _ in range(N):
        simu.solve()
        simu.save_iter()

    # ----------------------------------------------
    # Results
    # ----------------------------------------------

    viz.matplotlib.plot_boundary_conditions(simu)

    if make_paraview:
        io.paraview.save_simu(simu, folder)

    deform = 10
    if make_movie:
        viz.pyvista.create_movie_simu(
            simu,
            result,
            folder,
            f"{result}.gif",
            num_samples=20,
            deform_factor=deform,
            plot_mesh=True,
        )

    print(simu)

    viz.matplotlib.plot(simu, result, deform_factor=deform)
    ax = viz.matplotlib.plot_mesh(section)
    ax.set_title("Section")
    viz.matplotlib.plot_mesh(simu, deform_factor=deform)

    plt.show()

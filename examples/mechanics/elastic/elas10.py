# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
elas10
======

Wave propagation.
"""

# TODO: Compare results with analytical values.

import matplotlib.pyplot as plt
import numpy as np

from easyfea import paths, terminal, models, simulations, viz, Tic, ElemType
from easyfea.geoms import Circle, Rectangle, Line

if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Configuration
    # ----------------------------------------------

    # outputs
    folder = paths.get_results_dir()
    plot_tags = False
    plot_iter = False
    make_movie = True
    result = "ux"

    # Define geometric parameters
    a = 1
    mesh_size = a / 50
    diam = a / 10
    r = diam / 2

    # Time parameters
    t_max = 1e-6
    num_times = 10
    dt = t_max / num_times

    # Load parameters
    load = 1e-3
    f0 = 2
    a0 = 1
    t0 = dt * 4

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------

    # Define the domain and create the mesh
    domain = Rectangle((-a / 2, -a / 2), (a / 2, a / 2), mesh_size)
    circle = Circle((0, 0), diam, mesh_size, is_filled=True)
    line = Line((0, 0), (diam / 4, 0))

    mesh = domain.create_mesh_2d([circle], ElemType.TRI6, cracks=[line])

    # Plot the model if specified
    if plot_tags:
        viz.matplotlib.plot_tags(mesh)
        plt.show()

    # Get nodes for boundary conditions and loading
    nodes_borders = mesh.get_nodes_tags(["L0", "L1", "L2", "L3"])
    nodes_load = mesh.get_nodes_point((0, 0))

    # ----------------------------------------------
    # Simulation
    # ----------------------------------------------

    # Define material properties
    material = models.mechanics.elastic.Isotropic(E=210000e6, v=0.3)
    lmbda = material.get_lambda()
    mu = material.get_mu()

    # Create the simulation object
    simu = simulations.mechanics.Elastic(mesh, material)
    simu.set_rayleigh_damping_coefs(1e-10, 1e-10)
    simu.set_solver_hyperbolic_algorithm(beta=1 / 4, gamma=1 / 2, dt=dt)

    # Plot the result at the initial iteration if specified
    if plot_iter:
        ax = viz.matplotlib.plot(simu, result, at_nodes=True, title=result)

    # Create a timer object
    tic = Tic()

    # Time loop
    t = 0
    result_max = 0.0
    while t <= t_max:
        simu.reset_bc()

        # Set displacement boundary conditions
        simu.add_dirichlet(nodes_borders, [0, 0], ["x", "y"], description="[0,0]")

        # Set Neumann boundary conditions (loading) at t = t0
        if t == t0:
            simu.add_point_load(nodes_load, [load], ["x"])

        # Solve the simulation
        simu.solve()

        # Save the iteration results
        simu.save_iter()

        # Print the progress
        print(f"{t / t_max * 100:.3f}  %", end="\r")

        # Update the plot at each iteration if specified
        if plot_iter:
            ax = viz.matplotlib.plot(simu, result, at_nodes=True, ax=ax, title=result)
            plt.pause(1e-12)

        result_max = np.max([result_max, simu.get_result(result).max()])

        t += dt

    # ----------------------------------------------
    # Results
    # ----------------------------------------------

    if make_movie:
        viz.pyvista.create_movie_simu(
            simu,
            f"{result}",
            folder,
            f"{result}.gif",
            clim=(0.0, result_max),
        )

    plt.show()

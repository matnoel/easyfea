# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
heat2
=====

Transient heat simulation.
"""

# sphinx_gallery_thumbnail_number = -1

from easyfea import paths, terminal, models, simulations, viz, ElemType
from easyfea.geoms import Circle, Rectangle

if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Configuration
    # ----------------------------------------------
    dim = 3  # Set the simulation dimension (2D or 3D)

    # outputs
    folder = paths.get_results_dir() + f"_{dim}d"
    make_movie = True
    result = "heat"

    # geom
    a = 1

    # load
    tmax = 0.5
    N = 20
    dt = tmax / N

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------
    mesh_size = a / 4
    domain = Rectangle((0, 0), (a, a), mesh_size)
    circle = Circle((a / 2, a / 2), diam=a / 3, mesh_size=mesh_size)

    if dim == 2:
        mesh = domain.create_mesh_2d([circle], ElemType.TRI6)
    else:
        mesh = domain.create_mesh_extrusion(
            [circle],
            [0, 0, -a],
            [a // mesh_size],
            ElemType.PRISM18,
        )

    nodes_x0 = mesh.get_nodes_where(lambda x, y, z: x == 0)
    nodes_xa = mesh.get_nodes_where(lambda x, y, z: x == a)
    nodes_circle = mesh.get_nodes_cylinder(circle, direction=[0, 0, -1])

    if dim == 3:
        print(f"Volume: {mesh.volume:.3}")

    # ----------------------------------------------
    # Simulation
    # ----------------------------------------------
    model = models.scalar.Heat(k=1, c=1)
    simu = simulations.scalar.Heat(mesh, model)
    simu.rho = 1

    simu.add_dirichlet(nodes_x0, [0], ["t"])
    simu.add_dirichlet(nodes_xa, [40], ["t"])

    # Set the parabolic algorithm for the solver
    simu.set_solver_parabolic_algorithm(alpha=0.5, dt=dt)

    t = -dt  # init time
    while t < tmax:
        t += dt

        simu.solve()
        simu.save_iter()

        print(f"{t:.3f} s", end="\r")

    # ----------------------------------------------
    # Results
    # ----------------------------------------------
    print(simu)

    viz.pyvista.plot(simu, result, plot_mesh=True, at_nodes=True).show()

    if make_movie:
        viz.pyvista.create_movie_simu(
            simu,
            result,
            folder,
            f"{result}.gif",
            plot_mesh=True,
        )

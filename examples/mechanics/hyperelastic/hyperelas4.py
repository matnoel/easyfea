# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
hyperelas4
==========

A cantilever beam undergoing bending deformation in dynamic.
"""

# sphinx_gallery_thumbnail_number = -2

from easyfea import paths, terminal, models, simulations, viz, ElemType
from easyfea.geoms import Rectangle

if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Configuration
    # ----------------------------------------------

    # outputs
    folder = paths.get_results_dir()
    make_movie = True
    result = "uy"

    # geom
    L = 120
    h = 13

    # model
    lmbda = 121153.84615384616  # Mpa
    mu = 80769.23076923077

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------
    mesh_size = h / 3

    contour = Rectangle((0, 0), (L, h), mesh_size)

    mesh = contour.create_mesh_extrusion(
        [],
        [0, 0, h],
        [h // mesh_size],
        ElemType.HEXA8,
        is_organised=True,
    )
    nodes_x0 = mesh.get_nodes_where(lambda x, y, z: x == 0)
    nodes_xl = mesh.get_nodes_where(lambda x, y, z: x == L)

    # ----------------------------------------------
    # Simulation
    # ----------------------------------------------

    mat = models.mechanics.hyperelastic.SaintVenantKirchhoff(lmbda, mu)

    simu = simulations.mechanics.Hyperelastic(mesh, mat)
    components = simu.get_field_components()

    simu.add_dirichlet(nodes_x0, [0, 0, 0], components)
    simu.add_dirichlet(nodes_xl, [-h], ["y"])

    # static
    simu.solve()
    simu.save_iter()

    # dynamic
    T = 7
    dt = T / 7
    simu.reset_bc()
    simu.set_solver_hyperbolic_algorithm(dt)
    simu.add_dirichlet(nodes_x0, [0, 0, 0], components)

    for _ in range(int(T / dt)):
        simu.solve()
        simu.save_iter()

    # ----------------------------------------------
    # Results
    # ----------------------------------------------

    viz.pyvista.plot_boundary_conditions(simu).show()

    if make_movie:
        viz.pyvista.create_movie_simu(
            simu,
            result,
            folder,
            "hyperelas4.gif",
            deform_factor=1,
            plot_mesh=True,
        )

    viz.pyvista.plot(simu, result, 1, plot_mesh=True).show()

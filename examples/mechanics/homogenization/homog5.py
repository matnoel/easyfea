# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
homog5
======

Conduct 3d homogenization on a periodic mesh generated with `microgen <https://microgen.readthedocs.io/en/v1.3.2/examples/mesh.html#periodic-mesh>`_.
"""

# sphinx_gallery_thumbnail_number = -1

import matplotlib.pyplot as plt
import numpy as np

from easyfea import terminal, paths, models, simulations, io, viz

from homog1 import compute_homogenized_elasticity, compute_ukl
from homog4 import (
    get_nodes,
    get_paired_nodes,
    get_strain_tensors,
    get_volume,
)

if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Configuration
    # ----------------------------------------------

    # use Periodic boundary conditions ?
    use_pbc = True
    plot_pbc = False
    plot_surfaces = False

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------

    gmsh_file = paths.join(paths.dirname(), "homog5.msh")
    mesh = io.gmsh.load_mesh(gmsh_file)
    mesh.translate(*-mesh.center)  # center mesh on 0,0,0

    plotter = viz.pyvista.plot_mesh(mesh)
    plotter.show_grid()
    plotter.add_title("RVE")
    plotter.show()

    # ----------------------------------------------
    # Get paired nodes
    # ----------------------------------------------

    tuple_nodes = get_nodes(mesh, plot_surfaces=plot_surfaces)
    if use_pbc:
        nodes_kubc = None
        paired_nodes = get_paired_nodes(mesh, *tuple_nodes, plot_pbc=plot_pbc)
    else:
        nodes_kubc = list(set(np.concatenate(tuple_nodes)))
        paired_nodes = None

    # ----------------------------------------------
    # Material and Simulation
    # ----------------------------------------------
    material = models.mechanics.elastic.Isotropic(E=1, v=0.3)

    simu = simulations.mechanics.Elastic(mesh, material)

    # ----------------------------------------------
    # Homogenization
    # ----------------------------------------------
    E11, E22, E33, E12, E13, E23 = get_strain_tensors()

    u11 = compute_ukl(simu, E11, nodes_kubc, paired_nodes, True)
    u22 = compute_ukl(simu, E22, nodes_kubc, paired_nodes)
    u33 = compute_ukl(simu, E33, nodes_kubc, paired_nodes)
    u12 = compute_ukl(simu, E12, nodes_kubc, paired_nodes, True)
    u13 = compute_ukl(simu, E13, nodes_kubc, paired_nodes)
    u23 = compute_ukl(simu, E23, nodes_kubc, paired_nodes)

    C_hom = compute_homogenized_elasticity(
        mesh,
        material,
        [u11, u22, u33, u23, u13, u12],
        get_volume(mesh),
    )

    print("C_hom =")
    for row in C_hom:
        print(" ".join(f"{value:10.3e}" for value in row))

    plt.show()

# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
modal2
======

Modal analysis of a structure.
"""

# sphinx_gallery_thumbnail_number = -2

import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import linalg

from easyfea import terminal, models, simulations, viz, ElemType, Mesh, Mesher


def construct_struct(L: float, e: float, t: float, mesh_size: float = 0.0) -> Mesh:
    mesher = Mesher()

    h = L - e - t

    factory = mesher._factory

    # create the pillars
    offsets = [(0, 0), (L - e, 0), (L - e, L - e), (0, L - e)]
    pilars = [(3, factory.addBox(x, y, 0, e, e, h)) for x, y in offsets]

    # create the plate
    plate = [(3, factory.addBox(0, 0, h, L, L, t))]

    # create the table (pilars + plate)
    table, _ = factory.fragment(plate, pilars)

    # create the cuve (Empty Box)
    box = [(3, factory.addBox(0, 0, L - e, L, L, L))]
    inc = [(3, factory.addBox(e, e, L, L - 2 * e, L - 2 * e, L - 2 * e))]
    cuve, _ = factory.cut(box, inc)

    # create the structure (table + cuve)
    factory.fragment(table, cuve)

    if mesh_size > 0:
        mesher.set_mesh_size(mesh_size)

    mesher._set_physical_groups()

    mesher._generate_mesh(3, ElemType.TETRA10)

    return mesher._get_mesh()


if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Configuration
    # ----------------------------------------------

    # geom
    L = 21  # m
    e = 1
    t = 0.5

    # outputs
    is_fixed = True
    num_modes = 3

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------

    mesh = construct_struct(L, e, t)

    nodes_pilars = mesh.get_nodes_tags(["V0", "V1", "V2", "V3"])
    elems_pilars = mesh.get_elements_tags(["V0", "V1", "V2", "V3"])

    nodes_plate = mesh.get_nodes_tags(["V4"])
    nodes_cuve = mesh.get_nodes_tags(["V5"])
    nodes_z0 = mesh.get_nodes_where(lambda x, y, z: z == 0)
    nodes_sup_z0 = mesh.get_nodes_where(lambda x, y, z: z > 0)

    plotter = viz.pyvista.plot_elements(
        mesh, nodes_pilars, color="red", alpha=0.5, label="Pilars"
    )
    viz.pyvista.plot_elements(
        mesh, nodes_plate, color="blue", alpha=0.5, plotter=plotter, label="Plate"
    )
    viz.pyvista.plot_elements(
        mesh, nodes_cuve, color="green", alpha=0.5, plotter=plotter, label="Cuve"
    )
    viz.pyvista._set_camera_position(plotter, 3, "yz", roll=-90)
    plotter.zoom_camera(0.8)
    plotter.add_legend()
    plotter.show()

    plotter = viz.pyvista.plot_mesh(mesh, alpha=0.5)
    viz.pyvista._set_camera_position(plotter, 3, "yz", roll=-90)
    plotter.zoom_camera(0.8)
    plotter.show()

    # ----------------------------------------------
    # Material
    # ----------------------------------------------

    E_pilars = 2000 * 1e9  # GPa
    E_cuve = 20 * 1e9

    E = np.ones(mesh.num_elements) * E_cuve
    E[elems_pilars] = E_pilars

    material = models.mechanics.elastic.Isotropic(E, 0.3)

    # ----------------------------------------------
    # Simulation
    # ----------------------------------------------
    simu = simulations.mechanics.Elastic(mesh, material)
    simu.rho = 7860  # kg/m3

    if is_fixed:
        simu.add_dirichlet(nodes_z0, [0] * 3, simu.get_field_components())
        _, unknown = simu.get_known_and_unknown_dofs(simu.problem_type)

    plotter = viz.pyvista.plot_boundary_conditions(simu)
    viz.pyvista._set_camera_position(plotter, 3, "yz", roll=-90)
    plotter.zoom_camera(0.8)
    plotter.show()

    K, _, M, _ = simu.assemble()

    if is_fixed:
        K_t = K[unknown, :].tocsc()[:, unknown].tocsr()
        M_t = M[unknown, :].tocsc()[:, unknown].tocsr()
    else:
        K_t, M_t = K, M

    # shift below the spectrum, so that K - sigma M = K + |sigma| M stays definite
    # even when K is singular
    sigma = -1e-3 * K_t.diagonal().sum() / M_t.diagonal().sum()
    eigen_values, eigen_vectors = linalg.eigsh(
        K_t,
        num_modes,
        M_t,
        sigma=sigma,
        which="LM",
    )

    freq_t = np.sqrt(eigen_values) / (2 * np.pi)

    # ----------------------------------------------
    # Plot modes
    # ----------------------------------------------
    for n in range(eigen_values.size):
        if is_fixed:
            mode = np.zeros((mesh.num_nodes, 3))
            mode[nodes_sup_z0, :] = np.reshape(eigen_vectors[:, n], (-1, 3))
        else:
            mode = np.reshape(eigen_vectors[:, n], (-1, 3))

        simu._set_dofs_values(simu.problem_type, mode.ravel())
        simu.save_iter()

        sol = np.linalg.norm(mode, axis=1)
        deform_factor = L / 5 / np.abs(sol).max()

        plotter = viz.pyvista.plot(simu, alpha=0.5)
        viz.pyvista.plot(
            simu, None, deform_factor, alpha=0.8, color="r", plotter=plotter
        )
        plotter.add_title(f"mode {n + 1}")
        viz.pyvista._set_camera_position(plotter, 3, "yz", roll=-90)
        plotter.zoom_camera(0.8)
        plotter.show()

    ax_modes = viz.matplotlib.init_axes()
    ax_modes.plot(np.arange(eigen_values.size), freq_t, ls="", marker=".")
    ax_modes.set_xticks(np.arange(eigen_values.size))
    ax_modes.set_xlabel("modes")
    ax_modes.set_ylabel("freq [Hz]")
    ax_modes.grid()

    plt.show()

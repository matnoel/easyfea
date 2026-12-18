# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
modal1
======

Modal analysis of a wall structure.
"""

# sphinx_gallery_thumbnail_number = -3

import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import linalg

from easyfea import terminal, models, simulations, viz, ElemType
from easyfea.geoms import Rectangle

if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Configuration
    # ----------------------------------------------

    dim = 3

    # outputs
    is_fixed = True
    num_modes = 3

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------
    mesh_size = 1 / 10
    thickness = 1 / 10
    contour = Rectangle((0, 0), (1, 1), mesh_size)

    if dim == 2:
        mesh = contour.create_mesh_2d(elem_type=ElemType.QUAD9, is_organised=True)
    else:
        mesh = contour.create_mesh_extrusion(
            extrude=[0, 0, -thickness],
            layers=[thickness // mesh_size],
            elem_type=ElemType.HEXA27,
            is_organised=True,
        )
    nodes_y0 = mesh.get_nodes_where(lambda x, y, z: y == 0)
    nodes_sup_y0 = mesh.get_nodes_where(lambda x, y, z: y > 0)

    viz.pyvista.plot_mesh(mesh).show()

    # ----------------------------------------------
    # Simulation
    # ----------------------------------------------
    material = models.mechanics.elastic.Isotropic(is_plane_strain=False)

    simu = simulations.mechanics.Elastic(mesh, material, thickness=thickness)

    K, _, M, _ = simu.assemble()

    if is_fixed:
        simu.add_dirichlet(nodes_y0, [0] * dim, simu.get_field_components())
        _, unknown = simu.get_known_and_unknown_dofs(simu.field)
        K_t = K[unknown, :].tocsc()[:, unknown].tocsr()
        M_t = M[unknown, :].tocsc()[:, unknown].tocsr()
        num_rigid = 0
    else:
        K_t, M_t = K, M
        # free-free: 2 translations + 1 rotation in 2D, 3 + 3 in 3D
        num_rigid = 3 if dim == 2 else 6

    # shift below the spectrum, so that K - sigma M = K + |sigma| M stays definite
    # even when K is singular
    sigma = -1e-3 * K_t.diagonal().sum() / M_t.diagonal().sum()
    eigen_values, eigen_vectors = linalg.eigsh(
        K_t,
        num_rigid + num_modes,
        M_t,
        sigma=sigma,
        which="LM",
    )

    # sort and drop the rigid-body modes
    order = np.argsort(eigen_values)[num_rigid:]
    eigen_values = eigen_values[order]
    eigen_vectors = eigen_vectors[:, order]
    freq_t = np.sqrt(eigen_values) / (2 * np.pi)

    # ----------------------------------------------
    # Plot modes
    # ----------------------------------------------
    for n in range(eigen_values.size):
        if is_fixed:
            mode = np.zeros((mesh.num_nodes, dim))
            mode[nodes_sup_y0, :] = np.reshape(eigen_vectors[:, n], (-1, dim))
        else:
            mode = np.reshape(eigen_vectors[:, n], (-1, dim))

        simu._set_dofs_values(simu.field, mode.ravel())
        simu.save_iter()

        sol = np.linalg.norm(mode, axis=1)
        deform_factor = 1 / 5 / np.abs(sol).max()

        plotter = viz.pyvista.plot(simu, alpha=0.5)
        viz.pyvista.plot(
            simu, None, deform_factor, alpha=0.8, color="r", plotter=plotter
        )
        plotter.add_title(f"mode {n + 1}")
        plotter.show()

    ax_modes = viz.matplotlib.init_axes()
    ax_modes.plot(np.arange(eigen_values.size), freq_t, ls="", marker=".")
    ax_modes.set_xlabel("modes")
    ax_modes.set_xticks(np.arange(eigen_values.size))
    ax_modes.set_ylabel("freq [Hz]")
    ax_modes.grid()

    plt.show()

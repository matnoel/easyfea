# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
hyperelas2
==========

A hyper elastic cube in compression.
"""

# sphinx_gallery_thumbnail_number = -1

import numpy as np

from easyfea import terminal, models, simulations, viz, ElemType
from easyfea.geoms import Rectangle

if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Configuration
    # ----------------------------------------------
    dim = 3

    # geom
    L = 1
    h = 1

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------
    mesh_size = h / 3

    contour = Rectangle((0, 0), (L, h), mesh_size)

    if dim == 2:
        mesh = contour.create_mesh_2d([], ElemType.QUAD8, is_organised=True)
    else:
        mesh = contour.create_mesh_extrusion(
            [],
            [0, 0, h],
            [h // mesh_size],
            ElemType.HEXA27,
            is_organised=True,
        )

    nodes_x0 = mesh.get_nodes_where(lambda x, y, z: x == 0)
    nodes_xl = mesh.get_nodes_where(lambda x, y, z: x == L)

    # ----------------------------------------------
    # Simulation
    # ----------------------------------------------

    isot = models.mechanics.elastic.Isotropic(E=1, v=0.3, is_plane_strain=False)
    lmbda = isot.get_stiffness(dim)[0, 1]  # λ*, in plane stress
    mu = isot.get_mu()
    mat = models.mechanics.hyperelastic.SaintVenantKirchhoff(
        lmbda, mu, is_plane_strain=True
    )

    simu = simulations.mechanics.Hyperelastic(mesh, mat, thickness=h)
    components = simu.get_field_components()

    uc = -0.3
    simu.add_dirichlet(nodes_x0, [0] * dim, components)
    values = np.zeros_like(components, dtype=float)
    values[0] = uc
    simu.add_dirichlet(nodes_xl, values, components)

    simu.solve()

    # ----------------------------------------------
    # Results
    # ----------------------------------------------

    viz.pyvista.plot_boundary_conditions(simu).show()
    viz.pyvista.plot(simu, "ux", 1, plot_mesh=True).show()

# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
linear_elasticity1
==================

A cantilever beam undergoing bending deformation.

Note that this simulation is also performed in `examples/mechanics/elastic/elas1.py`.
"""

# sphinx_gallery_thumbnail_number = -1

import matplotlib.pyplot as plt
import numpy as np

from easyfea import terminal, models, simulations, viz, ElemType
from easyfea.geoms import Rectangle
from easyfea.fem import FeArray, Field, operators, sym_grad, trace
from easyfea.simulations import ProblemType, Term

if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Configuration
    # ----------------------------------------------

    dim = 2

    # geom
    L = 120  # mm
    h = 13

    # load
    F = -800  # N

    # model
    E = 210000  # MPa
    v = 0.3

    elastic = models.mechanics.elastic.Isotropic(
        E,
        v,
        is_plane_strain=False,
    )
    lmbda = elastic.get_stiffness(dim)[0, 1]  # λ*, in plane stress
    mu = elastic.get_mu()

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------

    contour = Rectangle((0, 0), (L, h), h / 3)

    if dim == 2:
        mesh = contour.create_mesh_2d(
            [],
            ElemType.QUAD9,
            is_organised=True,
        )
    else:
        mesh = contour.create_mesh_extrusion(
            [],
            [0, 0, h],
            [3],
            ElemType.HEXA27,
            is_organised=True,
        )

    nodes_x0 = mesh.get_nodes_where(lambda x, y, z: x == 0)
    nodes_xl = mesh.get_nodes_where(lambda x, y, z: x == L)

    # ----------------------------------------------
    # Formulations
    # ----------------------------------------------

    U = ProblemType("u")
    u = Field(U, dim)

    def sig(u, mu, lmbda) -> FeArray:
        eps = sym_grad(u)
        return 2 * mu * eps + lmbda * trace(eps) * np.eye(dim)

    @operators.bilinear.form
    def compute_k(u: Field, v: Field, *, mu, lmbda):
        return sig(u, mu, lmbda).ddot(sym_grad(v))

    # ----------------------------------------------
    # Simulations
    # ----------------------------------------------

    simu = simulations.Custom(
        mesh,
        [u],
        [Term("K", compute_k, mu=mu, lmbda=lmbda)],
    )

    simu.add_dirichlet(nodes_x0, [0] * dim, simu.get_field_components())
    simu.add_surface_load(nodes_xl, [F / h**2], ["y"])

    simu.solve()

    # ----------------------------------------------
    # Results
    # ----------------------------------------------

    viz.matplotlib.plot(simu, "uy", 10, plot_mesh=True)

    def von_mises_stress(u: Field):
        stress = sig(u, mu, lmbda)
        if dim == 2:
            xx = stress[..., 0, 0]
            yy = stress[..., 1, 1]
            xy = stress[..., 0, 1]
            return np.sqrt(xx**2 + yy**2 - xx * yy + 3 * xy**2)
        else:
            stress_d = stress - 1 / 3 * trace(stress) * np.eye(3)
            return np.sqrt(3 / 2 * stress_d.ddot(stress_d))

    svm_e = simu._evaluate(von_mises_stress)

    viz.matplotlib.plot(simu, svm_e, plot_mesh=True, num_colors=11)

    plt.show()

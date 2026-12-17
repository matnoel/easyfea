# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
linear_elasticity2
==================

A cantilever beam undergoing dynamic bending deformation.

Note that this simulation is also performed in `examples/mechanics/elastic/elas9.py`.
"""

import matplotlib.pyplot as plt
import numpy as np

from easyfea import paths, terminal, models, simulations, viz, ElemType
from easyfea.geoms import Rectangle
from easyfea.fem import FeArray, Field, operators, sym_grad, trace
from easyfea.simulations import ProblemType, Term

if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Configuration
    # ----------------------------------------------

    dim = 3

    # outputs
    make_movie = True
    folder = paths.get_results_dir()

    # geom
    L = 120  # mm
    h = 13

    # model
    elastic = models.mechanics.elastic.Isotropic(
        210000,
        0.3,
        is_plane_strain=False,
    )
    lmbda = elastic.get_stiffness(dim)[0, 1]  # λ*, in plane stress
    mu = elastic.get_mu()
    rho = 8100 * 1e-9

    # load
    tmax = 0.5
    N = 50
    dt = tmax / N
    time = -dt

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------

    contour = Rectangle((0, 0), (L, h), h / 3)

    if dim == 2:
        mesh = contour.create_mesh_2d(
            [],
            ElemType.QUAD4,
            is_organised=True,
        )
    else:
        mesh = contour.create_mesh_extrusion(
            [],
            [0, 0, h],
            [3],
            ElemType.HEXA8,
            is_organised=True,
        )

    nodes_x0 = mesh.get_nodes_where(lambda x, y, z: x == 0)
    nodes_xl = mesh.get_nodes_where(lambda x, y, z: x == L)

    # ----------------------------------------------
    # Formulations
    # ----------------------------------------------

    U = ProblemType("u")
    u = Field(U, dim)

    def s(u: Field, mu, lmbda) -> FeArray:
        eps = sym_grad(u)
        return 2 * mu * eps + lmbda * trace(eps) * np.eye(dim)

    @operators.bilinear.form
    def compute_k(u: Field, v: Field, *, mu, lmbda):
        return s(u, mu, lmbda).ddot(sym_grad(v))

    @operators.bilinear.form
    def compute_m(u: Field, v: Field, *, rho):
        return rho * u.dot(v)

    @operators.bilinear.form
    def compute_c(u: Field, v: Field, *, mu, lmbda, rho):
        K = compute_k(u, v, mu=mu, lmbda=lmbda)
        M = compute_m(u, v, rho=rho)
        return K * 1e-3 + M * 1e-3

    # ----------------------------------------------
    # Simulations
    # ----------------------------------------------

    simu = simulations.Custom(
        mesh,
        [u],
        [
            Term("K", compute_k, mu=mu, lmbda=lmbda),
            Term("M", compute_m, rho=rho),
            Term("C", compute_c, mu=mu, lmbda=lmbda, rho=rho),
        ],
    )
    components = simu.get_field_components()

    # static simulation
    simu.add_dirichlet(nodes_x0, [0] * dim, components)
    simu.add_dirichlet(nodes_xl, [-10], ["y"])

    simu.solve()

    # dynamic simulation
    simu.set_solver_hyperbolic_algorithm(dt)
    simu.save_iter()

    simu.reset_bc()
    simu.add_dirichlet(nodes_x0, [0] * dim, components)

    while time <= tmax:
        time += dt

        simu.solve()
        simu.save_iter()

        print(f"{time:.3f} s", end="\r")

    # ----------------------------------------------
    # Results
    # ----------------------------------------------

    if make_movie:
        viz.pyvista.create_movie_simu(
            simu,
            "uy",
            folder,
            "uy.gif",
            deform_factor=1,
            plot_mesh=True,
            num_samples=400,
            at_nodes=True,
        )

    simu.set_iter(0)
    viz.pyvista.plot(simu, "uy", 1, plot_mesh=True).show()

    plt.show()

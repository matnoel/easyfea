# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
poisson2
========

Poisson equation with a sine load.

Reference: https://scikit-fem.readthedocs.io/en/latest/gettingstarted.html
"""

import matplotlib.pyplot as plt
import numpy as np

from easyfea import terminal, simulations, viz, ElemType
from easyfea.geoms import Rectangle
from easyfea.fem import Field, operators
from easyfea.simulations import ProblemType, Term

if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------

    contour = Rectangle((0, 0), (1, 1), 1 / 8)

    mesh = contour.create_mesh_2d(
        [],
        ElemType.TRI15,
        is_organised=True,
    )

    nodes = mesh.get_nodes_tags(["L0", "L1", "L2", "L3"])

    # ----------------------------------------------
    # Formulations
    # ----------------------------------------------

    U = ProblemType("u")
    u = Field(U, 1)

    @operators.bilinear.form
    def bilinear_form(u: Field, v: Field):
        return u.grad.dot(v.grad)

    @operators.linear.form
    def linear_form(v: Field):
        x, y, _ = v.get_coords()
        f = np.sin(np.pi * x) * np.sin(np.pi * y)
        return f * v

    # ----------------------------------------------
    # Simulation
    # ----------------------------------------------

    simu = simulations.Custom(
        mesh,
        [u],
        [
            Term("K", bilinear_form),
            Term("F", linear_form),
        ],
    )

    simu.add_dirichlet(nodes, [0], ["u"])

    simu.solve()

    # ----------------------------------------------
    # Results
    # ----------------------------------------------

    viz.matplotlib.plot(simu, "u", plot_mesh=True)

    # compute error
    x, y, z = mesh.coord.T
    u_an = 1 / 2 / np.pi**2 * np.sin(np.pi * x) * np.sin(np.pi * y)
    error = np.linalg.norm(u_an - simu.get_result("u")) / np.linalg.norm(u_an)
    print(f"Relative error: {error:.3e}")

    plt.show()

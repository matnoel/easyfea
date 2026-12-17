# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
poisson1
========

Poisson equation with unit load.

Reference: https://scikit-fem.readthedocs.io/en/latest/listofexamples.html#example-1-poisson-equation-with-unit-load
"""

import matplotlib.pyplot as plt

from easyfea import terminal, simulations, viz, ElemType
from easyfea.geoms import Rectangle
from easyfea.fem import Field, operators
from easyfea.simulations import ProblemType, Term

if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------

    contour = Rectangle((0, 0), (1, 1), 1 / 2**6)

    mesh = contour.create_mesh_2d(
        [],
        ElemType.TRI3,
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
        return 1.0 * v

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

    viz.matplotlib.plot(simu, "u")

    plt.show()

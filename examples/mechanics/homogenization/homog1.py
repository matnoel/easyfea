# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
homog1
======

Conduct homogenization using an example outlined in `Computational Homogenization of Heterogeneous Materials with Finite Elements <https://doi.org/10.1007/978-3-030-18383-7>`_.

Section 4.7 with corrected values on page 89 (Erratum).
"""

# sphinx_gallery_thumbnail_number = -1

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np

from easyfea import terminal, models, simulations, viz, ElemType
from easyfea.geoms import Circle, Points
from easyfea.fem import FeArray, LagrangeCondition, MatrixType


def compute_ukl(
    simu: simulations.mechanics.Elastic,
    e_kl: np.ndarray,
    nodes_kubc: np.ndarray | None = None,
    paired_nodes: np.ndarray | None = None,
    plt_sol=False,
):
    """Solves the fluctuation problem for the macroscopic strain e_kl.

    The rigid body motion is removed when the periodic pairs are the only
    constraints.
    """
    simu.reset_bc()
    mesh = simu.mesh
    coord = mesh.coord

    directions = simu.get_field_components()
    dim = len(directions)

    if nodes_kubc is not None:
        # imposed displacement e_kl · [x, y, z] along each direction
        funcs = [lambda x, y, z, d=d: e_kl.dot([x, y, z][:dim])[d] for d in range(dim)]
        simu.add_dirichlet(nodes_kubc, funcs, directions)

    if paired_nodes is not None:
        for n0, n1 in paired_nodes:
            nodes = np.array([n0, n1])

            delta = (coord[n0] - coord[n1])[:dim]
            values = e_kl @ delta

            for d, direction in enumerate(directions):
                dofs = simu.get_nodes_dofs(nodes, [direction])

                condition = LagrangeCondition(
                    simu.U,
                    nodes,
                    dofs,
                    [direction],
                    [values[d]],
                    [1, -1],
                )
                simu._add_bc_lagrange(condition)

    if paired_nodes is not None and nodes_kubc is None:
        # remove rigid body motion
        nodes = mesh.nodes
        vect = np.full(mesh.num_nodes, 1 / mesh.num_nodes)
        for direction in directions:
            # sum d_i / nn = 0
            dofs = simu.get_nodes_dofs(nodes, [direction])
            condition = LagrangeCondition(
                simu.U,
                nodes,
                dofs,
                [direction],
                [0],
                [vect],
            )
            simu._add_bc_lagrange(condition)

    ukl = simu.solve()

    simu.save_iter()

    if plt_sol:
        for result in ["ux", "uy", "Sxx", "Syy", "Sxy"]:
            if dim == 2:
                viz.matplotlib.plot(simu, result, deform_factor=0.3)
            else:
                viz.pyvista.plot(simu, result, deform_factor=0.3).show()

    return ukl


def plot_paired_nodes(mesh, corners: np.ndarray) -> np.ndarray:
    """Draws the periodic node pairs, one colour per edge, and returns them."""

    paired_nodes = mesh.get_paired_nodes(corners)

    corners = np.asarray(corners)
    if corners.ndim == 1:
        corners = mesh.coord[corners]

    ax = viz.matplotlib.plot_mesh(mesh, alpha=0, title="Periodic boundary conditions")

    for edge in range(len(corners) // 2):
        # the pairs whose first node lies on this edge
        line = corners[edge + 1] - corners[edge]
        vect = mesh.coord[paired_nodes[:, 0]] - corners[edge]
        distance = np.linalg.norm(np.cross(vect, line / np.linalg.norm(line)), axis=1)
        lines = mesh.coord[paired_nodes[distance < 1e-12], :2]
        if lines.size == 0:
            continue

        pc = ax.scatter(lines[:, :, 0], lines[:, :, 1], label=f"edges{edge}")
        ax.add_collection(LineCollection(lines, edgecolor=pc.get_edgecolor()))

    ax.legend()

    return paired_nodes


def compute_homogenized_elasticity(
    mesh, material, list_u: list[np.ndarray], volume: float
) -> np.ndarray:
    """Effective elasticity tensor from the fluctuation fields u_kl."""
    matrix_type = MatrixType.MASS
    u_e = np.stack([mesh.locate_sol(u) for u in list_u], axis=-1)  # (ne, npe·dim, n)

    wj_e_q = mesh.group_elem.get_weighted_jacobian(matrix_type)
    B_e_q = mesh.group_elem.get_strain_matrix(matrix_type)

    ne, nq, num_strains, _ = B_e_q.shape
    u_e_q = FeArray.from_element_values(u_e, nq)
    C_Mat = FeArray.broadcast(
        material.get_stiffness(mesh.dim),
        ne,
        nq,
        tensor_shape=(num_strains, num_strains),
    )

    return (wj_e_q * C_Mat @ B_e_q @ u_e_q).sum((0, 1)) / volume


if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Configuration
    # ----------------------------------------------

    # use Periodic boundary conditions ?
    use_pbc = True

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------
    mesh_size = 1 / 15

    p0 = (-1 / 2, -1 / 2)
    p1 = (1 / 2, -1 / 2)
    p2 = (1 / 2, 1 / 2)
    p3 = (-1 / 2, 1 / 2)
    contour = Points([p0, p1, p2, p3], mesh_size)

    # inclusion
    f = 0.4
    r = np.sqrt(f / np.pi)
    inclusion = Circle((0, 0), 2 * r, mesh_size, is_filled=True)

    mesh = contour.create_mesh_2d([inclusion], elem_type=ElemType.TRI6)

    viz.matplotlib.plot_mesh(mesh, title="RVE")

    if use_pbc:
        nodes_kubc = mesh.get_nodes_tags(["P0", "P1", "P2", "P3"])
        paired_nodes = plot_paired_nodes(mesh, nodes_kubc)
    else:
        nodes_kubc = mesh.get_nodes_tags(["L0", "L1", "L2", "L3"])
        paired_nodes = None

    # ----------------------------------------------
    # Material and Simulation
    # ----------------------------------------------
    elements_inclusion = mesh.get_elements_tags(["S1"])
    elements_matrix = mesh.get_elements_tags(["S0"])

    E = np.zeros(mesh.num_elements)
    v = np.zeros(mesh.num_elements)

    E[elements_matrix] = 1  # MPa
    v[elements_matrix] = 0.45

    if elements_inclusion.size > 0:
        E[elements_inclusion] = 50
        v[elements_inclusion] = 0.3

    material = models.mechanics.elastic.Isotropic(E, v)

    simu = simulations.mechanics.Elastic(mesh, material)

    viz.matplotlib.plot(simu, E, at_nodes=False, title="E [MPa]")
    viz.matplotlib.plot(simu, v, at_nodes=False, title="v")

    # ----------------------------------------------
    # Homogenization
    # ----------------------------------------------
    r2 = np.sqrt(2)
    E11 = np.array([[1, 0], [0, 0]])
    E22 = np.array([[0, 0], [0, 1]])
    E12 = np.array([[0, 1 / r2], [1 / r2, 0]])

    u11 = compute_ukl(simu, E11, nodes_kubc, paired_nodes)
    u22 = compute_ukl(simu, E22, nodes_kubc, paired_nodes)
    u12 = compute_ukl(simu, E12, nodes_kubc, paired_nodes, True)

    C_hom = compute_homogenized_elasticity(
        mesh,
        material,
        [u11, u22, u12],
        mesh.area,
    )

    print(f"f = {f}")
    print(f"c1111 = {C_hom[0, 0]}")
    print(f"c1122 = {C_hom[0, 1]}")
    print(f"c1212 = {C_hom[2, 2] / 2}")

    plt.show()

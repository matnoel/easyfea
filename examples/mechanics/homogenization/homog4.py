# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
homog4
======

Conduct 3d homogenization on a simple RVE.
"""

# sphinx_gallery_thumbnail_number = -1

import matplotlib.pyplot as plt
import numpy as np

from easyfea import terminal, models, simulations, viz, ElemType, Mesh
from easyfea.geoms import Circle, Points

from homog1 import compute_homogenized_elasticity, compute_ukl


def get_nodes(mesh: Mesh, tol=1e-6, plot_surfaces=False):
    """Returns nodes_xm, nodes_xp, nodes_ym, nodes_yp, nodes_zm, nodes_zp"""

    coord = mesh.coord
    nodes_xm = mesh.get_nodes_where(lambda x, y, z: x <= coord[:, 0].min() + tol)
    nodes_xp = mesh.get_nodes_where(lambda x, y, z: x >= coord[:, 0].max() - tol)
    nodes_ym = mesh.get_nodes_where(lambda x, y, z: y <= coord[:, 1].min() + tol)
    nodes_yp = mesh.get_nodes_where(lambda x, y, z: y >= coord[:, 1].max() - tol)
    nodes_zm = mesh.get_nodes_where(lambda x, y, z: z <= coord[:, 2].min() + tol)
    nodes_zp = mesh.get_nodes_where(lambda x, y, z: z >= coord[:, 2].max() - tol)

    if plot_surfaces:
        plotter = viz.pyvista.plot(mesh, alpha=0.1)
        colors = plt.get_cmap("tab10").colors

        dict_nodes = {
            "nodes_xm": nodes_xm,
            "nodes_xp": nodes_xp,
            "nodes_ym": nodes_ym,
            "nodes_yp": nodes_yp,
            "nodes_zm": nodes_zm,
            "nodes_zp": nodes_zp,
        }

        for i, (name, nodes) in enumerate(dict_nodes.items()):
            viz.pyvista.plot_elements(
                mesh,
                nodes,
                2,
                color=colors[i],
                label=name,
                plotter=plotter,
            )
        plotter.add_legend()
        plotter.show()

    return nodes_xm, nodes_xp, nodes_ym, nodes_yp, nodes_zm, nodes_zp


def get_paired_nodes(
    mesh: Mesh,
    nodes_xm: np.ndarray,
    nodes_xp: np.ndarray,
    nodes_ym: np.ndarray,
    nodes_yp: np.ndarray,
    nodes_zm: np.ndarray,
    nodes_zp: np.ndarray,
    plot_pbc=False,
) -> np.ndarray:
    coord = mesh.coord

    # remove Xp nodes on Y nodes
    nodes_yp = np.setdiff1d(nodes_yp, nodes_xp)
    nodes_ym = np.setdiff1d(nodes_ym, nodes_xp)

    # remove Xp and Yp nodes on Z nodes
    nodes_zp = np.setdiff1d(nodes_zp, np.union1d(nodes_xp, nodes_yp))
    nodes_zm = np.setdiff1d(nodes_zm, np.union1d(nodes_xp, nodes_yp))

    list_tuple_nodes = [
        (nodes_xm, nodes_xp),
        (nodes_ym, nodes_yp),
        (nodes_zm, nodes_zp),
    ]

    list_paired_nodes = []
    for i, (nodes1, nodes2) in enumerate(list_tuple_nodes):
        # pair each node with the closest node on the opposite face
        sorted_nodes2 = np.zeros_like(nodes1)
        for n, node in enumerate(nodes1):
            dist = np.linalg.norm(coord[nodes2] - coord[node], axis=1)
            sorted_nodes2[n] = nodes2[dist.argmin()]

        if plot_pbc:
            plotter = viz.pyvista.plot_mesh(mesh, alpha=0.1)
            viz.pyvista.plot_nodes(mesh, nodes1, plotter=plotter)
            viz.pyvista.plot_nodes(mesh, sorted_nodes2, plotter=plotter)
            plotter.add_lines(
                np.concatenate((coord[nodes1], coord[sorted_nodes2]), axis=1).reshape(
                    -1, 3
                ),
                color="k",
            )
            plotter.add_title(f"paired nodes along {['x', 'y', 'z'][i]} axis.")
            plotter.show()

        list_paired_nodes.append(np.array([nodes1, sorted_nodes2], dtype=int).T)

    return np.concatenate(list_paired_nodes)


def get_strain_tensors() -> list[np.ndarray]:
    """The six symmetric strain tensors E11, E22, E33, E12, E13, E23."""
    r2 = np.sqrt(2)
    strains = [np.diag([1, 0, 0]), np.diag([0, 1, 0]), np.diag([0, 0, 1])]
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        E = np.zeros((3, 3))
        E[i, j] = E[j, i] = 1 / r2
        strains.append(E)
    return strains


def get_volume(mesh: Mesh) -> float:
    """Volume of the RVE bounding box."""
    x_min, y_min, z_min = mesh.coord.min(axis=0)
    x_max, y_max, z_max = mesh.coord.max(axis=0)
    return (x_max - x_min) * (y_max - y_min) * (z_max - z_min)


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
    mesh_size = 1 / 3

    p0 = (-1 / 2, -1 / 2)
    p1 = (1 / 2, -1 / 2)
    p2 = (1 / 2, 1 / 2)
    p3 = (-1 / 2, 1 / 2)
    contour = Points([p0, p1, p2, p3], mesh_size)

    # inclusion
    f = 0.4
    r = np.sqrt(f / np.pi)
    inclusion = Circle((0, 0), 2 * r, mesh_size, is_filled=True)

    elem_type = ElemType.PRISM18
    mesh = contour.create_mesh_extrusion(
        [inclusion], extrude=[0, 0, 1], layers=[1 / mesh_size], elem_type=elem_type
    )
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
    elements_inclusion = mesh.get_elements_tags(["V1"])
    elements_matrix = mesh.get_elements_tags(["V0"])

    E = np.zeros(mesh.num_elements)
    v = np.zeros(mesh.num_elements)

    E[elements_matrix] = 1  # MPa
    v[elements_matrix] = 0.45

    if elements_inclusion.size > 0:
        E[elements_inclusion] = 50
        v[elements_inclusion] = 0.3

    material = models.mechanics.elastic.Isotropic(E, v)

    simu = simulations.mechanics.Elastic(mesh, material)

    viz.pyvista.plot(simu, E, at_nodes=False, colorbar_title="E [MPa]").show()
    viz.pyvista.plot(simu, v, at_nodes=False, colorbar_title="v").show()

    # ----------------------------------------------
    # Homogenization
    # ----------------------------------------------
    E1, E2, E3, E12, E13, E23 = get_strain_tensors()

    u11 = compute_ukl(simu, E1, nodes_kubc, paired_nodes, True)
    u22 = compute_ukl(simu, E2, nodes_kubc, paired_nodes)
    u33 = compute_ukl(simu, E3, nodes_kubc, paired_nodes)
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

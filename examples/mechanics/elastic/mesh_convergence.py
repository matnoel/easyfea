# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
mesh_convergence
================

Verification of energy convergence for a bending beam for all available elements.
"""

import matplotlib.pyplot as plt
import numpy as np

from easyfea import paths, terminal, models, simulations, io, viz, Tic, ElemType
from easyfea.geoms import Domain, Point
from easyfea.fem import Kinematics, MatrixType


def zz1_error(simu: simulations.mechanics.Elastic) -> float:
    """ZZ1 error: strain energy of the raw stress against the node-smoothed one [F. Pled, Vers une stratégie robuste ... ingénierie mécanique, p. 20-21]."""
    mesh = simu.mesh
    list_kinematics = [
        Kinematics(group_elem, simu.displacement, MatrixType.RIGI)
        for group_elem in mesh.get_list_group_elem(mesh.dim)
    ]
    list_sigma = [simu.material.compute_sigma(k) for k in list_kinematics]
    # element stresses averaged at the nodes
    sigma_n = mesh.get_node_values(
        np.concatenate([np.mean(sigma, 1) for sigma in list_sigma])
    )
    W_e, Ws_e = [], []
    for kinematics, sigma in zip(list_kinematics, list_sigma):
        group_elem = kinematics.group_elem
        wJ = simu.thickness * group_elem.get_weighted_jacobian(MatrixType.RIGI)
        epsilon = kinematics.compute_epsilon()
        sigma_s = group_elem.interpolate_at_quadrature_points(sigma_n)
        W_e.append((wJ * (0.5 * sigma @ epsilon)).integrate())
        Ws_e.append((wJ * (0.5 * sigma_s @ epsilon)).integrate())
    W_e, Ws_e = np.concatenate(W_e), np.concatenate(Ws_e)
    W = W_e.sum()
    return float(abs(W - Ws_e.sum()) / W)


if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Configuration
    # ----------------------------------------------
    dim = 2  # dimension of the problem (2D or 3D)

    # outputs
    folder = paths.get_results_dir() + f"{dim}D"
    make_paraview = False

    # geom
    L = 120  # mm
    h = 13  # Height
    b = 13  # Width

    # model
    E = 210000  # MPa (Young's modulus)
    v = 0.25  # Poisson's ratio
    material = models.mechanics.elastic.Isotropic(E=E, v=v, is_plane_strain=False)

    # load
    P = 800  # N

    # expected energy
    wdef_ref = 2 * P**2 * L / E / h / b * (L**2 / h / b + (1 + v) * 3 / 5)

    # ----------------------------------------------
    # Simulations
    # ----------------------------------------------
    elem_types = ElemType.get_list_elem_type(dim)

    # number of elements along the height
    list_divisions = np.arange(1, 10) if dim == 2 else np.arange(1, 8, 2)

    # elem_type -> {"dofs": [...], "wdef": [...], "times": [...], "zz1": [...]}
    results = {}

    for elem_type in elem_types:
        dict_results = {"dofs": [], "wdef": [], "times": [], "zz1": []}

        for N in list_divisions:
            domain = Domain(Point(), Point(x=L, y=h), b / N)

            # mesh
            if dim == 2:
                mesh = domain.create_mesh_2d([], elem_type, is_organised=True)
                volume = mesh.area * b
            else:
                mesh = domain.create_mesh_extrusion(
                    [],
                    elem_type=elem_type,
                    extrude=[0, 0, b],
                    layers=[4],
                    is_organised=True,
                )
                volume = mesh.volume
            assert mesh.elem_type == elem_type
            assert np.abs(volume - L * h * b) / volume <= 1e-10

            # left boundary (x=0) and right boundary (x=L)
            nodes_x0 = mesh.get_nodes_where(lambda x, y, z: x == 0)
            nodes_x_l = mesh.get_nodes_where(lambda x, y, z: x == L)

            simu = simulations.mechanics.Elastic(mesh, material, thickness=b)
            simu.add_dirichlet(nodes_x0, [0] * dim, simu.get_unknowns())
            simu.add_surface_load(nodes_x_l, [-P / h / b], ["y"])

            tic = Tic()
            simu.solve()
            simu.save_iter()
            time = tic.tac("Resolutions", "Total time", False)

            wdef = simu.get_result("strain_energy")
            dict_results["dofs"].append(mesh.num_nodes * dim)
            dict_results["wdef"].append(wdef)
            dict_results["times"].append(time)
            dict_results["zz1"].append(zz1_error(simu))

            print(
                f"Elem: {mesh.elem_type}, nby: {N:2}, Wdef = {np.round(wdef, 3)}, "
                f"error = {np.abs(wdef_ref - wdef) / wdef_ref:.2e}"
            )

        results[elem_type] = dict_results

    # ----------------------------------------------
    # Results
    # ----------------------------------------------
    ax_wdef = viz.matplotlib.init_axes()
    ax_error = viz.matplotlib.init_axes()
    ax_times = viz.matplotlib.init_axes()
    ax_zz1 = viz.matplotlib.init_axes()

    print(f"\nWSA = {np.round(wdef_ref, 4)} mJ")

    for elem_type, dict_results in results.items():
        dofs = dict_results["dofs"]
        error = (wdef_ref - np.array(dict_results["wdef"])) / wdef_ref * 100

        ax_wdef.plot(dofs, dict_results["wdef"], label=elem_type)
        ax_error.loglog(dofs, error, label=elem_type)
        ax_times.loglog(dofs, dict_results["times"], label=elem_type)

        # ZZ1 against the energy error, for the first element type only
        if elem_type == elem_types[0]:
            line = ax_zz1.loglog(dofs, error, label=elem_type)
            ax_zz1.loglog(
                dofs,
                dict_results["zz1"],
                ls="--",
                color=line[0].get_color(),
                label=f"{elem_type} (ZZ1)",
            )

    dict_first = results[elem_types[0]]
    dofs0 = dict_first["dofs"]

    # Deformation energy
    ax_wdef.grid()
    ax_wdef.set_xlim([-10, np.max(dofs0)])
    ax_wdef.set_xlabel("Degrees of Freedom (DOF)")
    ax_wdef.set_ylabel("Strain energy W [mJ]")
    ax_wdef.legend()
    ax_wdef.fill_between(dofs0, wdef_ref, 0.95 * wdef_ref, alpha=0.5, color="red")

    # Error in deformation energy
    ax_error.grid()
    ax_error.set_xlabel("Degrees of Freedom (DOF)")
    ax_error.set_ylabel("Error W [%]")
    ax_error.legend()

    # ZZ1 error
    ax_zz1.grid()
    ax_zz1.set_xlabel("Degrees of Freedom (DOF)")
    ax_zz1.set_ylabel("Error [%]")
    ax_zz1.legend()

    # Computation time
    ax_times.grid()
    ax_times.set_xlabel("Degrees of Freedom (DOF)")
    ax_times.set_ylabel("Computation Time [s]")
    ax_times.legend()

    for ax, name in [
        (ax_wdef, "Energy"),
        (ax_error, "Error"),
        (ax_zz1, "Error ZZ1"),
        (ax_times, "Time"),
    ]:
        plt.figure(ax.figure)
        viz.matplotlib.save_fig(folder, name)

    # von Mises stress of the last simulation
    viz.matplotlib.plot(simu, "Svm", num_colors=20)

    if make_paraview:
        io.paraview.save_simu(simu, folder, details=True)

    print()
    Tic.get_summary()

    plt.show()

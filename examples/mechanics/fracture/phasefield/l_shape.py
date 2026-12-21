# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
l_shape
=======

Damage simulation for an L-shaped specimen.
"""

import matplotlib.pyplot as plt
import numpy as np

from easyfea import paths, terminal, models, simulations, io, viz, ElemType
from easyfea.geoms import Circle, Rectangle, Point, Points
from easyfea.models.mechanics.fracture import phasefield

if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Configuration
    # ----------------------------------------------

    # simu options
    do_simu = True
    num_l0 = 40
    is_coarse = True
    is_refined = True
    tol_conv = 1e-0  # 1e-1, 1e-2, 1e-3

    # outputs
    plt_iter = False
    plt_load = False
    make_movie = True
    make_paraview = False

    # geom
    dim = 2
    L = 250  # mm
    thickness = 100

    # model
    E = 2e4  # MPa
    v = 0.18

    split = phasefield.split.Miehe()
    regularization = phasefield.regularization.AT1()
    Gc = 130  # J/m2
    Gc *= 1000 / 1e6  # mJ/mm2

    # convergence
    conv_option = 2

    # load
    u_max = 1  # mm
    inc0 = u_max / 25
    inc1 = inc0 / 2

    config = f"""
    uMax = {u_max}
    inc0 = {inc0}
    inc1 = {inc1}

    while ud <= uMax:
    
        ud += inc0 if simu.damage.max() < 0.6 else inc1

        simu.add_dirichlet(nodes_circle, [0], ['d'], simu.D)
        simu.add_dirichlet(nodes_y0, [0]*dim, simu.get_dofs())
        simu.add_dirichlet(nodes_load, [ud], ['y'])
    """

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------
    l0 = L / num_l0

    if is_coarse:
        h1 = l0
    else:
        h1 = 0.5
        # h1 = 0.25

    p1 = Point()
    p2 = Point(L, 0)
    p3 = Point(L, L)
    p4 = Point(2 * L - 30, L)
    p5 = Point(2 * L, L)
    p6 = Point(2 * L, 2 * L)
    p7 = Point(0, 2 * L)

    if is_refined:
        h = 100
        refine_domain = Rectangle(
            Point(0, L - h / 3),
            Point(L + h / 3, L + h),
            h1,
        )
        h2 = h1 * 5
    else:
        refine_domain = None
        h2 = h1

    contour = Points([p1, p2, p3, p4, p5, p6, p7], h2)

    circle = Circle(p5, 100, h1)
    if dim == 2:
        mesh = contour.create_mesh_2d(
            [],
            ElemType.TRI3,
            refine_geoms=[refine_domain, circle],
        )
    else:
        mesh = contour.create_mesh_extrusion(
            [],
            [0, 0, -thickness],
            [3],
            ElemType.HEXA8,
            refine_geoms=[refine_domain, circle],
        )

    nodes_y0 = mesh.get_nodes_where(lambda x, y, z: y == 0)
    nodes_load = mesh.get_nodes_where(lambda x, y, z: (y == L) & (x >= 2 * L - 30))
    node_p3 = mesh.get_nodes_point(p3)
    node_p4 = mesh.get_nodes_point(p4)
    nodes_circle = mesh.get_nodes_cylinder(circle, direction=[0, 0, thickness])
    nodes_edges = mesh.get_nodes_where(lambda x, y, z: (x == 0) | (y == 0))

    # ----------------------------------------------
    # Simulation
    # ----------------------------------------------
    material = models.mechanics.elastic.Isotropic(E, v, is_plane_strain=False)

    pfm = phasefield.PhaseField(Gc, l0, split=split, regularization=regularization)

    simu = simulations.mechanics.fracture.PhaseField(
        mesh, material, pfm, thickness=thickness
    )

    folder_save = paths.join(
        paths.get_results_dir(),
        simu.get_results_name(
            {
                "num_l0": num_l0,
                "is_coarse": is_coarse,
                "is_refined": is_refined,
                "tol_conv": tol_conv,
            }
        ),
    )

    terminal.print_color(folder_save, "green", end="\n")

    if do_simu:
        simu.folder = folder_save
        simu.set_results_bc_summary(config)

        dofs_y_load = simu.get_nodes_dofs(nodes_load, ["y"])

        if plt_iter:
            ax_iter = viz.matplotlib.plot(simu, "damage")

            ax_load = viz.matplotlib.init_axes()
            ax_load.set_xlabel("displacement [mm]")
            ax_load.set_ylabel("load [kN]")

        list_ud = []
        list_f = []
        ud = -inc0
        iter = -1

        while ud <= u_max:
            # update displacement
            iter += 1
            ud += inc0 if simu.damage.max() < 0.6 else inc1

            # update boundary conditions
            simu.reset_bc()
            simu.add_dirichlet(nodes_circle, [0], ["d"], simu.D)
            simu.add_dirichlet(nodes_y0, [0] * dim, simu.get_field_components())
            simu.add_dirichlet(nodes_load, [ud], ["y"])

            # solve
            u, d, convergence = simu.solve(tol_conv, 500, conv_option)
            # calc load
            f = simu.compute_resultant(dofs_y_load)

            # saves load and displacement
            list_ud.append(ud)
            list_f.append(f)

            # print iter
            simu.set_results_iteration_summary(iter, ud, "mm", ud / u_max, True)

            # saves iteration
            simu.save_iter()

            if plt_iter:
                plt.figure(ax_iter.figure)
                viz.matplotlib.plot(simu, "damage", ax=ax_iter)
                plt.pause(1e-12)

                plt.figure(ax_load.figure)
                ax_load.scatter(ud, f / 1000, c="black")
                plt.pause(1e-12)

            if not convergence or simu.detect_damage(nodes_edges):
                # stops simulation if damage occurs on edges or convergence has not been reached
                break

        # saves load and displacement
        simulations.save_pickle((list_f, list_ud), folder_save, "force-displacement")

        # saves the simulation
        simu.save(folder_save)

    else:
        simu = simulations.load_simu(folder_save)
        mesh = simu.mesh

    list_f, list_ud = simulations.load_pickle(folder_save, "force-displacement")

    # ----------------------------------------------
    # Results
    # ----------------------------------------------
    viz.matplotlib.plot(simu, "damage", folder=folder_save)
    viz.matplotlib.plot_mesh(simu)
    viz.matplotlib.plot_boundary_conditions(simu)

    ax_load = viz.matplotlib.init_axes()
    ax_load.set_xlabel("displacement [mm]")
    ax_load.set_ylabel("load [kN]")
    ax_load.plot(list_ud, np.abs(list_f) / 1000, c="blue")
    viz.matplotlib.save_fig(folder_save, "forcedep")

    viz.matplotlib.plot_iter_summary(simu, folder_save)

    if make_movie:
        simu.set_iter(-1)
        deform_factor = L * 0.05 / simu.get_result("displacement_norm").max()

        iterations = simu._get_sampled_iterations(20)

        def func(plotter, iter):
            simu.set_iter(iterations[iter])
            thresh = viz.pyvista._create_pv_mesh(
                simu,
                "damage",
                deform_factor,
            ).threshold((0, 0.8))
            viz.pyvista.plot(
                thresh,
                "damage",
                plot_mesh=True,
                plotter=plotter,
                clim=(0, 1),
            )

        viz.pyvista.create_movie_func(
            func,
            iterations.size,
            folder_save,
            "damage.gif",
        )

    if make_paraview:
        io.paraview.save_simu(simu, folder_save)

    plt.show()

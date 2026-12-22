# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
bi_ventricular
==============

Passive + active hyperelastic simulation of a bi-ventricular model.

Combines a ``Holzapfel-Ogden`` orthotropic law (fiber + sheet directions), an ``active stress`` along the fiber direction, and a ``following pressure`` on the left and right endocardial surfaces. Time integration uses the midpoint hyperbolic scheme.

Reproduces *Benchmark 2: biventricular mechanics* (section 4) of the cardiac elastodynamics benchmark published in Comput. Methods Appl. Mech. Engrg.: https://www.sciencedirect.com/science/article/pii/S0045782524007394

The geometry is built from four ellipsoids fitted on the benchmark meshes, and the fibers/sheets come from Laplace problems (Bayer et al. 2012, https://doi.org/10.1007/s10439-012-0593-5), see ``mesh.py``. No external data is needed.

With ``use_coarse_config=False`` this becomes a large 3D, non-linear, transient problem for which the default direct solver is slow. In that case it is recommended to run it either in parallel with MPI and PETSc (e.g. ``mpiexec -n <N> python bi_ventricular.py`` with a PETSc-backed solver), or, on a single process, with the ``pypardiso`` solver. The default ``use_coarse_config=True`` is light enough to run as-is.
"""

from enum import Enum

import numpy as np


from easyfea import paths, terminal, simulations, viz, ElemType, MatrixType

from load import get_pressures, get_stresses
from mesh import get_biventricular_mesh
from simu import BiVentricle, get_material


class Config(str, Enum):
    A = "A"
    B = "B"
    C = "C"


if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Config
    # ----------------------------------------------

    use_coarse_config = True

    mesh_size = 0.02 if use_coarse_config else 0.005

    config = Config.A

    matrix_type = MatrixType.RIGI
    # matrix_type = MatrixType.MASS
    # matrix_type = MatrixType.order(5)  # 15 points on TETRA4

    elem_type = ElemType.TETRA4  # the benchmark's straight tetrahedra
    # elem_type = ElemType.TETRA10  # curved walls

    order = 1
    # order = 2  # P2 FE space, as the benchmark (Table 10)

    do_simu = True
    plot_graph = False
    plot_particles = False
    save_particles = True
    make_movie = True

    # ----------------------------------------------
    # time-history needed for plotting in both do_simu / load_simu flows

    num_times = 80 if use_coarse_config else 1000

    times = np.linspace(0, 1, num_times + 1)
    dt = times[1] - times[0]

    sig_0 = {
        Config.A: 2 * 1e5,
        Config.B: 1 * 1e5,
        Config.C: 2 * 1e5,
    }[config]

    stresses = get_stresses(times, sig_0=sig_0, t_sys=0.163, t_dias=0.5)
    pressures_lv = get_pressures(times, alpha_mid=15, sig_pre=12000)
    pressures_rv = get_pressures(
        times, alpha_pre=1, alpha_mid=10, sig_pre=3000, sig_mid=4000
    )

    results_dir = paths.join(
        paths.get_results_dir(),
        config.name,
        f"{elem_type}_h{mesh_size}",
        f"P{order}_{matrix_type}_dt{dt}",
    )

    if plot_graph:
        ax = viz.matplotlib.init_axes()
        ax.grid()
        ax.set_xlabel(r"$t$ [s]")
        ax.set_ylabel(r"$\tau(t)$ [Pa]")
        ax.plot(times, stresses)
        name = "active_pressure"
        viz.matplotlib.save_fig(results_dir, name)

        ax = viz.matplotlib.init_axes()
        ax.set_xlabel(r"$t$ [s]")
        ax.grid()
        ax2 = ax.twinx()
        ax2.grid()

        ax.plot(times, pressures_lv, color="blue")
        ax.tick_params(axis="y", labelcolor="blue")
        ax.set_ylabel(r"Left ventricle $p(t)$ [Pa]", color="blue")
        ax2.plot(times, pressures_rv, color="red")
        ax2.tick_params(axis="y", labelcolor="red")
        ax2.set_ylabel(r"Right ventricle $p(t)$ [Pa]", color="red")
        name = "pressure"
        viz.matplotlib.save_fig(results_dir, name)

    if do_simu:
        # ----------------------------------------------
        # Mesh, fibers and sheets
        # ----------------------------------------------

        mesh, fibers_e_q, sheets_e_q = get_biventricular_mesh(
            mesh_size,
            matrix_type=matrix_type,
            elem_type=elem_type,
            order=order,
            plot_mesh=False,
            plot_tags=False,
            plot_normals=False,
            plot_fibers=False,
        )

        # ----------------------------------------------
        # Material
        # ----------------------------------------------

        # solid
        a, a_f, a_fs, a_s = {
            Config.A: (177, 55416, 648, 7443),
            Config.B: (295, 92360, 1080, 12405),
            Config.C: (19, 6157, 72, 827),
        }[config]

        material = get_material(
            fibers_e_q,
            sheets_e_q,
            a,
            a_f,
            a_fs,
            a_s,
            use_jax=False,
        )

        # ----------------------------------------------
        # Simulation
        # ----------------------------------------------

        simu = BiVentricle(
            mesh,
            material,
            dt,
            matrix_type=matrix_type,
            folder=results_dir,
        )

        for t in times:
            simu.reset_bc()
            simu.pressure_lv = np.interp(t + dt / 2, times, pressures_lv)
            simu.pressure_rv = np.interp(t + dt / 2, times, pressures_rv)
            material.active_stress = np.interp(t + dt / 2, times, stresses)
            simu.solve()
            simu.save_iter()

        simu.save(results_dir)

    else:
        simu = simulations.load_simu(results_dir)

    simu._gather()

    num_iterations = simu.num_iterations
    if (plot_particles or save_particles) and simu.is_gathered:
        coords = [
            (0.025, 0.03, 0),
            (0, 0.03, 0),
            (0.025, 0, 0.072),
        ]
        eval_coords = np.array(coords)

        values = np.empty((num_iterations, len(coords), 3))
        for i in range(num_iterations):
            simu.set_iter(i)
            values[i] = simu.mesh.evaluate_dofs_values_at_coordinates(
                eval_coords, simu.displacement
            )

        times = times[:num_iterations]
        axs = viz.matplotlib.plt.subplots(3, 3, sharex=True)[1]

        for p, (particle, coord) in enumerate(zip(["p0", "p1", "p2"], coords)):
            for c, component in enumerate(["x", "y", "z"]):
                ax: viz.matplotlib.plt.Axes = axs[c, p]

                ax.grid()

                if c == 2:
                    ax.set_xlabel("Time [s]")
                if p == 0:
                    ax.set_ylabel(f"Displacement {component}-component [m]")
                if c == 0:
                    ax.set_title(f"Particle {particle}")

                ax.plot(times, values[:, p, c])

        width, height = ax.figure.get_size_inches()
        ax.figure.set_size_inches(width * 1.5, height * 2.5)
        viz.matplotlib.save_fig(results_dir, "particles")

    if save_particles and simu.is_gathered:
        # per-iteration deformed volume
        volumes = np.empty(num_iterations)
        for i in range(num_iterations):
            simu.set_iter(i)
            deformed = simu.mesh.copy()
            deformed.coord += simu.displacement.reshape(-1, 3)
            volumes[i] = deformed.volume

        dict_particles = {
            "time": times,
            "displacement": {
                f"p{p}": {
                    "ux": values[:, p, 0],
                    "uy": values[:, p, 1],
                    "uz": values[:, p, 2],
                    "magnitude": np.linalg.norm(values[:, p, :], axis=1),
                }
                for p in range(3)
            },
            "stress": {
                "time": None,
                "p0": {"magnitude": None},
                "p1": {"magnitude": None},
                "p2": {"magnitude": None},
            },
            "volume": volumes,
        }
        simulations.save_pickle(dict_particles, results_dir, "particles")

    if make_movie:
        norm_values = [
            simu.get_result("displacement_norm", iter=i)
            for i in range(simu.num_iterations)
        ]
        clim = (np.min(norm_values), np.max(norm_values))
        viz.pyvista.create_movie_simu(
            simu,
            "displacement_norm",
            results_dir,
            "displacement_norm.gif",
            num_samples=20,
            deform_factor=1.0,
            clim=clim,
            # apex at x > 0: view-up -x, base on top, both ventricles side by side
            camera_position=((-1, 1, 0.5), (0, 0, 0), (-1, 0, 0)),
            plot_mesh=True,
        )

    viz.matplotlib.plt.show()

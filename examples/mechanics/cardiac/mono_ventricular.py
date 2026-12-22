# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
mono_ventricular
================

Passive + active hyperelastic simulation of an ellipsoidal left-ventricle model.

Combines a ``Holzapfel-Ogden`` orthotropic law (fiber + sheet directions), an ``active stress`` along the fiber direction, and a ``following pressure`` on the endocardial surface. Time integration uses the midpoint hyperbolic scheme.

Reproduces *Benchmark 1: monoventricular mechanics* (§3) of the cardiac elastodynamics benchmark published in Comput. Methods Appl. Mech. Engrg.: https://www.sciencedirect.com/science/article/pii/S0045782524007394

The ellipsoid is meshed at ``mesh_size`` and its fibers/sheets are built directly in EasyFEA, both ported from the `cardiac_benchmark_toolkit <https://github.com/Reidmen/cardiac_benchmark_toolkit>`_ (see ``mesh.py``), so no external data is needed.

With ``use_coarse_config=False`` this becomes a large 3D, non-linear, transient problem for which the default direct solver is slow. In that case it is recommended to run it either in parallel with MPI and PETSc (e.g. ``mpiexec -n <N> python mono_ventricular.py`` with a PETSc-backed solver), or, on a single process, with the ``pypardiso`` solver — both markedly cut the solve time. The default ``use_coarse_config=True`` is light enough to run as-is.
"""

from enum import Enum

import numpy as np

from easyfea import paths, terminal, simulations, viz, ElemType, MatrixType

from load import get_pressures, get_stresses
from mesh import get_ellipsoid_mesh
from simu import MonoVentricle, get_material


class Config(str, Enum):
    STEP0A = "STEP0A"  # active_stress
    STEP0B = "STEP0B"  # pressure
    STEP1 = "STEP1"  # active_stress + pressure


if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Config
    # ----------------------------------------------

    use_coarse_config = True

    mesh_size = 0.03 if use_coarse_config else 0.005

    config = Config.STEP1

    matrix_type = MatrixType.RIGI
    # matrix_type = MatrixType.MASS
    # matrix_type = MatrixType.order(5)  # 15 points on TETRA4

    elem_type = ElemType.TETRA4  # the benchmark's straight tetrahedra
    # elem_type = ElemType.TETRA10  # curved walls

    order = 1
    # order = 2  # P2 FE space, as the benchmark (Table 10)

    do_simu = True
    plot_graph = False
    plot_particles = True
    save_particles = True
    make_movie = True

    # ----------------------------------------------
    # time-history needed for plotting in both do_simu / load_simu flows

    num_times = 80 if use_coarse_config else 1000

    times = np.linspace(0, 1, num_times + 1)
    dt = times[1] - times[0]

    stresses = get_stresses(times)
    pressures = get_pressures(times)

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
        ax.grid()
        ax.set_xlabel(r"$t$ [s]")
        ax.set_ylabel(r"$p(t)$ [Pa]")
        ax.plot(times, pressures)
        name = "pressure"
        viz.matplotlib.save_fig(results_dir, name)

    if config is Config.STEP0B:
        stresses *= 0
    if config is Config.STEP0A:
        pressures *= 0

    if do_simu:
        # ----------------------------------------------
        # Mesh, fibers and sheets
        # ----------------------------------------------

        mesh, fibers_e_q, sheets_e_q = get_ellipsoid_mesh(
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
        a, a_f, a_fs, a_s = 59.0, 18472.0, 216.0, 2481.0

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

        simu = MonoVentricle(
            mesh,
            material,
            dt,
            matrix_type=matrix_type,
            folder=results_dir,
        )

        for t in times:
            simu.reset_bc()
            simu.pressure = np.interp(t + dt / 2, times, pressures)
            material.active_stress = np.interp(t + dt / 2, times, stresses)
            simu.solve()
            simu.save_iter()

        simu.save(results_dir)

    else:
        simu = simulations.load_simu(results_dir)

    simu._gather()

    if (plot_particles or save_particles) and simu.is_gathered:
        # every saved iteration on the coarse mesh, 101 evenly spread on the fine one
        sampled_iterations = simu._get_sampled_iterations(
            None if use_coarse_config else 101
        )
        times = times[sampled_iterations]
        num_samples = sampled_iterations.size

        coords = np.array([(0.025, 0.03, 0), (0, 0.03, 0)])
        # the deformed volume, on the displacement's own elements (TETRA10 cells for P2)
        deformed = simu.mesh._get_function_space(simu.field).get_mesh()
        coord = deformed.coord

        values = np.empty((num_samples, *coords.shape))
        volumes = np.empty(num_samples)
        for i, iter in enumerate(sampled_iterations):
            simu.set_iter(iter)
            values[i] = simu.mesh.evaluate_dofs_values_at_coordinates(
                coords, simu.displacement, simu.field
            )
            deformed.coord = coord + simu.displacement.reshape(-1, 3)
            volumes[i] = deformed.volume

        if plot_particles:
            axs = viz.matplotlib.plt.subplots(3, 2, sharex=True)[1]

            for p, particle in enumerate(["p0", "p1"]):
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

        if save_particles:
            dict_particles = {
                "time": times,
                "displacement": {
                    f"p{p}": {
                        "ux": values[:, p, 0],
                        "uy": values[:, p, 1],
                        "uz": values[:, p, 2],
                        "magnitude": np.linalg.norm(values[:, p, :], axis=1),
                    }
                    for p in range(2)
                },
                "stress": {
                    "time": None,
                    "p0": {"magnitude": None},
                    "p1": {"magnitude": None},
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
            camera_position=((1, -0.5, 1), (0, 0, 0), (1, 0, 0)),
            plot_mesh=True,
        )

    viz.matplotlib.plt.show()

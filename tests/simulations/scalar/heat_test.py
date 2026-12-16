# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import importlib.util

import numpy as np
import pytest

from easyfea import SolverType, models
from easyfea.utilities import mpi

from tests._checks import rel_error, slab_temperature
from tests import _ranks

T0, TL = 10.0, 40.0
L, H = 4.0, 1.0
"""of the `heat` slab"""


@pytest.mark.mpi(serial=True)
def test_heat(heat, subtests):
    if mpi.SIZE > 1:
        with subtests.test("solves over the ranks like the serial solve"):
            _ranks.check_solve("heat")
            _ranks.check_gather("heat")
        return

    nodes_x0 = heat.mesh.get_nodes_where(lambda x, y, z: x == 0)
    nodes_xl = heat.mesh.get_nodes_where(lambda x, y, z: x == L)
    free = heat.get_known_and_unknown_dofs(heat.problem_type)[1]

    def flux() -> float:
        """Heat entering at x=0: the reaction of the held nodes."""
        return heat.compute_resultant(heat.get_nodes_dofs(nodes_x0, ["t"]))

    with subtests.test("gives its heat, and its rate when parabolic, as node fields"):
        assert heat.get_results_node_fields_element_fields() == (["heat"], [])

        heat.set_solver_parabolic_algorithm(0.1)

        assert heat.get_results_node_fields_element_fields() == (
            ["heat", "heat_rate"],
            [],
        )
        heat.set_solver_elliptic_algorithm()

    with subtests.test("takes the given heat model"):
        model = models.scalar.Heat(1.0, 1.0)

        heat.heat_model = model

        assert heat.heat_model is model

    with subtests.test("conduction of a slab stores half k ∇T² over the slab"):
        k = 3.0
        heat.heat_model.k = k
        t = slab_temperature(heat.mesh.coord[:, 0], L, T0, TL)
        heat._set_dofs_values(heat.problem_type, t, np.zeros_like(t))
        K = heat.assemble()[0]

        energy = t @ K @ t / 2

        assert rel_error(K @ np.ones_like(t), 0.0, scale=abs(K).max()) < 1e-12
        assert rel_error(energy, k * ((TL - T0) / L) ** 2 / 2 * L * H) < 1e-12
        heat.heat_model.k = 1.0

    with subtests.test("a flux through a slab does not depend on the thickness"):
        # held at 0 on x=0, a flux q enters at x=L: t = q x / k balances K t = q
        k, q = 3.0, 5.0
        heat.heat_model.k = k
        t = q * heat.mesh.coord[:, 0] / k
        for thickness in (1.0, 2.5):
            heat.reset_bc()
            heat.thickness = thickness
            heat.add_dirichlet(nodes_x0, [0], ["t"])
            heat.add_surface_load(nodes_xl, [q], ["t"])
            K = heat.assemble()[0]

            residual = K @ t - heat.get_bc_vector_neumann()

            assert rel_error(residual[free], 0.0, scale=q * H * thickness) < 1e-12
        heat.heat_model.k = 1.0
        heat.thickness = 1.0

    with subtests.test("a thickness write scales the flux, not the temperature"):
        heat.reset_bc()
        heat.add_dirichlet(nodes_x0, [T0], ["t"])
        heat.add_dirichlet(nodes_xl, [TL], ["t"])
        heat.solve()
        flux_thin, temperature = flux(), heat.heat
        assert abs(flux_thin) > 0 and not heat.needs_update

        heat.thickness = 3.0
        assert heat.needs_update
        heat.solve()

        # a warm-started iterative solve: its tolerance, not round-off
        assert rel_error(flux(), 3 * flux_thin) < 1e-4
        assert rel_error(heat.heat, temperature) < 1e-4
        heat.thickness = 1.0

    with subtests.test("a model change flags the reassembly"):
        for name, factor in (("k", 2.0), ("c", 0.2)):
            heat.assemble()
            assert not heat.needs_update

            model = heat.heat_model
            setattr(model, name, factor * getattr(model, name))

            assert heat.needs_update

    with subtests.test("every solver gives the slab temperature"):
        # direct solvers to round-off, iterative ones to their default tolerance
        expected = slab_temperature(heat.mesh.coord[:, 0], L, T0, TL)
        solvers = {
            SolverType.PETSC: (1e-4, "petsc4py"),
            SolverType.PYPARDISO: (1e-12, "pypardiso"),
            SolverType.SCIPY: (1e-12, None),
            SolverType.CG: (1e-4, None),
            SolverType.BICG: (1e-4, None),
            SolverType.GMRES: (1e-4, None),
            SolverType.LGMRES: (1e-4, None),
        }
        for solver, (tol, module) in solvers.items():
            with subtests.test(solver=str(solver)):
                if module is not None and importlib.util.find_spec(module) is None:
                    pytest.skip(f"{module} not installed")
                heat.solver = solver

                heat.solve()

                assert rel_error(heat.heat, expected) < tol


def test_heat_heat(heat, subtests):
    with subtests.test("of the held slab is its result"):
        expected = slab_temperature(heat.mesh.coord[:, 0], L, T0, TL)
        heat._set_dofs_values(heat.problem_type, expected, np.zeros_like(expected))

        assert heat.heat.shape == (heat.mesh.num_nodes,)
        assert np.array_equal(heat.get_result("heat"), expected)
        assert np.array_equal(heat.heat, expected)


def test_heat_heat_rate(heat, subtests):
    with subtests.test("vanishes on a steady slab"):
        # the steady temperature balances the parabolic system with a zero rate
        t = slab_temperature(heat.mesh.coord[:, 0], L, T0, TL)
        heat._set_dofs_values(heat.problem_type, t, np.zeros_like(t))
        heat.set_solver_parabolic_algorithm(dt=0.1)
        K, C, _, F = heat.assemble()
        free = heat.get_known_and_unknown_dofs(heat.problem_type)[1]

        residual = K @ heat.heat + C @ heat.heat_rate - F

        assert np.all(heat.heat_rate == 0)
        assert rel_error(residual[free], 0.0, scale=TL - T0) < 1e-12

    with subtests.test("of an insulated heated body is r / (rho c)"):
        # c·ṫ = r: a uniform rate r / (rho c) balances the source
        rho, c, r = 2.0, 3.0, 12.0
        heat.reset_bc()
        heat.heat_model.c = c
        heat.rho = rho
        heat.set_solver_parabolic_algorithm(0.1, alpha=1.0)
        heat.add_volume_load(heat.mesh.nodes, [r], ["t"])
        rate = np.full(heat.mesh.num_nodes, r / (rho * c))
        heat._set_dofs_values(heat.problem_type, np.zeros(heat.mesh.num_nodes), rate)
        C = heat.assemble()[1]

        assert rel_error(C @ heat.heat_rate, heat.get_bc_vector_neumann()) < 1e-12

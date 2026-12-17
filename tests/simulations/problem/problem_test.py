# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""`Problem`: the fields a simulation solves as one system, their A and b, known dofs and checks."""

import numpy as np
import pytest

from easyfea import simulations
from easyfea.simulations import time_schemes
from easyfea.simulations.time_schemes import hyperbolic
from easyfea.fem import LagrangeCondition
from easyfea.simulations.problem._assembly import Assembly
from easyfea.solvers._backends import get_backend
from easyfea.solvers._constraints import ResolType
from easyfea.solvers._system import System

from tests._checks import rel_error

U = simulations.mechanics.fracture.PhaseField.U
D = simulations.mechanics.fracture.PhaseField.D
P = simulations.mechanics.IncompressibleHyperelastic.P


def test_Problem(phasefield, elastic, subtests):
    with subtests.test("rejects a field given twice"):
        with pytest.raises(ValueError, match="twice"):
            phasefield._Simu__get_problem((U, U))

    with subtests.test("is kept by the simulation"):
        problem = elastic._Simu__get_problem()

        assert elastic._Simu__get_problem() is problem


def test_Problem_system(elastic, subtests):
    problem = elastic._Simu__get_problem()

    with subtests.test("is the linear system of the dof layout"):
        assert isinstance(problem.system, System)
        assert problem.system.get_exchange(problem.comm) is None  # not partitioned

    with subtests.test("is built once"):
        assert problem.system is problem.system

    with subtests.test("numbers the unknowns of the layout"):
        unknown = problem.get_unknown_mask()

        problem.system.set_known(~unknown, problem.comm)

        assert np.array_equal(problem.system.rows, np.flatnonzero(unknown))


def test_Problem_assembly(elastic, subtests):
    problem = elastic._Simu__get_problem()

    with subtests.test("is the assembly of the dof layout"):
        assert isinstance(problem.assembly, Assembly)
        assert problem.assembly.num_dofs == problem.dof_layout.num_dofs

    with subtests.test("is built once"):
        assert problem.assembly is problem.assembly


def test_Problem_free(elastic, subtests):
    problem = elastic._Simu__get_problem()

    with subtests.test("builds no system to destroy"):
        problem.free()

        assert "system" not in problem.__dict__

    with subtests.test("destroys the system it kept"):
        calls = []
        system = problem.system
        with pytest.MonkeyPatch.context() as monkeypatch:
            monkeypatch.setattr(system, "free", lambda: calls.append(1))

            problem.free()

        assert calls == [1]
        assert problem.system is system

    with subtests.test("can be called twice"):
        problem.free()
        problem.free()


def test_Problem_get_contributions(elastic, heated, pinned_pressure, subtests):
    with subtests.test("holds the terms of the problem, integrated"):
        problem = elastic._Simu__get_problem()
        assert problem.needs_update

        contributions = problem.get_contributions()

        assert not problem.needs_update
        assert {c.slot for c in contributions} >= {"K"}

    with subtests.test("keeps a linear problem's contributions"):
        assert problem.get_contributions() is contributions

    with subtests.test("integrates them again once stale"):
        problem.request_update()

        fresh = problem.get_contributions()

        assert fresh is not contributions
        assert not problem.needs_update

    with subtests.test("follows what a user simulation changes"):
        problem = heated._Simu__get_problem()
        before = problem.assembly.get_load(problem.get_contributions())

        heated.source = 3.0

        assert problem.needs_update
        after = problem.assembly.get_load(problem.get_contributions())
        assert np.allclose(after, 3.0 * before)

    with subtests.test("integrates a nonlinear problem at the committed state"):
        problem = pinned_pressure._Simu__get_problem()
        assert problem.is_nonlinear
        n = problem.dof_layout.num_dofs
        K_rest = problem.assembly.get_operator(problem.get_contributions(), "K")
        assert problem.get_contributions() is not problem.get_contributions()

        u = np.zeros(n)
        u[: n // 2] = 1e-2 * np.arange(n // 2)
        pinned_pressure._set_dofs_values(problem.field_names, u)

        K_moved = problem.assembly.get_operator(problem.get_contributions(), "K")
        assert abs(K_moved - K_rest).max() > 1e-6 * abs(K_rest).max()


def test_Problem_get_product(elastic, heated, subtests):
    rng = np.random.default_rng(0)

    with subtests.test("is K u of the stiffness"):
        problem = elastic._Simu__get_problem()
        n = problem.dof_layout.num_dofs
        u = rng.standard_normal(n)
        K = problem.assembly.get_operator(problem.get_contributions(), "K")

        product = problem.get_product((u, None, None))

        assert rel_error(product, K @ u) < 1e-12

    with subtests.test("does not resist a translation"):
        translation = np.tile([1.0, 0.0], elastic.mesh.num_nodes)

        product = problem.get_product((translation, None, None))

        assert np.abs(product).max() < 1e-9 * abs(K).max()

    with subtests.test("adds K u, C v and M a"):
        problem = heated._Simu__get_problem()
        n = problem.dof_layout.num_dofs
        u, v, a = rng.standard_normal((3, n))
        contributions = problem.get_contributions()
        K, C, M = (problem.assembly.get_operator(contributions, s) for s in "KCM")
        assert abs(C).max() > 0

        assert rel_error(problem.get_product((u, v, a)), K @ u + C @ v + M @ a) < 1e-12
        assert rel_error(problem.get_product((u, v, None)), K @ u + C @ v) < 1e-12

    with subtests.test("skips a field that is None"):
        assert rel_error(problem.get_product((None, v, None)), C @ v) < 1e-12
        assert not problem.get_product((None, None, None)).any()


def test_Problem_warn_orphan_conditions(
    elastic, elastic_with_orphans, capsys, subtests
):
    simu = elastic_with_orphans
    problem = simu._Simu__get_problem()
    orphans = simu.mesh.get_nodes_where(lambda x, y, z: x == 2)
    orphan_dofs = (2 * orphans[:, None] + [0, 1]).ravel()
    # known, though nothing loads or prescribes them yet
    assert not problem.get_unknown_mask()[orphan_dofs].any()

    with subtests.test("is silent without an orphan dof"):
        elastic._Simu__get_problem().warn_orphan_conditions()

        assert capsys.readouterr().out == ""

    with subtests.test("is silent when no condition touches an orphan dof"):
        problem.warn_orphan_conditions()

        assert capsys.readouterr().out == ""

    with subtests.test("warns about a Dirichlet condition on orphan dofs"):
        simu.add_dirichlet(orphans, [0.0], ["x"])

        problem.warn_orphan_conditions()

        assert f"{orphans.size} dofs in no element" in capsys.readouterr().out

    with subtests.test("warns about a load on orphan dofs, counting each dof once"):
        simu.reset_bc()
        simu.add_point_load(orphans, [1.0, 2.0], ["x", "y"])

        problem.warn_orphan_conditions()

        assert f"{2 * orphans.size} dofs in no element" in capsys.readouterr().out

    with subtests.test("is silent when the conditions are on connected dofs"):
        simu.reset_bc()
        nodes = simu.mesh.get_nodes_where(lambda x, y, z: x == 0)
        simu.add_dirichlet(nodes, [0.0, 0.0], ["x", "y"])

        problem.warn_orphan_conditions()

        assert capsys.readouterr().out == ""


def test_Problem_comm(elastic):
    problem = elastic._Simu__get_problem()

    assert problem.comm is elastic.mesh.comm


def test_Problem_check_monolithic(phasefield, elastic, subtests):
    with subtests.test("accepts coupled fields under the elliptic scheme"):
        phasefield._Simu__get_problem((U, D)).check_monolithic()

    with subtests.test("refuses coupled fields under another scheme"):
        problem = phasefield._Simu__get_problem((U, D))
        phasefield._set_solver_time_scheme(time_schemes.Parabolic(0.1))

        with pytest.raises(NotImplementedError, match="elliptic"):
            problem.check_monolithic()

    with subtests.test("accepts a field alone under any scheme"):
        problem = elastic._Simu__get_problem()
        elastic._set_solver_time_scheme(time_schemes.hyperbolic.Newmark(0.1))

        problem.check_monolithic()


def test_Problem_get_unknown_mask(elastic, phasefield, pinned_pressure, subtests):
    with subtests.test("leaves out the Dirichlet dofs"):
        problem = elastic._Simu__get_problem()

        mask = problem.get_unknown_mask()

        nodes = elastic.mesh.get_nodes_where(lambda x, y, z: x == 0)
        assert mask.sum() == 2 * (elastic.mesh.num_nodes - nodes.size)
        assert not mask[
            problem.dof_layout.concatenate_dofs(elastic.get_bc_dofs_dirichlet)
        ].any()

    with subtests.test("pins nothing when every field has a diagonal block"):
        # damage has a diagonal block; displacement does too
        problem = phasefield._Simu__get_problem((U, D))

        assert problem.get_unknown_mask().all()

    with subtests.test("holds one dof of a field free up to a constant out"):
        problem = pinned_pressure._Simu__get_problem()
        pressure = problem.dof_layout.slices[P]

        unknown = problem.get_unknown_mask()

        # the node 0 pressure is pinned, the other pressure dofs stay unknown
        assert unknown[pressure].sum() == pressure.stop - pressure.start - 1
        assert not unknown[pressure.start]

    with subtests.test("pins nothing when a free equation feels the field"):
        pinned_pressure.reset_bc()
        nodes = pinned_pressure.mesh.get_nodes_where(lambda x, y, z: x == 0)
        pinned_pressure.add_dirichlet(nodes, [0.0, 0.0], ["x", "y"])
        problem = pinned_pressure._Simu__get_problem()
        pressure = problem.dof_layout.slices[P]

        assert problem.get_unknown_mask()[pressure].all()


def test_Problem_get_constraints(elastic, pinned_pressure, subtests):
    with subtests.test("pins the known dofs at their values"):
        problem = elastic._Simu__get_problem()

        constraints = problem.get_constraints()

        assert constraints.known_dofs.size == (~problem.get_unknown_mask()).sum()
        assert not np.any(constraints.known_values)

    with subtests.test(
        "a nonlinear problem follows the iterate off the Dirichlet dofs"
    ):
        problem = pinned_pressure._Simu__get_problem()
        x = np.full(problem.dof_layout.num_dofs, 7.0)

        constraints = problem.get_constraints(x)

        known = constraints.known_dofs
        dirichlet = np.asarray(
            problem.dof_layout.concatenate_dofs(pinned_pressure.get_bc_dofs_dirichlet),
            dtype=int,
        )
        values = dict(zip(known, constraints.known_values))
        assert np.array_equal(known, np.flatnonzero(~problem.get_unknown_mask()))
        assert all(values[d] in (0.0, 0.01) for d in dirichlet)  # Dirichlet values win
        assert np.array_equal(
            constraints.known_values[np.isin(known, dirichlet, invert=True)],
            np.full(known.size - dirichlet.size, 7.0),
        )  # the pinned dof is held at x

    with subtests.test("carries the Lagrange conditions of the problem"):
        problem = elastic._Simu__get_problem()
        assert problem.get_constraints().list_lagrange_constraints == ()
        nodes = elastic.mesh.get_nodes_where(lambda x, y, z: (y == 2) & (x > 0))[:2]
        dofs = elastic.get_nodes_dofs(nodes, ["x"])
        elastic._add_bc_lagrange(
            LagrangeCondition(
                elastic.field,
                nodes,
                dofs,
                ["x"],
                np.array([0.5]),
                np.array([1.0, -1.0]),
            )
        )

        constraints = problem.get_constraints()

        (lagrange,) = constraints.list_lagrange_constraints
        assert np.array_equal(lagrange.dofs, dofs)
        assert np.array_equal(lagrange.coefs, [1.0, -1.0])
        assert lagrange.value == 0.5
        assert constraints.resolution == ResolType.R2

    # last: the hyperbolic scheme solves for a, the checks above are elliptic
    elastic.rho = 1.0
    elastic.set_solver_hyperbolic_algorithm(0.1, hyperbolic.EulerExplicit)
    problem = elastic._Simu__get_problem()

    with subtests.test("solving for a, holds the known dofs at rest"):
        assert not np.any(problem.get_constraints().known_values)

    with subtests.test(
        "solving for a, refuses a Dirichlet value the step does not reach, solve included"
    ):
        nodes = elastic.mesh.get_nodes_where(lambda x, y, z: x == 2)
        elastic.add_dirichlet(nodes, [0.1], ["x"])

        with pytest.raises(ValueError, match="cannot move a Dirichlet dof"):
            problem.get_constraints()
        with pytest.raises(ValueError, match="cannot move a Dirichlet dof"):
            elastic.solve()


def test_Problem_assemble_system(elastic, pinned_pressure, subtests):
    with subtests.test("a linear problem refuses an iterate"):
        problem = elastic._Simu__get_problem()

        with pytest.raises(ValueError, match="do not depend on x"):
            problem.assemble_system(np.zeros(problem.dof_layout.num_dofs))

    with subtests.test("assembles a square system of the layout size"):
        n = problem.dof_layout.num_dofs

        A, b = problem.assemble_system()

        assert A.shape == (n, n)
        assert b.shape == (n,)

    with subtests.test("a nonlinear problem assembles at the iterate"):
        problem = pinned_pressure._Simu__get_problem()
        assert problem.is_nonlinear
        n = problem.dof_layout.num_dofs
        x = np.zeros(n)
        x[: n // 2] = 1e-4 * np.arange(n // 2)

        A, b = problem.assemble_system(x)
        A0, b0 = problem.assemble_system()

        assert A.shape == (n, n) and b.shape == (n,)
        assert A0.shape == (n, n)
        assert not np.allclose(b, b0)
        # the default is the committed state, here x = 0
        assert np.allclose(b0, problem.assemble_system(np.zeros(n))[1])


def test_Problem_solve(elastic, subtests):
    problem = elastic._Simu__get_problem()

    with subtests.test("a clamped unloaded bar is at rest"):
        x = problem.solve(get_backend("SCIPY"))

        assert np.abs(x).max() < 1e-12

    with subtests.test("follows a pulled Dirichlet value"):
        nodes = elastic.mesh.get_nodes_where(lambda x, y, z: x == 2)
        elastic.add_dirichlet(nodes, [0.1], ["x"])

        x = problem.solve(get_backend("SCIPY"))

        assert np.allclose(x[2 * nodes], 0.1)


def test_Problem_get_load(elastic):
    problem = elastic._Simu__get_problem()
    nodes = elastic.mesh.get_nodes_where(lambda x, y, z: x == 2)
    elastic.add_surface_load(nodes, [5.0], ["x"])

    load = problem.get_load()

    # 5 over the edge of length 2
    assert load[0::2].sum() == pytest.approx(10.0)
    assert not load[1::2].any()


def test_Problem_request_update(elastic):
    problem = elastic._Simu__get_problem()
    problem.get_contributions()
    assert not problem.needs_update

    problem.request_update()

    assert problem.needs_update


def test_Problem_shift_pinned(pinned_pressure, elastic, subtests):
    with subtests.test("brings the pinned field to zero mean"):
        problem = pinned_pressure._Simu__get_problem()
        pressure = problem.dof_layout.slices[P]
        x = np.zeros(problem.dof_layout.num_dofs)
        x[pressure] = 3.0 + np.arange(pressure.stop - pressure.start)
        other = x.copy()

        problem.shift_pinned(x)

        weights = problem._Problem__get_weights(P)
        assert weights @ x[pressure] == pytest.approx(0.0, abs=1e-12)
        assert np.allclose(np.diff(x[pressure]), 1.0)  # a constant shift
        assert np.array_equal(x[: pressure.start], other[: pressure.start])

    with subtests.test("leaves an unpinned problem alone"):
        problem = elastic._Simu__get_problem()
        x = np.arange(problem.dof_layout.num_dofs, dtype=float)
        before = x.copy()

        problem.shift_pinned(x)

        assert np.array_equal(x, before)

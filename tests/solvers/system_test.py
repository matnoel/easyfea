# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""System: numbering of the unknowns, the solve with its constraints."""

import pickle

import numpy as np
import pytest
from scipy import sparse

from easyfea.utilities import mpi
from easyfea.solvers._backends import get_backend
from easyfea.solvers._constraints import Constraints, LagrangeConstraint, ResolType
from easyfea.solvers._system import (
    System,
    _apply_lagrange,
    _apply_penalty,
    _compute_residual_norm,
)


def test_System(subtests):
    with subtests.test("starts with no numbered unknowns"):
        system = System()
        assert system.rows.size == 0
        assert system.ids.size == 0
        assert system.row_ids.size == 0

    with subtests.test("pickles without its petsc solver"):
        restored = pickle.loads(pickle.dumps(System()))
        assert restored.rows.size == 0


def test_System_set_known(subtests):
    with subtests.test("numbers the unknowns in order"):
        system = System()
        system.set_known(np.array([True, False, False, True]), None)
        assert system.rows.tolist() == [1, 2]
        assert system.ids.tolist() == [-1, 0, 1, -1]
        assert system.known.tolist() == [True, False, False, True]

    with subtests.test("keeps the numbering while known holds"):
        system = System()
        system.set_known(np.array([True, False, False, True]), None)
        rows = system.rows.copy()
        system.set_known(np.array([True, False, False, True]), None)
        assert np.array_equal(system.rows, rows)


def test_System_known(subtests):
    with subtests.test("raises before set_known"):
        with pytest.raises(AssertionError):
            System().known

    with subtests.test("returns the known dofs set_known numbered around"):
        system = System()
        system.set_known(np.array([True, False]), None)
        assert system.known.tolist() == [True, False]


def test_System_norm():
    assert System().norm(np.array([3.0, 4.0]), None) == 5.0


@pytest.mark.mpi(serial=True)
def test_System_get_exchange(request, subtests):
    if mpi.SIZE > 1:
        mesh = request.getfixturevalue("order_mesh")
        space = mesh._get_function_space()
        comm = mesh.comm
        owners = np.repeat(space._dof_owners, 2)
        ids = (space.global_nodes[space._dof_nodes][:, None] * 2 + [0, 1]).ravel()
        system = System(owners, comm.Get_rank(), ids)

        with subtests.test(
            "over the ranks copies the owners' rows on the ghosts sizes"
        ):
            exchange = system.get_exchange(comm)
            assert exchange is not None and exchange.size == ids.size
            assert system.get_exchange(comm) is exchange

        with subtests.test("over the ranks is none without global ids"):
            assert System().get_exchange(mpi.COMM) is None
        return

    with subtests.test("is none unless shared"):
        assert System().get_exchange(None) is None

    with subtests.test("is none over the ranks without global ids"):
        assert System().get_exchange(mpi.COMM) is None


@pytest.mark.mpi(serial=True)
def test_System__scatter_forward(request, subtests):
    if mpi.SIZE > 1:
        mesh = request.getfixturevalue("order_mesh")
        space = mesh._get_function_space()
        comm = mesh.comm
        owners = np.repeat(space._dof_owners, 2)
        ids = (space.global_nodes[space._dof_nodes][:, None] * 2 + [0, 1]).ravel()
        system = System(owners, comm.Get_rank(), ids)

        with subtests.test("over the ranks copies the owners' rows on the ghosts"):
            values = np.where(owners == mpi.RANK, ids, -1).astype(float)
            system._scatter_forward(values, comm)
            assert np.array_equal(values[owners >= 0], ids[owners >= 0])
            assert (owners[owners >= 0] != mpi.RANK).any()
        return

    with subtests.test("without an exchange does nothing"):
        values = np.array([1.0, 2.0])
        System()._scatter_forward(values, None)
        assert np.array_equal(values, [1.0, 2.0])


def test_System_solve(a, rhs, scipy_backend, no_constraints, request, subtests):
    A, b = a, rhs

    with subtests.test("solves without constraint"):
        dx, rhs_norm = System().solve(
            A, b, np.zeros(4), no_constraints, scipy_backend, None
        )
        assert np.allclose(A @ dx, b)
        assert np.isclose(rhs_norm, np.linalg.norm(b))

    with subtests.test("returns an increment meeting the known values"):
        constraints = Constraints(np.array([0]), np.array([2.0]))
        x = np.array([1.0, 0.0, 0.0, 0.0])
        dx, _ = System().solve(A, b, x, constraints, scipy_backend, None)
        assert np.isclose((x + dx)[0], 2.0)
        assert np.allclose((A @ dx)[1:], b[1:])

    with subtests.test("meets a lagrange constraint"):
        lagrange = LagrangeConstraint(np.array([1, 2]), np.array([1.0, 1.0]), 3.0)
        constraints = Constraints(np.array([0]), np.array([0.0]), (lagrange,))
        dx, _ = System().solve(A, b, np.zeros(4), constraints, scipy_backend, None)
        assert dx.size == 4
        assert np.isclose(dx[1] + dx[2], 3.0)

    with subtests.test("with penalty meets the known values"):
        constraints = Constraints(np.array([0]), np.array([1.0]), (), ResolType.R3)
        dx, _ = System().solve(A, b, np.zeros(4), constraints, scipy_backend, None)
        assert np.isclose(dx[0], 1.0)

    with subtests.test("rejects an iterative backend on a saddle point"):
        lagrange = LagrangeConstraint(np.array([1]), np.array([1.0]), 1.0)
        constraints = Constraints(np.empty(0, dtype=int), np.empty(0), (lagrange,))
        with pytest.raises(ValueError, match="saddle point"):
            System().solve(A, b, np.zeros(4), constraints, get_backend("CG"), None)

    with subtests.test("lagrange grows A and b by one row per constraint"):
        lagrange = LagrangeConstraint(np.array([0, 1]), np.array([1.0, 2.0]), 4.0)
        big_A, big_b = _apply_lagrange(A, b, [lagrange], None)
        alpha = 2.0
        assert big_A.shape == (5, 5)
        assert big_A[4, 0] == alpha * 1.0 and big_A[1, 4] == alpha * 2.0
        assert big_b[4] == alpha * 4.0

    with subtests.test("lagrange refuses mpi"):

        class Comm: ...

        with pytest.raises(NotImplementedError):
            _apply_lagrange(A, b, [], Comm())

    with subtests.test("penalty replaces known rows by the identity"):
        known = np.array([True, False, False, False])
        new_A, new_b, new_known = _apply_penalty(A, b, np.array([5.0, 0, 0, 0]), known)
        assert new_A[0].toarray().tolist() == [[1.0, 0.0, 0.0, 0.0]]
        assert new_b[0] == 5.0 and new_b[1] == b[1]
        assert not new_known.any()

    with subtests.test("residual norm is the 2-norm"):
        assert _compute_residual_norm(np.array([3.0, 4.0]), None) == 5.0

    with subtests.test("residual norm raises on NaN"):
        with pytest.raises(FloatingPointError):
            _compute_residual_norm(np.array([np.nan]), None)

    with subtests.test("petsc matches scipy without constraint"):
        petsc_backend = request.getfixturevalue("petsc_backend")
        dx, rhs_norm = System().solve(
            A, b, np.zeros(4), no_constraints, petsc_backend, None
        )
        expected, _ = System().solve(
            A, b, np.zeros(4), no_constraints, scipy_backend, None
        )
        assert np.allclose(dx, expected)
        assert np.isclose(rhs_norm, np.linalg.norm(b))

    with subtests.test("petsc meets the known values"):
        petsc_backend = request.getfixturevalue("petsc_backend")
        constraints = Constraints(np.array([0, 3]), np.array([2.0, -1.0]))
        x = np.array([1.0, 0.0, 0.0, 0.0])
        system = System()
        dx, _ = system.solve(A, b, x, constraints, petsc_backend, None)
        expected, _ = System().solve(A, b, x, constraints, scipy_backend, None)
        assert np.allclose(dx, expected)
        assert np.allclose((x + dx)[[0, 3]], [2.0, -1.0])
        assert system.rows.tolist() == [1, 2]

    with subtests.test("petsc refuses a saddle point its own lu cannot factor"):
        petsc_backend = request.getfixturevalue("petsc_backend")
        lagrange = LagrangeConstraint(np.array([1, 2]), np.array([1.0, 1.0]), 3.0)
        constraints = Constraints(np.array([0]), np.array([0.0]), (lagrange,))
        with pytest.raises(ValueError, match="saddle point"):
            System().solve(A, b, np.zeros(4), constraints, petsc_backend, None)

    with subtests.test("petsc meets a lagrange constraint through mumps"):
        request.getfixturevalue("petsc")
        backend = get_backend("PETSC", ("preonly", "lu", "mumps"))
        lagrange = LagrangeConstraint(np.array([1, 2]), np.array([1.0, 1.0]), 3.0)
        constraints = Constraints(np.array([0]), np.array([0.0]), (lagrange,))
        try:
            dx, _ = System().solve(A, b, np.zeros(4), constraints, backend, None)
        except Exception as error:  # this PETSc build has no mumps
            pytest.skip(f"PETSc without mumps: {error}")
        expected, _ = System().solve(
            A, b, np.zeros(4), constraints, scipy_backend, None
        )
        assert np.isclose(dx[1] + dx[2], 3.0)
        assert np.allclose(dx, expected)

    with subtests.test("petsc with penalty meets the known values"):
        petsc_backend = request.getfixturevalue("petsc_backend")
        constraints = Constraints(np.array([0]), np.array([1.0]), (), ResolType.R3)
        dx, _ = System().solve(A, b, np.zeros(4), constraints, petsc_backend, None)
        assert np.isclose(dx[0], 1.0)

    with subtests.test(
        "petsc keeps its solver while the pattern holds and refills on new values"
    ):
        petsc_backend = request.getfixturevalue("petsc_backend")
        system = System()
        constraints = Constraints(np.array([0]), np.array([0.0]))
        first, _ = system.solve(A, b, np.zeros(4), constraints, petsc_backend, None)
        ksp = system._petsc._PETScSolver__ksp

        # same A, new b: nothing laid out again
        second, _ = system.solve(
            A, 2 * b, np.zeros(4), constraints, petsc_backend, None
        )
        assert system._petsc._PETScSolver__ksp is ksp
        assert np.allclose(second, 2 * first)

        # same pattern, new values: the Mat is refilled
        A2 = A.copy() * 3.0
        third, _ = system.solve(A2, b, np.zeros(4), constraints, petsc_backend, None)
        assert system._petsc._PETScSolver__ksp is ksp
        assert np.allclose(third, first / 3.0)

        # another set of known dofs: laid out again
        other = Constraints(np.array([3]), np.array([0.0]))
        fourth, _ = system.solve(A, b, np.zeros(4), other, petsc_backend, None)
        assert system._petsc._PETScSolver__ksp is not ksp
        assert fourth[3] == 0.0
        assert np.allclose((A @ fourth)[:3], b[:3])

    with subtests.test("petsc pickles after a solve without the solver"):
        petsc_backend = request.getfixturevalue("petsc_backend")
        system = System()
        system.solve(A, b, np.zeros(4), no_constraints, petsc_backend, None)
        restored = pickle.loads(pickle.dumps(system))
        assert restored._petsc._PETScSolver__ksp is None
        dx, _ = restored.solve(A, b, np.zeros(4), no_constraints, petsc_backend, None)
        assert np.allclose(A @ dx, b)

    with subtests.test("petsc raises when the iteration does not converge"):
        request.getfixturevalue("petsc")
        backend = get_backend("PETSC", ("richardson", "none", "petsc"))
        stiff = sparse.diags(
            [-10.0, 1.0, -10.0], [-1, 0, 1], shape=(4, 4), format="csr"
        )
        with pytest.raises(Exception, match="did not converge"):
            System().solve(stiff, b, np.zeros(4), no_constraints, backend, None)


def test_System_free(request, a, rhs, no_constraints, subtests):
    with subtests.test("destroys the petsc solver and lets it be rebuilt"):
        petsc_backend = request.getfixturevalue("petsc_backend")
        system = System()
        system.solve(a, rhs, np.zeros(4), no_constraints, petsc_backend, None)
        assert system._petsc._PETScSolver__ksp is not None

        system.free()
        assert system._petsc._PETScSolver__ksp is None
        system.free()  # twice is harmless

        dx, _ = system.solve(a, rhs, np.zeros(4), no_constraints, petsc_backend, None)
        assert np.allclose(a @ dx, rhs)

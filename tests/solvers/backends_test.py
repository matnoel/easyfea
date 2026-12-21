# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import shutil
import subprocess
import sys

import numpy as np
import pytest

from easyfea import SolverType
from easyfea.solvers._backends import Backend, _get_petsc, get_backend
from easyfea.solvers._system import System


def test_SolverType(subtests):
    with subtests.test("prints its value"):
        assert [str(solver) for solver in SolverType] == [s.value for s in SolverType]

    with subtests.test("PETSC first used on rank 0 only does not hang the others"):
        if shutil.which("mpirun") is None or _get_petsc() is None:
            pytest.skip("needs mpirun and petsc4py")
        code = (
            "from easyfea.utilities import mpi\n"
            "from easyfea.solvers._backends import _has_petsc_package\n"
            "if mpi.RANK == 0:\n"
            "    _has_petsc_package('mumps')\n"
            "mpi.COMM.Barrier()\n"
            "print('done')\n"
        )
        command = ["mpirun", "-n", "2", "--oversubscribe", sys.executable, "-c", code]
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=60)
        except subprocess.TimeoutExpired:
            pytest.fail("PETSc initialized on rank 0 only hangs the other ranks")
        assert result.stdout.count("done") == 2, result.stderr

    with subtests.test("a serial import does not import petsc4py"):
        code = "import sys, easyfea\nprint('petsc4py' in sys.modules)"
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=True
        )
        assert result.stdout.strip() == "False"


def test_Backend(subtests):
    with subtests.test("cannot be instantiated"):
        with pytest.raises(TypeError):
            Backend(SolverType.SCIPY)  # type: ignore[abstract]

    with subtests.test("keeps its type and an empty x0 by default"):
        backend = get_backend("SCIPY")
        assert backend.type == SolverType.SCIPY
        assert backend.x0.size == 0

    with subtests.test("keeps the given x0"):
        backend = get_backend("SCIPY", x0=np.array([1.0, 2.0]))
        assert np.array_equal(backend.x0, [1.0, 2.0])


def test_Backend_solve(scipy_backend, a, rhs, subtests):
    system = System()
    system.set_known(np.zeros(4, dtype=bool), None)

    with subtests.test("solves A x = b on every unknown"):
        x = scipy_backend.solve(a, rhs, system, None)
        assert np.allclose(a @ x, rhs)

    with subtests.test("puts 0 on the known dofs"):
        system.set_known(np.array([True, False, False, True]), None)
        x = scipy_backend.solve(a, rhs, system, None)
        assert x[0] == x[3] == 0.0
        assert np.allclose((a @ x)[[1, 2]], rhs[[1, 2]])


def test_Backend__is_factoring_saddle(subtests):
    with subtests.test("a direct serial backend factors a saddle point"):
        assert get_backend("SCIPY")._is_factoring_saddle()

    with subtests.test("an iterative backend does not"):
        assert not get_backend("CG")._is_factoring_saddle()

    with subtests.test(
        "petsc lu through an external package does, its own lu does not"
    ):
        assert get_backend("PETSC", ("preonly", "lu", "mumps"))._is_factoring_saddle()
        assert not get_backend(
            "PETSC", ("preonly", "lu", "petsc")
        )._is_factoring_saddle()
        assert not get_backend("PETSC", ("cg", "lu", "mumps"))._is_factoring_saddle()


def test_Backend__describe(subtests):
    with subtests.test("is the solver type"):
        assert get_backend("CG")._describe() == "CG"

    with subtests.test("for petsc names its options"):
        backend = get_backend("PETSC", ("preonly", "lu", "mumps"))
        assert backend._describe() == "petsc (preonly, lu, mumps)"


def test_Backend_check_saddle_point(subtests):
    with subtests.test("accepts a factoring backend on a saddle point"):
        get_backend("SCIPY").check_saddle_point(lambda: True)

    with subtests.test("accepts any backend off a saddle point"):
        get_backend("CG").check_saddle_point(lambda: False)

    with subtests.test("rejects an iterative backend on a saddle point"):
        with pytest.raises(ValueError, match="saddle point"):
            get_backend("CG").check_saddle_point(lambda: True)


def test_Backend__get_x0(subtests):
    with subtests.test("pads a short x0 with zeros"):
        backend = get_backend("CG", x0=np.array([1.0, 2.0]))
        assert np.array_equal(backend._get_x0(4), [1.0, 2.0, 0.0, 0.0])

    with subtests.test("with no x0 is zeros"):
        assert np.array_equal(get_backend("CG")._get_x0(3), [0.0, 0.0, 0.0])

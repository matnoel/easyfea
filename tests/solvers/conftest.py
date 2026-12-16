# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""The 4 × 4 tridiagonal system, its right-hand side and backends; the identity problem and a quadratic one; the cracked plate over the ranks."""

import numpy as np
import pytest
from scipy import sparse

from easyfea.solvers._backends import get_backend
from easyfea.solvers._constraints import Constraints
from easyfea.solvers._problem_protocol import _Problem
from easyfea.solvers._system import System

# A = tridiag(-1, 2, -1) of size 4
A = sparse.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(4, 4), format="csr")


@pytest.fixture
def a() -> sparse.csr_matrix:
    return A.copy()


@pytest.fixture
def rhs() -> np.ndarray:
    return np.array([1.0, 0.0, 0.0, 1.0])


@pytest.fixture
def scipy_backend():
    return get_backend("SCIPY")


@pytest.fixture
def petsc_backend(petsc):
    return get_backend("PETSC", ("preonly", "lu", "petsc"))


@pytest.fixture
def no_constraints() -> Constraints:
    return Constraints(np.empty(0, dtype=int), np.empty(0))


class _Identity:
    """The smallest problem: A = I, b = 1."""

    system = System()
    comm = None

    def assemble_system(self, x):
        return sparse.identity(x.size, format="csr"), np.ones(x.size)

    def get_constraints(self, x):
        return Constraints(np.empty(0, dtype=int), np.empty(0))


@pytest.fixture
def problem() -> _Problem:
    return _Identity()  # type: ignore[return-value]


class _Quadratic:
    """A = I, b = target - x: Newton reaches the target in one iteration."""

    system = System()
    comm = None

    def __init__(self, target: np.ndarray):
        self.target = target

    def assemble_system(self, x):
        return sparse.identity(x.size, format="csr"), self.target - x

    def get_constraints(self, x):
        return Constraints(np.empty(0, dtype=int), np.empty(0))


@pytest.fixture
def quadratic_problem() -> _Problem:
    return _Quadratic(np.array([1.0, 2.0, 3.0]))  # type: ignore[return-value]


@pytest.fixture
def order_mesh():
    """The cracked plate of order 1, partitioned over the ranks by the mesh."""
    from tests._ranks import order_mesh as _order_mesh

    return _order_mesh(1)

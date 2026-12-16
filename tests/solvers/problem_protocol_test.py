# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""The `_Problem` protocol: what a problem must provide."""

import numpy as np

from easyfea.solvers._system import System


def test__Problem_system(problem):
    """A plain class satisfies the protocol through its attributes."""
    assert isinstance(problem.system, System)


def test__Problem_comm(problem):
    assert problem.comm is None


def test__Problem_assemble_system(problem):
    A, b = problem.assemble_system(np.zeros(3))
    assert A.shape == (3, 3) and b.shape == (3,)
    assert np.allclose(A.toarray(), np.eye(3))
    assert np.allclose(b, np.ones(3))


def test__Problem_get_constraints(problem):
    constraints = problem.get_constraints(np.zeros(3))
    assert constraints.known_dofs.size == 0

# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import numpy as np
import pytest

from easyfea.solvers import Newton
from easyfea.solvers._newton import NotConvergedError, NonlinearStrategy


def test_NotConvergedError():
    assert issubclass(NotConvergedError, AssertionError)
    with pytest.raises(NotConvergedError, match="did not converge"):
        raise NotConvergedError("Newton did not converge in 2 iterations.")


def test_Newton(subtests):
    with subtests.test("checks its parameters"):
        with pytest.raises(AssertionError, match="> 1"):
            Newton(max_iter=1)
        with pytest.raises(AssertionError, match=r"\]0, 1\["):
            Newton(abs_tol=2.0)

    with subtests.test("defaults to PETSc SNES's tolerances"):
        newton = Newton()
        assert newton.abs_tol == 1e-50
        assert newton.rel_tol == 1e-8
        assert newton.inc_tol == 1e-8
        assert newton.max_iter == 50

    with subtests.test("keeps its parameters"):
        newton = Newton(
            abs_tol=1e-8, rel_tol=1e-9, inc_tol=1e-10, max_iter=5, verbosity=False
        )
        assert newton.abs_tol == 1e-8
        assert newton.rel_tol == 1e-9
        assert newton.inc_tol == 1e-10
        assert newton.max_iter == 5
        assert not newton.verbosity


def test_NonlinearStrategy(quadratic_problem, problem, scipy_backend, subtests):
    with subtests.test("Newton solves a problem from x0"):
        strategy: NonlinearStrategy = Newton(verbosity=False)
        x, norms = strategy(quadratic_problem, scipy_backend, np.zeros(3))

        assert np.allclose(x, [1.0, 2.0, 3.0])
        assert norms[-1] == pytest.approx(0.0)

    with subtests.test("Newton raises when it does not converge"):
        with pytest.raises(NotConvergedError, match="did not converge"):
            Newton(max_iter=2, verbosity=False)(problem, scipy_backend, np.zeros(3))

# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import numpy as np
import pytest

from easyfea.simulations import time_schemes

from tests._checks import rel_error

hyperbolic = time_schemes.hyperbolic

DT = 0.1


def test_Midpoint(subtests):
    with subtests.test("integrates u, v and a, solves for u"):
        scheme = hyperbolic.Midpoint(DT)

        assert scheme.roles == ("u", "v", "a")
        assert scheme.solves_for == "u"

    with subtests.test("keeps dt"):
        assert hyperbolic.Midpoint(0.25).dt == 0.25

    for dt in (0.0, -1.0):
        with subtests.test("rejects a dt that is not strictly positive", dt=dt):
            with pytest.raises(Exception):
                hyperbolic.Midpoint(dt)


def test_Midpoint_evaluate_t(subtests):
    with subtests.test("evaluates t by averaging n and n+1"):
        u_tn, v_tn, a_tn, u_tnp1 = np.random.default_rng(0).standard_normal((4, 6))

        u_t, v_t, a_t = hyperbolic.Midpoint(DT).evaluate_t(u_tnp1, u_tn, v_tn, a_tn)

        v_tnp1 = 2 / DT * (u_tnp1 - u_tn) - v_tn
        a_tnp1 = 2 / DT * (v_tnp1 - v_tn) - a_tn
        assert rel_error(u_t, (u_tn + u_tnp1) / 2) < 1e-14
        assert rel_error(v_t, (v_tn + v_tnp1) / 2) < 1e-14
        assert rel_error(a_t, (a_tn + a_tnp1) / 2) < 1e-14


def test_Midpoint_evaluate_tnp1(subtests):
    u_tn, v_tn, a_tn, x = np.random.default_rng(1).standard_normal((4, 6))

    with subtests.test("differences the step with the midpoint rule"):
        u, v, a = hyperbolic.Midpoint(DT).evaluate_tnp1(x, u_tn, v_tn, a_tn)

        assert u is x
        # the mean speed over the step is the finite difference of u
        assert rel_error((v + v_tn) / 2, (x - u_tn) / DT) < 1e-12
        # and the mean acceleration is the finite difference of v
        assert rel_error((a + a_tn) / 2, (v - v_tn) / DT) < 1e-12

    with subtests.test("keeps a constant motion"):
        u, v, a = hyperbolic.Midpoint(DT).evaluate_tnp1(
            u_tn + DT * v_tn, u_tn, v_tn, np.zeros(6)
        )

        assert rel_error(v, v_tn) < 1e-12 and np.allclose(a, 0.0, atol=1e-12)

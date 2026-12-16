# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""`EulerExplicit`: forward Euler, a the unknown, u and v advanced from step n."""

import numpy as np

from easyfea import time_schemes

from tests._checks import rel_error

hyperbolic = time_schemes.hyperbolic

DT = 0.1


def test_euler_explicit(subtests):
    scheme = hyperbolic.EulerExplicit(DT)
    u_tn, v_tn, a_tn, a = np.random.default_rng(0).standard_normal((4, 6))

    with subtests.test("solves for a"):
        assert scheme.unknown == "a"

    with subtests.test("evaluates t at the state at n with the unknown acceleration"):
        u_t, v_t, a_t = scheme.evaluate_t(a, u_tn, v_tn, a_tn)

        assert np.array_equal(u_t, u_tn)
        assert np.array_equal(v_t, v_tn)
        assert np.array_equal(a_t, a)

    with subtests.test("advances u and v at n+1"):
        u, v, a_tnp1 = scheme.evaluate_tnp1(a, u_tn, v_tn, a_tn)

        assert rel_error(u, u_tn + DT * v_tn) < 1e-14
        assert rel_error(v, v_tn + DT * a) < 1e-14
        assert np.array_equal(a_tnp1, a)

    with subtests.test("puts only the mass on the left"):
        assert scheme.coefs == (0.0, 0.0, 1.0)

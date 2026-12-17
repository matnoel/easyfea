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
BETA, GAMMA = 0.25, 0.5
"""of the default Newmark"""


def test_Newmark(subtests):
    with subtests.test("integrates u, v and a, solves for u"):
        scheme = hyperbolic.Newmark(DT)

        assert scheme.roles == ("u", "v", "a")
        assert scheme.solves_for == "u"

    with subtests.test("is the average acceleration by default"):
        scheme = hyperbolic.Newmark(DT)

        assert (scheme.beta, scheme.gamma) == (BETA, GAMMA)

    with subtests.test("keeps dt, beta and gamma"):
        scheme = hyperbolic.Newmark(0.25, 1 / 6, 0.0)

        assert (scheme.dt, scheme.beta, scheme.gamma) == (0.25, 1 / 6, 0.0)

    for kwargs in ({"beta": 0.0}, {"beta": -1.0}, {"gamma": -0.5}):
        with subtests.test("rejects beta <= 0 and gamma < 0", **kwargs):
            with pytest.raises(Exception):
                hyperbolic.Newmark(DT, **kwargs)


def test_Newmark_evaluate_t(subtests):
    u_tn, v_tn, a_tn, x = np.random.default_rng(1).standard_normal((4, 6))

    for beta, gamma in ((BETA, GAMMA), (1 / 6, 1 / 2), (1 / 4, 1.0)):
        with subtests.test("is the evaluation at n+1", beta=beta, gamma=gamma):
            scheme = hyperbolic.Newmark(DT, beta, gamma)

            for t, tnp1 in zip(
                scheme.evaluate_t(x, u_tn, v_tn, a_tn),
                scheme.evaluate_tnp1(x, u_tn, v_tn, a_tn),
            ):
                assert np.array_equal(t, tnp1)


def test_Newmark_evaluate_tnp1(subtests):
    with subtests.test("evaluates n+1 with the corrector"):
        u_tn, v_tn, a_tn, u_tnp1 = np.random.default_rng(0).standard_normal((4, 6))

        u, speed, accel = hyperbolic.Newmark(DT).evaluate_tnp1(u_tnp1, u_tn, v_tn, a_tn)

        predictor = u_tn + DT * v_tn + DT**2 / 2 * (1 - 2 * BETA) * a_tn
        expected_a = (u_tnp1 - predictor) / (BETA * DT**2)
        assert u is u_tnp1
        assert rel_error(accel, expected_a) < 1e-12
        expected_v = v_tn + DT * ((1 - GAMMA) * a_tn + GAMMA * expected_a)
        assert rel_error(speed, expected_v) < 1e-12

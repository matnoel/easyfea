# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""`EulerImplicit`: backward Euler, u the unknown, v and a by finite differences."""

import numpy as np
import pytest

from easyfea import time_schemes

from tests._checks import rel_error

hyperbolic = time_schemes.hyperbolic

DT = 0.1


def test_euler_implicit(subtests):
    scheme = hyperbolic.EulerImplicit(DT)
    u_tn, v_tn, a_tn, u_tnp1 = np.random.default_rng(0).standard_normal((4, 6))

    with subtests.test("solves for u"):
        assert scheme.unknown == "u"

    with subtests.test("differences the step"):
        u, v, a = scheme.evaluate_tnp1(u_tnp1, u_tn, v_tn, a_tn)

        v_expected = (u_tnp1 - u_tn) / DT
        assert rel_error(u, u_tnp1) < 1e-14
        assert rel_error(v, v_expected) < 1e-14
        assert rel_error(a, (v_expected - v_tn) / DT) < 1e-14

    with subtests.test("evaluates the equation at the end of the step"):
        for t, tnp1 in zip(
            scheme.evaluate_t(u_tnp1, u_tn, v_tn, a_tn),
            scheme.evaluate_tnp1(u_tnp1, u_tn, v_tn, a_tn),
        ):
            assert np.array_equal(t, tnp1)

    with subtests.test("coefs"):
        assert scheme.coefs == pytest.approx((1.0, 1 / DT, 1 / DT**2))

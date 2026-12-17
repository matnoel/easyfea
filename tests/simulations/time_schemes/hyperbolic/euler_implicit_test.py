# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""`EulerImplicit`: backward Euler, u the unknown, v and a by finite differences."""

import numpy as np
import pytest

from easyfea.simulations import time_schemes

from tests._checks import rel_error

hyperbolic = time_schemes.hyperbolic

DT = 0.1


def test_EulerImplicit(subtests):
    with subtests.test("integrates u, v and a"):
        assert hyperbolic.EulerImplicit(DT).roles == ("u", "v", "a")

    with subtests.test("solves for u"):
        assert hyperbolic.EulerImplicit(DT).solves_for == "u"

    with subtests.test("keeps dt"):
        assert hyperbolic.EulerImplicit(0.25).dt == 0.25

    for dt in (0.0, -1.0):
        with subtests.test("rejects a dt that is not strictly positive", dt=dt):
            with pytest.raises(Exception):
                hyperbolic.EulerImplicit(dt)


def test_EulerImplicit_evaluate_t(subtests):
    with subtests.test("evaluates the equation at the end of the step"):
        u_tn, v_tn, a_tn, x = np.random.default_rng(1).standard_normal((4, 6))
        scheme = hyperbolic.EulerImplicit(DT)

        for t, tnp1 in zip(
            scheme.evaluate_t(x, u_tn, v_tn, a_tn),
            scheme.evaluate_tnp1(x, u_tn, v_tn, a_tn),
        ):
            assert np.array_equal(t, tnp1)


def test_EulerImplicit_evaluate_tnp1(subtests):
    with subtests.test("differences the step"):
        u_tn, v_tn, a_tn, u_tnp1 = np.random.default_rng(0).standard_normal((4, 6))

        u, v, a = hyperbolic.EulerImplicit(DT).evaluate_tnp1(u_tnp1, u_tn, v_tn, a_tn)

        v_expected = (u_tnp1 - u_tn) / DT
        assert rel_error(u, u_tnp1) < 1e-14
        assert rel_error(v, v_expected) < 1e-14
        assert rel_error(a, (v_expected - v_tn) / DT) < 1e-14

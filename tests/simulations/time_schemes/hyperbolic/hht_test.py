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


def test_HHT(subtests):
    with subtests.test("integrates u, v and a, solves for u"):
        scheme = hyperbolic.HHT(DT)

        assert scheme.roles == ("u", "v", "a")
        assert scheme.solves_for == "u"

    with subtests.test("keeps dt and alpha, 1/6 by default"):
        assert hyperbolic.HHT(DT).alpha == 1 / 6
        assert hyperbolic.HHT(0.25, 0.1).dt == 0.25

    for alpha in (0.0, 1 / 3):
        with subtests.test("accepts the ends of [0, 1/3]", alpha=alpha):
            assert hyperbolic.HHT(DT, alpha).alpha == alpha

    for alpha in (-0.1, 0.4):
        with subtests.test("rejects an alpha outside [0, 1/3]", alpha=alpha):
            with pytest.raises(Exception):
                hyperbolic.HHT(DT, alpha)

    def spectral_radius(scheme: hyperbolic._Hyperbolic, omega: float) -> float:
        """Spectral radius of `scheme`'s step on the undamped spring ``a + omega² u = 0``."""

        def step(u_tn: float, v_tn: float, a_tn: float) -> np.ndarray:
            state = [np.array([value]) for value in (u_tn, v_tn, a_tn)]
            residual = lambda x: sum(  # noqa: E731
                c * f for c, f in zip((omega**2, 0, 1), scheme.evaluate_t(x, *state))
            )
            r0, r1 = residual(np.zeros(1)), residual(np.ones(1))
            x = -r0 / (r1 - r0)
            return np.concatenate(scheme.evaluate_tnp1(x, *state))

        amplification = np.column_stack([step(*row) for row in np.eye(3)])
        return float(np.abs(np.linalg.eigvals(amplification)).max())

    with subtests.test("damps the high frequencies"):
        omega = 1000 / DT

        assert spectral_radius(hyperbolic.Newmark(DT), omega) > 1 - 1e-9
        assert spectral_radius(hyperbolic.HHT(DT, alpha=1 / 6), omega) < 0.9


def test_HHT_evaluate_t(subtests):
    with subtests.test("shifts the displacement only"):
        alpha = 0.2
        scheme = hyperbolic.HHT(DT, alpha=alpha)
        u_tn, v_tn, a_tn, u_tnp1 = np.random.default_rng(0).standard_normal((4, 6))

        u_t, v_t, a_t = scheme.evaluate_t(u_tnp1, u_tn, v_tn, a_tn)
        _, v_tnp1, a_tnp1 = scheme.evaluate_tnp1(u_tnp1, u_tn, v_tn, a_tn)

        assert rel_error(u_t, (1 - alpha) * u_tnp1 + alpha * u_tn) < 1e-14
        assert np.array_equal(v_t, v_tnp1) and np.array_equal(a_t, a_tnp1)


def test_HHT_beta(subtests):
    for alpha in (0.0, 1 / 6, 1 / 3):
        with subtests.test("is (1 + alpha)² / 4", alpha=alpha):
            assert hyperbolic.HHT(DT, alpha).beta == pytest.approx((1 + alpha) ** 2 / 4)

    with subtests.test("is the average acceleration's 1/4 for alpha 0"):
        assert hyperbolic.HHT(DT, 0.0).beta == hyperbolic.Newmark(DT).beta

    with subtests.test("follows alpha"):
        scheme = hyperbolic.HHT(DT, 0.1)
        scheme.alpha = 0.2

        assert scheme.beta == pytest.approx(0.36)


def test_HHT_gamma(subtests):
    for alpha in (0.0, 1 / 6, 1 / 3):
        with subtests.test("is 1/2 + alpha", alpha=alpha):
            assert hyperbolic.HHT(DT, alpha).gamma == pytest.approx(0.5 + alpha)

    with subtests.test("is the average acceleration's 1/2 for alpha 0"):
        assert hyperbolic.HHT(DT, 0.0).gamma == hyperbolic.Newmark(DT).gamma

    with subtests.test("follows alpha"):
        scheme = hyperbolic.HHT(DT, 0.1)
        scheme.alpha = 0.2

        assert scheme.gamma == pytest.approx(0.7)


def test_HHT_evaluate_tnp1(subtests):
    u_tn, v_tn, a_tn, x = np.random.default_rng(2).standard_normal((4, 6))

    for alpha in (0.0, 0.1, 1 / 3):
        with subtests.test("is Newmark's update with beta and gamma", alpha=alpha):
            scheme = hyperbolic.HHT(DT, alpha)
            newmark = hyperbolic.Newmark(DT, scheme.beta, scheme.gamma)

            for hht, ref in zip(
                scheme.evaluate_tnp1(x, u_tn, v_tn, a_tn),
                newmark.evaluate_tnp1(x, u_tn, v_tn, a_tn),
            ):
                assert rel_error(hht, ref) < 1e-14

    with subtests.test("leaves the unknown unshifted"):
        u, _, _ = hyperbolic.HHT(DT, 0.2).evaluate_tnp1(x, u_tn, v_tn, a_tn)

        assert u is x

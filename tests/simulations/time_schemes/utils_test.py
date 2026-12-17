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
ALPHA_HHT = 1 / 6
BETA_HHT, GAMMA_HHT = (1 + ALPHA_HHT) ** 2 / 4, 0.5 + ALPHA_HHT


def test__TimeScheme(schemes, subtests):
    with subtests.test("is abstract"):
        with pytest.raises(TypeError):
            time_schemes._TimeScheme()

    with subtests.test("is equal to a scheme of the same type and parameters"):
        assert time_schemes.Parabolic(DT, 0.5) == time_schemes.Parabolic(DT, 0.5)
        assert time_schemes.Elliptic() == time_schemes.Elliptic()
        assert time_schemes.Parabolic(DT, 0.5) != time_schemes.Parabolic(2 * DT, 0.5)
        assert time_schemes.Parabolic(DT, 1.0) != hyperbolic.Newmark(DT)

    with subtests.test("is not hashable, its parameters can change"):
        with pytest.raises(TypeError):
            hash(time_schemes.Elliptic())

    with subtests.test("prints its parameters"):
        assert repr(time_schemes.Parabolic(DT, 0.5)) == f"Parabolic(dt={DT}, alpha=0.5)"
        assert repr(time_schemes.Elliptic()) == "Elliptic()"

    with subtests.test("solves for one of the roles it integrates"):
        for scheme in schemes:
            assert scheme.solves_for in scheme.roles


def test__TimeScheme_evaluate_t(schemes, subtests):
    u_tn, v_tn, a_tn, x = np.random.default_rng(0).standard_normal((4, 5))

    for scheme in schemes:
        with subtests.test(
            "gives u, v and a, None for a role not integrated",
            scheme=type(scheme).__name__,
        ):
            fields = scheme.evaluate_t(x, u_tn, v_tn, a_tn)

            assert len(fields) == 3
            for role, field in zip("uva", fields):
                assert (field is not None) == (role in scheme.roles)


def test__TimeScheme_evaluate_tnp1(schemes, subtests):
    u_tn, v_tn, a_tn, x = np.random.default_rng(1).standard_normal((4, 5))

    for scheme in schemes:
        with subtests.test(
            "gives u, v and a, None for a role not integrated",
            scheme=type(scheme).__name__,
        ):
            fields = scheme.evaluate_tnp1(x, u_tn, v_tn, a_tn)

            assert len(fields) == 3
            for role, field in zip("uva", fields):
                assert (field is not None) == (role in scheme.roles)


def test_Elliptic(subtests):
    scheme = time_schemes.Elliptic()

    with subtests.test("integrates and solves for u alone"):
        assert scheme.roles == ("u",)
        assert scheme.solves_for == "u"

    with subtests.test("is K u = F: the coefficients are (1, 0, 0)"):
        assert scheme.coefs == (1.0, 0.0, 0.0)

    with subtests.test("takes the end-of-step load"):
        f_tn, f_tnp1 = np.array([1.0, 2.0]), np.array([5.0, -3.0])

        assert np.array_equal(scheme.evaluate_load(f_tn, f_tnp1), f_tnp1)


def test_Elliptic_evaluate_t(subtests):
    x = np.arange(3.0)

    with subtests.test("gives the unknown alone"):
        assert time_schemes.Elliptic().evaluate_t(x, 0, 0, 0) == (x, None, None)

    with subtests.test("ignores the state at n"):
        u_tn = np.full(3, 7.0)

        u_t, v_t, a_t = time_schemes.Elliptic().evaluate_t(x, u_tn, u_tn, u_tn)

        assert np.array_equal(u_t, x) and v_t is None and a_t is None


def test_Elliptic_evaluate_tnp1(subtests):
    x = np.arange(3.0)

    with subtests.test("gives the unknown alone"):
        assert time_schemes.Elliptic().evaluate_tnp1(x, 0, 0, 0) == (x, None, None)

    with subtests.test("is the evaluation point"):
        scheme = time_schemes.Elliptic()

        assert scheme.evaluate_tnp1(x, 1, 2, 3) == scheme.evaluate_t(x, 1, 2, 3)


def test_Parabolic(subtests):
    with subtests.test("integrates u and v, solves for u"):
        scheme = time_schemes.Parabolic(DT)

        assert scheme.roles == ("u", "v")
        assert scheme.solves_for == "u"

    with subtests.test("is Crank-Nicolson by default"):
        assert time_schemes.Parabolic(DT).alpha == 0.5

    with subtests.test("keeps dt and alpha"):
        scheme = time_schemes.Parabolic(0.25, 1.0)

        assert scheme.dt == 0.25 and scheme.alpha == 1.0

    for dt in (0.0, -1.0):
        with subtests.test("rejects a dt that is not strictly positive", dt=dt):
            with pytest.raises(Exception):
                time_schemes.Parabolic(dt)

    for alpha in (0.0, 1.5):
        with subtests.test("rejects an alpha outside ]0, 1]", alpha=alpha):
            with pytest.raises(Exception):
                time_schemes.Parabolic(DT, alpha)


def test_Parabolic_evaluate_t(subtests):
    u_tn, v_tn, a_tn, x = np.random.default_rng(0).standard_normal((4, 6))

    with subtests.test("is the evaluation at n+1"):
        scheme = time_schemes.Parabolic(DT, 0.7)

        assert scheme.evaluate_t(x, u_tn, v_tn, a_tn)[0] is x
        for t, tnp1 in zip(
            scheme.evaluate_t(x, u_tn, v_tn, a_tn),
            scheme.evaluate_tnp1(x, u_tn, v_tn, a_tn),
        ):
            assert t is None or np.array_equal(t, tnp1)

    with subtests.test("leaves the acceleration out"):
        assert time_schemes.Parabolic(DT).evaluate_t(x, u_tn, v_tn, a_tn)[2] is None


def test_Parabolic_evaluate_tnp1(subtests):
    u_tn, v_tn, a_tn, x = np.random.default_rng(1).standard_normal((4, 6))

    for alpha in (1.0, 0.5, 0.2):
        with subtests.test("steps u with v at n + alpha", alpha=alpha):
            u, v, a = time_schemes.Parabolic(DT, alpha).evaluate_tnp1(
                x, u_tn, v_tn, a_tn
            )

            assert u is x and a is None
            # u_tnp1 = u_tn + dt ((1 - alpha) v_tn + alpha v_tnp1)
            assert rel_error(u_tn + DT * ((1 - alpha) * v_tn + alpha * v), x) < 1e-12

    with subtests.test("is the backward difference for alpha 1"):
        _, v, _ = time_schemes.Parabolic(DT, 1.0).evaluate_tnp1(x, u_tn, v_tn, a_tn)

        assert rel_error(v, (x - u_tn) / DT) < 1e-14


def test__TimeScheme_evaluate_load(subtests):
    """Each scheme and the share of the end-of-step load its evaluation point takes."""
    shares = {
        "elliptic": (time_schemes.Elliptic(), 1),
        "parabolic": (time_schemes.Parabolic(DT), 1),
        "newmark": (hyperbolic.Newmark(DT), 1),
        "hht": (hyperbolic.HHT(DT, alpha=ALPHA_HHT), 1 - ALPHA_HHT),
        "midpoint": (hyperbolic.Midpoint(DT), 0.5),
        "euler_implicit": (hyperbolic.EulerImplicit(DT), 1),
        "euler_explicit": (hyperbolic.EulerExplicit(DT), 0),
    }
    f_tn, f_tnp1 = np.array([1.0, 2.0]), np.array([5.0, -3.0])
    for name, (scheme, share) in shares.items():
        with subtests.test(
            "blends the step loads like its evaluation point", scheme=name
        ):
            load = scheme.evaluate_load(f_tn, f_tnp1)

            assert np.allclose(load, share * f_tnp1 + (1 - share) * f_tn, rtol=1e-14)


def test__TimeScheme_coefs(subtests):
    coefs = {
        "parabolic": (time_schemes.Parabolic, {"alpha": 0.5}, (1, 1 / (0.5 * DT), 0)),
        "newmark": (
            hyperbolic.Newmark,
            {},
            (1, GAMMA / (BETA * DT), 1 / (BETA * DT**2)),
        ),
        "hht": (
            hyperbolic.HHT,
            {"alpha": ALPHA_HHT},
            (1 - ALPHA_HHT, GAMMA_HHT / (BETA_HHT * DT), 1 / (BETA_HHT * DT**2)),
        ),
        "midpoint": (hyperbolic.Midpoint, {}, (0.5, 1 / DT, 2 / DT**2)),
        "euler_implicit": (hyperbolic.EulerImplicit, {}, (1, 1 / DT, 1 / DT**2)),
        "euler_explicit": (hyperbolic.EulerExplicit, {}, (0, 0, 1)),
    }
    for name, (scheme, params, expected) in coefs.items():
        with subtests.test("are the chain-rule factors", scheme=name):
            assert np.allclose(scheme(DT, **params).coefs, expected, rtol=1e-14)

# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import numpy as np

from easyfea import time_schemes

hyperbolic = time_schemes.hyperbolic

DT = 0.1
BETA, GAMMA = 0.25, 0.5
"""of the default Newmark"""
ALPHA_HHT = 1 / 6
BETA_HHT, GAMMA_HHT = (1 + ALPHA_HHT) ** 2 / 4, 0.5 + ALPHA_HHT


def test__time_scheme_evaluate_t(subtests):
    x = np.arange(3.0)

    with subtests.test("the elliptic scheme gives the unknown alone"):
        assert time_schemes.Elliptic().evaluate_t(x, 0, 0, 0) == (x, None, None)


def test__time_scheme_evaluate_tnp1(subtests):
    with subtests.test("the elliptic scheme leaves v and a"):
        assert time_schemes.Elliptic().evaluate_tnp1(np.zeros(1), 0, 0, 0)[1:] == (
            None,
            None,
        )


def test__time_scheme_evaluate_load(subtests):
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


def test__time_scheme_coefs(subtests):
    coefs = {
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


def test_parabolic_coefs(subtests):
    with subtests.test("of the alpha scheme", alpha=0.5):
        assert time_schemes.Parabolic(DT, alpha=0.5).coefs == (1, 1 / (0.5 * DT), 0)

# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import numpy as np
import pytest

from easyfea.models.mechanics.inelastic.yield_surfaces import (
    DruckerPrager,
    Hill,
    VonMises,
)

SIGMA_Y = 250.0
SIG = np.random.default_rng(0).normal(0.0, 200.0, 6)
UNIAXIAL = np.array([1.0, 0, 0, 0, 0, 0])
HILL = Hill(SIGMA_Y, F=0.7, G=0.4, H=0.6, L=1.8, M=1.2, N=1.4)
SURFACES = {
    "VonMises": (VonMises, ()),
    "Hill": (Hill, ()),
    "DruckerPrager": (DruckerPrager, (0.2,)),
}
"""Surface subclass and its arguments after sigma_y."""


def test_Surface(jax, subtests):
    # the protocol: `__call__(sig, R)` and a positive sigma_y, whatever the surface
    for name, (surface, args) in SURFACES.items():
        with subtests.test("is minus sigma_y minus R at zero stress", surface=name):
            f = surface(SIGMA_Y, *args)
            assert np.isclose(f(np.zeros(6), 10.0), -SIGMA_Y - 10.0)
        with subtests.test("rejects a non-positive sigma_y", surface=name):
            with pytest.raises(AssertionError, match="sigma_y must be > 0"):
                surface(0.0, *args)


def test_VonMises(jax, subtests):
    with subtests.test("yields uniaxially at sigma_y"):
        f = VonMises(SIGMA_Y)(1.2 * SIGMA_Y * UNIAXIAL, 0.0)
        assert np.isclose(f, 0.2 * SIGMA_Y)


def test_Hill(jax, subtests):
    with subtests.test("defaults to von Mises"):
        assert np.isclose(Hill(SIGMA_Y)(SIG, 10.0), VonMises(SIGMA_Y)(SIG, 10.0))
    with subtests.test("yields uniaxially at sigma_y / sqrt(G + H)"):
        sig = 1.2 * SIGMA_Y / np.sqrt(0.4 + 0.6) * UNIAXIAL
        assert np.isclose(HILL(sig, 0.0), 0.2 * SIGMA_Y)


def test_Hill_P(jax, subtests):
    P = HILL.P
    with subtests.test("is symmetric and deviatoric"):
        assert np.array_equal(P, P.T)
        assert np.allclose(P @ [1, 1, 1, 0, 0, 0], 0.0)
    with subtests.test("holds the shear coefficients on its diagonal"):
        assert np.array_equal(np.diag(P)[3:], [1.8, 1.2, 1.4])


def test_DruckerPrager(jax, subtests):
    eta = 0.2
    with subtests.test("shifts von Mises by eta trace"):
        expected = VonMises(SIGMA_Y)(SIG, 10.0) + eta * SIG[:3].sum()
        assert np.isclose(DruckerPrager(SIGMA_Y, eta)(SIG, 10.0), expected)

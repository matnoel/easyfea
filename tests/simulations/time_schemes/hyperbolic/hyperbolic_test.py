# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""`_Hyperbolic` carries a strictly positive `dt` and the roles u, v, a."""

import pytest

from easyfea.simulations import time_schemes

hyperbolic = time_schemes.hyperbolic


def test__Hyperbolic(subtests):
    with subtests.test("integrates the three roles"):
        assert hyperbolic._Hyperbolic.roles == ("u", "v", "a")

    with subtests.test("keeps dt"):
        assert hyperbolic.EulerImplicit(0.25).dt == 0.25

    for dt in (0.0, -1.0):
        with subtests.test("rejects a dt that is not strictly positive", dt=dt):
            with pytest.raises(Exception):
                hyperbolic.EulerImplicit(dt)

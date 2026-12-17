# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import pytest

from easyfea.simulations import time_schemes


@pytest.fixture
def schemes() -> list[time_schemes._TimeScheme]:
    """One of every time scheme, with its default parameters and `dt = 0.1`."""
    dt = 0.1
    return [
        time_schemes.Elliptic(),
        time_schemes.Parabolic(dt),
        time_schemes.hyperbolic.Newmark(dt),
        time_schemes.hyperbolic.HHT(dt),
        time_schemes.hyperbolic.Midpoint(dt),
        time_schemes.hyperbolic.EulerImplicit(dt),
        time_schemes.hyperbolic.EulerExplicit(dt),
    ]

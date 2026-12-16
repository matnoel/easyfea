# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Checks of the scalar simulation tests: closed forms. Builds no mesh and no simulation."""

import numpy as np


def slab_temperature(x: np.ndarray, L: float, T0: float, TL: float) -> np.ndarray:
    """Steady temperature of a slab held at T0 on x=0 and TL on x=L, insulated elsewhere."""
    return T0 + (TL - T0) * x / L

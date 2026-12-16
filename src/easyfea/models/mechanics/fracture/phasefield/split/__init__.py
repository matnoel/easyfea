# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Splits of the undamaged elastic energy density into tensile and compressive parts."""

from ._split import SplitResponse, _InPlaneSplit, _Split
from ._isotropic import Amor, Bourdin, Miehe, MieheStress
from ._spectral import He, SpectralStrain, SpectralStress, Zhang

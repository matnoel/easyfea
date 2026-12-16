# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Beam model: the beam element, its section and the structure the simulation assembles."""

from ._beam import _Beam, Isotropic
from ._beam_formulation import _BeamFormulation
from .euler_bernoulli import EulerBernoulli
from .timoshenko import Timoshenko

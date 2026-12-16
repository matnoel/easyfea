# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Simulations of continuum mechanics."""

from ._inelastic import Inelastic
from ._elastic import Elastic
from ._hyperelastic import Hyperelastic
from ._incompressible_hyperelastic import IncompressibleHyperelastic
from . import structural
from . import fracture

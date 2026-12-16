# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Constitutive laws of continuum mechanics."""

from . import elastic
from . import hyperelastic
from . import inelastic
from . import structural
from . import fracture
from ._pmat import get_pmat, apply_pmat

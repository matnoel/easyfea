# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

from typing import Callable

from easyfea.fem import ElemType, Mesh

MeshOf = Callable[[ElemType], Mesh]

MEASURES = {1: 1.0, 2: 2.0, 3: 4.0}
"""of `mesh_of` (conftest): unit line on x, 2 × 1 rectangle, 2 × 1 × 2 box"""

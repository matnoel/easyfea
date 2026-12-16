# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""The incompressible simulation the ranks module builds."""

from easyfea import Mesh, models, simulations


def incompressible(
    mesh: Mesh, K: float = 1.0
) -> simulations.mechanics.IncompressibleHyperelastic:
    """NeoHookean (`K` = μ/2) u/p simulation of `mesh`."""
    material = models.mechanics.hyperelastic.NeoHookean(K)
    return simulations.mechanics.IncompressibleHyperelastic(mesh, material)

# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import pytest

from easyfea import ElemType, models, simulations


@pytest.fixture
def heat(construct_mesh) -> simulations.scalar.Heat:
    """The slab [0, 4] × [0, 1] of 4 QUAD4, k = c = 1, held at 10 on x = 0 and 40 on x = 4: unsolved."""
    mesh = construct_mesh(ElemType.QUAD4, num_cells=(4, 1))
    simu = simulations.scalar.Heat(mesh, models.scalar.Heat(1.0, 1.0))
    nodes_x0 = mesh.get_nodes_where(lambda x, y, z: x == 0)
    nodes_xl = mesh.get_nodes_where(lambda x, y, z: x == 4)
    simu.add_dirichlet(nodes_x0, [10.0], ["t"])
    simu.add_dirichlet(nodes_xl, [40.0], ["t"])
    return simu

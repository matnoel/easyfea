# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

from typing import Callable

import numpy as np
import pytest

from easyfea import ElemType, Mesh
from easyfea.fem import Kinematics

from tests._checks import affine, mandel
from tests.models._checks import GRAD_U, AffineKinematics


@pytest.fixture
def affine_kinematics(
    construct_mesh: Callable[..., Mesh],
) -> Callable[..., AffineKinematics]:
    """`affine_kinematics(dim, ne=1, scale=1.0, grad_u=GRAD_U)`: `ne` QUAD4 / HEXA8 unit elements in a row, displaced by the affine `u = scale·grad_u[:dim, :dim]·x`."""

    def construct(
        dim: int,
        ne: int = 1,
        scale: float = 1.0,
        grad_u: np.ndarray = GRAD_U,
    ) -> AffineKinematics:
        if dim == 2:
            mesh = construct_mesh(ElemType.QUAD4, num_cells=(ne, 1))
        else:
            mesh = construct_mesh(ElemType.HEXA8, num_cells=(ne, 1, 1))
        G = np.zeros((3, 3))
        G[:dim, :dim] = scale * np.asarray(grad_u)[:dim, :dim]
        u = affine(mesh.coord, G[:dim, :dim])
        return AffineKinematics(
            Kinematics(mesh.group_elem, u), mandel(G, dim), np.eye(3) + G
        )

    return construct

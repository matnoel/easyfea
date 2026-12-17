# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""A smooth synthetic image and its rigid translation by (UX, UY) pixels: the exact displacement is known, recovered to the spline interpolation and the finite-difference image gradient, ~3e-3. Its mesh, images and DIC analyses."""

from typing import Callable

import numpy as np
import pytest

from easyfea import ElemType, Mesh
from easyfea.geoms import Rectangle
from easyfea.inverse.dic import DIC

N = 64
UX, UY = 0.4, -0.3
MESH_SIZE = 8.0
TOL = 5e-3


def _pattern(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return (
        100
        + 40 * np.sin(2 * np.pi * x / 13) * np.cos(2 * np.pi * y / 11)
        + 30 * np.cos(2 * np.pi * (x + y) / 17)
    )


def _disk(xc: float, yc: float, radius: float) -> np.ndarray:
    y, x = np.mgrid[0:N, 0:N].astype(float)
    return np.where((x - xc) ** 2 + (y - yc) ** 2 <= radius**2, 0.0, 255.0)


@pytest.fixture
def images() -> tuple[np.ndarray, np.ndarray]:
    """Reference f and deformed g(x) = f(x - u), so that f(x) = g(x + u)."""
    y, x = np.mgrid[0:N, 0:N].astype(float)
    return _pattern(x, y), _pattern(x - UX, y - UY)


@pytest.fixture
def mesh() -> Mesh:
    domain = Rectangle((8, 8), (56, 56), MESH_SIZE)
    return domain.create_mesh_2d([], ElemType.QUAD4, is_organised=True)


@pytest.fixture
def shared_mesh() -> Mesh:
    """A TRI3 mesh the ranks share, which `DIC` refuses over the ranks."""
    domain = Rectangle((0, 0), (20, 10), 2)
    return domain.create_mesh_2d([], ElemType.TRI3, is_organised=True)


@pytest.fixture
def mesh_3d() -> Mesh:
    """A HEXA8 extrusion of the DIC mesh's domain, which `DIC` rejects."""
    domain = Rectangle((8, 8), (56, 56), MESH_SIZE)
    return domain.create_mesh_extrusion([], [0, 0, 8], [1], ElemType.HEXA8)


@pytest.fixture
def make_dic(images, mesh) -> Callable[..., DIC]:
    """A DIC analysis of the reference image on the mesh, fresh each call."""
    return lambda lr=0.0: DIC(mesh.copy(), images[0], lr)


@pytest.fixture
def dic(make_dic) -> DIC:
    return make_dic()


@pytest.fixture
def uniform() -> Callable[[Mesh, float, float], np.ndarray]:
    """The nodal vector of a uniform displacement field."""

    def make(mesh: Mesh, ux: float, uy: float) -> np.ndarray:
        return np.tile([ux, uy], mesh.num_nodes)

    return make


@pytest.fixture
def disk() -> Callable[[float, float, float], np.ndarray]:
    """A white image with a dark disk."""
    return _disk

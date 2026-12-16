# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

from typing import Callable

import numpy as np
import pytest

from easyfea import ElemType, Mesh, models, simulations

from tests._checks import bar_displacement


def _pulled_bar(mesh: Mesh) -> simulations.mechanics.Elastic:
    """Isotropic bar (E = 210000, v = 0.3, plane stress) under uniaxial σxx = 10, 20 and 30, its exact displacement injected and saved once per load."""
    material = models.mechanics.elastic.Isotropic(is_plane_strain=False)
    simu = simulations.mechanics.Elastic(mesh, material)
    length = mesh.coord[:, 0].max()
    for load in (10.0, 20.0, 30.0):
        ud = load / material.E * length
        u = bar_displacement(mesh.coord, length, ud, material.v, mesh.dim)
        simu._set_dofs_values(simu.problem_type, u.ravel())
        simu.save_iter()
    return simu


@pytest.fixture
def bar_simu(construct_mesh) -> simulations.mechanics.Elastic:
    """QUAD4 bar of 2 × 1 cells, three saved iterations."""
    return _pulled_bar(construct_mesh(ElemType.QUAD4, num_cells=(2, 1)))


@pytest.fixture
def bar_simu_3d(construct_mesh) -> simulations.mechanics.Elastic:
    """`bar_simu` on a HEXA8 bar of 2 × 1 × 1 cells."""
    return _pulled_bar(construct_mesh(ElemType.HEXA8, num_cells=(2, 1, 1)))


@pytest.fixture
def bar_simu_quad9(construct_mesh) -> simulations.mechanics.Elastic:
    """`bar_simu` on a QUAD9 bar, whose mid nodes the high-order formats keep."""
    return _pulled_bar(construct_mesh(ElemType.QUAD9, num_cells=(2, 1)))


@pytest.fixture
def pressure_simu(construct_mesh) -> simulations.mechanics.IncompressibleHyperelastic:
    """u/p simulation on a TRI6 square (the pressure lives on the cells), one saved iteration: u = 0.1 x, p ramping from 0 to 1."""
    mesh = construct_mesh(ElemType.TRI6, num_cells=2)
    material = models.mechanics.hyperelastic.NeoHookean(1.0)
    simu = simulations.mechanics.IncompressibleHyperelastic(mesh, material)
    simu._set_dofs_values(simu.U, 0.1 * mesh.coord[:, :2].ravel())
    simu._set_dofs_values(simu.P, np.linspace(0.0, 1.0, simu.pressure.size))
    simu.save_iter()
    return simu


@pytest.fixture
def moved_on() -> Callable[[simulations._Simu], simulations._Simu]:
    """Factory: `simu` past its last saved iteration, twice its u, v = 2u, a = 3u, unsaved."""

    def move(simu: simulations._Simu) -> simulations._Simu:
        u = 2 * simu._get_u(simu.problem_type)
        simu._set_dofs_values(simu.problem_type, u, 2 * u, 3 * u)
        return simu

    return move


@pytest.fixture
def main_group() -> Callable[[Mesh], Mesh]:
    """Factory: the mesh's main group alone, without its boundary groups."""

    def only_main(mesh: Mesh) -> Mesh:
        return Mesh({mesh.elem_type: mesh.group_elem})

    return only_main


@pytest.fixture
def translations() -> Callable[[Mesh], list[np.ndarray]]:
    """Factory: three rigid translations of the mesh along x, one per frame."""

    def frames(mesh: Mesh) -> list[np.ndarray]:
        return [np.tile([0.1 * i, 0, 0], (mesh.num_nodes, 1)) for i in range(3)]

    return frames


@pytest.fixture
def elastic_p2(construct_mesh) -> simulations.mechanics.Elastic:
    """Elastic simulation of a TRI3 mesh whose displacement space is P2: the space holds more nodes than the mesh."""
    problem_type = simulations.mechanics.Elastic.problem_type
    mesh = construct_mesh(ElemType.TRI3, num_cells=(2, 1))
    mesh = mesh._with_function_space(problem_type, 2)
    return simulations.mechanics.Elastic(mesh, models.mechanics.elastic.Isotropic())

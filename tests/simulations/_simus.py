# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Simulations shared by these tests and by IO and Viz, which save and draw them."""

import numpy as np

from easyfea import ElemType, Mesh, models, simulations

from tests._builders import element_mesh
from tests._checks import bar_displacement


LOADS = (10.0, 20.0, 30.0)
"""σxx of the saved `pulled_bar` states."""


def pulled_bar(
    mesh: Mesh, loads=LOADS, with_bcs: bool = False
) -> simulations.mechanics.Elastic:
    """Isotropic bar (E = 210000, v = 0.3, plane stress) under uniaxial σxx = `load`, its exact displacement injected and saved once per load; `with_bcs` also declares the clamp and pull, never solved."""
    material = models.mechanics.elastic.Isotropic(is_plane_strain=False)
    simu = simulations.mechanics.Elastic(mesh, material)
    length = mesh.coord[:, 0].max()
    nodes_clamped = mesh.get_nodes_where(lambda x, y, z: x == 0)
    nodes_pulled = mesh.get_nodes_where(lambda x, y, z: x == length)
    for load in loads:
        if with_bcs:
            simu.reset_bc()
            simu.add_dirichlet(nodes_clamped, [0] * mesh.dim, simu.get_unknowns())
            simu.add_surface_load(nodes_pulled, [load], ["x"])
        ud = load / material.E * length
        u = bar_displacement(mesh.coord, length, ud, material.v, mesh.dim)
        simu._set_dofs_values(simu.problem_type, u.ravel())
        simu.save_iter()
    return simu


PRESSURE = simulations.mechanics.IncompressibleHyperelastic.P


def incompressible(
    mesh: Mesh, K: float = 1.0
) -> simulations.mechanics.IncompressibleHyperelastic:
    """NeoHookean (`K` = μ/2) u/p simulation of `mesh`."""
    material = models.mechanics.hyperelastic.NeoHookean(K)
    return simulations.mechanics.IncompressibleHyperelastic(mesh, material)


def incompressible_square(
    elem_type: ElemType = ElemType.QUAD9,
) -> simulations.mechanics.IncompressibleHyperelastic:
    """`incompressible` on a 2 × 2 organised unit square."""
    return incompressible(element_mesh(2, elem_type, layers=2))


def moved_on(simu: simulations._Simu) -> simulations._Simu:
    """`simu` past its last saved iteration: twice its u, v = 2u, a = 3u, unsaved."""
    u = 2 * simu._get_u(simu.problem_type)
    simu._set_dofs_values(simu.problem_type, u, 2 * u, 3 * u)
    return simu


def live_state(simu: simulations._Simu) -> dict[tuple, np.ndarray]:
    """u, v, a of every problem and every result, at nodes and elements."""
    state = {
        (problem_type, role): np.copy(get(problem_type))
        for problem_type in simu.problem_types
        for role, get in (
            ("u", simu._get_u),
            ("v", simu._get_v),
            ("a", simu._get_a),
        )
    }
    state.update(every_result(simu))
    return state


def every_result(simu: simulations._Simu) -> dict[tuple[str, bool], np.ndarray]:
    """Every available result, at nodes and elements."""
    return {
        (result, node_values): np.asarray(simu.get_result(result, node_values))
        for result in simu.get_results_available()
        for node_values in (True, False)
    }


def assert_same_state(actual: dict, expected: dict) -> None:
    assert actual.keys() == expected.keys()
    for key, value in expected.items():
        assert np.array_equal(actual[key], value, equal_nan=True), key

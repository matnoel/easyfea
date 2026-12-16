# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import matplotlib.pyplot as plt
import numpy as np
import pytest

from easyfea import ElemType, Mesher, models, simulations
from easyfea.geoms import Domain, Line

from tests.simulations._simus import pulled_bar

from ._simus import L, H


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.fixture
def bar_simu(make_mesh_2d) -> simulations.mechanics.Elastic:
    """2D QUAD4 bar (6 × 3 elements), one saved iteration per load."""
    mesh = make_mesh_2d(L=L, H=H, elem_type=ElemType.QUAD4, is_organised=True)
    return pulled_bar(mesh, with_bcs=True)


@pytest.fixture
def bar_simu_3d(make_mesh_3d) -> simulations.mechanics.Elastic:
    """`bar_simu` on a HEXA8 box."""
    mesh = make_mesh_3d(L=L, H=H, elem_type=ElemType.HEXA8, is_organised=True)
    return pulled_bar(mesh, with_bcs=True)


@pytest.fixture
def phasefield_simu(make_mesh_2d) -> simulations.mechanics.fracture.PhaseField:
    """QUAD4 bar, its damage injected twice: half-way, then broken at x=L."""
    mesh = make_mesh_2d(L=L, H=H, elem_type=ElemType.QUAD4, is_organised=True)
    material = models.mechanics.elastic.Isotropic(210e3, 0.3, is_plane_strain=False)
    pfm = models.mechanics.fracture.phasefield.PhaseField(
        2.7,
        0.1,
        split=models.mechanics.fracture.phasefield.split.Bourdin(),
        regularization=models.mechanics.fracture.phasefield.regularization.AT2(),
    )
    simu = simulations.mechanics.fracture.PhaseField(mesh, material, pfm)
    x = mesh.coord[:, 0]
    for d_max in (0.5, 1.0):
        u = np.zeros((mesh.num_nodes, 2))
        u[:, 0] = 0.01 * x
        simu._set_dofs_values(simu.U, u.ravel())
        simu._set_dofs_values(simu.D, d_max * x / L)
        simu.save_iter()
    return simu


@pytest.fixture
def frame_simu() -> simulations.mechanics.structural.Beam:
    """2D frame: clamped at the origin, hinged at (L, 0), a moment at (L, L)."""
    origin, corner, tip = (0, 0), (L, 0), (L, L)
    domain = Domain((-0.1, -0.1), (0.1, 0.1))
    section = domain.create_mesh_2d([], ElemType.TRI3)
    line1 = Line(origin, corner, L / 4)
    line2 = Line(corner, tip, L / 4)
    list_beam = [
        models.mechanics.structural.beam.Isotropic(
            line, section, 210e3, 0.3, space_dim=2
        )
        for line in (line1, line2)
    ]
    mesh = Mesher().create_mesh_beams(list_beam)
    simu = simulations.mechanics.structural.Beam(mesh, list_beam)
    nodes_clamped = mesh.get_nodes_point(origin)
    nodes_corner = mesh.get_nodes_point(corner)
    nodes_tip = mesh.get_nodes_point(tip)
    simu.add_dirichlet(nodes_clamped, [0, 0, 0], ["x", "y", "rz"])
    simu.add_connection_hinged(nodes_corner)
    simu.add_neumann(nodes_tip, [1.0], ["rz"])
    return simu

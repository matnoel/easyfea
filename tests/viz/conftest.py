# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

from types import SimpleNamespace
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import pytest

from easyfea import ElemType, Mesh, Mesher, models, simulations
from easyfea.fem import GroupElemFactory, _GroupElem
from easyfea.geoms import Circle, CircleArc, Domain, Line, Point, Points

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


@pytest.fixture
def moved_on() -> Callable[[simulations._Simu], simulations._Simu]:
    """Factory: `simu` past its last saved iteration, twice its u, v = 2u, a = 3u, unsaved."""

    def move(simu: simulations._Simu) -> simulations._Simu:
        u = 2 * simu._get_u(simu.problem_type)
        simu._set_dofs_values(simu.problem_type, u, 2 * u, 3 * u)
        return simu

    return move


@pytest.fixture
def grid(construct_mesh) -> Mesh:
    """QUAD4 rectangle of 4 × 3 cells."""
    return construct_mesh(ElemType.QUAD4, num_cells=(4, 3))


@pytest.fixture
def grid_simu(grid) -> tuple[simulations.mechanics.Elastic, np.ndarray]:
    """The grid, its right side held at (0.2, 0.1) and pulled by a surface load along x, and the nodes of that side."""
    simu = simulations.mechanics.Elastic(grid, models.mechanics.elastic.Isotropic())
    right = simu.mesh.get_nodes_where(lambda x, y, z: x == 4)
    simu.add_dirichlet(right, [0.2, 0.1], ["x", "y"])
    simu.add_surface_load(right, [3.0], ["x"])
    return simu, right


@pytest.fixture
def geoms() -> SimpleNamespace:
    """Geometries to draw: lines, a box, circles, arcs, points and contours."""
    corners = Points([(0, 0), (1, 0), (0, 1)])
    return SimpleNamespace(
        line=Line((0, 0), (1, 0)),
        slanted=Line((0, 0), (5, 1)),
        line_3d=Line((0, 0), (1, 1, 1)),
        domain=Domain((0, 0), (1, 1, 1)),
        circle=Circle((0, 0), 1),
        big_circle=Circle((0, 0), 5, n=(1, 1, 1)),
        arc=CircleArc((1, 0), (-1, 0), center=(0, 0)),
        arc_3d=CircleArc((3, 1, 3), (-3, 1, 3), center=(0, 1)),
        point=Point(1, 1),
        corners=corners,
        contour=corners.get_contour(),
        # a 5 × 5 square, one corner filleted (r = 2), one chamfered (r = -3)
        rounded=Points([(0, 0), (5, 0), Point(5, 5, r=2), Point(0, 5, r=-3)]),
        rounded_one=Points([(0, 0), (1, 0), Point(1, 1, r=0.2)]),
    )


@pytest.fixture
def inner_face(grid) -> _GroupElem:
    """The segment of the grid between the nodes 1 and 2 of its inner vertical line x = 2: two elements hold it."""
    nodes = grid.get_nodes_where(lambda x, y, z: x == 2)
    nodes = nodes[np.argsort(grid.coord[nodes, 1])]
    return GroupElemFactory.create(ElemType.SEG2, np.array([nodes[1:3]]), grid.coord)

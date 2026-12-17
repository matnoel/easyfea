# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

from types import SimpleNamespace
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import pytest

from easyfea import ElemType, Mesh, Mesher, Tic, models, simulations
from easyfea.fem import GroupElemFactory, _GroupElem
from easyfea.geoms import Circle, CircleArc, Rectangle, Line, Point, Points

from tests._checks import bar_displacement


@pytest.fixture(autouse=True)
def close_figures():
    """One test opens many figures, one per behaviour: closed after it, without the warning of 20 open."""
    with plt.rc_context({"figure.max_open_warning": 0}):
        yield
    plt.close("all")


def _pulled_bar(mesh: Mesh) -> simulations.mechanics.Elastic:
    """Isotropic bar (E = 210000, v = 0.3, plane stress) clamped at x = 0 and pulled at its far end by σxx = 10, 20 and 30: its exact displacement is injected and saved for each load, the last conditions stay declared and are never solved."""
    material = models.mechanics.elastic.Isotropic(is_plane_strain=False)
    simu = simulations.mechanics.Elastic(mesh, material)
    length = mesh.coord[:, 0].max()
    nodes_clamped = mesh.get_nodes_where(lambda x, y, z: x == 0)
    nodes_pulled = mesh.get_nodes_where(lambda x, y, z: x == length)
    for load in (10.0, 20.0, 30.0):
        simu.reset_bc()
        simu.add_dirichlet(nodes_clamped, [0] * mesh.dim, simu.get_field_components())
        simu.add_surface_load(nodes_pulled, [load], ["x"])
        ud = load / material.E * length
        u = bar_displacement(mesh.coord, length, ud, material.v, mesh.dim)
        simu._set_dofs_values(simu.problem_type, u.ravel())
        simu.save_iter()
    return simu


@pytest.fixture
def bar_simu(construct_mesh) -> simulations.mechanics.Elastic:
    """QUAD4 bar of 4 × 2 cells, three saved iterations."""
    return _pulled_bar(construct_mesh(ElemType.QUAD4, num_cells=(4, 2)))


@pytest.fixture
def bar_simu_3d(construct_mesh) -> simulations.mechanics.Elastic:
    """`bar_simu` on a HEXA8 bar of 4 × 2 × 1 cells."""
    return _pulled_bar(construct_mesh(ElemType.HEXA8, num_cells=(4, 2, 1)))


@pytest.fixture
def phasefield_simu(construct_mesh) -> simulations.mechanics.fracture.PhaseField:
    """QUAD4 bar of 4 × 2 cells, its damage injected twice: half-way, then broken at x = 4."""
    mesh = construct_mesh(ElemType.QUAD4, num_cells=(4, 2))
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
        simu._set_dofs_values(simu.D, d_max * x / x.max())
        simu.save_iter()
    return simu


@pytest.fixture
def heat_simu(construct_mesh) -> simulations.scalar.Heat:
    """Heat simulation of a QUAD4 bar of 4 × 2 cells, no condition, no energy."""
    mesh = construct_mesh(ElemType.QUAD4, num_cells=(4, 2))
    return simulations.scalar.Heat(mesh, models.scalar.Heat(1.0))


@pytest.fixture
def elastic_p2(construct_mesh) -> simulations.mechanics.Elastic:
    """Elastic simulation of the unit square, its displacement space P2: the space adds a node on each edge."""
    problem_type = simulations.mechanics.Elastic.problem_type
    mesh = construct_mesh(ElemType.QUAD4)._with_function_space(problem_type, 2)
    return simulations.mechanics.Elastic(mesh, models.mechanics.elastic.Isotropic())


@pytest.fixture
def pressure_simu(construct_mesh) -> simulations.mechanics.IncompressibleHyperelastic:
    """u/p simulation on a TRI6 square (the pressure lives on the cells), nothing set."""
    mesh = construct_mesh(ElemType.TRI6, num_cells=2)
    material = models.mechanics.hyperelastic.NeoHookean(1.0)
    return simulations.mechanics.IncompressibleHyperelastic(mesh, material)


def _beam_simu(
    lines: list[Line], space_dim: int
) -> simulations.mechanics.structural.Beam:
    section = Rectangle((-0.1, -0.1), (0.1, 0.1)).create_mesh_2d([], ElemType.TRI3)
    list_beam = [
        models.mechanics.structural.beam.Isotropic(
            line, section, 210e3, 0.3, space_dim=space_dim
        )
        for line in lines
    ]
    mesh = Mesher().create_mesh_beams(list_beam)
    return simulations.mechanics.structural.Beam(mesh, list_beam)


@pytest.fixture
def frame_simu() -> simulations.mechanics.structural.Beam:
    """2D frame of side 2: clamped at the origin, hinged at (2, 0), a moment at (2, 2)."""
    origin, corner, tip = (0, 0), (2, 0), (2, 2)
    simu = _beam_simu([Line(origin, corner, 0.5), Line(corner, tip, 0.5)], 2)
    mesh = simu.mesh
    simu.add_dirichlet(mesh.get_nodes_point(origin), [0, 0, 0], ["x", "y", "rz"])
    simu.add_connection_hinged(mesh.get_nodes_point(corner))
    simu.add_point_load(mesh.get_nodes_point(tip), [1.0], ["rz"])
    return simu


@pytest.fixture
def beam_3d_simu() -> simulations.mechanics.structural.Beam:
    """3D beam along y from (0, 0) to (0, 2): planar geometry, 3D space, no condition."""
    return _beam_simu([Line((0, 0), (0, 2), 2)], 3)


@pytest.fixture
def moved_on() -> Callable[[simulations._Simu], simulations._Simu]:
    """Factory: `simu` past its last saved iteration, twice its u, v = 2u, a = 3u, unsaved."""

    def move(simu: simulations._Simu) -> simulations._Simu:
        u = 2 * simu._get_u(simu.problem_type)
        simu._set_dofs_values(simu.problem_type, u, 2 * u, 3 * u)
        return simu

    return move


@pytest.fixture
def untagged() -> Callable[[Mesh], Mesh]:
    """Factory: the mesh's main group alone, rebuilt without any tag."""

    def rebuild(mesh: Mesh) -> Mesh:
        group_elem = mesh.group_elem
        rebuilt = GroupElemFactory.create(
            group_elem.elem_type, group_elem.connect, group_elem.coord
        )
        return Mesh({rebuilt.elem_type: rebuilt})

    return rebuild


@pytest.fixture
def far_meshes(construct_mesh) -> tuple[Mesh, Mesh]:
    """A cube of side 2 at the origin and a unit cube at 20: a view holding both spans [0, 21]."""
    big = construct_mesh(ElemType.HEXA8, num_cells=2)
    small = construct_mesh(ElemType.HEXA8)
    small.translate(20, 20, 20)
    return big, small


@pytest.fixture
def tetra_on_prism() -> Mesh:
    """A prism (nodes 0-5) and a tetra (3, 4, 5, 6) on its top triangle."""
    coord = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1], [0, 0, 2]],
        dtype=float,
    )
    prism = GroupElemFactory.create(
        ElemType.PRISM6, np.array([[0, 1, 2, 3, 4, 5]]), coord
    )
    tetra = GroupElemFactory.create(ElemType.TETRA4, np.array([[3, 4, 5, 6]]), coord)
    return Mesh({ElemType.PRISM6: prism, ElemType.TETRA4: tetra})


@pytest.fixture
def geoms() -> SimpleNamespace:
    """Geometries to draw: lines, a tilted rectangle, circles, arcs, points and contours."""
    corners = Points([(0, 0), (1, 0), (0, 1)])
    return SimpleNamespace(
        line=Line((0, 0), (1, 0)),
        slanted=Line((0, 0), (5, 1)),
        line_3d=Line((0, 0), (1, 1, 1)),
        rectangle=Rectangle.from_axes((0, 0), 1, 1, (1, 0, 0), (0, 1, 1)),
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
def tic_history():
    """Three timed steps in two categories, the history cleared before and after."""
    Tic.clear()
    tic = Tic()
    tic.tac("Assembly", "K")
    tic.tac("Assembly", "F")
    tic.tac("Solve", "x")
    yield
    Tic.clear()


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
def inner_face(grid) -> _GroupElem:
    """The segment of the grid between the nodes 1 and 2 of its inner vertical line x = 2: two elements hold it."""
    nodes = grid.get_nodes_where(lambda x, y, z: x == 2)
    nodes = nodes[np.argsort(grid.coord[nodes, 1])]
    return GroupElemFactory.create(ElemType.SEG2, np.array([nodes[1:3]]), grid.coord)

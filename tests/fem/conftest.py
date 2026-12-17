# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import functools
from typing import Callable, Iterator, Sequence

import gmsh
import numpy as np
import pytest

from easyfea import ElemType, Mesh, Mesher, models, simulations
from easyfea.fem import BoundaryCondition, GroupElemFactory, Kinematics, _GroupElem
from easyfea.geoms import Circle, Rectangle, Line
from easyfea.utilities import Event, _IObserver, Observable

from tests import _ranks
from tests._checks import affine, rel_error
from tests.fem._checks import AFFINE_MAPS, G3, pad


@pytest.fixture(scope="module")
def grid(construct_mesh: Callable[..., Mesh]) -> Mesh:
    """The 4 × 3 QUAD4 rectangle of unit cells, once per module: mutate only a `grid.copy()`."""
    return construct_mesh(ElemType.QUAD4, num_cells=(4, 3))


@pytest.fixture(scope="module")
def slab(construct_mesh: Callable[..., Mesh]) -> Mesh:
    """The 4 × 3 × 2 HEXA8 box of unit cells, once per module: mutate only a `slab.copy()`."""
    return construct_mesh(ElemType.HEXA8, num_cells=(4, 3, 2))


@pytest.fixture(scope="module")
def mixed(construct_mesh: Callable[..., Mesh]) -> Mesh:
    """A 2 × 2 QUAD4 block beside a 2 × 2 TRI3 one, once per module: two groups of dimension 2, 4 + 8 elements. Mutate only a `mixed.copy()`."""
    return construct_mesh(ElemType.QUAD4, ElemType.TRI3, num_cells=2)


@pytest.fixture
def boxes(construct_mesh: Callable[..., Mesh]) -> list[Mesh]:
    """An organised 2 × 1 rectangle of TRI3 and 2 × 1 × 1 box of TETRA4."""
    return [
        construct_mesh(ElemType.TRI3, num_cells=(2, 1)),
        construct_mesh(ElemType.TETRA4, num_cells=(2, 1, 1)),
    ]


@pytest.fixture(scope="session")
def tets_under_prisms(construct_mesh: Callable[..., Mesh]) -> Callable[..., Mesh]:
    """`tets_under_prisms(tetra, prism)`: a 2 × 2 × 2 block of `tetra` under one of `prism`, merged: they meet on a plane of triangles, so the nodes of the interface are shared at any order."""

    def create(tetra: ElemType, prism: ElemType) -> Mesh:
        top = construct_mesh(prism, num_cells=2)
        top.translate(dz=2)
        return Mesh.merge([construct_mesh(tetra, num_cells=2), top])

    return create


class _Recorder(_IObserver):
    def __init__(self):
        self.events: list[Event] = []

    def _update(self, observable: Observable, event: Event) -> None:
        self.events.append(event)


@pytest.fixture
def recorder() -> _Recorder:
    """An observer that keeps the events it is notified of in `events`."""
    return _Recorder()


@pytest.fixture
def do_mesh() -> Callable[[str | None], Mesh]:
    """`do_mesh(refine)`: the unit square in TRI3 at size 0.3, refined by the `.pos` file `refine` when given."""

    def create(refine: str | None) -> Mesh:
        contour = Rectangle((0, 0), (1, 1), 0.3)
        return contour.create_mesh_2d(
            [], ElemType.TRI3, refine_geoms=[refine] if refine else []
        )

    return create


@pytest.fixture(scope="session")
def aspect_criterion() -> Callable[[float], Callable]:
    """`aspect_criterion(quality)`: the criterion of `optimize_mesh` that asks every element for an aspect quality of `quality`."""

    def create(quality: float) -> Callable:
        def criterion(mesh: Mesh) -> tuple[bool, np.ndarray]:
            qual_e = mesh.get_quality("aspect", False)
            return bool(np.all(qual_e >= quality)), np.abs(qual_e - quality) / quality

        return criterion

    return create


# --- meshes carrying a space of higher order than their elements ---


@pytest.fixture
def square_p2(construct_mesh: Callable[..., Mesh]) -> Mesh:
    """The 2 × 2 TRI3 square, its elastic space of order 2."""
    mesh = construct_mesh(ElemType.TRI3, num_cells=2)
    return mesh._with_function_space(simulations.mechanics.Elastic.problem_type, 2)


@pytest.fixture
def tetra_p2(construct_mesh: Callable[..., Mesh]) -> Mesh:
    """The 2 × 2 × 2 TETRA4 box, its elastic space of order 2."""
    mesh = construct_mesh(ElemType.TETRA4, num_cells=2)
    return mesh._with_function_space(simulations.mechanics.Elastic.problem_type, 2)


@pytest.fixture
def ring_p2() -> tuple[Mesh, Circle, Circle]:
    """A TRI3 ring of radii 1 and 0.75, one element through the wall, its elastic space of order 2: (mesh, outer circle, inner circle)."""
    outer = Circle((0, 0), 2.0, 0.25)
    inner = Circle((0, 0), 1.5, 0.25)
    mesh = outer.create_mesh_2d([inner], ElemType.TRI3)
    return (
        mesh._with_function_space(simulations.mechanics.Elastic.problem_type, 2),
        outer,
        inner,
    )


@pytest.fixture
def cylinder_p2() -> tuple[Mesh, Circle]:
    """A TETRA4 cylinder of radius 0.5 and height 1, its elastic space of order 2: (mesh, base circle)."""
    base = Circle((0, 0), 1.0, 0.25)
    mesh = base.create_mesh_extrusion([], (0, 0, 1), [3], ElemType.TETRA4)
    return (
        mesh._with_function_space(simulations.mechanics.Elastic.problem_type, 2),
        base,
    )


@pytest.fixture
def horizontal_line() -> Line:
    """The line y = 0 from x = 0 to x = 2."""
    return Line((0, 0), (2, 0))


@pytest.fixture(scope="session")
def boundary_condition() -> Callable[..., BoundaryCondition]:
    """`boundary_condition(problem_type="elastic", value=1.0)`: x and z of nodes 0 and 2 among the unknowns x, y, z, described as "clamped"."""

    def create(problem_type: str = "elastic", value: float = 1.0) -> BoundaryCondition:
        nodes = np.array([0, 2])
        dofs = BoundaryCondition.get_dofs_nodes(["x", "y", "z"], nodes, ["x", "z"])
        return BoundaryCondition(
            problem_type,
            nodes,
            dofs,
            ["x", "z"],
            np.full(dofs.size, value),
            "clamped",
        )

    return create


# --- a small simulation, for the names that need one ---


@pytest.fixture(scope="session")
def elastic_on() -> Callable[[Mesh], simulations.mechanics.Elastic]:
    """`elastic_on(mesh)`: an isotropic `Elastic` simulation on `mesh`, with no condition."""

    def create(mesh: Mesh) -> simulations.mechanics.Elastic:
        return simulations.mechanics.Elastic(mesh, models.mechanics.elastic.Isotropic())

    return create


@pytest.fixture
def plate_p2() -> tuple:
    """The cracked TRI3 plate with a P2 space, partitioned over the ranks: (mesh, space)."""
    mesh = _ranks.order_mesh(2)
    return mesh, mesh._get_function_space(simulations.mechanics.Elastic.problem_type)


# --- gmsh and the mesher ---


@pytest.fixture(autouse=True)
def reset_gmsh() -> Iterator[Callable[[], None]]:
    """`reset_gmsh()`: finalizes gmsh, so that a case left mid-model leaks no option into the next one. Called again after every test."""

    def reset() -> None:
        if gmsh.isInitialized():
            gmsh.finalize()

    yield reset
    reset()


@pytest.fixture(scope="session")
def generate_mesh() -> Callable[..., Mesh]:
    """`generate_mesh(mesher, dim, elem_type, **kwargs)`: the mesh the mesher generates, physical groups set."""

    def generate(mesher, dim: int, elem_type: ElemType, **kwargs) -> Mesh:
        mesher._set_physical_groups()
        mesher._generate_mesh(dim, elem_type, **kwargs)
        return mesher._get_mesh()

    return generate


@pytest.fixture
def refined_ne() -> Callable[[list], int]:
    """`refined_ne(refine_geoms)`: the number of TRI3 elements of the unit square at size 1/2 refined by `refine_geoms`."""

    def count(refine_geoms: list) -> int:
        mesher = Mesher()
        mesher._create_surfaces(Rectangle((0, 0), (1, 1), 1 / 2))
        mesher._refine_mesh(refine_geoms, 1 / 2)
        mesher._set_physical_groups()
        mesher._generate_mesh(2, ElemType.TRI3)
        return mesher._get_mesh().num_elements

    return count


@pytest.fixture
def box_step(tmp_path) -> str:
    """The path of a 1 × 2 × 3 box saved as STEP."""
    path = str(tmp_path / "box.stp")
    gmsh.initialize()
    gmsh.option.setNumber("General.Verbosity", 0)
    gmsh.model.occ.addBox(0, 0, 0, 1, 2, 3)
    gmsh.model.occ.synchronize()
    gmsh.write(path)
    gmsh.finalize()
    return path


# --- one group of elements ---


@pytest.fixture(scope="session")
def reference_element() -> Callable[..., _GroupElem]:
    """`reference_element(elem_type, A=None, b=(0, 0, 0))`: one element whose nodes are `A ξ + b`, ξ its reference coordinates; `A` is (3, dim), identity by default."""

    def create(
        elem_type: ElemType, A: np.ndarray | None = None, b=(0, 0, 0)
    ) -> _GroupElem:
        npe = GroupElemFactory.DICT_ELEMTYPE[elem_type][1]
        connect = np.arange(npe)[np.newaxis]
        local = GroupElemFactory.create(elem_type, connect, np.zeros((npe, 3)))
        xi = local.get_local_coords()
        A = np.eye(3)[:, : xi.shape[1]] if A is None else np.asarray(A, dtype=float)
        coord = xi @ A.T + np.asarray(b, dtype=float)
        return GroupElemFactory.create(elem_type, connect, coord)

    return create


@pytest.fixture(scope="session")
def affine_element(
    reference_element: Callable[..., _GroupElem],
) -> Callable[[ElemType], tuple[_GroupElem, np.ndarray]]:
    """`affine_element(elem_type)`: one element x = A ξ + (1, 2, 0) for the matrix of its dimension in `AFFINE_MAPS`, and its square part `A[:dim, :dim]`."""

    def create(elem_type: ElemType) -> tuple[_GroupElem, np.ndarray]:
        dim = reference_element(elem_type).dim
        A = AFFINE_MAPS[dim]
        return reference_element(elem_type, A, b=(1, 2, 0)), A[:dim, :dim]

    return create


@pytest.fixture(scope="session")
def curved(
    reference_element: Callable[..., _GroupElem],
) -> Callable[[ElemType, Callable], _GroupElem]:
    """`curved(elem_type, phi)`: one element whose nodes are `phi(ξ)`, ξ its reference coordinates as a (npe, dim) array."""

    def create(elem_type: ElemType, phi: Callable) -> _GroupElem:
        xi = reference_element(elem_type).get_local_coords()
        connect = np.arange(xi.shape[0])[np.newaxis]
        return GroupElemFactory.create(elem_type, connect, phi(xi))

    return create


@pytest.fixture(scope="session")
def segments() -> Callable[..., _GroupElem]:
    """`segments(coord, elem_type=ElemType.SEG2)`: a chain of segments through `coord`."""

    def create(coord: Sequence, elem_type: ElemType = ElemType.SEG2) -> _GroupElem:
        coord = np.asarray(coord, dtype=float)
        connect = np.array([[i, i + 1] for i in range(len(coord) - 1)])
        return GroupElemFactory.create(elem_type, connect, coord)

    return create


@pytest.fixture
def point_group() -> _GroupElem:
    """One POINT at (1, 1, 1)."""
    return GroupElemFactory.create(ElemType.POINT, np.array([[0]]), np.ones((1, 3)))


@pytest.fixture
def empty_tri3() -> _GroupElem:
    """A TRI3 group with no element."""
    return GroupElemFactory.create(
        ElemType.TRI3, np.empty((0, 3), dtype=int), np.empty((0, 3))
    )


@pytest.fixture(scope="session")
def partitioned(segments: Callable[..., _GroupElem]) -> Callable[..., _GroupElem]:
    """`partitioned(rank=1)`: segments of length 1, 10, 100, 1000, rows of global elements [1, 2, 3, 5] owned by ranks [1, 0, 1, 1], on rank `rank`."""

    def create(rank: int = 1) -> _GroupElem:
        group_elem = segments([(x, 0, 0) for x in (0, 1, 11, 111, 1111)])
        group_elem._set_partition(
            np.array([1, 2, 3, 5]),
            np.array([1, 0, 1, 1]),
            np.array([2, 3, 4, 6, 7]),
            np.array([0, 1, 1, 1, 1]),
            rank,
        )
        return group_elem

    return create


# --- elements of known geometry ---


@pytest.fixture
def rectangle(reference_element: Callable[..., _GroupElem]) -> _GroupElem:
    """One 2 × 1 QUAD4 on [0, 2] × [0, 1]."""
    return reference_element(ElemType.QUAD4, [[1, 0], [0, 0.5], [0, 0]], b=(1, 0.5, 0))


@pytest.fixture
def tilted_triangle(reference_element: Callable[..., _GroupElem]) -> _GroupElem:
    """One TRI3 of area √2 / 2 in the plane y = z, with nodes (0, 0, 0), (1, 0, 0), (0, 1, 1)."""
    return reference_element(ElemType.TRI3, [[1, 0], [0, 1], [0, 1]])


# --- geometries the node selections take ---


@pytest.fixture
def vertical_line() -> Line:
    """The line x = 1 from y = 0 to y = 2."""
    return Line((1, 0), (1, 2))


@pytest.fixture
def selection_rectangle() -> Rectangle:
    """The rectangle [1, 2] × [1, 3]."""
    return Rectangle((1, 1), (2, 3))


@pytest.fixture
def circle() -> Circle:
    """The circle of radius 1 around (2, 1) in the xy plane."""
    return Circle((2, 1), 2)


@pytest.fixture
def circle_in_xz() -> Circle:
    """The circle of radius 1 around (2, 0, 1) in the xz plane."""
    return Circle((2, 0, 1), 2, n=(0, 1, 0))


@pytest.fixture
def circle_at_z1() -> Circle:
    """The circle of radius 1 around (2, 1, 1) in the xy plane."""
    return Circle((2, 1, 1), 2)


# --- meshes of a contour, flat or extruded, that `construct_mesh` doesn't make ---


@functools.cache
def _contour_mesh(
    elem_type: ElemType,
    contour: str,
    center: tuple[float, float],
    mesh_size: float,
    is_organised: bool,
    extrude: tuple[float, float, float] | None,
) -> Mesh:
    geom = (
        Rectangle((0, 0), (2, 1), mesh_size)
        if contour == "rectangle"
        else Circle(center, 2, mesh_size)
    )
    if extrude is None:
        return geom.create_mesh_2d([], elem_type, is_organised=is_organised)
    return geom.create_mesh_extrusion(
        [], extrude, [2], elem_type, is_organised=is_organised
    )


@pytest.fixture(scope="session")
def contour_mesh() -> Callable[..., Mesh]:
    """`contour_mesh(elem_type, contour="disc", mesh_size=0.5, is_organised=False, extrude=None, center=(0, 0))`: the 2 × 1 `"rectangle"` or the unit `"disc"` around `center` (curved, so it needs more than `construct_mesh`), or its extrusion by `extrude` in two layers. Every call returns a copy of a cached mesh."""

    def create(
        elem_type: ElemType,
        contour: str = "disc",
        mesh_size: float = 0.5,
        is_organised: bool = False,
        extrude: tuple[float, float, float] | None = None,
        center: tuple[float, float] = (0, 0),
    ) -> Mesh:
        return _contour_mesh(
            elem_type, contour, center, mesh_size, is_organised, extrude
        ).copy()

    return create


@pytest.fixture
def polyline() -> _GroupElem:
    """Two SEG2 along y then along x, in the xy plane."""
    coord = np.array([[0, 0, 0], [0, 2, 0], [3, 2, 0.0]])
    return GroupElemFactory.create(ElemType.SEG2, np.array([[0, 1], [1, 2]]), coord)


class KinematicsCase:
    """Kinematics of u = G x on a `dim` mesh, with its closed-form F and C."""

    def __init__(self, mesh: Mesh):
        self.dim = mesh.dim
        self.mesh = mesh
        self.kinematics = Kinematics(
            mesh.group_elem, affine(mesh.coord, G3[: self.dim, : self.dim])
        )
        self.G = pad(G3, self.dim)
        self.F = np.eye(3) + self.G
        self.C = self.F.T @ self.F

    def assert_everywhere(self, values, expected) -> None:
        values = np.asarray(values)
        expected = np.broadcast_to(expected, values.shape)
        assert rel_error(values, expected, scale=1.0) < 1e-10


@pytest.fixture(scope="module")
def cases(construct_mesh: Callable[..., Mesh]) -> list[KinematicsCase]:
    """One kinematics case per dimension: SEG3, QUAD8 and HEXA20 meshes of 2 cells."""
    return [
        KinematicsCase(construct_mesh(ElemType.SEG3, num_cells=2)),
        KinematicsCase(construct_mesh(ElemType.QUAD8, num_cells=(2, 1))),
        KinematicsCase(construct_mesh(ElemType.HEXA20, num_cells=(2, 1, 1))),
    ]

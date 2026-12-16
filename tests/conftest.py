# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import functools
import os
from pathlib import Path
from typing import Callable, Sequence

import pytest

from easyfea import ElemType, Mesh
from easyfea.geoms import Domain, Points, Line
from easyfea.utilities import mpi

# no figure window: matplotlib and pyvista read these on first use
os.environ["MPLBACKEND"] = "Agg"
os.environ["PYVISTA_OFF_SCREEN"] = "true"

# not a test file, yet it holds assertions
pytest.register_assert_rewrite("tests._ranks")


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """`api` checks run only when asked: `-m api`, or a path in `tests/api`."""
    asked = config.option.markexpr or any(
        "api" in Path(str(arg)).parts for arg in config.args
    )
    if not asked:
        kept = [item for item in items if "api" not in item.keywords]
        config.hook.pytest_deselected(
            items=[item for item in items if item not in kept]
        )
        items[:] = kept
    """`mpi` tests run only under `mpirun` (`pixi run test-mpi`)."""
    if mpi.SIZE > 1:
        return
    skip = pytest.mark.skip(reason="needs pixi run test-mpi")
    for item in items:
        marker = item.get_closest_marker("mpi")
        if marker is not None and not marker.kwargs.get("serial"):
            item.add_marker(skip)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call):
    """Under `mpirun`, a failure on one rank aborts every rank: the others would wait for it in a collective forever."""
    outcome = yield
    report = outcome.get_result()
    if mpi.SIZE > 1 and mpi.COMM is not None and report.failed:
        # pytest's global capture would swallow the report, and Abort never flushes it
        item.config.pluginmanager.getplugin("capturemanager").suspend_global_capture()
        print(f"\n{report.nodeid} FAILED\n{report.longreprtext}", flush=True)
        mpi.COMM.Abort(1)


@pytest.fixture
def petsc() -> None:
    pytest.importorskip("petsc4py")


@pytest.fixture(name="folder")
def _shared_folder(petsc: None, tmp_path: Path) -> str:
    """Rank 0's `tmp_path`, on every rank."""
    return mpi.bcast(str(tmp_path), mpi.COMM)


L = 2
H = 1
B = 1

MakeMesh2D = Callable[..., Mesh]
MakeMesh3D = Callable[..., Mesh]


def _make_mesh_2d(
    L: float = L,
    H: float = H,
    elem_type: ElemType = ElemType.TRI3,
    mesh_size: float | None = None,
    is_organised: bool = False,
) -> Mesh:
    mesh_size = mesh_size or H / 3
    contour = Points([(0, 0), (L, 0), (L, H), (0, H)], mesh_size)
    return contour.create_mesh_2d([], elem_type, is_organised=is_organised)


def _make_mesh_3d(
    L: float = L,
    H: float = H,
    B: float = B,
    elem_type: ElemType = ElemType.TETRA4,
    is_organised: bool = False,
) -> Mesh:
    contour = Points([(0, 0), (L, 0), (L, H), (0, H)], H / 3)
    return contour.create_mesh_extrusion(
        [],
        [0, 0, -B],
        [3],
        elem_type,
        is_organised=is_organised,
    )


@pytest.fixture
def make_mesh_2d() -> MakeMesh2D:
    """Factory: build a rectangular 2D mesh."""
    return _make_mesh_2d


def _unit_square(
    mesh_size: float = 1 / 3,
    elem_type: ElemType = ElemType.QUAD4,
    is_organised: bool = True,
    x0: float = 0.0,
) -> Mesh:
    contour = Points([(x0, 0), (x0 + 1, 0), (x0 + 1, 1), (x0, 1)], mesh_size)
    return contour.create_mesh_2d([], elem_type, is_organised=is_organised)


@pytest.fixture(scope="session")
def unit_square() -> MakeMesh2D:
    """Factory: the square [x0, x0 + 1] × [0, 1], an organised QUAD4 mesh by default."""
    return _unit_square


def _unit_box(elem_type: ElemType, z0: float = 0.0) -> Mesh:
    contour = Domain((0, 0, z0), (1, 1, z0), 0.5)
    return contour.create_mesh_extrusion(
        [],
        (0, 0, 1),
        [2],
        elem_type,
        is_organised=True,
    )


@pytest.fixture(scope="session")
def unit_box() -> MakeMesh3D:
    """Factory: the box [0, 1]² × [z0, z0 + 1] of 2 × 2 × 2 cells, one interior node."""
    return _unit_box


@pytest.fixture
def make_mesh_3d() -> MakeMesh3D:
    """Factory: build an extruded 3D mesh."""
    return _make_mesh_3d


def _dim_of(elem_type: ElemType) -> int:
    for dim in (1, 2, 3):
        if elem_type in ElemType.get_list_elem_type(dim):
            return dim
    raise ValueError(f"{elem_type} is not a segment, a surface or a volume element")


@functools.cache
def _unit_cells_mesh(
    elem_types: tuple[ElemType, ...], num_cells: tuple[int, ...], is_organised: bool
) -> Mesh:
    """Pristine mesh of `construct_mesh`: one block of unit cells per type, side by side along x."""
    nx, ny, nz = (*num_cells, 1, 1)[:3]
    blocks = []
    for i, elem_type in enumerate(elem_types):
        x0 = i * nx
        if len(num_cells) == 1:
            geom = Line((x0, 0), (x0 + nx, 0), 1)
            block = geom.create_mesh_1d(elem_type)
        elif len(num_cells) == 2:
            geom = Domain((x0, 0), (x0 + nx, ny), 1)
            block = geom.create_mesh_2d([], elem_type, is_organised=is_organised)
        else:
            geom = Domain((x0, 0), (x0 + nx, ny), 1)
            block = geom.create_mesh_extrusion(
                [],
                (0, 0, nz),
                [nz],
                elem_type,
                is_organised=is_organised,
            )
        blocks.append(block)
    return blocks[0] if len(blocks) == 1 else Mesh.merge(blocks)


@pytest.fixture(scope="session")
def construct_mesh() -> Callable[..., Mesh]:
    """`construct_mesh(*elem_types, num_cells=1, is_organised=True)`: a mesh of unit cells, `[0, nx] × [0, ny] (× [0, nz])`.

    The dimension comes from the element type (segment, square, cube). `num_cells` is an int, or one count per direction. Several types give one block each, side by side along x, one group each. `is_organised=False` is gmsh's free mesh at size 1. Every call returns a copy of a cached mesh.
    """

    def construct(
        *elem_types: ElemType,
        num_cells: int | Sequence[int] = 1,
        is_organised: bool = True,
    ) -> Mesh:
        if not elem_types:
            raise ValueError("construct_mesh needs at least one element type")
        dims = {_dim_of(elem_type) for elem_type in elem_types}
        if len(dims) > 1:
            raise ValueError(f"{elem_types} do not share a dimension")
        (dim,) = dims
        counts = (num_cells,) * dim if isinstance(num_cells, int) else tuple(num_cells)
        if len(counts) != dim:
            raise ValueError(
                f"num_cells {num_cells} needs {dim} counts, one per direction"
            )
        if min(counts) < 1:
            raise ValueError(f"num_cells {num_cells} must be positive")
        return _unit_cells_mesh(elem_types, counts, is_organised).copy()

    return construct


def elem_type_mesh_of(elem_type: ElemType) -> Mesh:
    """Organised unit line, L×H rectangle or L×H×L box of `elem_type`."""
    if elem_type in ElemType.get_list_elem_type(1):
        line = Line((0, 0), (1, 0), H / 3)
        return line.create_mesh_1d(elem_type)
    if elem_type in ElemType.get_list_elem_type(2):
        return _make_mesh_2d(elem_type=elem_type, is_organised=True)
    return _make_mesh_3d(elem_type=elem_type, B=L, is_organised=True)


@pytest.fixture(scope="session")
def mesh_of() -> Callable[[ElemType], Mesh]:
    """`elem_type_mesh_of`, built once per element type. Session-scoped: mutate only a `mesh.copy()`."""
    return functools.cache(elem_type_mesh_of)

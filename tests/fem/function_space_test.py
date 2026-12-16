# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Tests of the function space a field lives on."""

import numpy as np
import pytest

from easyfea import ElemType, simulations
from easyfea.fem._function_space import _FunctionSpace
from easyfea.utilities import mpi
from tests._checks import owned_nodes

ELASTIC = simulations.mechanics.Elastic.problem_type


@pytest.mark.mpi(serial=True)
def test__function_space(construct_mesh, plate_p2, subtests):
    mesh = construct_mesh(ElemType.QUAD4, num_cells=(4, 3))
    space = mesh._get_function_space(ELASTIC)
    group = mesh.group_elem

    with subtests.test("numbers the mesh nodes as they are"):
        assert space.num_nodes == mesh.num_nodes and space.order == 1
        assert np.array_equal(space.get_connect(group), group.connect)
        assert np.array_equal(space.get_dof_nodes(mesh.nodes), mesh.nodes)
        assert np.array_equal(space.coord, mesh.coord)
    with subtests.test("pickles without its exchange"):
        _, space_p2 = plate_p2
        space_p2._get_exchange()

        state = space_p2.__getstate__()

        assert state["_FunctionSpace__exchange"] is None


def test__function_space_num_nodes(construct_mesh, subtests):
    mesh = construct_mesh(ElemType.TETRA4, num_cells=2)
    with subtests.test("P2 on TETRA4 adds the mid nodes"):
        space = mesh._with_function_space(ELASTIC, 2)._get_function_space(ELASTIC)

        assert space.num_nodes > mesh.num_nodes
    with subtests.test("P1 on TETRA10 keeps the vertices only"):
        mesh10 = construct_mesh(ElemType.TETRA10, num_cells=2)
        space = mesh10._with_function_space(ELASTIC, 1)._get_function_space(ELASTIC)

        assert space.num_nodes == mesh.num_nodes


def test__function_space_num_coords(construct_mesh):
    mesh = construct_mesh(ElemType.TETRA10, num_cells=2)

    space = mesh._with_function_space(ELASTIC, 1)._get_function_space(ELASTIC)

    assert space.num_coords == mesh.num_nodes > space.num_nodes


def test__function_space_order(construct_mesh):
    mesh = construct_mesh(ElemType.TETRA4, num_cells=2)

    assert mesh._get_function_space(ELASTIC).order == 1
    assert mesh._with_function_space(ELASTIC, 2)._get_function_space(ELASTIC).order == 2


def test__function_space_coord(construct_mesh):
    mesh = construct_mesh(ElemType.TETRA4, num_cells=2)

    space = mesh._with_function_space(ELASTIC, 2)._get_function_space(ELASTIC)

    assert space.coord.shape == (space.num_coords, 3)
    assert np.allclose(space.coord[: mesh.num_nodes], mesh.coord), (
        "the mesh nodes first"
    )


def test__function_space_get_mesh(construct_mesh):
    mesh = construct_mesh(ElemType.TETRA4, num_cells=2)
    space = mesh._with_function_space(ELASTIC, 2)._get_function_space(ELASTIC)

    partner = space.get_mesh()

    assert partner.elem_type == ElemType.TETRA10
    assert partner.num_nodes == space.num_nodes, "numbered as the rows"


def test__function_space_get_mesh_values(construct_mesh):
    mesh = construct_mesh(ElemType.TETRA4, num_cells=2)
    space = mesh._with_function_space(ELASTIC, 2)._get_function_space(ELASTIC)
    values = np.arange(space.num_nodes, dtype=float)

    mesh_values = space.get_mesh_values(values, 1)

    assert mesh_values.shape == (mesh.num_nodes, 1)
    assert np.array_equal(mesh_values[:, 0], values[: mesh.num_nodes])


def test__function_space_get_node_values(construct_mesh, subtests):
    with subtests.test("is the identity when every node carries a dof"):
        mesh = construct_mesh(ElemType.TETRA4, num_cells=2)
        space = mesh._with_function_space(ELASTIC, 2)._get_function_space(ELASTIC)
        values = np.arange(space.num_coords * 2, dtype=float)

        assert space.get_node_values(values, 2) is values
    with subtests.test("zeroes the nodes without a dof"):
        mesh10 = construct_mesh(ElemType.TETRA10, num_cells=2)
        space = mesh10._with_function_space(ELASTIC, 1)._get_function_space(ELASTIC)

        full = space.get_node_values(np.ones(space.num_nodes), 1)

        assert full.size == space.num_coords and full.sum() == space.num_nodes


def test__function_space_get_dof_nodes(construct_mesh, elastic_on, subtests):
    """P1 on a QUAD9 numbers its vertices first, so no row table holds the mid nodes."""
    mesh = construct_mesh(ElemType.QUAD9)
    mesh_p1 = mesh._with_function_space(ELASTIC, 1)
    space = mesh_p1._get_function_space(ELASTIC)
    vertices = mesh.group_elem.connect[:, : mesh.group_elem.num_vertices].ravel()
    for name, ids, expected in (
        ("every node", mesh.nodes, np.sort(vertices)),
        ("mid nodes only", np.setdiff1d(mesh.nodes, vertices), []),
    ):
        with subtests.test(name):
            assert np.array_equal(space.get_dof_nodes(ids), expected)
    with subtests.test("a condition on the left takes the vertices only"):
        simu = elastic_on(mesh_p1)
        nodes_left = mesh_p1.get_nodes_where(lambda x, y, z: x == 0)

        simu.add_dirichlet(nodes_left, [0, 0], ["x", "y"])

        assert simu.get_bc_dofs_dirichlet(ELASTIC).size == 4


def test__function_space_get_assembly(construct_mesh):
    mesh = construct_mesh(ElemType.QUAD4, num_cells=(4, 3))
    space = mesh._get_function_space(ELASTIC)
    group = mesh.group_elem

    assembly = space.get_assembly(group, 2)

    assert assembly.shape == (group.num_elements, 8)
    assert np.array_equal(
        assembly[0, :4],
        [2 * group.connect[0, 0] + d for d in (0, 1)]
        + [2 * group.connect[0, 1] + d for d in (0, 1)],
    ), "each element's dofs, node by node"


def test__function_space_get_dofs(construct_mesh):
    space = construct_mesh(ElemType.QUAD4, num_cells=(4, 3))._get_function_space(
        ELASTIC
    )
    nodes = np.array([1, 3])

    assert np.array_equal(space.get_dofs(nodes, 2), [2, 3, 6, 7])
    assert np.array_equal(space.get_dofs(nodes, 2, [1]), [3, 7]), "selects components"


def test__function_space__get_dofs():
    assert np.array_equal(
        _FunctionSpace._get_dofs(np.array([7, 9]), 2), [14, 15, 18, 19]
    )
    assert _FunctionSpace._get_dofs(np.zeros((0, 4), dtype=int), 2).shape == (0, 8)


def test__function_space__get_rows():
    assembly = np.array([[0, 1], [2, 3]])

    rows = _FunctionSpace._get_rows(assembly)

    assert np.array_equal(rows, [[0, 0, 1, 1], [2, 2, 3, 3]])


def test__function_space__get_columns():
    assembly = np.array([[0, 1], [2, 3]])

    columns = _FunctionSpace._get_columns(assembly)

    assert np.array_equal(columns, [[0, 1, 0, 1], [2, 3, 2, 3]])


@pytest.mark.mpi(serial=True)
def test__function_space__dof_owners(plate_p2, subtests):
    mesh, space = plate_p2
    owners = space._dof_owners

    if mpi.SIZE == 1:
        with subtests.test("none when never partitioned"):
            assert owners is None
    else:
        with subtests.test("partition the dof nodes over the ranks"):
            assert owners is not None and owners.shape == (space.num_nodes,)
            assert (owners >= 0).all() and (owners < mpi.SIZE).all()
            assert (owners != mpi.RANK).any(), "no ghost DOF on this rank"
            owned = space.global_nodes[owned_nodes(space)]
            ids = np.sort(np.concatenate(mpi.allgather(owned, mesh.comm)))
            assert np.array_equal(ids, np.arange(ids.size))


@pytest.mark.mpi(serial=True)
def test__function_space_rank(plate_p2):
    _, space = plate_p2

    assert space.rank == mpi.RANK


@pytest.mark.mpi(serial=True)
def test__function_space_global_nodes(plate_p2):
    _, space = plate_p2

    global_nodes = space.global_nodes

    assert not global_nodes.flags.writeable
    assert global_nodes.shape == (space.num_coords,)
    assert np.unique(global_nodes).size == global_nodes.size


@pytest.mark.mpi(serial=True)
def test__function_space__get_exchange(plate_p2, subtests):
    _, space = plate_p2
    exchange = space._get_exchange()

    if mpi.SIZE == 1:
        with subtests.test("none unless partitioned"):
            assert exchange is None
    else:
        with subtests.test("copies the owners' rows onto the ghosts"):
            assert exchange is not None and exchange.size == space._dof_nodes.size
            owners = space._dof_owners
            ids = space.global_nodes[space._dof_nodes].astype(float)
            values = np.where(owners == mpi.RANK, ids, -1.0)
            mpi._scatter_forward(values, exchange)

            is_ghost = (owners != mpi.RANK) & (owners >= 0)
            assert is_ghost.any()
            assert np.array_equal(values[owners >= 0], ids[owners >= 0])
            assert space._get_exchange() is exchange, "built once"

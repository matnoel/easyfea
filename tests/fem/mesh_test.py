# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import pickle

import numpy as np
import pytest
from scipy.spatial import cKDTree

from easyfea import models, paths, simulations
from easyfea.fem import (
    ElemType,
    GroupElemFactory,
    MatrixType,
    Mesh,
    assemble_projector,
    load_mesh,
    optimize_mesh,
)
from easyfea.geoms import rotate
from easyfea.utilities import Event, mpi
from easyfea.utilities._cache import cached_computed_values
from tests import _ranks
from tests._checks import owned_nodes, rel_error
from tests.fem._checks import (
    assert_all_ranks_hold,
    assert_same_numbering,
    has_no_duplicate_coords,
    held_nodes,
    moved,
    nodes_of_elements_on,
    on_radius,
    owned_elements,
    same_measures,
    tagged_elements,
)

ELASTIC = simulations.mechanics.Elastic.U


@pytest.mark.mpi(serial=True)
def test_Mesh(grid, subtests):
    other = GroupElemFactory.create(ElemType.SEG2, np.array([[0, 1]]), np.zeros((2, 3)))

    with subtests.test("holds at least one group"):
        with pytest.raises(AssertionError):
            Mesh([])
    with subtests.test("needs groups sharing their coordinates"):
        with pytest.raises(AssertionError):
            Mesh([grid.group_elem, other])
    with subtests.test("refuses two groups of one element type"):
        tri = GroupElemFactory.create(
            ElemType.TRI3, np.array([[0, 1, 2]]), np.zeros((3, 3))
        )
        twin = GroupElemFactory.create(
            ElemType.TRI3, np.array([[0, 1, 2]]), np.zeros((3, 3))
        )
        with pytest.raises(ValueError, match="TRI3"):
            Mesh([tri, twin])

    with subtests.test("built from its own list behaves like the mesh"):
        from_list = Mesh(grid._list_group_elem)
        assert from_list.num_elements == grid.num_elements
        assert from_list.num_nodes == grid.num_nodes
        assert from_list.group_elem is grid.group_elem

    text = str(grid)

    with subtests.test("str names the counts"):
        assert "num_elements" in text and "num_nodes" in text
    if mpi.SIZE == 1:
        with subtests.test("str serial prints plain counts"):
            assert f"num_nodes: {grid.num_nodes}" in text
    else:
        with subtests.test(
            "str partitioned prints the whole mesh, this rank in parentheses"
        ):
            node_owners = next(iter(grid._list_group_elem))._node_owners
            owned = int(np.count_nonzero(node_owners == mpi.RANK))
            total = grid.comm.allreduce(owned)
            assert total > grid.num_nodes or mpi.SIZE == 1
            assert f"{total} ({grid.num_nodes} on rank {mpi.RANK})" in text


def test_Mesh__reset_matrix(grid):
    mesh = grid.copy()
    jacobian = mesh.group_elem.get_jacobian(MatrixType.RIGI)

    mesh._reset_matrix()

    assert mesh.group_elem.get_jacobian(MatrixType.RIGI) is not jacobian


def test_Mesh_get_list_group_elem(grid, mixed, subtests):
    def elem_types(dim=None):
        return [group_elem.elem_type for group_elem in grid.get_list_group_elem(dim)]

    with subtests.test("filters by dimension"):
        assert elem_types() == [ElemType.QUAD4]
        assert elem_types(1) == [ElemType.SEG2]
        assert elem_types(0) == [ElemType.POINT]
        assert grid.get_list_group_elem(3) == []
    with subtests.test("one group per type of a mixed mesh"):
        assert len(mixed.get_list_group_elem()) == 2
    with subtests.test("takes no elem_type"):
        with pytest.raises(TypeError):
            grid.get_list_group_elem(elem_type=ElemType.SEG2)


def test_Mesh_get_group_elem(grid, subtests):
    with subtests.test("the line group of a 2D mesh"):
        assert grid.get_group_elem(ElemType.SEG2).elem_type is ElemType.SEG2
    with subtests.test("the main group"):
        assert grid.get_group_elem(ElemType.QUAD4) is grid.group_elem
    with subtests.test("no group of that type"):
        with pytest.raises(ValueError, match="no group"):
            grid.get_group_elem(ElemType.TRI3)


def test_Mesh__list_group_elem(grid, mixed, subtests):
    with subtests.test("every dimension, in storage order"):
        assert {group_elem.elem_type for group_elem in grid._list_group_elem} == {
            ElemType.POINT,
            ElemType.SEG2,
            ElemType.QUAD4,
        }
    with subtests.test("the groups of a mixed mesh"):
        assert len(mixed._list_group_elem) == 4


def test_Mesh_group_elem(grid, mixed, subtests):
    with subtests.test("the main group"):
        assert grid.group_elem.elem_type is ElemType.QUAD4
    with subtests.test("ambiguous on a mixed mesh"):
        with pytest.raises(Exception, match="several groups|ragged"):
            mixed.group_elem


def test_Mesh_elem_type(grid):
    assert grid.elem_type is ElemType.QUAD4


def test_Mesh_num_elements(grid, mixed, subtests):
    with subtests.test("one group"):
        assert grid.num_elements == 12
    with subtests.test("every main group"):
        assert (
            mixed.num_elements
            == sum(
                group_elem.num_elements for group_elem in mixed.get_list_group_elem()
            )
            == 4 + 8
        )


def test_Mesh_num_nodes(grid):
    assert grid.num_nodes == 20


def test_Mesh_dim(grid, slab):
    assert grid.dim == 2 and slab.dim == 3


def test_Mesh_in_dim(grid):
    tilted = grid.copy()
    tilted.rotate(30, axis=(1, 0, 0))

    assert grid.in_dim == 2
    assert tilted.in_dim == 3


def test_Mesh__get_realistic_vector_magnitude(grid):
    radius = np.linalg.norm([2, 1.5])

    assert rel_error(grid._get_realistic_vector_magnitude(0.1), 0.1 * radius) < 1e-12


def test_Mesh_copy(grid, subtests):
    copied = grid.copy()

    with subtests.test("is independent"):
        copied.translate(1)

        assert copied.coord[:, 0].min() == 1 and grid.coord[:, 0].min() == 0
    with subtests.test("keeps the geometry and the tags"):
        assert np.array_equal(copied.connect, grid.connect)
        assert copied.group_elem.node_tags == grid.group_elem.node_tags
    with subtests.test("carries no observer"):
        material = models.mechanics.elastic.Isotropic(1.0, 0.3)
        observer = simulations.mechanics.Elastic(grid, material)

        assert grid.observers == [observer]
        assert grid.copy().observers == []
    with subtests.test("starts with no computed values, as a pickle does"):
        cached_computed_values(grid.group_elem)["value"] = 1.0

        assert cached_computed_values(grid.copy().group_elem) == {}
        loaded = pickle.loads(pickle.dumps(grid))
        assert cached_computed_values(loaded.group_elem) == {}
        assert cached_computed_values(grid.group_elem)["value"] == 1.0


@pytest.mark.mpi(serial=True)
def test_Mesh_merge(construct_mesh, subtests):
    if mpi.SIZE > 1:
        with subtests.test("refuses a partitioned mesh"):
            partitioned = construct_mesh(ElemType.TRI3, num_cells=3, is_organised=False)

            with pytest.raises(ValueError, match="partitioned"):
                Mesh.merge([partitioned, partitioned])
        return
    with subtests.test("adjacent 2D meshes: area, shared nodes merged"):
        for elem_type in ElemType.get_list_elem_type(2):
            left = construct_mesh(elem_type)
            right = construct_mesh(elem_type)
            right.translate(1)

            merged = Mesh.merge([left, right])

            assert abs(merged.area - 2.0) / 2.0 < 1e-10, elem_type
            assert merged.num_nodes < left.num_nodes + right.num_nodes
            assert has_no_duplicate_coords(merged)
    with subtests.test("adjacent 3D meshes: volume, shared nodes merged"):
        for elem_type in ElemType.get_list_elem_type(3):
            left = construct_mesh(elem_type)
            right = construct_mesh(elem_type)
            right.translate(1)

            merged = Mesh.merge([left, right])

            assert abs(merged.volume - 2.0) / 2.0 < 1e-10, elem_type
            assert merged.num_nodes < left.num_nodes + right.num_nodes
            assert has_no_duplicate_coords(merged)
    mesh = construct_mesh(ElemType.QUAD4, num_cells=2)
    with subtests.test("a single mesh returns itself"):
        result, mapping = Mesh.merge([mesh], return_mapping=True)

        assert Mesh.merge([mesh]) is mesh and result is mesh
        assert len(mapping) == 1
        np.testing.assert_array_equal(mapping[0], np.arange(mesh.num_nodes))
    with subtests.test("construct_unique_elements removes the duplicates"):
        merged = Mesh.merge([mesh, mesh], construct_unique_elements=True)
        kept = Mesh.merge([mesh, mesh], construct_unique_elements=False)

        assert merged.num_elements == mesh.num_elements
        assert merged.num_nodes == mesh.num_nodes
        assert kept.num_elements == 2 * mesh.num_elements
    with subtests.test("merge_points_tol merges the near coincident nodes only"):

        def perturbed(d):
            copy = mesh.copy()
            copy.coord = mesh.coord + d
            return copy

        assert Mesh.merge([mesh, perturbed(1e-13)]).num_nodes == mesh.num_nodes
        assert Mesh.merge([mesh, perturbed(1e-11)]).num_nodes == 2 * mesh.num_nodes
    left = construct_mesh(ElemType.QUAD4)
    right = construct_mesh(ElemType.QUAD4)
    right.translate(1)
    with subtests.test("without merging the points, concatenates them"):
        merged = Mesh.merge([left, right], merge_points=False)

        assert merged.num_nodes == left.num_nodes + right.num_nodes
        assert abs(merged.area - 2.0) / 2.0 < 1e-10
    with subtests.test("the mapping sends each node to its merged position"):
        merged, mapping = Mesh.merge([left, right], return_mapping=True)

        assert len(mapping) == 2
        np.testing.assert_allclose(merged.coord[mapping[0]], left.coord, atol=1e-12)
        np.testing.assert_allclose(merged.coord[mapping[1]], right.coord, atol=1e-12)
        shared_left = mapping[0][left.coord[:, 0] == 1.0]
        shared_right = mapping[1][right.coord[:, 0] == 1.0]
        assert set(shared_left) == set(shared_right)
    with subtests.test("tags survive a mixed merge"):
        tris = construct_mesh(ElemType.TRI3, is_organised=False)
        tris.translate(1)
        merged, mapping = Mesh.merge([left, tris], return_mapping=True)

        for mesh_i, nodes in zip([left, tris], mapping):
            group_elem = mesh_i.group_elem
            merged_group = merged.get_group_elem(group_elem.elem_type)
            assert merged_group.element_tags == ["S0"]
            np.testing.assert_array_equal(
                merged_group.get_elements_tag("S0"), np.arange(group_elem.num_elements)
            )
            np.testing.assert_array_equal(
                np.sort(merged_group.get_nodes_tag("S0")),
                np.unique(nodes[group_elem.get_nodes_tag("S0")]),
            )
    with subtests.test("tags follow the kept duplicates"):
        merged = Mesh.merge([mesh, mesh])

        for elem_type in [ElemType.POINT, ElemType.SEG2, ElemType.QUAD4]:
            group_elem = mesh.get_group_elem(elem_type)
            merged_group = merged.get_group_elem(elem_type)
            assert merged_group.element_tags == group_elem.element_tags
            assert tagged_elements(merged_group) == tagged_elements(group_elem)


def test_Mesh_translate(boxes, subtests):
    shift = np.array([0.3, -1.2, 2.5])
    for mesh in boxes:
        with subtests.test(elem_type=str(mesh.elem_type)):
            copy = mesh.copy()

            copy.translate(*shift)

            assert rel_error(copy.center, mesh.center + shift) < 1e-12
            same_measures(mesh, copy)


def test_Mesh_rotate(boxes, subtests):
    pivot = (0.5, -1, 2)
    for mesh in boxes:
        for name, axis in [("z", (0, 0, 1)), ("oblique", (1, 3, -1))]:
            with subtests.test(elem_type=str(mesh.elem_type), axis=name):
                copy = mesh.copy()

                copy.rotate(37, pivot, axis)

                expected = rotate(mesh.center, 37, pivot, axis)[0]
                assert rel_error(copy.center, expected) < 1e-12
                same_measures(mesh, copy)


def test_Mesh_mirror(boxes, subtests):
    for mesh in boxes:
        with subtests.test(elem_type=str(mesh.elem_type)):
            mirrored = mesh.copy()

            mirrored.mirror((1, 0, 0), (1, 0, 0))

            expected = mesh.center * [-1, 1, 1] + [2, 0, 0]
            assert rel_error(mirrored.center, expected) < 1e-12
            same_measures(mesh, mirrored)


def test_Mesh_nodes(grid, mixed, subtests):
    with subtests.test("those of the main groups"):
        assert np.array_equal(grid.nodes, np.arange(grid.num_nodes))
        assert np.array_equal(mixed.nodes, np.arange(mixed.num_nodes))
    with subtests.test("every node is owned in serial"):
        for mesh in (grid, mixed):
            space = mesh._get_function_space()
            assert np.array_equal(owned_nodes(space), mesh.nodes)


@pytest.mark.mpi(serial=True)
def test_Mesh_global_nodes(construct_mesh, subtests):
    mesh = construct_mesh(ElemType.TRI3, num_cells=3, is_organised=False)

    global_nodes = mesh.global_nodes

    with subtests.test("is read only and numbers the nodes"):
        assert not global_nodes.flags.writeable
        assert global_nodes.shape == (mesh.num_nodes,)
        assert np.all(np.diff(global_nodes) > 0)
    if mpi.SIZE == 1:
        with subtests.test("is arange(nn) when never partitioned"):
            assert np.array_equal(global_nodes, np.arange(mesh.num_nodes))


def test_Mesh_coord(grid, tetra_p2, recorder, subtests):
    with subtests.test("moves every group and notifies"):
        mesh = grid.copy()
        mesh._add_observer(recorder)
        coord = mesh.coord
        coord[:, 0] *= 2

        mesh.coord = coord

        assert np.array_equal(mesh.coord, coord)
        assert rel_error(mesh.area, 2 * grid.area) < 1e-12
        assert mesh.get_list_group_elem(0)[0].coord[:, 0].max() == 8
        assert recorder.events == [Event.MESH_MODIFIED]
    changes = {
        "translate": lambda mesh: mesh.translate(1.0, 2.0),
        "rotate": lambda mesh: mesh.rotate(30.0),
        "mirror": lambda mesh: mesh.mirror(),
        "coord": lambda mesh: setattr(mesh, "coord", mesh.coord * 2),
    }
    for name, change in changes.items():
        with subtests.test(f"{name} leaves the numbering of its space"):
            mesh = tetra_p2.copy()
            space = mesh._get_function_space(ELASTIC)
            before = mesh.copy()

            change(mesh)

            assert mesh._get_function_space(ELASTIC) is space
            assert_same_numbering(mesh, before, ELASTIC)


def test_Mesh_connect(grid):
    assert np.array_equal(grid.connect, grid.group_elem.connect)


@pytest.mark.mpi(serial=True)
def test_Mesh__gather(grid, construct_mesh, subtests):
    with subtests.test("is the mesh in serial"):
        if mpi.SIZE == 1:
            assert grid._gather() is grid
    if mpi.SIZE > 1:
        with subtests.test("is the whole mesh on rank 0"):
            mesh = construct_mesh(ElemType.TRI3, num_cells=3, is_organised=False)

            whole = mesh._gather()

            if mpi.RANK == 0:
                assert whole is not None and whole.num_elements > 0
                assert not whole.is_partitioned
            else:
                assert whole is None


def test_Mesh__get_owned_part(grid, subtests):
    part = grid._get_owned_part()

    with subtests.test("holds every node in global ids"):
        assert np.array_equal(part.nodes, grid.global_nodes)
        assert np.array_equal(part.coord, grid.coord)
    with subtests.test("owns every element in serial"):
        for group_elem in grid._list_group_elem:
            elem_type = group_elem.elem_type
            group = part.groups[elem_type]
            assert np.array_equal(
                np.sort(group.elements), np.arange(group_elem.num_elements)
            )


def test_Mesh__get_assembled(grid, mixed, subtests):
    for name, mesh in [("one group", grid), ("mixed", mixed)]:
        with subtests.test(name):
            rebuilt = Mesh._get_assembled([mesh._get_owned_part()])

            assert np.array_equal(rebuilt.coord, mesh.coord)
            for group_elem in mesh._list_group_elem:
                elem_type = group_elem.elem_type
                other = rebuilt.get_group_elem(elem_type)
                assert np.array_equal(other.connect, group_elem.connect)
                assert other.node_tags == group_elem.node_tags


def test_Mesh_verbosity(grid, capsys):
    mesh = Mesh(grid._list_group_elem, verbosity=True)

    assert mesh.verbosity and not grid.verbosity
    assert "elem_type: QUAD4" in capsys.readouterr().out


def test_Mesh_get_connectivity_matrix(grid, mixed, subtests):
    with subtests.test("one group"):
        connect_n_e = grid.get_connectivity_matrix()

        assert connect_n_e.shape == (grid.num_nodes, grid.num_elements)
    with subtests.test("stacks the main groups"):
        connect_n_e = mixed.get_connectivity_matrix()
        npe = np.concatenate(
            [
                [group_elem.num_nodes_per_element] * group_elem.num_elements
                for group_elem in mixed.get_list_group_elem()
            ]
        )

        assert connect_n_e.shape == (mixed.num_nodes, mixed.num_elements)
        assert np.array_equal(np.ravel(connect_n_e.sum(0)), npe)


def test_Mesh_get_assembly(grid):
    assert np.array_equal(grid.get_assembly(2), grid.group_elem.get_assembly(2))


def test_Mesh__get_function_space(tets_under_prisms, elastic_on, subtests):
    mesh = tets_under_prisms(ElemType.TETRA4, ElemType.PRISM6)
    with subtests.test("its geometry's when it has no other"):
        space = mesh._get_function_space(ELASTIC)

        assert space.num_nodes == mesh.num_nodes
    with subtests.test("the rule samples the geometry where the field integrates"):
        # P2 on TETRA4 + PRISM6 integrates rigi on TETRA10 + PRISM18: data sampled on the geometry at the space's rule lands on those points
        for order in (1, 2):
            mesh_pk = mesh._with_function_space(ELASTIC, order)
            space = mesh_pk._get_function_space(ELASTIC)
            for group_elem, space_group in zip(
                mesh_pk.get_list_group_elem(3), space.get_list_group_elem(3)
            ):
                for matrix_type in (MatrixType.RIGI, MatrixType.MASS):
                    rule = space.get_rule(space_group, matrix_type)

                    sampled = group_elem.get_quadrature_coordinates(rule)
                    integrated = space_group.get_quadrature_coordinates(matrix_type)

                    assert sampled.shape == integrated.shape
                    assert rel_error(sampled, integrated) < 1e-14
        mesh_p2 = mesh._with_function_space(ELASTIC, 2)
        tetra = mesh_p2.get_group_elem(ElemType.TETRA4)
        space = mesh_p2._get_function_space(ELASTIC)
        space_group = next(
            group_elem
            for group_elem in space.get_list_group_elem(3)
            if group_elem.elem_type == ElemType.TETRA10
        )
        rule = space.get_rule(space_group, MatrixType.RIGI)
        assert tetra.get_quadrature(rule).num_quadrature_points == 4
    with subtests.test("simulations on one mesh share its space"):
        mesh_p2 = mesh._with_function_space(ELASTIC, 2)

        first, second = elastic_on(mesh_p2), elastic_on(mesh_p2)

        assert first._get_function_space() is second._get_function_space()
        assert first._get_function_space() is mesh_p2._get_function_space(ELASTIC)


def test_Mesh__get_lists_group_elem(grid, mixed, subtests):
    with subtests.test("the mesh alone when it has no space"):
        assert grid._get_lists_group_elem(2) == [grid.get_list_group_elem(2)]
    with subtests.test("the mesh, then each space"):
        mesh = mixed._with_function_space(ELASTIC, 2)

        lists = mesh._get_lists_group_elem(2)

        assert lists == [
            mesh.get_list_group_elem(2),
            mesh._get_function_space(ELASTIC).get_list_group_elem(2),
        ]
        assert [{group.elem_type for group in groups} for groups in lists] == [
            {ElemType.QUAD4, ElemType.TRI3},
            {ElemType.QUAD9, ElemType.TRI6},
        ]


@pytest.mark.mpi(serial=True)
def test_Mesh__with_function_space(
    construct_mesh, tets_under_prisms, elastic_on, tmp_path, subtests
):
    if mpi.SIZE > 1:
        with subtests.test("a piece takes a space without communicating"):
            # a detached piece, held whole by its rank: only rank 0 acts, so any collective call would wait forever
            mesh = construct_mesh(ElemType.TRI3, num_cells=3, is_organised=False)
            piece = pickle.loads(pickle.dumps(mesh))
            if mpi.RANK == 0:
                assert piece.comm is None

                piece._with_function_space(ELASTIC, 2)

                assert piece.area > 0
        with subtests.test("the space groups take their group partition"):
            mesh = construct_mesh(
                ElemType.TRI3, num_cells=3, is_organised=False
            )._with_function_space(ELASTIC, 2)
            space = mesh._get_function_space(ELASTIC)

            for group_elem, space_group in zip(
                mesh.get_list_group_elem(), space.get_list_group_elem()
            ):
                assert space_group.is_partitioned
                assert space_group.rank == group_elem.rank
                assert np.array_equal(
                    owned_elements(space_group), owned_elements(group_elem)
                )
                owned = np.flatnonzero(space_group._node_owners == space_group.rank)
                assert np.array_equal(owned, owned_nodes(space))
        for order in (2, 3):
            with subtests.test(f"order {order} has the serial ids over the ranks"):
                mesh = _ranks.order_mesh(order)
                space = mesh._get_function_space(ELASTIC)
                held = held_nodes(space)
                global_nodes = space.global_nodes

                serial = _ranks.serial_run("space", str(order))["coord"]

                assert (
                    mpi.reduce_max(int(global_nodes.max()), mesh.comm) + 1
                    == serial.shape[0]
                )
                np.testing.assert_allclose(
                    space.coord[held], serial[global_nodes[held]], rtol=0, atol=1e-12
                )
                owned = np.concatenate(
                    mpi.allgather(global_nodes[owned_nodes(space)], mesh.comm)
                )
                assert np.array_equal(np.sort(owned), np.arange(serial.shape[0]))
        return
    with subtests.test("returns a new mesh and leaves the original"):
        mesh = construct_mesh(ElemType.TETRA4, num_cells=2)
        simu = elastic_on(mesh)
        space = mesh._get_function_space(ELASTIC)
        K = simu.assemble()[0]

        mesh_p2 = mesh._with_function_space(ELASTIC, 2)
        mesh_p2.translate(1.0)

        assert mesh_p2 is not mesh and mesh_p2.observers == []
        assert mesh._get_function_space(ELASTIC) is space
        assert space.num_nodes == mesh.num_nodes
        assert np.array_equal(
            mesh.coord, construct_mesh(ElemType.TETRA4, num_cells=2).coord
        )
        simu.request_update()
        assert simu.mesh is mesh and (simu.assemble()[0] != K).nnz == 0
    with subtests.test("is the complete space_group of each group"):
        # its points are those of the mesh of that order, one at each place in every element: one per node, interface edge and face included
        cases = {
            "TETRA4+PRISM6": (
                tets_under_prisms(ElemType.TETRA4, ElemType.PRISM6),
                tets_under_prisms(ElemType.TETRA10, ElemType.PRISM18),
                2,
            ),
            "HEXA8": (
                construct_mesh(ElemType.HEXA8),
                construct_mesh(ElemType.HEXA27),
                2,
            ),
            "QUAD4+TRI3": (
                construct_mesh(ElemType.QUAD4, ElemType.TRI3, num_cells=2),
                construct_mesh(ElemType.QUAD9, ElemType.TRI6, num_cells=2),
                2,
            ),
            "QUAD9+TRI3": (
                construct_mesh(ElemType.QUAD9, ElemType.TRI3, num_cells=2),
                construct_mesh(ElemType.QUAD9, ElemType.TRI6, num_cells=2),
                2,
            ),
            "QUAD8": (
                construct_mesh(ElemType.QUAD8, num_cells=2),
                construct_mesh(ElemType.QUAD9, num_cells=2),
                2,
            ),
            "TRI3 order 3": (
                construct_mesh(ElemType.TRI3, num_cells=2),
                construct_mesh(ElemType.TRI10, num_cells=2),
                3,
            ),
            "TRI3 order 4": (
                construct_mesh(ElemType.TRI3, num_cells=2),
                construct_mesh(ElemType.TRI15, num_cells=2),
                4,
            ),
        }
        for name, (mesh, raised, order) in cases.items():
            mesh_pk = mesh._with_function_space(ELASTIC, order)
            space = mesh_pk._get_function_space(ELASTIC)
            space_groups = {
                group_elem.elem_type.topology: group_elem
                for group_elem in raised._list_group_elem
            }

            points, places = [], []
            for group_elem in mesh_pk.get_list_group_elem():
                if group_elem.dim == 0:
                    continue
                space_group = space_groups[group_elem.elem_type.topology]
                connect = space.get_connect(group_elem)
                assert connect.shape == space_group.connect.shape, name
                # where each point sits: the geometry's map at the space group's reference nodes
                xi = space_group.get_local_coords()
                N = group_elem._eval_functions(group_elem._get_shape_functions(), xi)[
                    :, 0
                ]
                points.append(connect.ravel())
                places.append((N @ mesh_pk.coord[group_elem.connect]).reshape(-1, 3))
            distance, nodes = cKDTree(raised.coord).query(np.vstack(places))
            pairs = np.unique(np.column_stack([np.concatenate(points), nodes]), axis=0)

            assert distance.max() < 1e-12, name
            assert space.num_nodes == raised.num_nodes == pairs.shape[0], name
            assert (
                np.unique(pairs[:, 0]).size
                == np.unique(pairs[:, 1]).size
                == raised.num_nodes
            ), name
    with subtests.test("keeps the geometry nodes it holds"):
        # a space-group node at a geometry node's place is that node: QUAD8, 2 appends the centres only; TETRA10, 1 keeps the vertices only
        quad8 = construct_mesh(ElemType.QUAD8, num_cells=2)
        cases = {
            "QUAD8, 2": (quad8, 2, quad8.num_nodes + quad8.num_elements),
            "TETRA10, 1": (
                construct_mesh(ElemType.TETRA10, num_cells=2),
                1,
                construct_mesh(ElemType.TETRA4, num_cells=2).num_nodes,
            ),
        }
        for name, (mesh, order, nn) in cases.items():
            mesh_pk = mesh._with_function_space(ELASTIC, order)
            space = mesh_pk._get_function_space(ELASTIC)

            assert space.num_nodes == nn, name
            for group_elem in mesh_pk._list_group_elem:
                connect = space.get_connect(group_elem)
                n = min(connect.shape[1], group_elem.num_nodes_per_element)
                assert np.array_equal(connect[:, :n], group_elem.connect[:, :n]), name
    with subtests.test("raises on an order it cannot build"):
        tetra = construct_mesh(ElemType.TETRA4)

        with pytest.raises(ValueError, match="order 3"):
            tetra._with_function_space(ELASTIC, 3)
        with pytest.raises(ValueError, match="order 0"):
            tetra._with_function_space(ELASTIC, 0)
    with subtests.test("P2 on TETRA4 numbers as a straight TETRA10"):
        # same DOFs per element once each point is relabelled to the TETRA10 node at its place; the nodes first, then the appended points nn + k
        mesh = construct_mesh(ElemType.TETRA4, num_cells=2)
        tetra10 = construct_mesh(ElemType.TETRA10, num_cells=2)
        mesh_p2 = mesh._with_function_space(ELASTIC, 2)
        space = mesh_p2._get_function_space(ELASTIC)
        group_elem = mesh_p2.group_elem
        connect = space.get_connect(group_elem)

        # points of a straight element: the linear map at the TETRA10 reference nodes
        xi = tetra10.group_elem.get_local_coords()
        N = np.column_stack([1 - xi.sum(1), xi])
        coord = np.empty((space.num_nodes, 3))
        coord[connect] = N @ mesh_p2.coord[group_elem.connect]
        distance, relabel = cKDTree(tetra10.coord).query(coord)
        centers = cKDTree(tetra10.coord[tetra10.connect].mean(1))
        _, elements = centers.query(mesh.coord[mesh.connect].mean(1))
        dofs = (relabel[:, None] * 3 + np.arange(3)).ravel()

        assert distance.max() < 1e-12 and np.unique(relabel).size == tetra10.num_nodes
        assert (
            elastic_on(mesh_p2).displacement.size
            == elastic_on(tetra10).displacement.size
        )
        assert np.array_equal(
            dofs[space.get_assembly(group_elem, 3)],
            tetra10.group_elem.get_assembly(3)[elements],
        )
        assert np.array_equal(connect[:, :4], group_elem.connect)
        assert np.array_equal(
            np.unique(connect[:, 4:]), np.arange(mesh.num_nodes, space.num_nodes)
        )
        assert np.array_equal(
            space.get_dofs(np.arange(mesh.num_nodes), 3), np.arange(mesh.num_nodes * 3)
        )
    with subtests.test("the choice survives save, load_mesh and a mesh swap"):
        mesh_p2 = tets_under_prisms(ElemType.TETRA4, ElemType.PRISM6)
        mesh_p2 = mesh_p2._with_function_space(ELASTIC, 2)

        loaded = load_mesh(mesh_p2.save(str(tmp_path), "meshP2"))

        assert_same_numbering(loaded, mesh_p2, ELASTIC)
        simu = elastic_on(mesh_p2)
        simu.folder = str(tmp_path / "run")
        simu.save_iter()
        simu.mesh = construct_mesh(ElemType.TETRA4, num_cells=2)
        simu.save_iter()
        simu.save(simu.folder)

        reloaded = simulations.load_simu(simu.folder)
        reloaded.set_iter(0)

        assert_same_numbering(reloaded.mesh, mesh_p2, ELASTIC)
        assert (
            reloaded.displacement.size == simu._get_dict_results(0)["displacement"].size
        )


@pytest.mark.mpi(serial=True)
def test_Mesh_is_partitioned(grid, construct_mesh, subtests):
    with subtests.test("False when this rank holds the mesh whole"):
        if mpi.SIZE == 1:
            assert not grid.is_partitioned
    with subtests.test("only a rank's partition is shared"):
        if mpi.SIZE == 1:
            with pytest.raises(AssertionError):
                grid.copy().is_partitioned = True
    if mpi.SIZE > 1:
        with subtests.test("the owned nodes and elements partition the mesh"):
            mesh = construct_mesh(ElemType.TRI3, num_cells=3, is_organised=False)
            assert mesh.is_partitioned

            nodes = np.concatenate(
                mpi.allgather(
                    mesh.global_nodes[owned_nodes(mesh._get_function_space())],
                    mesh.comm,
                )
            )
            assert np.array_equal(np.sort(nodes), np.arange(nodes.size))
            for group_elem in mesh._list_group_elem:
                owned = group_elem._global_elements[owned_elements(group_elem)]
                elements = np.sort(np.concatenate(mpi.allgather(owned, mesh.comm)))
                assert np.array_equal(elements, np.arange(elements.size))


@pytest.mark.mpi(serial=True)
def test_Mesh_comm(grid, construct_mesh):
    if mpi.SIZE == 1:
        assert grid.comm is None
    else:
        mesh = construct_mesh(ElemType.TRI3, num_cells=3, is_organised=False)

        assert mesh.comm is not None


@pytest.mark.mpi(serial=True)
def test_Mesh__sum_on_owned_elements_e(grid, construct_mesh, request, subtests):
    if mpi.SIZE > 1:
        with subtests.test("counts each element once over the ranks"):
            mesh = construct_mesh(ElemType.TRI3, num_cells=3, is_organised=False)
            group_elem = mesh.group_elem
            total = mpi.reduce_sum(owned_elements(group_elem).size, mesh.comm)
            ones = np.ones(group_elem.num_elements)

            assert mesh._sum_on_owned_elements_e([ones]) == total
        return
    mixed = request.getfixturevalue("mixed")  # merged: serial only
    with subtests.test("sums each group, once"):
        values = [
            np.ones(group_elem.num_elements)
            for group_elem in mixed.get_list_group_elem()
        ]

        assert mixed._sum_on_owned_elements_e(values) == mixed.num_elements
    with subtests.test("one group of a dimension"):
        values = [np.arange(grid.num_elements)]

        assert grid._sum_on_owned_elements_e(values, 2) == values[0].sum()


def test_Mesh_length(grid, subtests):
    with subtests.test("sums the lines"):
        assert rel_error(grid.length, 2 * (4 + 3)) < 1e-12
    with subtests.test("None without a line"):
        point = GroupElemFactory.create(
            ElemType.POINT, np.array([[0]]), np.zeros((1, 3))
        )

        assert Mesh([point]).length is None


def test_Mesh_area(boxes, grid, subtests):
    # the 2 × 1 rectangle, or the 2 × 1 × 1 box whose surface is 10
    for mesh in boxes:
        with subtests.test(elem_type=str(mesh.elem_type)):
            expected = 2.0 if mesh.dim == 2 else 10.0

            assert rel_error(moved(mesh).area, expected) < 1e-10
    with subtests.test("None without a surface"):
        edges = Mesh([grid.get_list_group_elem(1)[0]])

        assert edges.area is None


def test_Mesh_volume(boxes, subtests):
    for mesh in boxes:
        with subtests.test(elem_type=str(mesh.elem_type)):
            if mesh.dim == 2:
                assert mesh.volume is None
            else:
                assert rel_error(moved(mesh).volume, 2.0) < 1e-12


def test_Mesh_center(grid, mixed):
    assert rel_error(grid.center, [2, 1.5, 0]) < 1e-12
    assert rel_error(mixed.center, [2, 1, 0]) < 1e-12


def test_Mesh_get_normals(grid, subtests):
    with subtests.test("point out of the boundary"):
        nodes = grid.get_nodes_where(lambda x, y, z: (x == 4) & (y > 0) & (y < 3))

        normals, used = grid.get_normals(nodes)

        assert np.array_equal(np.sort(used), np.sort(nodes))
        expected = np.tile([1, 0, 0], (nodes.size, 1))
        assert rel_error(np.abs(normals), expected, scale=1.0) < 1e-12
    with subtests.test("rejects an out of range node"):
        with pytest.raises(AssertionError):
            grid.get_normals(np.array([grid.num_nodes]))


@pytest.mark.mpi(serial=True)
def test_Mesh_get_nodes_where(
    grid, square_p2, ring_p2, cylinder_p2, capsys, construct_mesh, request, subtests
):
    if mpi.SIZE > 1:
        with subtests.test("under MPI, closes the nodes of this rank"):
            mesh, _ = cylinder_p2
            space = mesh._get_function_space(ELASTIC)
            local = space.coord[held_nodes(space)]

            nodes = mesh.get_nodes_where(on_radius(0.5), field=ELASTIC)

            # on the circle or its chords, whose sagitta is below this
            expected = local[np.hypot(local[:, 0], local[:, 1]) > 0.5 - 0.02]
            assert_all_ranks_hold(mesh, space, nodes, expected)
        return
    mixed = request.getfixturevalue("mixed")  # merged: serial only
    with subtests.test("selects by coordinates"):
        assert grid.get_nodes_where(lambda x, y, z: x == 0).size == 4
        nodes = mixed.get_nodes_where(lambda x, y, z: y == 0)
        assert np.array_equal(np.sort(mixed.coord[nodes, 0]), np.linspace(0, 4, 5))
    with subtests.test("with a field, a region and its mid nodes"):
        coord = square_p2._get_function_space(ELASTIC).coord

        nodes = square_p2.get_nodes_where(lambda x, y, z: x <= 1, field=ELASTIC)
        vertices = square_p2.get_nodes_where(lambda x, y, z: x <= 1)

        assert set(nodes.tolist()) == set(np.flatnonzero(coord[:, 0] <= 1).tolist())
        assert vertices.max() < square_p2.num_nodes < nodes.max()
    with subtests.test("with a field, a curved boundary closed over its elements"):
        ring, _, _ = ring_p2
        cylinder, _ = cylinder_p2

        def on_ring(x, y, z):
            return on_radius(1.0)(x, y, z) | on_radius(0.75)(x, y, z)

        for mesh, condition in [(ring, on_ring), (cylinder, on_radius(0.5))]:
            nodes = mesh.get_nodes_where(condition, field=ELASTIC)

            # exactly these: no mid node inside the wall
            expected = nodes_of_elements_on(mesh, ELASTIC, condition)
            assert set(nodes.tolist()) == expected
    with subtests.test("with a field, a side a call spans two faces over"):
        strip = construct_mesh(ElemType.TRI3, num_cells=(3, 1))
        strip = strip._with_function_space(ELASTIC, 2)
        coord = strip._get_function_space(ELASTIC).coord
        on_both = strip.get_nodes_where(
            lambda x, y, z: (y == 0) | (y == 1), field=ELASTIC
        )
        on_bottom = strip.get_nodes_where(lambda x, y, z: y == 0, field=ELASTIC)
        on_top = strip.get_nodes_where(lambda x, y, z: y == 1, field=ELASTIC)

        assert np.count_nonzero(coord[on_both, 1] == 0.5) > 0
        assert np.count_nonzero(coord[on_bottom, 1] == 0.5) == 0
        assert np.count_nonzero(coord[on_top, 1] == 0.5) == 0
    with subtests.test("with a field adding no node, closes nothing"):
        iso = construct_mesh(ElemType.TRI6, num_cells=(3, 1))
        for mesh in (iso, iso._with_function_space(ELASTIC, 1)):
            nodes = mesh.get_nodes_where(
                lambda x, y, z: (y == 0) | (y == 1), field=ELASTIC
            )

            coord = mesh._get_function_space(ELASTIC).coord
            assert np.all(np.isin(coord[nodes, 1], (0, 1)))
    with subtests.test("warns once on the geometry of a space adding nodes"):

        def is_left(x, y, z):
            return x == 0

        def warned() -> bool:
            return "field=" in capsys.readouterr().out

        capsys.readouterr()
        mesh = construct_mesh(ElemType.TRI3, num_cells=2)._with_function_space(
            ELASTIC, 2
        )
        mesh.get_nodes_where(is_left)
        assert warned()
        mesh.get_nodes_where(is_left)
        assert not warned()

        mesh = construct_mesh(ElemType.TRI3, num_cells=2)._with_function_space(
            ELASTIC, 2
        )
        mesh.get_nodes_where(is_left, field=ELASTIC)
        assert not warned()

        construct_mesh(ElemType.TRI6, num_cells=2)._with_function_space(
            ELASTIC, 1
        ).get_nodes_where(is_left)
        assert not warned()


def test_Mesh_get_nodes_point(grid):
    nodes = grid.get_nodes_point((0, 0), [(4, 3), (4, 0)])

    assert {tuple(c) for c in grid.coord[nodes, :2]} == {(0, 0), (4, 3), (4, 0)}


def test_Mesh_get_nodes_line(grid, vertical_line, horizontal_line):
    nodes = grid.get_nodes_line(vertical_line, [horizontal_line])

    # x = 1 for y in [0, 2], y = 0 for x in [0, 2], one node in common
    assert nodes.size == 3 + 3 - 1


def test_Mesh_get_nodes_rectangle(grid, selection_rectangle):
    nodes = grid.get_nodes_rectangle(selection_rectangle)

    assert nodes.size == 2 * 3
    assert np.all((grid.coord[nodes, 0] >= 1) & (grid.coord[nodes, 0] <= 2))
    assert np.all((grid.coord[nodes, 1] >= 1) & (grid.coord[nodes, 1] <= 3))


def test_Mesh_get_nodes_circle(grid, circle, ring_p2, subtests):
    for only_on_edge, count in [(True, 4), (False, 5)]:
        with subtests.test(only_on_edge=only_on_edge):
            nodes = grid.get_nodes_circle(circle, only_on_edge=only_on_edge)

            assert nodes.size == count
    with subtests.test("with a field, closed over the ring's elements"):
        ring, outer, inner = ring_p2

        nodes = ring.get_nodes_circle(outer, inner, field=ELASTIC)

        def on_ring(x, y, z):
            return on_radius(1.0)(x, y, z) | on_radius(0.75)(x, y, z)

        assert set(nodes.tolist()) == nodes_of_elements_on(ring, ELASTIC, on_ring)


def test_Mesh_get_nodes_cylinder(slab, circle, cylinder_p2, subtests):
    with subtests.test("through the thickness"):
        nodes = slab.get_nodes_cylinder(circle)

        assert nodes.size == 5 * 3
        distances = np.linalg.norm(slab.coord[nodes, :2] - [2, 1], axis=1)
        assert np.all(distances <= 1 + 1e-12)
    with subtests.test("only on the edge"):
        assert slab.get_nodes_cylinder(circle, only_on_edge=True).size == 4 * 3
    with subtests.test("with a field, closed over its elements"):
        cylinder, base = cylinder_p2

        nodes = cylinder.get_nodes_cylinder(base, only_on_edge=True, field=ELASTIC)

        expected = nodes_of_elements_on(cylinder, ELASTIC, on_radius(0.5))
        assert set(nodes.tolist()) == expected


def test_Mesh_get_elements_nodes(grid, mixed, capsys, subtests):
    with subtests.test("grows by neighbor layers"):
        corner = grid.get_nodes_point((0, 0))

        touching = grid.get_elements_nodes(corner, exclusively=False)
        second = grid.get_elements_nodes(corner, exclusively=False, neighbor_layer=2)
        everything = grid.get_elements_nodes(
            corner, exclusively=False, neighbor_layer=10
        )

        assert touching.size == 1 and second.size == 4
        assert everything.size == grid.num_elements
        assert "All the neighbors" in capsys.readouterr().out
    with subtests.test("numbers the elements of a mixed mesh group after group"):
        # global numbering follows get_list_group_elem: the TRI3 block sits at its offset
        groups = mixed.get_list_group_elem()
        offset = sum(
            group_elem.num_elements
            for group_elem in groups[
                : [group_elem.elem_type for group_elem in groups].index(ElemType.TRI3)
            ]
        )

        right = mixed.get_elements_nodes(mixed.get_nodes_where(lambda x, y, z: x >= 2))

        assert np.array_equal(np.sort(right), offset + np.arange(8))


def test_Mesh_get_nodes_tags(grid, ring_p2, construct_mesh, capsys, subtests):
    if mpi.SIZE > 1:
        with subtests.test("under MPI, holds the nodes of this rank"):
            # a rank can hold a mid node through a cell without the tagged face it sits on
            mesh = construct_mesh(ElemType.TETRA4, num_cells=2)._with_function_space(
                ELASTIC, 2
            )
            space = mesh._get_function_space(ELASTIC)
            local = space.coord[held_nodes(space)]
            for tag in ("S0", "S1", "S2", "S3", "S4", "S5"):
                nodes = mesh.get_nodes_tags(tag, field=ELASTIC)
                # the plane the tag lies in, from every rank's nodes it holds
                held = nodes[np.isin(nodes, held_nodes(space))]
                coord = np.concatenate(mpi.allgather(space.coord[held], mesh.comm))
                axis = int(np.argmin(np.ptp(coord, axis=0)))
                expected = local[local[:, axis] == coord[0, axis]]
                assert_all_ranks_hold(mesh, space, nodes, expected)
        return
    with subtests.test("unites the tagged nodes"):
        nodes = grid.get_nodes_tags("L0", ["L1"])

        assert nodes.size == 5 + 4 - 1
        assert np.all((grid.coord[nodes, 1] == 0) | (grid.coord[nodes, 0] == 4))
    with subtests.test("an untagged mesh has none"):
        group_elem = GroupElemFactory.create(
            ElemType.SEG2, np.array([[0, 1]]), np.zeros((2, 3))
        )

        nodes = Mesh([group_elem]).get_nodes_tags("L0")

        assert nodes.size == 0 and "no tags" in capsys.readouterr().out
    with subtests.test("with a field, every node of the tagged elements"):
        mesh, _, _ = ring_p2
        group = mesh.get_list_group_elem(1)[0]
        space_group = mesh._get_function_space(ELASTIC).get_list_group_elem(1)[0]
        for tag in group.element_tags:
            nodes = mesh.get_nodes_tags(tag, field=ELASTIC)
            expected = space_group.connect[group.get_elements_tag(tag)]
            assert set(nodes.tolist()) == set(expected.ravel().tolist()), tag
        # no mid node inside the wall
        nodes = mesh.get_nodes_tags(*group.element_tags, field=ELASTIC)
        assert set(nodes.tolist()) == set(space_group.connect.ravel().tolist())
    with subtests.test("warns on the geometry of a space adding nodes"):
        mesh = construct_mesh(ElemType.TRI3, num_cells=2)._with_function_space(
            ELASTIC, 2
        )
        capsys.readouterr()

        mesh.get_nodes_tags("L0")

        assert "field=" in capsys.readouterr().out
        mesh.get_nodes_tags("L0", field=ELASTIC)
        assert "field=" not in capsys.readouterr().out


def test_Mesh_get_elements_tags(grid, capsys, subtests):
    with subtests.test("gives the tagged main elements"):
        assert np.array_equal(
            np.sort(grid.get_elements_tags("S0")), np.arange(grid.num_elements)
        )
    with subtests.test("an untagged mesh has none"):
        group_elem = GroupElemFactory.create(
            ElemType.SEG2, np.array([[0, 1]]), np.zeros((2, 3))
        )

        assert Mesh([group_elem]).get_elements_tags("L0").size == 0
        assert "no tags" in capsys.readouterr().out


def test_Mesh_set_tag(grid, square_p2, subtests):
    with subtests.test("tags every group but the points"):
        mesh = grid.copy()
        nodes = mesh.get_nodes_where(lambda x, y, z: x <= 1)

        mesh.set_tag(nodes, "left")

        assert "left" not in mesh.get_list_group_elem(0)[0].node_tags
        assert "left" in mesh.get_list_group_elem(1)[0].node_tags
        assert mesh.get_elements_tags("left").size == 3
    with subtests.test("reaches the mid nodes of a space"):
        mesh = square_p2.copy()
        coord = mesh._get_function_space(ELASTIC).coord
        nodes_left = mesh.get_nodes_where(lambda x, y, z: x == 0)

        mesh.set_tag(nodes_left, "left")

        nodes = mesh.get_nodes_tags("left", field=ELASTIC)
        assert set(nodes.tolist()) == set(np.flatnonzero(coord[:, 0] == 0).tolist())


def test_Mesh_locate_sol(grid):
    sol = np.arange(grid.num_nodes * 2, dtype=float)

    assert np.array_equal(grid.locate_sol(sol), sol[grid.get_assembly(2)])


def test_Mesh_get_node_values(grid):
    # constant element values stay constant, a scalar stays a vector
    scalar = grid.get_node_values(np.full(grid.num_elements, 3.0))
    vector = grid.get_node_values(np.tile([1.0, -2.0], (grid.num_elements, 1)))

    assert scalar.shape == (grid.num_nodes,) and np.allclose(scalar, 3)
    assert vector.shape == (grid.num_nodes, 2) and np.allclose(vector, [1, -2])
    with pytest.raises(AssertionError):
        grid.get_node_values(np.ones(grid.num_elements + 1))


def test_Mesh_evaluate_dofs_values_at_coordinates(construct_mesh, mixed, subtests):
    for elem_type in ElemType.get_list_elem_type(2) + ElemType.get_list_elem_type(3):
        with subtests.test("exact at the nodes", elem_type=str(elem_type)):
            mesh = construct_mesh(elem_type)
            dofs_values = np.arange(mesh.num_nodes * 2) + 1.0

            values = mesh.evaluate_dofs_values_at_coordinates(mesh.coord, dofs_values)

            # Newton inverse mapping in get_mapping converges to ~1e-12, amplified by max(dofs_values)
            expected = dofs_values.reshape(-1, 2)
            np.testing.assert_allclose(values, expected, rtol=1e-9, atol=1e-12)
    with subtests.test("exact on affine fields of a mixed mesh"):
        points = np.array([[0.3, 0.6, 0], [3.7, 0.2, 0], [2.0, 1.0, 0]])
        f = mixed.coord @ [2.0, -1.0, 0] + 1

        values = mixed.evaluate_dofs_values_at_coordinates(points, f)

        assert rel_error(values[:, 0], points @ [2.0, -1.0, 0] + 1) < 1e-12


def test_Mesh_get_paired_nodes(grid, subtests):
    corners = grid.get_nodes_point((0, 0), (4, 0), (4, 3), (0, 3))
    with subtests.test("pairs the opposite edges"):
        coord = grid.coord[corners][
            np.lexsort((grid.coord[corners, 0], grid.coord[corners, 1]))
        ]
        coord = coord[[0, 1, 3, 2]]  # counterclockwise from the origin

        paired = grid.get_paired_nodes(coord)

        assert paired.shape == (3 + 2, 2)
        offsets = grid.coord[paired[:, 1]] - grid.coord[paired[:, 0]]
        assert {tuple(o) for o in offsets} == {(0, 3, 0), (-4, 0, 0)}
    with subtests.test("from the corner nodes"):
        nodes = [grid.get_nodes_point(p)[0] for p in [(0, 0), (4, 0), (4, 3), (0, 3)]]

        assert grid.get_paired_nodes(np.array(nodes)).shape == (5, 2)


def test_Mesh_get_mesh_size(grid, mixed, construct_mesh, subtests):
    with subtests.test("the cell size"):
        assert np.allclose(grid.get_mesh_size(), 1)
        assert np.allclose(
            grid.get_mesh_size(do_mean=False), np.ones((grid.num_elements, 4))
        )
        assert np.allclose(construct_mesh(ElemType.QUAD9).get_mesh_size(), 1)
    with subtests.test("a mixed mesh"):
        assert mixed.get_mesh_size().size == mixed.num_elements
        with pytest.raises(Exception, match="several groups|ragged"):
            mixed.get_mesh_size(do_mean=False)


def test_Mesh_get_quality(grid, slab, construct_mesh, capsys, subtests):
    for criteria in ["aspect", "angular", "jacobian"]:
        with subtests.test("squares are perfect", criteria=criteria):
            assert rel_error(grid.get_quality(criteria), 1.0) < 1e-12
            quality_n = grid.get_quality(criteria, at_nodes=True)
            assert rel_error(quality_n, 1.0) < 1e-12
    with subtests.test("gamma of right isosceles triangles"):
        # 2 r_inscribed / r_circumscribed = 2(√2 - 1)
        mesh = construct_mesh(ElemType.TRI3, num_cells=(4, 3))

        assert rel_error(mesh.get_quality("gamma"), 2 * (np.sqrt(2) - 1)) < 1e-12
    for name, mesh, criteria in [
        ("gamma on quads", grid, "gamma"),
        ("angular in 3D", slab, "angular"),
        ("unknown", grid, "unknown"),
    ]:
        with subtests.test(f"{name} is None and says so"):
            capsys.readouterr()

            assert mesh.get_quality(criteria) is None
            assert capsys.readouterr().out


def test_Mesh_get_new_mesh_size(grid, subtests):
    with subtests.test("shrinks where the error peaks"):
        error_e = np.ones(grid.num_elements)

        mesh_size_n = grid.get_new_mesh_size(error_e, 1 / 4)

        assert np.allclose(mesh_size_n, 1 / 4)
        with pytest.raises(AssertionError):
            grid.get_new_mesh_size(np.ones(grid.num_elements + 1))
    with subtests.test("refuses an error with nothing to refine"):
        with pytest.raises(ValueError, match="no element to refine"):
            grid.get_new_mesh_size(np.zeros(grid.num_elements))


def test_Mesh_assemble_regulation_projector(grid):
    projector = grid.assemble_regulation_projector(1.0)

    assert rel_error(np.ravel(projector.sum(1)), 1.0) < 1e-12
    inner = grid.get_nodes_point((1, 1))[0]
    assert projector[inner].nnz == 5
    assert np.allclose(
        grid.assemble_regulation_projector(0.5).toarray(), np.eye(grid.num_nodes)
    )


def test_Mesh_save(grid, tmp_path, subtests):
    with subtests.test("writes 'folder/filename.pickle', read back by load_mesh"):
        path = grid.save(str(tmp_path), "grid")

        loaded = load_mesh(path)

        assert path == str(tmp_path / "grid.pickle")
        assert np.array_equal(loaded.coord, grid.coord)
        for elem_type in [ElemType.POINT, ElemType.SEG2, ElemType.QUAD4]:
            group_elem = grid.get_group_elem(elem_type)
            loaded_group = loaded.get_group_elem(elem_type)
            assert np.array_equal(loaded_group.connect, group_elem.connect)
            assert loaded_group.node_tags == group_elem.node_tags
    with subtests.test("gathered, saves the whole mesh"):
        path = grid.save(str(tmp_path / "gathered"), "grid", gather=True)

        assert np.array_equal(load_mesh(path).coord, grid.coord)


def test_Mesh__dump(grid, tmp_path):
    path = str(tmp_path / "grid.pickle")

    grid._dump(path)

    assert not paths.exists(path + ".tmp")
    assert np.array_equal(load_mesh(path).coord, grid.coord)


def test_Mesh__get_data(grid, tetra_p2, subtests):
    with subtests.test("holds each group's connect, partition and tags"):
        groups, spaces = grid._get_data()

        assert set(groups) == {
            group_elem.elem_type for group_elem in grid._list_group_elem
        }
        (connect, coord), partition, tags = groups[ElemType.QUAD4]
        assert np.array_equal(connect, grid.group_elem.connect)
        assert np.array_equal(coord, grid.coord)
        assert tags == grid.group_elem._dict_nodes_tags
        assert spaces == {}
    with subtests.test("holds the spaces not isoparametric"):
        _, spaces = tetra_p2._get_data()

        assert set(spaces) == {ELASTIC}


@pytest.mark.mpi(serial=True)
def test_Mesh__from_data(grid, tetra_p2, construct_mesh, tmp_path, subtests):
    if mpi.SIZE > 1:
        with subtests.test("is detached, its partition kept"):
            mesh = construct_mesh(ElemType.TRI3, num_cells=3, is_organised=False)

            loaded = pickle.loads(pickle.dumps(mesh))
            saved = load_mesh(mesh.save(str(tmp_path / str(mpi.RANK)), "mesh"))

            for detached in (loaded, saved):
                assert not detached.is_partitioned and detached.comm is None
                assert np.array_equal(detached.global_nodes, mesh.global_nodes)
                assert np.array_equal(
                    owned_nodes(detached._get_function_space()),
                    owned_nodes(mesh._get_function_space()),
                )
        return
    for name, mesh in [("a mesh", grid), ("a mesh with a space", tetra_p2)]:
        with subtests.test(f"rebuilds {name} from its data"):
            rebuilt = Mesh._from_data(mesh._get_data())

            assert np.array_equal(rebuilt.coord, mesh.coord)
            for group_elem in mesh._list_group_elem:
                elem_type = group_elem.elem_type
                other = rebuilt.get_group_elem(elem_type)
                assert np.array_equal(other.connect, group_elem.connect)
                assert other.node_tags == group_elem.node_tags
            if mesh is tetra_p2:
                assert_same_numbering(rebuilt, mesh, ELASTIC)
    with subtests.test("pickles to a mesh with no observer"):
        copy = pickle.loads(pickle.dumps(grid))

        assert np.array_equal(copy.coord, grid.coord) and copy.observers == []


def test_load_mesh(grid, tmp_path, subtests):
    with subtests.test("reads what save wrote"):
        path = grid.save(str(tmp_path), "grid")

        assert np.array_equal(load_mesh(path).coord, grid.coord)
    with subtests.test("rejects a missing file"):
        with pytest.raises(AssertionError):
            load_mesh(str(tmp_path / "missing.pickle"))


def test_assemble_projector(grid, slab, mixed, construct_mesh, contour_mesh, subtests):
    a = np.array([1.0, -2.0, 0])
    with subtests.test("carries affine fields exactly"):
        new = construct_mesh(ElemType.TRI3, num_cells=(4, 3), is_organised=False)
        for elem_type in [ElemType.TRI3, ElemType.QUAD4, ElemType.TRI6]:
            old = construct_mesh(elem_type, num_cells=(4, 3))

            projector = assemble_projector(old, new)

            assert projector.shape == (new.num_nodes, old.num_nodes), elem_type
            projected = projector @ (old.coord @ a + 3)
            assert rel_error(projected, new.coord @ a + 3) < 1e-10, elem_type
    with subtests.test("needs meshes of one dimension"):
        with pytest.raises(AssertionError):
            assemble_projector(grid, slab)
    with subtests.test("carries affine fields through distorted elements"):
        distorted = grid.copy()
        coord = distorted.coord
        coord[distorted.get_nodes_point((1, 1)), :2] = [1.2, 0.9]
        distorted.coord = coord

        projected = assemble_projector(distorted, grid) @ (distorted.coord @ a + 3)

        assert rel_error(projected, grid.coord @ a + 3) < 1e-8

    def affine_3d(coord):
        return coord @ np.array([1.0, -2.0, 3.0]) + 0.5

    old = construct_mesh(ElemType.TETRA4, num_cells=(4, 2, 2), is_organised=False)
    new = construct_mesh(ElemType.TETRA4, num_cells=(4, 2, 2))
    with subtests.test("a mesh on itself is the identity"):
        projector = assemble_projector(old, old)

        np.testing.assert_allclose(
            projector.toarray(), np.eye(old.num_nodes), atol=1e-12
        )
    with subtests.test("carries an affine field between unrelated volumes"):
        projector = assemble_projector(old, new)

        np.testing.assert_allclose(
            projector @ affine_3d(old.coord), affine_3d(new.coord)
        )
    with subtests.test("carries an affine field from a mixed mesh"):
        mixed_3d = construct_mesh(ElemType.HEXA8, ElemType.PRISM6, num_cells=2)
        assert len(mixed_3d.get_list_group_elem()) == 2

        projector = assemble_projector(mixed_3d, new)

        np.testing.assert_allclose(
            projector @ affine_3d(mixed_3d.coord), affine_3d(new.coord)
        )
    with subtests.test("extrapolates the nodes outside the old mesh on request"):
        shifted = new.copy()
        shifted.translate(dx=0.1)  # the nodes at x = 4 leave the old mesh
        outside = np.isclose(shifted.coord[:, 0], 4.1)

        projector = assemble_projector(old, shifted, extrapolate=False)
        assert projector[outside].nnz == 0

        projector = assemble_projector(old, shifted)
        np.testing.assert_allclose(
            projector @ affine_3d(old.coord), affine_3d(shifted.coord)
        )
    with subtests.test("raises when extrapolation finds no xi"):
        # around a coarse curved QUAD9 disk, Newton finds no ξ for some outside nodes
        old_disk = contour_mesh(ElemType.QUAD9, mesh_size=2.0)
        new_disk = contour_mesh(ElemType.TRI3, mesh_size=0.5)
        new_disk.coord = new_disk.coord * 1.1

        with pytest.raises(ValueError, match="Newton did not converge"):
            assemble_projector(old_disk, new_disk)


def test_optimize_mesh(do_mesh, aspect_criterion, subtests):
    with subtests.test("returns at once when every element meets the quality"):
        mesh = optimize_mesh(do_mesh, aspect_criterion(0.1))

        assert np.all(mesh.get_quality("aspect") >= 0.1)
    with subtests.test("refines and cleans its pos files"):
        refines: list[str | None] = []

        def recording(refine: str | None) -> Mesh:
            refines.append(refine)
            return do_mesh(refine)

        optimize_mesh(recording, aspect_criterion(0.99), iter_max=1)

        assert refines[0] is None and len(refines) == 2
        assert refines[1] is not None and not paths.exists(refines[1])
    with subtests.test("refuses a criterion that is not callable, before meshing"):
        calls: list[str | None] = []

        with pytest.raises(TypeError, match="criterion"):
            optimize_mesh(
                lambda refine: calls.append(refine) or do_mesh(refine), "aspect"
            )  # type: ignore [arg-type]

        assert calls == []

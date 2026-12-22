# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import copy
import pickle

import numpy as np
import pytest

from easyfea.fem import (
    ElemType,
    FeArray,
    MatrixType,
    Mesh,
    Quadrature,
    GroupElemFactory,
    _GroupElem,
)

from tests._checks import affine, mandel, rel_error
from tests.fem._checks import (
    AFFINE_MAPS,
    REFERENCE_MEASURES,
    assert_second_derivative_of_x2,
    enclosed_measure,
    face_normal,
    owned_elements,
    polygon_normal,
    quadrature_points,
)

ALL = (
    ElemType.get_list_elem_type(1)
    + ElemType.get_list_elem_type(2)
    + ElemType.get_list_elem_type(3)
)
DIM_2_3 = ElemType.get_list_elem_type(2) + ElemType.get_list_elem_type(3)

# of `construct_mesh(elem_type)`: the unit segment, square and cube
# a flat-sided contour and a curved one, with the mesh size of each
CONTOURS = {"rectangle": 1.0, "disc": 0.5}

CENTERS = {1: (0.5, 0, 0), 2: (0.5, 0.5, 0), 3: (0.5, 0.5, 0.5)}

# a symmetric strain and a displacement gradient, cut to the dimension
STRAIN = np.array([[1.0, 0.2, -0.3], [0.2, -0.5, 0.4], [-0.3, 0.4, 2.0]])


def test__GroupElem(subtests):
    with subtests.test("rejects a connect of the wrong width"):
        with pytest.raises(AssertionError):
            GroupElemFactory.create(ElemType.TRI3, np.array([[0, 1]]), np.zeros((3, 3)))
    with subtests.test("rejects coordinates without three columns"):
        with pytest.raises(AssertionError):
            GroupElemFactory.create(ElemType.SEG2, np.array([[0, 1]]), np.zeros((2, 2)))
    with subtests.test("rejects a node without coordinates"):
        with pytest.raises(AssertionError):
            GroupElemFactory.create(ElemType.SEG2, np.array([[0, 2]]), np.zeros((2, 3)))


def test__GroupElem__init_matrix(reference_element):
    group_elem = reference_element(ElemType.QUAD4)
    jacobian = group_elem.get_jacobian(MatrixType.RIGI)
    assert group_elem.get_jacobian(MatrixType.RIGI) is jacobian

    group_elem._init_matrix()

    assert group_elem.get_jacobian(MatrixType.RIGI) is not jacobian


def test__GroupElem_gmsh_id(reference_element, subtests):
    for elem_type, gmsh_id in [
        (ElemType.POINT, 15),
        (ElemType.SEG2, 1),
        (ElemType.TRI3, 2),
        (ElemType.HEXA27, 12),
    ]:
        with subtests.test(elem_type=str(elem_type)):
            group_elem = reference_element(elem_type)

            assert group_elem.gmsh_id == gmsh_id


def test__GroupElem_elem_type(reference_element):
    assert reference_element(ElemType.QUAD9).elem_type is ElemType.QUAD9


def test__GroupElem_topology(reference_element):
    assert reference_element(ElemType.QUAD9).topology == "QUAD"


def test__GroupElem_num_nodes_per_element(reference_element):
    group_elem = reference_element(ElemType.QUAD9)

    assert group_elem.num_nodes_per_element == group_elem.connect.shape[1] == 9
    assert group_elem.num_nodes_per_element == (
        group_elem.num_vertices
        + group_elem.num_edges
        + group_elem.num_faces
        + group_elem.num_volumes
    )


def test__GroupElem_dim(reference_element):
    group_elem = reference_element(ElemType.QUAD9)

    assert group_elem.dim == group_elem.get_local_coords().shape[1] == 2


def test__GroupElem_order(reference_element, subtests):
    for elem_type, order in [
        (ElemType.SEG5, 4),
        (ElemType.TRI10, 3),
        (ElemType.QUAD8, 2),
        (ElemType.HEXA8, 1),
    ]:
        with subtests.test(elem_type=str(elem_type)):
            assert reference_element(elem_type).order == order


def test__GroupElem_in_dim(reference_element, segments, empty_tri3, subtests):
    with subtests.test("reads the coordinates"):
        for coord, in_dim in [
            ([(0, 0, 0), (1, 0, 0)], 1),
            ([(0, 0, 0), (1, 1, 0)], 2),
            ([(0, 0, 0), (1, 0, 1)], 3),
        ]:
            with subtests.test(inDim=in_dim):
                assert segments(coord).in_dim == in_dim
    with subtests.test("of a volume or an empty group"):
        assert reference_element(ElemType.TETRA4).in_dim == 3
        assert empty_tri3.in_dim == 2


def test__GroupElem_num_elements(segments):
    assert segments([(0, 0, 0), (1, 0, 0), (2, 0, 0)]).num_elements == 2


def test__GroupElem_nodes():
    connect = np.array([[4, 2]])
    group_elem = GroupElemFactory.create(ElemType.SEG2, connect, np.zeros((5, 3)))

    assert np.array_equal(group_elem.nodes, [2, 4])
    assert group_elem.nodes.size == 2 and group_elem.num_nodes == 5


def test__GroupElem__nodes_idx(segments, subtests):
    with subtests.test("gives the coord row of each node"):
        connect = np.array([[4, 2]])
        group_elem = GroupElemFactory.create(ElemType.SEG2, connect, np.zeros((5, 3)))

        assert np.array_equal(group_elem._nodes_idx[[2, 4]], [0, 1])
    with subtests.test("is read only"):
        group_elem = segments([(0, 0, 0), (1, 0, 0), (2, 0, 0)])

        with pytest.raises(AttributeError):
            group_elem._nodes_idx = np.arange(3)  # type: ignore [misc]
        for group in (group_elem, pickle.loads(pickle.dumps(group_elem))):
            with pytest.raises(ValueError):
                group._nodes_idx[0] = 1


def test__GroupElem_elements(segments):
    group_elem = segments([(0, 0, 0), (1, 0, 0), (2, 0, 0)])

    assert np.array_equal(group_elem.elements, [0, 1])


def test__GroupElem_num_nodes():
    connect = np.array([[3, 1]])

    assert (
        GroupElemFactory.create(ElemType.SEG2, connect, np.zeros((6, 3))).num_nodes == 6
    )


def test__GroupElem_coord():
    coord = np.arange(12.0).reshape(4, 3)
    group_elem = GroupElemFactory.create(ElemType.SEG2, np.array([[3, 1]]), coord)
    assert np.array_equal(group_elem.coord, coord[[1, 3]])
    length = group_elem.length

    group_elem.coord = 2 * coord

    assert np.array_equal(group_elem.coord, 2 * coord[[1, 3]])
    assert rel_error(group_elem.length, 2 * length) < 1e-12
    with pytest.raises(AssertionError):
        group_elem.coord = coord[:2]


def test__GroupElem_num_vertices(reference_element):
    assert reference_element(ElemType.QUAD9).num_vertices == 4


def test__GroupElem_num_edges(reference_element, subtests):
    for elem_type, num_edges in [
        (ElemType.SEG4, 2),
        (ElemType.TRI6, 3),
        (ElemType.TRI15, 9),
        (ElemType.HEXA20, 12),
    ]:
        with subtests.test(elem_type=str(elem_type)):
            assert reference_element(elem_type).num_edges == num_edges


def test__GroupElem_num_faces(reference_element, subtests):
    for elem_type, num_faces in [
        (ElemType.TRI6, 0),
        (ElemType.TRI10, 1),
        (ElemType.QUAD9, 1),
        (ElemType.HEXA27, 6),
    ]:
        with subtests.test(elem_type=str(elem_type)):
            assert reference_element(elem_type).num_faces == num_faces


def test__GroupElem_num_volumes(reference_element, subtests):
    for elem_type, num_volumes in [
        (ElemType.HEXA20, 0),
        (ElemType.HEXA27, 1),
        (ElemType.PRISM18, 0),
    ]:
        with subtests.test(elem_type=str(elem_type)):
            assert reference_element(elem_type).num_volumes == num_volumes


def test__GroupElem_connect(segments):
    group_elem = segments([(0, 0, 0), (1, 0, 0)])

    group_elem.connect[:] = -1

    assert np.array_equal(group_elem.connect, [[0, 1]])


def test__GroupElem_is_partitioned(segments, partitioned, subtests):
    with subtests.test("a serial group is not partitioned and owns everything"):
        group_elem = segments([(i, 0, 0) for i in range(4)])

        assert not group_elem.is_partitioned
        assert np.array_equal(owned_elements(group_elem), group_elem.elements)
    with subtests.test("a pickled group loads detached"):
        group_elem = partitioned()
        group_elem.is_partitioned = True

        loaded = pickle.loads(pickle.dumps(group_elem))

        assert group_elem.is_partitioned and not loaded.is_partitioned
        assert np.array_equal(owned_elements(loaded), owned_elements(group_elem))
        assert not loaded._global_nodes.flags.writeable  # type: ignore [union-attr]
    with subtests.test("a deep copy stays partitioned"):
        group_elem = partitioned()
        group_elem.is_partitioned = True

        copied = copy.deepcopy(group_elem)

        assert copied.is_partitioned
        assert not copied._global_nodes.flags.writeable  # type: ignore [union-attr]


def test__GroupElem_rank(segments, partitioned, subtests):
    with subtests.test("a serial group is rank 0"):
        assert segments([(0, 0, 0), (1, 0, 0)]).rank == 0
    with subtests.test("a partitioned group reports its rank"):
        assert partitioned(rank=2).rank == 2


def test__GroupElem__set_partition(segments, partitioned, subtests):
    with subtests.test("owns the elements of its rank"):
        group_elem = partitioned()

        assert np.array_equal(owned_elements(group_elem), [0, 2, 3])
        mesh = Mesh([group_elem])
        assert mesh.length == pytest.approx(1101)
    with subtests.test("locks the node arrays"):
        group_elem = partitioned()

        with pytest.raises(ValueError):
            group_elem._global_nodes[0] = 0  # type: ignore [index]
        with pytest.raises(ValueError):
            group_elem._node_owners[0] = 0  # type: ignore [index]
    with subtests.test("needs sorted global ids"):
        group_elem = segments([(i, 0, 0) for i in range(3)])

        with pytest.raises(AssertionError, match="sorted"):
            group_elem._set_partition(np.array([2, 1]), np.zeros(2, int), None, None)


def test__GroupElem__global_elements(segments, empty_tri3, partitioned, subtests):
    with subtests.test("of a serial group are its elements"):
        group_elem = segments([(i, 0, 0) for i in range(4)])

        assert np.array_equal(group_elem._global_elements, group_elem.elements)
    with subtests.test("of a partitioned group are its rows of global elements"):
        assert np.array_equal(partitioned()._global_elements, [1, 2, 3, 5])
    with subtests.test("of an empty group stays int"):
        global_elements = empty_tri3._global_elements

        assert global_elements.size == 0 == empty_tri3.num_elements
        assert global_elements.dtype.kind == "i"


def test__GroupElem__element_owners(segments, partitioned, subtests):
    with subtests.test("is None for a serial group"):
        assert segments([(0, 0, 0), (1, 0, 0)])._element_owners is None
    with subtests.test("gives the rank owning each element"):
        assert np.array_equal(partitioned()._element_owners, [1, 0, 1, 1])


def test__GroupElem__global_nodes(segments, partitioned, subtests):
    with subtests.test("is None for a serial group"):
        assert segments([(0, 0, 0), (1, 0, 0)])._global_nodes is None
    with subtests.test("gives the global number of each node"):
        assert np.array_equal(partitioned()._global_nodes, [2, 3, 4, 6, 7])


def test__GroupElem__node_owners(segments, partitioned, subtests):
    with subtests.test("is None for a serial group"):
        assert segments([(0, 0, 0), (1, 0, 0)])._node_owners is None
    with subtests.test("gives the rank owning each node"):
        assert np.array_equal(partitioned()._node_owners, [0, 1, 1, 1, 1])


def test__GroupElem_get_connectivity_matrix(segments):
    group_elem = segments([(i, 0, 0) for i in range(4)])

    connect_n_e = group_elem.get_connectivity_matrix()

    assert connect_n_e.shape == (4, 3)
    assert np.array_equal(connect_n_e @ np.ones(3), [1, 2, 2, 1])


def test__GroupElem_get_assembly(construct_mesh, subtests):
    for elem_type in ALL:
        with subtests.test(elem_type=str(elem_type)):
            group_elem = construct_mesh(elem_type).group_elem
            connect = group_elem.connect

            assembly_e = group_elem.get_assembly(3)

            assert np.array_equal(assembly_e[:, 0::3], 3 * connect)
            assert np.array_equal(assembly_e[:, 2::3], 3 * connect + 2)


def test__GroupElem__get_assembly():
    assembly_e = _GroupElem._get_assembly(np.array([[2, 0]]), 2)

    assert np.array_equal(assembly_e, [[4, 5, 0, 1]])


def test__GroupElem_get_rows(construct_mesh, empty_tri3, subtests):
    with subtests.test("repeats each dof along the row"):
        for elem_type in ALL:
            with subtests.test(elem_type=str(elem_type)):
                group_elem = construct_mesh(elem_type).group_elem
                assembly_e = group_elem.get_assembly(2)
                ndof = assembly_e.shape[1]

                rows_e = group_elem.get_rows(2).reshape(-1, ndof, ndof)

                expected = np.repeat(assembly_e[:, :, None], ndof, axis=2)
                assert np.array_equal(rows_e, expected)
    with subtests.test("of an empty group"):
        group_elem = empty_tri3

        assert (
            group_elem.get_rows(2).shape == group_elem.get_columns(2).shape == (0, 36)
        )


def test__GroupElem_get_columns(construct_mesh, subtests):
    for elem_type in ALL:
        with subtests.test(elem_type=str(elem_type)):
            group_elem = construct_mesh(elem_type).group_elem
            assembly_e = group_elem.get_assembly(2)
            ndof = assembly_e.shape[1]

            columns_e = group_elem.get_columns(2).reshape(-1, ndof, ndof)

            expected = np.repeat(assembly_e[:, None, :], ndof, axis=1)
            assert np.array_equal(columns_e, expected)


def test__GroupElem__get_basis_transformation_matrix(
    reference_element, segments, subtests
):
    with subtests.test("a segment is orthonormal along it"):
        for name, coord in {
            "x axis": [(0, 0, 0), (1, 0, 0)],
            "plane": [(0, 0, 0), (1, 2, 0)],
            "space": [(0, 0, 0), (1, 2, 3)],
            "space along x": [(0, 0, 0), (2, 0, 0), (2, 0, 3)],
        }.items():
            with subtests.test(coord=name):
                group_elem = segments(coord)

                P_e = group_elem._get_basis_transformation_matrix()

                identity = np.broadcast_to(np.eye(3), P_e.shape)
                assert rel_error(np.swapaxes(P_e, 1, 2) @ P_e, identity) < 1e-12
                tangents = np.diff(np.asarray(coord, dtype=float), axis=0)
                tangents /= np.linalg.norm(tangents, axis=1, keepdims=True)
                assert rel_error(P_e[:, :, 0], tangents) < 1e-12
    with subtests.test("a face has k normal to it"):
        # A face in the plane x + y + z = cst: k = ±(1, 1, 1)/√3.
        A = np.array([[1, 0], [0, 1], [-1, -1]])
        for elem_type in ElemType.get_list_elem_type(2):
            with subtests.test(elem_type=str(elem_type)):
                group_elem = reference_element(elem_type, A)

                P_e = group_elem._get_basis_transformation_matrix(
                    np.ones((group_elem.num_nodes, 3))
                )

                assert rel_error(np.swapaxes(P_e, 1, 2) @ P_e, np.eye(3)[None]) < 1e-12
                assert rel_error(np.abs(P_e[0, :, 2]), np.ones(3) / np.sqrt(3)) < 1e-12
    with subtests.test("a point or a volume is the global frame"):
        for elem_type in [ElemType.POINT, ElemType.HEXA8]:
            with subtests.test(elem_type=str(elem_type)):
                group_elem = reference_element(elem_type)

                assert np.array_equal(
                    group_elem._get_basis_transformation_matrix(), np.eye(3)[None]
                )


def test__GroupElem_get_normals(
    construct_mesh, contour_mesh, reference_element, subtests
):
    with subtests.test("enclose the area"):
        # 1D normals point inward on a counterclockwise contour
        for elem_type in ElemType.get_list_elem_type(2):
            for is_organised in [True, False]:
                for name, mesh_size in CONTOURS.items():
                    with subtests.test(
                        elem_type=str(elem_type),
                        is_organised=is_organised,
                        contour=name,
                    ):
                        mesh = contour_mesh(
                            elem_type,
                            name,
                            mesh_size,
                            is_organised,
                            center=(1, 0.5),
                        )
                        mesh.rotate(30, axis=(0, 0, 1))
                        mesh.translate(-1, 2)

                        assert rel_error(-enclosed_measure(mesh), mesh.area) < 1e-13
    with subtests.test("enclose the volume"):
        for elem_type in ElemType.get_list_elem_type(3):
            for extrude in [(0, 0, 1), (0, 0, -1)]:
                for name, mesh_size in CONTOURS.items():
                    with subtests.test(
                        elem_type=str(elem_type), extrude=extrude, contour=name
                    ):
                        mesh = contour_mesh(
                            elem_type,
                            name,
                            mesh_size,
                            True,
                            extrude,
                            center=(1, 0.5),
                        )
                        mesh.rotate(45, axis=(1, 0, 0))
                        mesh.rotate(45, axis=(0, 1, 0))
                        mesh.translate(-1, 2, 3)

                        assert rel_error(enclosed_measure(mesh), mesh.volume) < 1e-13
    with subtests.test("follow the displacement"):
        # Stretching x by 2 doubles the enclosed volume, read on the deformed configuration.
        for elem_type in ElemType.get_list_elem_type(3):
            with subtests.test(elem_type=str(elem_type)):
                mesh = construct_mesh(elem_type)
                displacement = np.zeros_like(mesh.coord)
                displacement[:, 0] = mesh.coord[:, 0]

                assert rel_error(enclosed_measure(mesh, displacement), 2.0) < 1e-12
                unit_e_q = mesh.get_list_group_elem(2)[0].get_normals(MatrixType.MASS)
                norms = np.linalg.norm(np.asarray(unit_e_q), axis=-1)
                assert rel_error(norms, 1.0) < 1e-12
    with subtests.test("rejects a volume"):
        with pytest.raises(AssertionError):
            reference_element(ElemType.HEXA8).get_normals(MatrixType.MASS)


def test__GroupElem__get_gap_and_normal(construct_mesh, contour_mesh, subtests):
    with subtests.test("measures along the outward normal"):
        # Points pushed off the circle by t along the outward normal sit at gap t.
        for elem_type in ElemType.get_list_elem_type(1):
            with subtests.test(elem_type=str(elem_type)):
                mesh = contour_mesh(
                    ElemType.TRI3 if elem_type == ElemType.SEG2 else ElemType.TRI6,
                    mesh_size=0.4,
                    center=(1, 2),
                )
                surface = mesh.get_list_group_elem(1)[0]
                samples_e_q = surface.get_quadrature_coordinates(MatrixType.MASS)
                outward_e_q = np.asarray(samples_e_q) - [1, 2, 0]
                outward_e_q /= np.linalg.norm(outward_e_q, axis=-1, keepdims=True)

                for t in [0.1, -0.05]:
                    normal_e_q = surface._get_gap_and_normal(samples_e_q)[1]
                    x_e_q = samples_e_q + t * normal_e_q
                    gap_e_q, _ = surface._get_gap_and_normal(
                        x_e_q, coord=np.array([1, 2, 0])
                    )

                    assert rel_error(gap_e_q, t) < 1e-12
                # the normals point away from the center
                assert np.all(np.einsum("eqi,eqi->eq", normal_e_q, outward_e_q) > 0.9)
    with subtests.test("on a patch"):
        mesh = construct_mesh(ElemType.QUAD4, num_cells=(2, 1))
        surface = mesh.get_list_group_elem(1)[0]
        bottom = surface.get_elements_tag("L0")
        x_e_q = FeArray.asfearray(np.array([[[0.6, -0.3, 0.0]]]))

        gap_e_q, normal_e_q = surface._get_gap_and_normal(x_e_q, bottom)

        assert rel_error(gap_e_q, 0.3) < 1e-12
        assert rel_error(normal_e_q, np.array([[[0, -1, 0]]]), scale=1.0) < 1e-12


def test__GroupElem_integrate_over_elements(construct_mesh, subtests):
    for elem_type in ALL:
        for matrix_type in [MatrixType.RIGI, MatrixType.MASS]:
            with subtests.test(elem_type=str(elem_type), matrix_type=matrix_type):
                group_elem = construct_mesh(elem_type).group_elem
                dim = group_elem.dim

                values_e = group_elem.integrate_over_elements(
                    lambda x, y, z: x, matrix_type
                )

                assert values_e.shape == (group_elem.num_elements,)
                assert rel_error(values_e.sum(), CENTERS[dim][0]) < 1e-12
                assert (
                    rel_error(group_elem.integrate_over_elements().sum(), 1.0) < 1e-12
                )


def test__GroupElem_element_measures(construct_mesh, subtests):
    for elem_type in ALL:
        with subtests.test(elem_type=str(elem_type)):
            group_elem = construct_mesh(elem_type).group_elem

            measures_e = group_elem.element_measures

            assert measures_e.shape == (group_elem.num_elements,)
            assert rel_error(measures_e.sum(), 1.0) < 1e-12


def test__GroupElem__get_moments(construct_mesh, subtests):
    for elem_type in ALL:
        with subtests.test(elem_type=str(elem_type)):
            group_elem = construct_mesh(elem_type).group_elem
            center = CENTERS[group_elem.dim]

            moments = group_elem._get_moments().sum(0)
            doubled = group_elem._get_moments(2.0).sum(0)

            # the measure, then the measure times the barycenter
            assert rel_error(moments, [1.0, *center], scale=1.0) < 1e-12
            assert rel_error(doubled, 2 * moments) < 1e-12


def test__GroupElem__get_node_exchange(segments):
    assert segments([(0, 0, 0), (1, 0, 0)])._get_node_exchange() is None


def test__GroupElem__get_element_exchange(segments):
    assert segments([(0, 0, 0), (1, 0, 0)])._get_element_exchange() is None


def test__GroupElem_element_lengths(construct_mesh, subtests):
    for elem_type in ALL:
        with subtests.test(elem_type=str(elem_type)):
            mesh = construct_mesh(elem_type)
            group_elem = mesh.get_list_group_elem(1)[0]
            if mesh.dim == 1:
                assert rel_error(group_elem.length, 1.0) < 1e-12
            assert (
                rel_error(group_elem.element_lengths.sum(), group_elem.length) < 1e-12
            )
            assert mesh.group_elem.element_lengths is None or mesh.dim == 1


def test__GroupElem_length(reference_element):
    assert reference_element(ElemType.QUAD9).length is None


def test__GroupElem_element_areas(construct_mesh, subtests):
    for elem_type in ElemType.get_list_elem_type(2) + ElemType.get_list_elem_type(3):
        with subtests.test(elem_type=str(elem_type)):
            mesh = construct_mesh(elem_type)
            group_elem = mesh.get_list_group_elem(2)[0]
            if mesh.dim == 2:
                assert rel_error(group_elem.area, 1.0) < 1e-12
            assert rel_error(group_elem.element_areas.sum(), group_elem.area) < 1e-12


def test__GroupElem_area(reference_element):
    group_elem = reference_element(ElemType.SEG3)

    assert group_elem.area is None
    assert group_elem.element_areas is None


def test__GroupElem_element_volumes(construct_mesh, subtests):
    for elem_type in ALL:
        with subtests.test(elem_type=str(elem_type)):
            group_elem = construct_mesh(elem_type).group_elem
            if group_elem.dim != 3:
                assert group_elem.element_volumes is None
            else:
                assert (
                    rel_error(group_elem.element_volumes.sum(), group_elem.volume)
                    < 1e-12
                )


def test__GroupElem_volume(construct_mesh, subtests):
    for elem_type in ALL:
        with subtests.test(elem_type=str(elem_type)):
            group_elem = construct_mesh(elem_type).group_elem

            if group_elem.dim == 3:
                assert rel_error(group_elem.volume, 1.0) < 1e-12
            else:
                assert group_elem.volume is None


def test__GroupElem_center(construct_mesh, subtests):
    for elem_type in ALL:
        with subtests.test(elem_type=str(elem_type)):
            group_elem = construct_mesh(elem_type).group_elem

            center = CENTERS[group_elem.dim]
            assert rel_error(group_elem.center, center, scale=1.0) < 1e-12


def test__GroupElem_origin(reference_element, point_group, subtests):
    for group_elem in [reference_element(ElemType.QUAD9), point_group]:
        with subtests.test(elem_type=str(group_elem.elem_type)):
            first = group_elem.get_local_coords()[0]

            assert np.array_equal(
                np.broadcast_to(group_elem.origin, first.shape), first
            )


def test__GroupElem_triangles(reference_element, subtests):
    for elem_type in ElemType.get_list_elem_type(2):
        with subtests.test(elem_type=str(elem_type)):
            group_elem = reference_element(elem_type)
            local = group_elem.get_local_coords()

            a, b, c = (
                local[np.asarray(group_elem.triangles).reshape(-1, 3)[:, i]]
                for i in range(3)
            )
            u, v = b - a, c - a
            areas = (u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]) / 2

            assert np.all(areas > 0)
            reference = REFERENCE_MEASURES[elem_type.topology]
            assert rel_error(areas.sum(), reference) < 1e-12


def test__GroupElem_segments(reference_element, segments, point_group, subtests):
    with subtests.test("join two vertices through the edge nodes"):
        for elem_type in ALL:
            with subtests.test(elem_type=str(elem_type)):
                group_elem = reference_element(elem_type)
                local = group_elem.get_local_coords()
                segments = np.asarray(group_elem.segments)

                assert np.all(segments[:, [0, -1]] < group_elem.num_vertices)
                for segment in segments:
                    start, end = local[segment[0]], local[segment[-1]]
                    t = np.linspace(0, 1, segment.size)[:, None]
                    expected = start + t * (end - start)
                    assert rel_error(local[segment], expected, scale=1.0) < 1e-12
    with subtests.test("of a point is none"):
        group_elem = point_group

        assert group_elem.segments is None


def test__GroupElem_edges(reference_element, segments, subtests):
    for elem_type in ALL:
        with subtests.test(elem_type=str(elem_type)):
            group_elem = reference_element(elem_type)
            segments = np.asarray(group_elem.segments)

            edges = group_elem.edges

            assert np.array_equal(edges[:, :2], segments[:, [0, -1]])
            assert np.array_equal(edges[:, 2:], segments[:, 1:-1])


def test__GroupElem_surfaces(reference_element, subtests):
    with subtests.test("of a volume point outward"):
        for elem_type in ElemType.get_list_elem_type(3):
            with subtests.test(elem_type=str(elem_type)):
                group_elem = reference_element(elem_type)
                local = group_elem.get_local_coords()
                centroid = local.mean(0)

                for surface in group_elem.surfaces:
                    normal = polygon_normal(local, surface)
                    assert np.dot(normal, centroid - local[surface[0]]) < 0
    with subtests.test("of a line or face go around its contour"):
        for elem_type in ElemType.get_list_elem_type(1) + ElemType.get_list_elem_type(
            2
        ):
            with subtests.test(elem_type=str(elem_type)):
                group_elem = reference_element(elem_type)

                surface = np.asarray(group_elem.surfaces).ravel()

                if group_elem.dim == 1:
                    assert np.array_equal(surface, group_elem.segments[0])
                else:
                    assert surface[0] == surface[-1]
                    edges = sorted(group_elem.segments[:, :-1].ravel())
                    assert sorted(surface[:-1]) == edges


def test__GroupElem_faces(reference_element, subtests):
    with subtests.test("of a volume point outward"):
        for elem_type in ElemType.get_list_elem_type(3):
            with subtests.test(elem_type=str(elem_type)):
                group_elem = reference_element(elem_type)
                local = group_elem.get_local_coords()
                centroid = local.mean(0)

                for face in group_elem.faces:
                    normal = face_normal(local, face)
                    assert np.dot(normal, centroid - local[face[0]]) < 0
    with subtests.test("of a face start counterclockwise"):
        for elem_type in ElemType.get_list_elem_type(2):
            with subtests.test(elem_type=str(elem_type)):
                group_elem = reference_element(elem_type)
                local = np.pad(group_elem.get_local_coords(), ((0, 0), (0, 1)))

                assert sorted(group_elem.faces) == list(
                    range(group_elem.num_nodes_per_element)
                )
                assert face_normal(local, group_elem.faces)[2] > 0
    with subtests.test("of a line is empty"):
        assert reference_element(ElemType.SEG3).faces.size == 0


def test__GroupElem_get_local_coords(reference_element, subtests):
    for elem_type in ALL:
        with subtests.test(elem_type=str(elem_type)):
            local = reference_element(elem_type).get_local_coords()

            quadrature = Quadrature(elem_type, MatrixType.MASS).coord
            low = np.minimum(local.min(0), quadrature.min(0))
            high = np.maximum(local.max(0), quadrature.max(0))
            assert np.array_equal(low, local.min(0))
            assert np.array_equal(high, local.max(0))
            assert len({tuple(xi) for xi in local}) == local.shape[0]


def test__GroupElem_get_quadrature(reference_element, subtests):
    for elem_type in ALL:
        with subtests.test(elem_type=str(elem_type)):
            quadrature = reference_element(elem_type).get_quadrature(MatrixType.RIGI)

            assert np.array_equal(
                quadrature.coord, Quadrature(elem_type, MatrixType.RIGI).coord
            )


def test__GroupElem_get_quadrature_weights(reference_element, subtests):
    for elem_type in ALL:
        with subtests.test(elem_type=str(elem_type)):
            weights = reference_element(elem_type).get_quadrature_weights(
                MatrixType.MASS
            )

            reference = REFERENCE_MEASURES[elem_type.topology]
            assert rel_error(weights.sum(), reference) < 1e-12


def test__GroupElem_get_quadrature_coordinates(reference_element, subtests):
    b = np.array([1.0, -2.0, 3.0])
    for elem_type in ALL:
        with subtests.test(elem_type=str(elem_type)):
            dim = reference_element(elem_type).dim
            A = np.random.default_rng(dim).random((3, dim)) + np.eye(3)[:, :dim]
            group_elem = reference_element(elem_type, A, b)
            xi_q = group_elem.get_quadrature(MatrixType.MASS).coord

            x_e_q = group_elem.get_quadrature_coordinates(MatrixType.MASS)
            moved_e_q = group_elem.get_quadrature_coordinates(
                MatrixType.MASS,
                displacement_matrix=np.ones((group_elem.num_nodes, 3)),
            )
            first_e_q = group_elem.get_quadrature_coordinates(
                MatrixType.MASS, np.array([0])
            )

            assert rel_error(np.asarray(x_e_q)[0], xi_q @ A.T + b) < 1e-12
            assert rel_error(moved_e_q - x_e_q, 1.0) < 1e-12
            assert np.array_equal(first_e_q, x_e_q)


def test__GroupElem_interpolate_at_quadrature_points(construct_mesh, subtests):
    for elem_type in ALL:
        with subtests.test(elem_type=str(elem_type)):
            mesh = construct_mesh(elem_type)
            group_elem = mesh.group_elem
            coord = mesh.coord
            x_e_q = np.asarray(group_elem.get_quadrature_coordinates(MatrixType.RIGI))

            scalar_e_q = group_elem.interpolate_at_quadrature_points(
                1 + coord @ [1, 2, 3]
            )
            vector_e_q = group_elem.interpolate_at_quadrature_points(
                coord[:, :2].ravel()
            )

            assert rel_error(scalar_e_q, 1 + x_e_q @ [1, 2, 3]) < 1e-12
            vector = np.asarray(vector_e_q)
            assert rel_error(vector, x_e_q[..., :2], scale=1.0) < 1e-12


def test__GroupElem__get_jacobian_matrix(affine_element, point_group, subtests):
    with subtests.test("is the transposed affine map"):
        for elem_type in ALL:
            with subtests.test(elem_type=str(elem_type)):
                group_elem, A = affine_element(elem_type)

                J_e_q = group_elem._get_jacobian_matrix(MatrixType.RIGI)

                expected = np.broadcast_to(A.T, J_e_q.shape)
                assert rel_error(J_e_q, expected) < 1e-12
    with subtests.test("of a point is none"):
        group_elem = point_group

        assert group_elem._get_jacobian_matrix(MatrixType.RIGI) is None
        assert group_elem.get_jacobian(MatrixType.RIGI) is None
        assert group_elem.get_weighted_jacobian(MatrixType.RIGI) is None
        assert group_elem._get_inverse_jacobian_matrix(MatrixType.RIGI) is None


def test__GroupElem_get_jacobian(reference_element, affine_element, curved, subtests):
    with subtests.test("of a face in space keeps its area"):
        # A unit-jacobian face rotated out of the plane.
        c, s = np.cos(0.3), np.sin(0.3)
        R = np.array([[1, 0], [0, c], [0, s]])
        for elem_type in ElemType.get_list_elem_type(2):
            with subtests.test(elem_type=str(elem_type)):
                group_elem = reference_element(elem_type, R)

                jacobian_e_q = group_elem.get_jacobian(MatrixType.RIGI)

                assert group_elem.in_dim == 3
                assert rel_error(jacobian_e_q, 1.0) < 1e-12
    with subtests.test("is the determinant of the map"):
        for elem_type in ALL:
            with subtests.test(elem_type=str(elem_type)):
                group_elem, A = affine_element(elem_type)
                det = np.linalg.det(A)

                jacobian_e_q = group_elem.get_jacobian(MatrixType.RIGI)
                signed_e_q = group_elem.get_jacobian(
                    MatrixType.RIGI, absolute_values=False
                )

                assert rel_error(jacobian_e_q, abs(det)) < 1e-12
                assert rel_error(signed_e_q, det) < 1e-12
    with subtests.test("of a curved line or face is its metric"):
        # x = (ξ, a(1 - ξ²), 0): |∂x/∂ξ| = √(1 + 4a²ξ²); x = (ξ, η, c(ξ² + η²)): √(1 + 4c²(ξ² + η²)).
        a = c = 0.3
        for elem_type in ElemType.get_list_elem_type(1) + ElemType.get_list_elem_type(
            2
        ):
            if reference_element(elem_type).order < 2:
                continue
            with subtests.test(elem_type=str(elem_type)):
                if elem_type in ElemType.get_list_elem_type(1):
                    group_elem = curved(
                        elem_type,
                        lambda xi: np.column_stack(
                            [xi[:, 0], a * (1 - xi[:, 0] ** 2), 0 * xi[:, 0]]
                        ),
                    )
                    xi_q = group_elem.get_quadrature(MatrixType.RIGI).coord
                    expected = np.sqrt(1 + 4 * a**2 * xi_q[:, 0] ** 2)
                else:
                    group_elem = curved(
                        elem_type, lambda xi: np.column_stack([xi, c * (xi**2).sum(1)])
                    )
                    xi_q = group_elem.get_quadrature(MatrixType.RIGI).coord
                    expected = np.sqrt(1 + 4 * c**2 * (xi_q**2).sum(1))

                jacobian_e_q = group_elem.get_jacobian(MatrixType.RIGI)

                assert group_elem.dim < group_elem.in_dim
                assert rel_error(jacobian_e_q[0], expected) < 1e-12


def test__GroupElem_get_weighted_jacobian(construct_mesh, contour_mesh, subtests):
    with subtests.test("sums to the measure"):
        for elem_type in ALL:
            with subtests.test(elem_type=str(elem_type)):
                group_elem = construct_mesh(elem_type).group_elem

                wj_e_q = group_elem.get_weighted_jacobian(MatrixType.MASS)

                assert rel_error(wj_e_q.sum(), 1.0) < 1e-12
    with subtests.test("of a circle converges at order four"):
        # The SEG3 boundary of a TRI6 disc: |Σ wJ - 2π| drops ~16× per halving.
        errors = []
        for mesh_size in [0.4, 0.2]:
            mesh = contour_mesh(ElemType.TRI6, mesh_size=mesh_size)
            boundary = mesh.get_list_group_elem(1)[0]
            wj_e_q = boundary.get_weighted_jacobian(MatrixType.MASS)
            errors.append(abs(wj_e_q.sum() - 2 * np.pi))

        assert errors[0] / errors[1] > 12


def test__GroupElem__get_inverse_jacobian_matrix(affine_element, subtests):
    for elem_type in ALL:
        with subtests.test(elem_type=str(elem_type)):
            group_elem, A = affine_element(elem_type)

            invJ_e_q = group_elem._get_inverse_jacobian_matrix(MatrixType.RIGI)

            expected = np.broadcast_to(np.linalg.inv(A.T), invJ_e_q.shape)
            assert rel_error(invJ_e_q, expected) < 1e-12


def test__GroupElem__get_shape_functions(reference_element, subtests):
    with subtests.test("evaluates each function at each point"):
        functions = np.array(
            [[lambda x, y: x, lambda x, y: y], [lambda x, y: x * y, lambda x, y: 1]]
        )
        points = np.array([[1.0, 2.0], [3.0, 4.0]])

        values = _GroupElem._eval_functions(functions, points)

        assert values.shape == (2, 2, 2)
        assert np.array_equal(values[1], [[3, 12], [4, 1]])
    with subtests.test("is the Kronecker delta at the nodes"):
        # N_i(ξ_j) = δ_ij on the reference element.
        group_elem = reference_element(ElemType.QUAD9)

        values = _GroupElem._eval_functions(
            group_elem._get_shape_functions(), group_elem.get_local_coords()
        )

        assert rel_error(values[:, 0], np.eye(group_elem.num_nodes_per_element)) < 1e-12


def test__GroupElem__init_functions(reference_element, subtests):
    for elem_type in [ElemType.SEG2, ElemType.TRI3, ElemType.TETRA4]:
        with subtests.test(elem_type=str(elem_type)):
            group_elem = reference_element(elem_type)
            point = group_elem.get_local_coords()[:1]

            functions = group_elem._init_functions(2)

            assert functions.shape == (
                group_elem.num_nodes_per_element,
                group_elem.dim,
            )
            assert not np.any(_GroupElem._eval_functions(functions, point))
            with pytest.raises(TypeError):
                group_elem._init_functions(1)


def test__GroupElem_get_shape_functions(reference_element):
    N_q = reference_element(ElemType.QUAD9).get_shape_functions(MatrixType.MASS)

    assert rel_error(N_q.sum(-1), 1.0) < 1e-12


def test__GroupElem_get_shape_functions_matrix(
    reference_element, point_group, subtests
):
    with subtests.test("is block diagonal"):
        group_elem = reference_element(ElemType.TRI6)
        N_q = group_elem.get_shape_functions(MatrixType.MASS)
        for repeat in [1, 2, 3]:
            with subtests.test(repeat=repeat):
                N_rep = group_elem.get_shape_functions_matrix(MatrixType.MASS, repeat)

                assert N_rep.shape == (
                    N_q.shape[0],
                    repeat,
                    repeat * group_elem.num_nodes_per_element,
                )
                for r in range(repeat):
                    assert np.array_equal(N_rep[:, r, r::repeat], N_q[:, 0])
                    others = np.delete(
                        N_rep[:, r], np.arange(r, N_rep.shape[2], repeat), axis=1
                    )
                    assert not np.any(others)
    with subtests.test("of a point is none"):
        group_elem = point_group

        assert group_elem.get_shape_functions_matrix(MatrixType.MASS, 2) is None


def test__GroupElem__get_shape_derivatives(reference_element, subtests):
    group_elem = reference_element(ElemType.QUAD9)
    xi_n = group_elem.get_local_coords()
    for order, tolerance in [(1, 1e-12), (2, 1e-10), (3, 1e-9), (4, 1e-9)]:
        with subtests.test(f"order {order} sums to zero at the nodes"):
            dN_n = _GroupElem._eval_functions(
                group_elem._get_shape_derivatives(order), xi_n
            )

            assert np.abs(dN_n.sum(-1)).max() < tolerance


def test__GroupElem_get_reference_shape_derivatives(
    reference_element, point_group, subtests
):
    with subtests.test("of a point is none"):
        for order in [1, 2, 3, 4]:
            with subtests.test(order=order):
                derivatives = point_group.get_reference_shape_derivatives(
                    MatrixType.RIGI, order
                )
                assert derivatives is None
    with subtests.test("rejects an order outside 1 to 4"):
        group_elem = reference_element(ElemType.QUAD9)
        for order in [0, 5, -1]:
            with subtests.test(order=order):
                with pytest.raises(ValueError, match="order must be 1, 2, 3 or 4"):
                    group_elem.get_reference_shape_derivatives(MatrixType.MASS, order)
                with pytest.raises(ValueError, match="order must be 1, 2, 3 or 4"):
                    group_elem._get_shape_derivatives(order)


def test__GroupElem_get_shape_derivatives(
    construct_mesh, reference_element, curved, subtests
):
    with subtests.test("order 1 differentiates the coordinates to the identity"):
        for elem_type in ALL:
            with subtests.test(elem_type=str(elem_type)):
                mesh = construct_mesh(elem_type)
                group_elem = mesh.group_elem
                dim = group_elem.dim
                coord_e = mesh.coord[group_elem.connect][..., :dim]

                dN_e_q = group_elem.get_shape_derivatives(MatrixType.RIGI, 1)

                gradient = np.einsum("eqdn,enj->eqdj", dN_e_q, coord_e)
                identity = np.broadcast_to(np.eye(dim), gradient.shape)
                assert rel_error(gradient, identity, scale=1.0) < 1e-10
    with subtests.test("order 2 differentiates a square twice"):
        # ∂²(x²)/∂x² = 2 on an axis-aligned element twice the reference size; x² needs order ≥ 2.
        for elem_type in [e for e in ALL if reference_element(e).order >= 2]:
            with subtests.test(elem_type=str(elem_type)):
                dim = reference_element(elem_type).dim
                group_elem = reference_element(
                    elem_type, 2 * np.eye(3)[:, :dim], (1, 2, 3)
                )

                assert_second_derivative_of_x2(group_elem)
    with subtests.test("order 2 differentiates a square on a rotated element"):
        # ∂²(x²)/∂x² = 2 once the reference axes are rotated, which needs the mixed derivatives.
        for elem_type in ElemType.get_list_elem_type(2) + ElemType.get_list_elem_type(
            3
        ):
            if reference_element(elem_type).order < 2:
                continue
            with subtests.test(elem_type=str(elem_type)):
                dim = reference_element(elem_type).dim
                cos, sin = np.cos(0.5), np.sin(0.5)
                R = np.array([[cos, -sin, 0], [sin, cos, 0], [0, 0, 1]])
                group_elem = reference_element(elem_type, 2 * R[:, :dim], (1, 2, 0))

                assert_second_derivative_of_x2(group_elem)
    with subtests.test("order 2 of the coordinates vanishes on a curved element"):
        # x interpolates itself on a curved element, so ∂²x/∂x² = 0 once the curvature term ∂²x/∂ξ² is in.
        for elem_type in ALL:
            if reference_element(elem_type).order < 2:
                continue
            with subtests.test(elem_type=str(elem_type)):
                dim = reference_element(elem_type).dim
                A = AFFINE_MAPS[dim]

                def phi(xi: np.ndarray) -> np.ndarray:
                    x = xi @ A.T
                    x[:, 0] += 0.2 * xi[:, 0] * xi[:, -1] + 0.1 * xi[:, 0] ** 2
                    return x

                group_elem = curved(elem_type, phi)

                ddN_e_q = group_elem.get_shape_derivatives(MatrixType.MASS, 2)

                values = ddN_e_q @ group_elem.coord[:, :dim]
                assert np.abs(values).max() < 1e-10
    with subtests.test("rejects an order outside 1 to 2"):
        group_elem = reference_element(ElemType.QUAD9)
        for order in [0, 3, 4]:
            with subtests.test(order=order):
                with pytest.raises(ValueError, match="order must be 1 or 2"):
                    group_elem.get_shape_derivatives(MatrixType.MASS, order)


def test__GroupElem_get_strain_matrix(construct_mesh, subtests):
    for elem_type in DIM_2_3:
        with subtests.test(elem_type=str(elem_type)):
            mesh = construct_mesh(elem_type)
            group_elem = mesh.group_elem
            E = STRAIN[: group_elem.dim, : group_elem.dim]
            u_e = affine(mesh.coord, E)[group_elem.get_assembly(group_elem.dim)]

            B_e_q = group_elem.get_strain_matrix(MatrixType.RIGI)

            strain_e_q = np.einsum("eqij,ej->eqi", B_e_q, u_e)
            expected = np.broadcast_to(mandel(E), strain_e_q.shape)
            assert rel_error(strain_e_q, expected) < 1e-10


def test__GroupElem_get_reaction_part(construct_mesh, subtests):
    for elem_type in DIM_2_3:
        for dpn in [1, 2]:
            with subtests.test(elem_type=str(elem_type), num_dofs_per_node=dpn):
                group_elem = construct_mesh(elem_type).group_elem

                reaction_part_e_q = group_elem.get_reaction_part(MatrixType.MASS, dpn)

                assert (
                    reaction_part_e_q.shape[-1]
                    == group_elem.num_nodes_per_element * dpn
                )
                expected = dpn
                assert rel_error(reaction_part_e_q.sum(), expected) < 1e-12


def test__GroupElem_get_diffusion_part(construct_mesh, subtests):
    for elem_type in DIM_2_3:
        with subtests.test(elem_type=str(elem_type)):
            mesh = construct_mesh(elem_type)
            group_elem = mesh.group_elem
            dim = group_elem.dim
            a = np.array([1.0, -2.0, 0.5])[:dim]
            f_e = affine(mesh.coord, a)[group_elem.connect]

            diffuse_part_e_q = group_elem.get_diffusion_part(MatrixType.RIGI)
            dN_e_q = group_elem.get_shape_derivatives(MatrixType.RIGI, 1)

            energy = np.einsum("ei,eqid,eqdj,ej->", f_e, diffuse_part_e_q, dN_e_q, f_e)
            assert rel_error(energy, a @ a) < 1e-10


def test__GroupElem_get_source_part(construct_mesh, subtests):
    for elem_type in DIM_2_3:
        for dpn in [1, 3]:
            with subtests.test(elem_type=str(elem_type), num_dofs_per_node=dpn):
                group_elem = construct_mesh(elem_type).group_elem

                source_part_e_q = group_elem.get_source_part(MatrixType.MASS, dpn)

                assert source_part_e_q.shape[-2:] == (
                    group_elem.num_nodes_per_element * dpn,
                    dpn,
                )
                expected = dpn
                assert rel_error(source_part_e_q.sum(), expected) < 1e-12


def test__GroupElem_get_gradient(construct_mesh, reference_element, subtests):
    with subtests.test("of an affine displacement is its matrix"):
        G = STRAIN + np.array([[0, 1, 0], [-1, 0, 0.5], [0, 0, 0]])
        for elem_type in ALL:
            with subtests.test(elem_type=str(elem_type)):
                mesh = construct_mesh(elem_type)
                group_elem = mesh.group_elem
                dim = group_elem.dim
                u = affine(mesh.coord, G[:dim, :dim])

                grad_e_q = group_elem.get_gradient(u)

                expected = np.zeros((3, 3))
                expected[:dim, :dim] = G[:dim, :dim]
                expected = np.broadcast_to(expected, grad_e_q.shape)
                assert rel_error(grad_e_q, expected) < 1e-10
    with subtests.test("of an affine scalar field is its slope, in row 0"):
        a = np.array([1.0, -2.0, 0.5])
        for elem_type in ALL:
            with subtests.test(elem_type=str(elem_type)):
                mesh = construct_mesh(elem_type)
                group_elem = mesh.group_elem
                dim = group_elem.dim
                u = mesh.coord[:, :dim] @ a[:dim]

                grad_e_q = group_elem.get_gradient(u)

                expected = np.zeros((3, 3))
                expected[0, :dim] = a[:dim]
                expected = np.broadcast_to(expected, grad_e_q.shape)
                assert rel_error(grad_e_q, expected) < 1e-10
    with subtests.test("rejects a field of the wrong size"):
        group_elem = reference_element(ElemType.TRI3)

        with pytest.raises(AssertionError):
            group_elem.get_gradient(np.ones(4))


def test__GroupElem_get_elements_nodes(grid, subtests):
    with subtests.test("exclusively or not"):
        group_elem = grid.group_elem
        corner = group_elem.get_nodes_where(lambda x, y, z: (x <= 1) & (y <= 1))

        only = group_elem.get_elements_nodes(corner)
        touching = group_elem.get_elements_nodes(list(corner), exclusively=False)

        assert only.size == 1
        assert touching.size == 4
        assert set(only) <= set(touching)
    with subtests.test("ignores nodes beyond the mesh"):
        # A group using nodes 5 and 6 of 7 keeps them when node 99 comes along.
        group_elem = GroupElemFactory.create(
            ElemType.SEG2, np.array([[5, 6]]), np.zeros((7, 3))
        )

        elements = group_elem.get_elements_nodes(np.array([5, 6, 99]))

        assert np.array_equal(elements, [0])


def test__GroupElem_get_nodes_where(grid, subtests):
    with subtests.test("selects by coordinates"):
        nodes = grid.group_elem.get_nodes_where(lambda x, y, z: x == 0)

        assert nodes.size == 4
        assert np.all(grid.coord[nodes, 0] == 0)
    with subtests.test("needs a boolean of x, y, z"):
        group_elem = grid.group_elem

        assert group_elem.get_nodes_where(lambda x, y, z: x) is None
        assert group_elem.get_nodes_where(lambda x: x == 0) is None


def test__GroupElem_get_nodes_point(segments):
    group_elem = segments([(0, 0, 0), (1, 1, 0)])

    with np.errstate(all="raise"):
        nodes = group_elem.get_nodes_point((1 + 1e-9, 1))

    assert np.array_equal(nodes, [1])
    assert np.array_equal(group_elem.get_nodes_point((0, 0)), [0])
    assert group_elem.get_nodes_point((1 + 1e-3, 1)).size == 0


def test__GroupElem_get_nodes_line(grid, vertical_line):
    nodes = grid.group_elem.get_nodes_line(vertical_line)

    assert np.array_equal(np.sort(grid.coord[nodes, 1]), [0, 1, 2])
    assert np.all(grid.coord[nodes, 0] == 1)


def test__GroupElem_get_nodes_rectangle(grid, selection_rectangle):
    nodes = grid.group_elem.get_nodes_rectangle(selection_rectangle)

    assert nodes.size == 6


def test__GroupElem_get_nodes_circle(grid, circle, subtests):
    for only_on_edge, count in [(False, 5), (True, 4)]:
        with subtests.test(onlyOnEdge=only_on_edge):
            nodes = grid.group_elem.get_nodes_circle(circle, only_on_edge)

            assert nodes.size == count


def test__GroupElem_get_nodes_cylinder(
    slab, circle, circle_in_xz, circle_at_z1, subtests
):
    with subtests.test("selects through the thickness"):
        for only_on_edge, count in [(False, 5 * 3), (True, 4 * 3)]:
            with subtests.test(onlyOnEdge=only_on_edge):
                nodes = slab.group_elem.get_nodes_cylinder(
                    circle, only_on_edge=only_on_edge
                )

                assert nodes.size == count
    with subtests.test("along another axis"):
        # Radius 1 around the x = 2, z = 1 line, along y: 5 nodes per y layer.
        nodes = slab.group_elem.get_nodes_cylinder(circle_in_xz, direction=[0, 1, 0])

        assert nodes.size == 5 * 4
        distances = np.linalg.norm(slab.coord[nodes][:, [0, 2]] - [2, 1], axis=1)
        assert np.all(distances <= 1 + 1e-12)
    with subtests.test("tilted from its circle"):
        # A circle in the xy plane swept along y selects within |x - 2| ≤ 1 at z = 1 only... and nothing outside the radius.
        nodes = slab.group_elem.get_nodes_cylinder(circle_at_z1, direction=[0, 1, 0])

        distances = np.linalg.norm(slab.coord[nodes][:, [0, 2]] - [2, 1], axis=1)
        assert nodes.size > 0 and np.all(distances <= 1 + 1e-12)


def test__GroupElem_set_tag(grid, subtests):
    with subtests.test("tags the nodes and their elements"):
        group_elem = grid.copy().group_elem
        corner = group_elem.get_nodes_where(lambda x, y, z: (x <= 1) & (y <= 1))

        group_elem.set_tag(corner, "corner")
        group_elem.set_tag(corner, "picked", np.array([0, 1]))
        group_elem.set_tag(np.array([], dtype=int), "nothing")

        assert np.array_equal(group_elem.get_nodes_tag("corner"), corner)
        assert group_elem.get_elements_tag("corner").size == 1
        assert np.array_equal(group_elem.get_elements_tag("picked"), [0, 1])
        assert "nothing" not in group_elem.node_tags
    with subtests.test("rejects out of range nodes or elements"):
        group_elem = grid.copy().group_elem

        with pytest.raises(Exception, match="nodes must be"):
            group_elem.set_tag(np.array([grid.num_nodes]), "out")
        with pytest.raises(Exception, match="elements must be"):
            group_elem.set_tag(np.array([0]), "out", np.array([grid.num_elements]))
        with pytest.raises(Exception, match="1D array of integers"):
            group_elem.set_tag(np.array([0]), "out", np.array([0.5]))


def test__GroupElem_node_tags(grid):
    assert grid.get_list_group_elem(0)[0].node_tags == ["P0", "P1", "P2", "P3"]
    assert grid.get_list_group_elem(1)[0].node_tags == ["L0", "L1", "L2", "L3"]
    assert grid.group_elem.node_tags == ["S0"]


def test__GroupElem__dict_nodes_tags(grid):
    points = grid.get_list_group_elem(0)[0]

    tags = points._dict_nodes_tags

    assert list(tags) == points.node_tags
    assert np.array_equal(tags["P2"], grid.get_nodes_point((4, 3)))


def test__GroupElem_element_tags(grid):
    assert grid.group_elem.element_tags == ["S0"]


def test__GroupElem__dict_elements_tags(grid):
    tags = grid.group_elem._dict_elements_tags

    assert np.array_equal(np.sort(tags["S0"]), np.arange(grid.num_elements))


def test__GroupElem_get_elements_tag(grid, segments, subtests):
    with subtests.test("rejects an unknown tag"):
        group_elem = segments([(0, 0, 0), (1, 0, 0)])
        group_elem.set_tag(np.array([0, 1]), "L0")
        for name in ["get_elements_tag", "get_nodes_tag"]:
            with subtests.test(name=name):
                assert getattr(group_elem, name)("L0").size > 0
                with pytest.raises(KeyError, match="L1"):
                    getattr(group_elem, name)("L1")
    with subtests.test("gives the tagged elements"):
        edges = grid.get_list_group_elem(1)[0]

        elements = edges.get_elements_tag("L0")

        assert elements.size == 4
        assert np.all(edges.coord[edges._nodes_idx[edges.connect[elements]], 1] == 0)


def test__GroupElem_get_nodes_tag(grid):
    nodes = grid.get_list_group_elem(1)[0].get_nodes_tag("L1")

    assert np.all(grid.coord[nodes, 0] == 4)


def test__GroupElem_locate_sol(grid):
    group_elem = grid.group_elem
    connect = group_elem.connect
    scalar = np.arange(grid.num_nodes, dtype=float)
    vector = np.arange(2 * grid.num_nodes, dtype=float)

    assert np.array_equal(group_elem.locate_sol(scalar), connect)
    assert np.array_equal(group_elem.locate_sol(vector), group_elem.get_assembly(2))
    assert np.array_equal(group_elem.locate_sol(scalar, 1), connect)
    with pytest.raises(Exception, match="Wrong dimension"):
        group_elem.locate_sol(np.ones(grid.num_nodes + 1))


def test__GroupElem_get_points_in_elem(
    reference_element, segments, point_group, subtests
):
    with subtests.test("finds the centroid but not a far point"):
        # POINT takes its own branch.
        quad = reference_element(ElemType.QUAD9, 2 * np.eye(3)[:, :2], (1, 2, 3))
        for group_elem, inside in [(quad, quad.center), (point_group, np.ones(3))]:
            with subtests.test(elem_type=str(group_elem.elem_type)):
                points = np.array([inside, inside + 10])

                assert np.array_equal(group_elem.get_points_in_elem(points, 0), [0])
                assert group_elem.get_points_in_elem(np.empty((0, 3)), 0).size == 0
    with subtests.test("includes the boundary"):
        for elem_type in ALL:
            with subtests.test(elem_type=str(elem_type)):
                group_elem = reference_element(elem_type)
                corner = group_elem.coord[group_elem.connect[0, 0]]
                points = np.array([corner, group_elem.center, corner - 0.5])

                assert np.array_equal(group_elem.get_points_in_elem(points, 0), [0, 1])
    with subtests.test("needs the point on a lower dimensional element"):
        segment = segments([[0, 0, 0], [2, 0, 0]])
        points = np.array([[1, 0, 0], [1, 1e-3, 0], [3, 0, 0]], dtype=float)

        assert np.array_equal(segment.get_points_in_elem(points, 0), [0])


def test__GroupElem_get_mapping(construct_mesh, subtests):
    with subtests.test("finds each quadrature point in its element"):
        for elem_type in ALL:
            with subtests.test(elem_type=str(elem_type)):
                group_elem, points, xi_q = quadrature_points(construct_mesh(elem_type))
                nq = xi_q.shape[0]

                nodes, elements, connect_e_n, coord_in_elem = group_elem.get_mapping(
                    points, need_coordinates=True
                )

                assert np.array_equal(nodes, np.arange(points.shape[0]))
                assert np.array_equal(elements, group_elem.elements)
                assert all(
                    np.array_equal(c, e * nq + np.arange(nq))
                    for e, c in zip(elements, connect_e_n)
                )
                expected = np.tile(xi_q, (group_elem.num_elements, 1))
                assert rel_error(coord_in_elem, expected, scale=1.0) < 1e-8
    with subtests.test("on given elements of a distorted mesh"):
        # Distorted elements take the iterative inverse mapping.
        mesh = construct_mesh(ElemType.QUAD4, num_cells=2)
        coord = mesh.coord
        coord[(coord[:, 0] == 1) & (coord[:, 1] == 1), :2] = [1.3, 0.8]
        mesh.coord = coord
        group_elem, points, xi_q = quadrature_points(mesh)

        nodes, elements, _, coord_in_elem = group_elem.get_mapping(
            points, np.array([0]), need_coordinates=True
        )

        assert np.array_equal(elements, [0])
        assert np.array_equal(nodes, np.arange(4))
        assert rel_error(coord_in_elem[:4], xi_q, scale=1.0) < 1e-8
        assert np.all(np.isinf(coord_in_elem[4:]))


def test__GroupElem__get_xi(construct_mesh, reference_element, curved, subtests):
    with subtests.test("inverts the mapping of every element"):
        for elem_type in ALL:
            with subtests.test(elem_type=str(elem_type)):
                group_elem, points, xi_q = quadrature_points(construct_mesh(elem_type))
                elements_n = group_elem.elements.repeat(xi_q.shape[0])

                xi_n = group_elem._get_xi(points, elements_n)

                expected = np.tile(xi_q, (group_elem.num_elements, 1))
                assert rel_error(xi_n, expected, scale=1.0) < 1e-8
    with subtests.test("solves a bilinear element"):
        coord = np.array([[0, 0, 0], [2, 0, 0], [3, 2, 0], [0, 1, 0]], dtype=float)
        group_elem = GroupElemFactory.create(
            ElemType.QUAD4, np.array([[0, 1, 2, 3]]), coord
        )
        xi = np.array([[0.3, -0.4]])
        x = (
            _GroupElem._eval_functions(group_elem._get_shape_functions(), xi)[:, 0]
            @ coord
        )

        assert rel_error(group_elem._get_xi(x, np.array([0])), xi, scale=1.0) < 1e-12
    with subtests.test("solves a curved element with a constant jacobian"):
        local = reference_element(ElemType.TRI6).coord[:, :2]
        coord = np.column_stack(
            [local[:, 0] + 0.4 * local[:, 1] ** 2, local[:, 1], 0 * local[:, 0]]
        )
        group_elem = GroupElemFactory.create(ElemType.TRI6, np.arange(6)[None], coord)
        xi = np.array([[0.2, 0.6]])
        x = (
            _GroupElem._eval_functions(group_elem._get_shape_functions(), xi)[:, 0]
            @ coord
        )

        assert rel_error(group_elem._get_xi(x, np.array([0])), xi, scale=1.0) < 1e-12
    with subtests.test("solves a curved tetrahedron"):
        group_elem = curved(
            ElemType.TETRA10,
            lambda xi: (
                xi
                + 0.2
                * np.column_stack([xi[:, 1] * xi[:, 2], xi[:, 0] ** 2, 0 * xi[:, 0]])
            ),
        )
        xi = np.array([[0.2, 0.3, 0.1]])
        x = (
            _GroupElem._eval_functions(group_elem._get_shape_functions(), xi)[:, 0]
            @ group_elem.coord
        )

        assert rel_error(group_elem._get_xi(x, np.array([0])), xi, scale=1.0) < 1e-12
    with subtests.test("projects on a curved line or face"):
        # A point off a curved element in space, along its normal at ξ, gives back ξ: the closest point, not a projection on the chord.
        a = 0.3
        for elem_type, phi, xi, normal in [
            (
                ElemType.SEG3,
                lambda xi: np.column_stack(
                    [xi[:, 0], a * (1 - xi[:, 0] ** 2), 0 * xi[:, 0]]
                ),
                np.array([[0.3]]),
                np.array([2 * a * 0.3, 1, 0]),
            ),
            (
                ElemType.TRI6,
                lambda xi: np.column_stack([xi, a * (xi**2).sum(1)]),
                np.array([[0.2, 0.6]]),
                np.array([-2 * a * 0.2, -2 * a * 0.6, 1]),
            ),
        ]:
            with subtests.test(elem_type=str(elem_type)):
                group_elem = curved(elem_type, phi)
                x = (
                    _GroupElem._eval_functions(group_elem._get_shape_functions(), xi)[
                        :, 0
                    ]
                    @ group_elem.coord
                )
                x += 0.05 * normal / np.linalg.norm(normal)

                assert (
                    rel_error(group_elem._get_xi(x, np.array([0])), xi, scale=1.0)
                    < 1e-12
                )


def test__GroupElem__get_all_containing_elements(grid):
    points = np.array([[1, 0.5, 0], [10, 10, 0]], dtype=float)

    nodes, elements, xi, ref_distance = grid.group_elem._get_all_containing_elements(
        points
    )

    assert np.array_equal(nodes, [0, 0])
    assert np.unique(elements).size == 2
    assert np.allclose(ref_distance, 0) and xi.shape == (2, 2)


def test__GroupElem__get_containing_elements(
    grid, monkeypatch: pytest.MonkeyPatch, subtests
):
    with subtests.test("keeps the most inside element"):
        # Overlapping segments [0, 2] and [1, 3]: x = 1.2 is deeper in the first.
        coord = np.array([[0, 0, 0], [2, 0, 0], [1, 0, 0], [3, 0, 0]], dtype=float)
        group_elem = GroupElemFactory.create(
            ElemType.SEG2, np.array([[0, 1], [2, 3]]), coord
        )
        points = np.array([[1.2, 0, 0]])

        assert group_elem._get_containing_elements(points)[0][0] == 0
        keep = lambda nodes_p, elements_p: elements_p == 1  # noqa: E731
        assert group_elem._get_containing_elements(points, keep=keep)[0][0] == 1
    with subtests.test("finds the element and its xi"):
        group_elem = grid.group_elem
        points = np.array([[1.2, 0.5, 0], [10, 10, 0]])

        elem_n, xi_n = group_elem._get_containing_elements(points)

        assert group_elem.get_points_in_elem(points[:1], elem_n[0]).size == 1
        N = _GroupElem._eval_functions(group_elem._get_shape_functions(), xi_n[:1])[
            0, 0
        ]
        assert (
            rel_error(N @ grid.coord[group_elem.connect[elem_n[0]]], points[0]) < 1e-12
        )
        assert elem_n[1] == -1 and np.all(np.isinf(xi_n[1]))
    with subtests.test("raises on an unknown topology"):
        group_elem = grid.group_elem
        monkeypatch.setattr(type(group_elem), "topology", property(lambda self: "PYRA"))

        with pytest.raises(ValueError, match="PYRA"):
            group_elem._get_containing_elements(np.array([[1.2, 0.5, 0]]))


def test_GroupElemFactory(subtests):
    with subtests.test("reads its tables both ways"):
        for gmsh_id, (elem_type, *infos) in GroupElemFactory.DICT_GMSH_DATA.items():
            assert GroupElemFactory.DICT_ELEMTYPE[elem_type] == (gmsh_id, *infos)
        assert len(GroupElemFactory.DICT_ELEMTYPE) == len(
            GroupElemFactory.DICT_GMSH_DATA
        )

    with subtests.test("knows every element type"):
        for elem_type in [ElemType.POINT] + ALL:
            assert elem_type in GroupElemFactory.DICT_ELEMTYPE
            assert GroupElemFactory.GROUP_CLASS_MAP[elem_type].__name__ == (
                elem_type.name
            )

    with subtests.test("its element infos give each group's nodes and dimension"):
        for elem_type in [ElemType.POINT] + ALL:
            _, npe, dim, order, *_ = GroupElemFactory.DICT_ELEMTYPE[elem_type]
            group_elem = GroupElemFactory.create(
                elem_type, np.arange(npe)[None], np.zeros((npe, 3))
            )

            assert (
                group_elem.num_nodes_per_element,
                group_elem.dim,
                group_elem.order,
            ) == (npe, dim, order)


def test_GroupElemFactory_create(reference_element, subtests):
    with subtests.test("creates the element class"):
        for elem_type in [ElemType.POINT] + ALL:
            with subtests.test(elem_type=str(elem_type)):
                group_elem = reference_element(elem_type)

                assert type(group_elem).__name__ == elem_type.name
    with subtests.test("rejects an unknown type"):
        with pytest.raises(KeyError):
            GroupElemFactory.create("PYRA5", np.array([[0]]), np.zeros((1, 3)))  # type: ignore [arg-type]


def test_GroupElemFactory_get_elem_infos():
    assert GroupElemFactory.get_elem_infos(9) == (
        ElemType.TRI6,
        6,
        2,
        2,
        3,
        3,
        0,
        0,
    )
    with pytest.raises(KeyError):
        GroupElemFactory.get_elem_infos(7)


def test_GroupElemFactory__create():
    group_elem = GroupElemFactory._create(3, np.array([[0, 1, 2, 3]]), np.zeros((4, 3)))

    assert group_elem.elem_type is ElemType.QUAD4


def test_GroupElemFactory__get_2d_element_types(construct_mesh, subtests):
    with subtests.test("are the faces of the mesh"):
        for elem_type in ElemType.get_list_elem_type(3):
            with subtests.test(elem_type=str(elem_type)):
                mesh = construct_mesh(elem_type)

                types = GroupElemFactory._get_2d_element_types(elem_type)

                assert {
                    group_elem.elem_type for group_elem in mesh.get_list_group_elem(2)
                } == set(types)
    with subtests.test("needs a volume"):
        with pytest.raises(AssertionError):
            GroupElemFactory._get_2d_element_types(ElemType.TRI3)


def test_GroupElemFactory__get_reference_element(subtests):
    for elem_type in ALL:
        with subtests.test(elem_type=str(elem_type)):
            element = GroupElemFactory._get_reference_element(elem_type)

            assert element.elem_type == elem_type
            assert element is GroupElemFactory._get_reference_element(elem_type)

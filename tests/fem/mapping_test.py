# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Tests of the geometry map of a group's elements."""

import numpy as np
import pytest

from easyfea import ElemType, MatrixType
from easyfea.fem._group_elem import GroupElemFactory
from easyfea.fem._mapping import _Mapping

RIGI = MatrixType.RIGI


def test__Mapping_get_jacobian(rectangle, tilted_triangle, reference_element, subtests):
    with subtests.test("is the actual over the reference measure"):
        # reference quad: area 4, actual: area 2
        assert np.allclose(_Mapping(rectangle).get_jacobian(RIGI), 0.5)

    with subtests.test("of a triangle in space uses its tangents"):
        # reference triangle: area 1/2, actual: √2 / 2
        assert np.allclose(_Mapping(tilted_triangle).get_jacobian(RIGI), np.sqrt(2))

    with subtests.test("of a line is half its length"):
        line = reference_element(ElemType.SEG2, [[1], [0], [0]], b=(1, 0, 0))
        assert np.allclose(_Mapping(line).get_jacobian(RIGI), 1.0)


def test__Mapping_get_inverse_jacobian_matrix(rectangle):
    mapping = _Mapping(rectangle)
    J = np.asarray(mapping.get_jacobian_matrix(RIGI))
    invJ = np.asarray(mapping.get_inverse_jacobian_matrix(RIGI))

    assert np.allclose(J @ invJ, np.eye(2))


def test__Mapping_get_shape_derivatives(rectangle, subtests):
    mapping = _Mapping(rectangle)

    with subtests.test("of a rectangle scale by its sides"):
        dN = np.asarray(mapping.get_shape_derivatives(RIGI, 1))
        ref = np.asarray(rectangle.get_reference_shape_derivatives(RIGI, 1))
        assert dN.shape == (1, ref.shape[0], 2, 4)
        assert np.allclose(dN[0, :, 0], ref[:, 0] / 1.0)  # dx/dξ = 1
        assert np.allclose(dN[0, :, 1], ref[:, 1] / 0.5)  # dy/dη = 1/2

    with subtests.test("sum to zero over the nodes"):
        assert np.allclose(
            np.asarray(mapping.get_shape_derivatives(RIGI, 1)).sum(-1), 0
        )
        assert np.allclose(
            np.asarray(mapping.get_shape_derivatives(RIGI, 2)).sum(-1), 0
        )


def test__Mapping_get_normals(
    tilted_triangle, reference_element, construct_mesh, subtests
):
    with subtests.test("are unit and perpendicular to the face"):
        mapping = _Mapping(tilted_triangle)
        normals = np.asarray(mapping.get_normals(RIGI))
        assert np.allclose(normals[0, 0], [0, -1, 1] / np.sqrt(2))
        raw = np.asarray(mapping.get_normals(RIGI, normalize=False))
        # the unnormalised cross product
        assert np.isclose(np.linalg.norm(raw[0, 0]), np.sqrt(2))

    with subtests.test("of a line turn it a quarter in the plane"):
        line = reference_element(ElemType.SEG2, [[1], [0], [0]], b=(1, 0, 0))
        assert np.allclose(_Mapping(line).get_normals(RIGI)[0, 0], [0, 1, 0])

    with subtests.test("refuses a volume"):
        group_elem = construct_mesh(ElemType.TETRA4).group_elem
        with pytest.raises(AssertionError):
            _Mapping(group_elem).get_normals(RIGI)


def test__Mapping_get_frame(tilted_triangle, construct_mesh, subtests):
    with subtests.test("is the identity for a volume"):
        group_elem = construct_mesh(ElemType.HEXA8).group_elem
        frame = _Mapping(group_elem).get_frame()
        assert np.allclose(frame, np.eye(3))
        assert frame.shape == (group_elem.num_elements, 3, 3)

    with subtests.test("of a tilted face is orthonormal with i along the first edge"):
        frame = _Mapping(tilted_triangle).get_frame()[0]
        assert np.allclose(frame.T @ frame, np.eye(3))
        assert np.allclose(frame[:, 0], [1, 0, 0])
        assert np.allclose(frame[:, 2], [0, -1, 1] / np.sqrt(2))


def test__Mapping_get_physical_coordinates(rectangle, subtests):
    mapping = _Mapping(rectangle)

    with subtests.test("maps the reference points"):
        x = np.asarray(mapping.get_physical_coordinates(RIGI))
        assert x[..., 0].min() > 0 and x[..., 0].max() < 2
        assert x[..., 1].min() > 0 and x[..., 1].max() < 1
        assert np.allclose(x.mean(1), [[1, 0.5, 0]])

    with subtests.test("follows a displacement"):
        u = np.zeros((rectangle.num_nodes, 3))
        u[:, 0] = 1.0
        moved = mapping.get_physical_coordinates(RIGI, displacement_matrix=u)
        still = mapping.get_physical_coordinates(RIGI)
        assert np.allclose(np.asarray(moved) - np.asarray(still), [1, 0, 0])

    with subtests.test("rejects a wrong displacement shape"):
        with pytest.raises(AssertionError):
            mapping.get_physical_coordinates(RIGI, displacement_matrix=np.zeros((2, 3)))


def test__Mapping_get_physical_nodes(rectangle):
    x = _Mapping(rectangle).get_physical_nodes(np.zeros((1, 2)), np.array([0]))

    # the reference centre is the centroid
    assert np.allclose(x, [[1, 0.5, 0]])


def test__Mapping_get_xi(rectangle, subtests):
    mapping = _Mapping(rectangle)

    with subtests.test("inverts the map on an affine element"):
        xi = mapping.get_xi(np.array([[0, 0, 0], [1, 0.5, 0]]), np.array([0, 0]))
        assert np.allclose(xi, [[-1, -1], [0, 0]])

    with subtests.test("leaves the reference element for an outside point"):
        xi = mapping.get_xi(np.array([[5, 5, 0.0]]), np.array([0]))
        assert np.allclose(xi, [[4, 9]])

    with subtests.test("of a distorted quad finds the nodes"):
        coord = np.array([[0, 0, 0], [2, 0, 0], [2.5, 1, 0], [0, 1.5, 0]], float)
        group = GroupElemFactory.create(ElemType.QUAD4, np.array([[0, 1, 2, 3]]), coord)
        xi = _Mapping(group).get_xi(coord, np.zeros(4, dtype=int))
        assert np.allclose(xi, group.get_local_coords(), atol=1e-8)

    with subtests.test("of no node is empty"):
        xi = mapping.get_xi(np.zeros((0, 3)), np.zeros(0, dtype=int))
        assert xi.shape == (0, 2)

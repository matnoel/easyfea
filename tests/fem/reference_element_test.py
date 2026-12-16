# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Tests of the reference element of each element type."""

import pickle

import numpy as np

from easyfea import ElemType
from easyfea.fem._group_elem import GroupElemFactory

reference = GroupElemFactory._get_reference_element


def test__reference_element(subtests):
    for elem_type in ElemType:
        with subtests.test(elem_type=str(elem_type)):
            ref = reference(elem_type)

            assert ref.elem_type == elem_type
            assert ref.topology == elem_type.name.rstrip("0123456789")
            if ref.dim > 0:
                shape = (ref.num_nodes_per_element, ref.dim)
                assert ref.get_local_coords().shape == shape
            # one instance per type, and it pickles to it
            assert reference(elem_type) is ref
            assert pickle.loads(pickle.dumps(ref)) is ref


def test__reference_element_num_vertices():
    counts = {
        ElemType.SEG2: 2,
        ElemType.TRI3: 3,
        ElemType.QUAD4: 4,
        ElemType.TETRA4: 4,
        ElemType.HEXA8: 8,
        ElemType.PRISM6: 6,
    }
    for elem_type, expected in counts.items():
        assert reference(elem_type).num_vertices == expected


def test__reference_element_edges(subtests):
    quad = reference(ElemType.QUAD4)

    with subtests.test("index the element vertices"):
        assert np.array_equal(quad.edges, [[0, 1], [1, 2], [2, 3], [3, 0]])
        assert quad.segments.shape == (4, 2)


def test__reference_element_faces():
    assert np.array_equal(reference(ElemType.QUAD4).faces, [0, 1, 2, 3])


def test__reference_element_get_ref_distance(subtests):
    with subtests.test("is positive inside, zero on a side, negative outside"):
        tri = reference(ElemType.TRI3)
        xi = np.array([[0.2, 0.2], [0.5, 0.5], [1.0, 1.0], [np.nan, 0.0]])

        distance = tri.get_ref_distance(xi)

        assert distance[0] > 0 and distance[1] == 0 and distance[2] < 0
        assert np.isnan(distance[3])

    with subtests.test("of a hexa and a prism"):
        points = np.array([[0, 0, 0], [1, 1, 2.0]])
        assert np.allclose(reference(ElemType.HEXA8).get_ref_distance(points), [1, -1])
        points = np.array([[0.2, 0.2, 0.0], [0.2, 0.2, 2.0]])
        prism = reference(ElemType.PRISM6).get_ref_distance(points)
        assert prism[0] > 0 and prism[1] < 0

    with subtests.test("of a point is zero"):
        zero = reference(ElemType.POINT).get_ref_distance(np.zeros((2, 0)))
        assert np.array_equal(zero, [0, 0])

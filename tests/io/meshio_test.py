# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Tests of the meshio bridge."""

import numpy as np
import pytest

from easyfea import ElemType
from easyfea.io._meshio import (
    DICT_ELEMTYPE_TO_MESHIO,
    DICT_MESHIO_TO_ELEMTYPE,
    _easyfea_to_meshio,
    _get_dict_tags,
    _get_dict_tags_converter,
    _get_field_data,
    _meshio_to_easyfea,
    _sort_tags,
)

pytest.importorskip("meshio")


def test__sort_tags():
    assert _sort_tags(["S10", "S2", "L1", "abc", "P3"]) == [
        "L1",
        "P3",
        "S2",
        "S10",
        "abc",
    ]


def test__get_field_data(construct_mesh):
    mesh = construct_mesh(ElemType.QUAD4, num_cells=(2, 1))
    converter = _get_dict_tags_converter(mesh)

    field_data = _get_field_data(mesh, converter)

    assert set(field_data) == set(converter)
    for tag, (number, dim) in field_data.items():
        assert number == converter[tag]
        assert dim == {"P": 0, "L": 1, "S": 2}[tag[0]]


def test__easyfea_to_meshio(construct_mesh, subtests):
    mesh = construct_mesh(ElemType.QUAD4, num_cells=(2, 1))

    with subtests.test("writes the points and the cells by type"):
        meshio_mesh = _easyfea_to_meshio(mesh)

        assert np.allclose(meshio_mesh.points, mesh.coord)
        cells = {block.type: block.data for block in meshio_mesh.cells}
        assert set(cells) == {"vertex", "line", "quad"}
        assert np.array_equal(cells["quad"], mesh.group_elem.connect)

    with subtests.test("names each element type and back"):
        for elem_type, name in DICT_ELEMTYPE_TO_MESHIO.items():
            assert DICT_MESHIO_TO_ELEMTYPE[name] == elem_type


def test__meshio_to_easyfea(construct_mesh, subtests):
    mesh = construct_mesh(ElemType.QUAD4, num_cells=(2, 1))

    back = _meshio_to_easyfea(_easyfea_to_meshio(mesh))

    assert back.num_nodes == mesh.num_nodes
    assert back.num_elements == mesh.num_elements
    assert back.elem_type == mesh.elem_type
    assert np.allclose(back.coord, mesh.coord)

    with subtests.test("merges several blocks of one type into one group"):
        import meshio

        points = np.array([[0, 0], [1, 0], [0, 1], [1, 1], [2, 0], [2, 1]], dtype=float)
        blocks = [
            np.array([[0, 1, 2], [1, 3, 2]]),
            np.array([[1, 4, 5]]),
            np.array([[3, 5, 4], [0, 2, 1]]),
        ]
        meshio_mesh = meshio.Mesh(points, [("triangle", block) for block in blocks])

        merged = _meshio_to_easyfea(meshio_mesh)

        assert len(merged._list_group_elem) == 1
        group = merged.get_group_elem(ElemType.TRI3)
        assert merged.num_elements == sum(len(block) for block in blocks)
        assert np.array_equal(group.connect, np.vstack(blocks))


def test__get_dict_tags(construct_mesh):
    mesh = construct_mesh(ElemType.QUAD4, num_cells=(2, 1))

    tags = _get_dict_tags(_easyfea_to_meshio(mesh))

    assert set(tags) == {"line", "quad", "vertex"}

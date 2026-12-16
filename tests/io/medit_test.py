# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import meshio
import numpy as np

from easyfea import ElemType, io

from tests.io._checks import assert_same_mesh, tag_names

# serendipity elements have no medit keyword
SERENDIPITY = (ElemType.QUAD8, ElemType.HEXA20, ElemType.PRISM15)


def test_save_mesh(construct_mesh, tmp_path, subtests):
    for elem_type in (
        ElemType.get_list_elem_type(1)
        + ElemType.get_list_elem_type(2)
        + ElemType.get_list_elem_type(3)
    ):
        if elem_type in SERENDIPITY:
            continue
        with subtests.test("round trips through load_mesh", elem_type=str(elem_type)):
            mesh = construct_mesh(elem_type)

            path = io.medit.save_mesh(mesh, str(tmp_path), "mesh")

            assert path.endswith(".mesh")
            assert_same_mesh(mesh, io.medit.load_mesh(path))

    mesh = construct_mesh(ElemType.TRI3, num_cells=(2, 1))

    with subtests.test("binary writes a meshb that round trips"):
        path = io.medit.save_mesh(mesh, str(tmp_path), "mesh", use_binary=True)

        assert path.endswith(".meshb")
        assert_same_mesh(mesh, io.medit.load_mesh(path))

    with subtests.test("writes no reference without a converter"):
        assert tag_names(mesh) != []

        path = io.medit.save_mesh(mesh, str(tmp_path), "plain")

        assert tag_names(io.medit.load_mesh(path)) == []

    with subtests.test("writes the converted tags as references"):
        path = io.medit.save_mesh(
            mesh, str(tmp_path), "converted", dict_tags_converter={"S0": 7}
        )
        new_mesh = io.medit.load_mesh(path)

        assert tag_names(new_mesh) == ["S7"]
        assert np.array_equal(
            np.sort(new_mesh.get_elements_tags("S7")), np.arange(mesh.num_elements)
        )


def test_load_mesh(tmp_path, subtests):
    with subtests.test("keeps each reference on its own elements"):
        # the middle triangle's nodes all belong to its neighbours' reference, which must not take it
        #  0---2---4
        #   \ / \ /      refs: (0,1,2) -> 1, (1,3,2) -> 2, (2,3,4) -> 1
        #    1---3
        points = np.array([[0, 0], [1, -1], [2, 0], [3, -1], [4, 0]], dtype=float)
        triangles = np.array([[0, 1, 2], [1, 3, 2], [2, 3, 4]])
        refs = np.array([1, 2, 1])
        meshio_mesh = meshio.Mesh(
            points, [("triangle", triangles)], cell_data={"medit:ref": [refs]}
        )
        path = str(tmp_path / "refs.mesh")
        meshio.medit.write(path, meshio_mesh)

        mesh = io.medit.load_mesh(path)

        assert np.array_equal(np.sort(mesh.get_elements_tags("S1")), [0, 2])
        assert np.array_equal(mesh.get_elements_tags("S2"), [1])

    with subtests.test("returns None for a file without elements"):
        path = tmp_path / "empty.mesh"
        path.write_text(
            "MeshVersionFormatted 2\nDimension 3\nVertices\n0\nEnd\n", encoding="utf-8"
        )

        assert io.medit.load_mesh(str(path)) is None

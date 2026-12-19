# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import os

import numpy as np
import pytest
import pyvista as pv

from easyfea import ElemType, io

from tests.io._checks import assert_same_mesh, tag_names


def test_save_mesh(construct_mesh, tmp_path, subtests):
    for elem_type in (
        ElemType.get_list_elem_type(1)
        + ElemType.get_list_elem_type(2)
        + ElemType.get_list_elem_type(3)
    ):
        if elem_type not in io.ensight.DICT_ELEMTYPE_TO_ENSIGHT:
            continue
        with subtests.test("round trips through load_mesh", elem_type=str(elem_type)):
            mesh = construct_mesh(elem_type)

            path = io.ensight.save_mesh(mesh, str(tmp_path), "mesh")

            assert path.endswith(".geo")
            assert_same_mesh(mesh, io.ensight.load_mesh(path))

    with subtests.test("is text only"):
        mesh = construct_mesh(ElemType.TRI3)
        with pytest.raises(ValueError):
            io.ensight.save_mesh(mesh, str(tmp_path), "mesh", use_binary=True)


def test_load_mesh(construct_mesh, tmp_path, subtests):
    mesh = construct_mesh(ElemType.TRI3, num_cells=(2, 1))
    path = io.ensight.save_mesh(mesh, str(tmp_path), "mesh")

    new_mesh = io.ensight.load_mesh(path)

    with subtests.test("names each tag after its part number"):
        # the part number is all load_mesh reads of a part description: S0, L0, P0 all give 0
        assert tag_names(new_mesh) == ["0", "1", "2", "3"]
        assert np.array_equal(
            np.sort(new_mesh.get_elements_tags("0")), np.arange(mesh.num_elements)
        )


def test__ensight_to_pyvista(construct_mesh, main_group, tmp_path, subtests):
    mesh = construct_mesh(ElemType.TRI3, num_cells=(2, 1))

    with subtests.test("reads the mesh and removes its case file"):
        folder = tmp_path / "main"
        path = io.ensight.save_mesh(main_group(mesh), str(folder), "mesh")

        multi_block = io.ensight._ensight_to_pyvista(path)

        assert isinstance(multi_block, pv.MultiBlock)
        assert multi_block.n_blocks == 1
        assert multi_block.get_block(0).n_cells == mesh.num_elements
        assert sorted(os.listdir(folder)) == ["mesh.geo"]

    # known bug: save_mesh repeats a part header per element type and VTK keeps the last
    # block, so the cells of a tagged mesh are not all read back
    with subtests.test("known bug: reads the cells of the last part only"):
        path = io.ensight.save_mesh(mesh, str(tmp_path / "tagged"), "mesh")

        multi_block = io.ensight._ensight_to_pyvista(path)

        num_cells = sum(
            multi_block.get_block(i).n_cells for i in range(multi_block.n_blocks)
        )
        assert num_cells < sum(
            group_elem.num_elements for group_elem in mesh._get_all_list_group_elem()
        )


def test__ensight_to_meshio(construct_mesh, main_group, tmp_path):
    mesh = main_group(construct_mesh(ElemType.TRI3, num_cells=(2, 1)))
    path = io.ensight.save_mesh(mesh, str(tmp_path), "mesh")

    meshio_mesh = io.ensight._ensight_to_meshio(path)

    # .geo coordinates carry 6 significant digits
    np.testing.assert_allclose(meshio_mesh.points, mesh.coord, atol=1e-5)
    assert np.array_equal(meshio_mesh.cells_dict["triangle"], mesh.connect)

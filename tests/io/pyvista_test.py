# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import numpy as np
import pytest
import pyvista as pv

from easyfea import ElemType, io

from tests._checks import rel_error
from tests.io._checks import assert_same_mesh, boundary_area, tag_names

# pyvista has no Lagrange triangle: TRI10 and TRI15 go out as their TRI3 sub-triangles
SUBDIVIDED = (ElemType.TRI10, ElemType.TRI15)


def test_reconstruct_surface(construct_mesh, main_group, subtests):
    for elem_type in ElemType.get_list_elem_type(3):
        with subtests.test("rebuilds the boundary faces", elem_type=str(elem_type)):
            mesh = construct_mesh(elem_type)

            new_mesh = io.pyvista.reconstruct_surface(mesh)

            assert_same_mesh(mesh, new_mesh)
            for group_elem1, group_elem2 in zip(
                mesh.get_list_group_elem(2), new_mesh.get_list_group_elem(2)
            ):
                assert group_elem1.num_elements == group_elem2.num_elements
            assert rel_error(boundary_area(new_mesh), boundary_area(mesh)) < 1e-12

    with subtests.test("returns a 2D mesh unchanged"):
        mesh = construct_mesh(ElemType.TRI3)

        assert io.pyvista.reconstruct_surface(mesh) is mesh

    with subtests.test("rebuilds the skin of a volume-only mesh"):
        # faces shared by two elements are inside, so they must not come back
        mesh = construct_mesh(ElemType.TETRA4, num_cells=2)

        new_mesh = io.pyvista.reconstruct_surface(main_group(mesh))

        assert rel_error(boundary_area(new_mesh), boundary_area(mesh)) < 1e-12


def test__get_pyvista_cell(construct_mesh, main_group, subtests):
    for elem_type in (
        ElemType.get_list_elem_type(1)
        + ElemType.get_list_elem_type(2)
        + ElemType.get_list_elem_type(3)
    ):
        with subtests.test("gives one cell per element", elem_type=str(elem_type)):
            mesh = construct_mesh(elem_type)
            group_elem = mesh.group_elem

            cell_type, connect = io.pyvista._get_pyvista_cell(group_elem)

            if elem_type in SUBDIVIDED:
                num_triangles = (
                    group_elem.num_elements * np.size(group_elem.triangles) // 3
                )
                assert cell_type == pv.CellType.TRIANGLE
                assert connect.shape == (num_triangles, 3)
            else:
                pv_mesh = io.pyvista.easyfea_to_pyvista(main_group(mesh))
                assert cell_type == pv.CellType(pv_mesh.celltypes[0])
                assert connect.shape == group_elem.connect.shape
                assert np.array_equal(
                    np.sort(connect, 1), np.sort(group_elem.connect, 1)
                )


def test_easyfea_to_pyvista(construct_mesh, subtests):
    for elem_type in (
        ElemType.get_list_elem_type(1)
        + ElemType.get_list_elem_type(2)
        + ElemType.get_list_elem_type(3)
    ):
        with subtests.test(
            "round trips through pyvista_to_easyfea", elem_type=str(elem_type)
        ):
            mesh = construct_mesh(elem_type)

            pv_mesh = io.pyvista.easyfea_to_pyvista(mesh)
            new_mesh = io.pyvista.pyvista_to_easyfea(pv_mesh)

            assert isinstance(pv_mesh, pv.UnstructuredGrid)
            if elem_type in SUBDIVIDED:
                assert rel_error(new_mesh.area, mesh.area) < 1e-12
            else:
                assert_same_mesh(mesh, new_mesh)

    mesh = construct_mesh(ElemType.TRI3, num_cells=(2, 1))

    with subtests.test("main group only aligns the cells with the elements"):
        pv_mesh = io.pyvista.easyfea_to_pyvista(mesh, use_all_elements=False)

        assert pv_mesh.n_cells == mesh.num_elements
        assert np.array_equal(pv_mesh.cells_dict[pv.CellType.TRIANGLE], mesh.connect)

    with subtests.test("uses the given coordinates"):
        coord = mesh.coord * 2

        pv_mesh = io.pyvista.easyfea_to_pyvista(mesh, coord)

        np.testing.assert_array_equal(pv_mesh.points, coord)

    with subtests.test("rejects coordinates of the wrong shape"):
        with pytest.raises(AssertionError, match="coord must be"):
            io.pyvista.easyfea_to_pyvista(mesh, mesh.coord[:, :2])


def test__group_elem_to_pyvista(construct_mesh):
    mesh = construct_mesh(ElemType.TRI3, num_cells=(2, 1))
    group_elem = mesh.get_list_group_elem(1)[0]
    elements = group_elem.get_elements_tag("L1")

    pv_mesh = io.pyvista._group_elem_to_pyvista(group_elem, elements)

    assert pv_mesh.n_cells == elements.size
    np.testing.assert_array_equal(
        pv_mesh.points[pv_mesh.cells_dict[pv.CellType.LINE]],
        mesh.coord[group_elem.connect[elements]],
    )


def test_pyvista_to_easyfea(construct_mesh, subtests):
    with subtests.test("merges blocks and tags the nodes of each"):
        mesh = construct_mesh(ElemType.TRI3, num_cells=(2, 1))
        pv_mesh = io.pyvista.easyfea_to_pyvista(mesh, use_all_elements=False)

        new_mesh = io.pyvista.pyvista_to_easyfea(pv.MultiBlock([pv_mesh, pv_mesh]))

        assert new_mesh.num_elements == 2 * mesh.num_elements
        assert tag_names(new_mesh) == ["0", "1"]

    with subtests.test("rejects anything else"):
        with pytest.raises(TypeError):
            io.pyvista.pyvista_to_easyfea(pv.PolyData())  # type: ignore [arg-type]

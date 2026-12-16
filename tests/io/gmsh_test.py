# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import gmsh
import numpy as np

from easyfea import ElemType, io

from tests.io._checks import (
    assert_same_mesh,
    assert_same_tags,
    read_gmsh_views,
    tag_names,
)


def test_save_mesh(construct_mesh, tmp_path, subtests):
    for elem_type in (
        ElemType.get_list_elem_type(1)
        + ElemType.get_list_elem_type(2)
        + ElemType.get_list_elem_type(3)
    ):
        mesh = construct_mesh(elem_type)

        with subtests.test("round trips through load_mesh", elem_type=str(elem_type)):
            path = io.gmsh.save_mesh(mesh, str(tmp_path), "mesh")
            new_mesh = io.gmsh.load_mesh(path)

            assert path.endswith(".msh")
            assert_same_mesh(mesh, new_mesh)
            # Mesher's tags claim disjoint elements, so each fits in the one reference gmsh stores
            assert_same_tags(mesh, new_mesh)

        with subtests.test("keeps a named tag", elem_type=str(elem_type)):
            nodes = mesh.get_nodes_where(lambda x, y, z: x == 0)
            for group_elem in mesh.get_list_group_elem(max(mesh.dim - 1, 0)):
                group_elem.set_tag(nodes, "endocardium")

            path = io.gmsh.save_mesh(mesh, str(tmp_path), "named")

            new_mesh = io.gmsh.load_mesh(path)
            assert "endocardium" in tag_names(new_mesh)
            tagged = np.sort(new_mesh.get_nodes_tags("endocardium"))
            assert np.array_equal(tagged, np.sort(nodes))

    with subtests.test("binary round trips"):
        mesh = construct_mesh(ElemType.TRI3, num_cells=(2, 1))

        path = io.gmsh.save_mesh(mesh, str(tmp_path), "binary", use_binary=True)

        assert_same_mesh(mesh, io.gmsh.load_mesh(path))


def test_load_mesh(tmp_path, subtests):
    with subtests.test("returns None for a file without elements"):
        path = tmp_path / "empty.msh"
        path.write_text(
            "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n1\n1 0 0 0\n$EndNodes\n"
            "$Elements\n0\n$EndElements\n",
            encoding="utf-8",
        )

        assert io.gmsh.load_mesh(str(path)) is None


def test_save_simu(bar_simu, bar_simu_quad9, tmp_path, subtests):
    path = io.gmsh.save_simu(bar_simu, str(tmp_path / "bar"), results=["ux"])
    _, views = read_gmsh_views(path)

    with subtests.test("writes one view per component and default field"):
        assert path == str(tmp_path / "bar" / "simu.msh")
        assert set(views) == {
            "ux",
            "displacement_0",
            "displacement_1",
            "Svm",
            "stress_0",
            "stress_1",
            "stress_2",
            "stress_3",
            "stress_4",
            "stress_5",
        }
        assert {len(values) for values in views.values()} == {bar_simu.num_iterations}

    with subtests.test("stores the nodal values of every iteration"):
        for i in range(bar_simu.num_iterations):
            bar_simu.set_iter(i)
            np.testing.assert_allclose(views["ux"][i], bar_simu.get_result("ux"))

    with subtests.test("samples at most num_samples iterations"):
        path = io.gmsh.save_simu(
            bar_simu, str(tmp_path / "samples"), num_samples=2, results=["ux"]
        )

        _, views = read_gmsh_views(path)

        assert len(views["ux"]) == 2

    quad9 = bar_simu_quad9
    path = io.gmsh.save_simu(quad9, str(tmp_path / "quad9"))
    element_types, views = read_gmsh_views(path)

    with subtests.test("keeps every node of a high-order mesh"):
        assert element_types == [quad9.mesh.group_elem.gmsh_id]
        quad9.set_iter(-1)
        np.testing.assert_allclose(views["displacement_0"][-1], quad9.get_result("ux"))

    with subtests.test("reopens with curved edges and high-order views"):
        gmsh.initialize()
        gmsh.option.setNumber("General.Verbosity", 0)
        gmsh.open(path)
        assert gmsh.option.getNumber("Mesh.SurfaceEdges") == 1
        assert gmsh.option.getNumber("View[0].ShowElement") == 0
        assert gmsh.option.getNumber("View[0].AdaptVisualizationGrid") == 1
        assert gmsh.option.getNumber("View[0].MaxRecursionLevel") == 2
        gmsh.finalize()

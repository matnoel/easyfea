# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import numpy as np
import pytest

from easyfea import ElemType, io

from tests.io._checks import read_vizir_solution


def test__get_barycentric_coordinates(construct_mesh, subtests):
    for elem_type in (
        ElemType.get_list_elem_type(1)
        + ElemType.get_list_elem_type(2)
        + ElemType.get_list_elem_type(3)
    ):
        if elem_type.topology not in ("SEG", "TRI", "TETRA"):
            continue
        with subtests.test("rebuilds the local coordinates", elem_type=str(elem_type)):
            group_elem = construct_mesh(elem_type).group_elem
            local_coords = group_elem.get_local_coords()
            vertices = local_coords[: group_elem.num_vertices]

            barycentric = io.vizir._get_barycentric_coordinates(group_elem)

            np.testing.assert_allclose(barycentric.sum(1), 1)
            np.testing.assert_allclose(barycentric @ vertices, local_coords, atol=1e-12)

    with subtests.test("rejects a quadrangle"):
        group_elem = construct_mesh(ElemType.QUAD4).group_elem

        with pytest.raises(TypeError):
            io.vizir._get_barycentric_coordinates(group_elem)


def test__get_empty_group_elem(construct_mesh, subtests):
    cases = [
        (ElemType.TRI3, 1, ElemType.TRI3),
        (ElemType.TRI3, 2, ElemType.TRI6),
        (ElemType.TRI6, 1, ElemType.TRI3),
        (ElemType.TRI15, 3, ElemType.TRI10),
        (ElemType.QUAD4, 2, ElemType.QUAD9),
        (ElemType.QUAD8, 2, ElemType.QUAD8),
    ]
    for elem_type, order, expected in cases:
        with subtests.test(
            "gives the element of the requested order",
            elem_type=str(elem_type),
            order=order,
        ):
            group_elem = construct_mesh(elem_type).group_elem

            empty_group_elem = io.vizir._get_empty_group_elem(group_elem, order)

            assert empty_group_elem.elem_type == expected
            assert empty_group_elem.num_elements == 0


def test__get_values_per_group(construct_mesh, subtests):
    mesh = construct_mesh(ElemType.TRI3, num_cells=(2, 1))
    values_e = np.arange(mesh.num_elements, dtype=float).reshape(-1, 1)

    with subtests.test("splits the main-dimension values by group"):
        per_group = io.vizir._get_values_per_group(mesh, values_e, mesh.dim)

        assert list(per_group) == [mesh.group_elem]
        assert np.array_equal(per_group[mesh.group_elem], values_e)

    with subtests.test("gives a boundary face the value of its element"):
        per_group = io.vizir._get_values_per_group(mesh, values_e, 1)

        for group_elem, values in per_group.items():
            for face, value in zip(group_elem.connect, values):
                holds = [set(face) <= set(element) for element in mesh.connect]
                assert np.flatnonzero(holds).size == 1
                assert value == values_e[np.flatnonzero(holds)[0]]


def test__write_solution_file(construct_mesh, tmp_path, subtests):
    mesh = construct_mesh(ElemType.TRI3, num_cells=(2, 1))

    with subtests.test("writes each element corner values"):
        ux = mesh.coord[:, 0]

        path = io.vizir._write_solution_file(
            mesh, ux, mesh.get_assembly(1), 1, 1, str(tmp_path), "ux"
        )

        assert path == str(tmp_path / "ux.sol")
        values = read_vizir_solution(path, "HOSolAtTrianglesP1", mesh.num_elements)
        np.testing.assert_allclose(values, ux[mesh.connect])

    with subtests.test("pads a 2D vector to 3 components"):
        u = mesh.coord[:, :2].ravel()

        path = io.vizir._write_solution_file(
            mesh, u, mesh.get_assembly(2), 2, 1, str(tmp_path), "u"
        )

        values = read_vizir_solution(
            path, "HOSolAtTrianglesP1", mesh.num_elements
        ).reshape(mesh.num_elements, -1, 3)
        np.testing.assert_allclose(values[..., :2], mesh.coord[mesh.connect, :2])
        np.testing.assert_allclose(values[..., 2], 0)

    with subtests.test("writes the warp vector and its factor"):
        folder = tmp_path / "sols"
        warp = mesh.coord[:, :2]

        path = io.vizir._write_solution_file(
            mesh,
            mesh.coord[:, 0],
            mesh.get_assembly(1),
            1,
            1,
            str(folder),
            "ux",
            warp,
            5.0,
        )

        values = read_vizir_solution(path, "SolAtVertices", mesh.num_nodes, 2)
        np.testing.assert_allclose(values, warp)
        assert (tmp_path / "default.vizir").read_text(encoding="utf-8").split() == [
            "WarpVec",
            "1",
            "5.0",
        ]

    with subtests.test("rejects an unknown solution type"):
        with pytest.raises(TypeError):
            io.vizir._write_solution_file(
                mesh,
                mesh.coord[:, 0],
                mesh.get_assembly(1),
                3,
                1,
                str(tmp_path),
                "ux",
            )


def test__write_element_solution_file(construct_mesh, tmp_path, subtests):
    mesh = construct_mesh(ElemType.TRI3, num_cells=(2, 1))
    values_e = np.arange(mesh.num_elements, dtype=float) + 1

    with subtests.test("writes one value per element"):
        path = io.vizir._write_element_solution_file(
            mesh, values_e, 1, str(tmp_path), "e"
        )

        assert path == str(tmp_path / "e.sol")
        values = read_vizir_solution(path, "HOSolAtTrianglesP1", mesh.num_elements)
        np.testing.assert_allclose(values.ravel(), values_e)

    with subtests.test("needs one value per element and component"):
        with pytest.raises(ValueError, match="values_e must hold"):
            io.vizir._write_element_solution_file(
                mesh, values_e[:-1], 1, str(tmp_path), "e"
            )


def test_save_simu(bar_simu, tmp_path, subtests):
    with subtests.test("lists one solution file per iteration"):
        command = io.vizir.save_simu(
            bar_simu, str(tmp_path), results=["ux", "displacement"], types=[1, 2]
        )

        mesh_file = tmp_path / "mesh.mesh"
        sols = [tmp_path / "ux.sols", tmp_path / "displacement.sols"]
        assert command == f"vizir4 -in {mesh_file} -sols {sols[0]} {sols[1]}"
        assert mesh_file.exists()
        for result, sols_file in zip(["ux", "displacement"], sols):
            assert sols_file.read_text(encoding="utf-8").split() == [
                str(tmp_path / f"{result}.{i}.sol")
                for i in range(bar_simu.num_iterations)
            ]

    with subtests.test("samples at most num_samples iterations"):
        folder = tmp_path / "samples"

        io.vizir.save_simu(
            bar_simu, str(folder), num_samples=2, results=["ux"], types=[1]
        )

        assert (folder / "ux.sols").read_text(encoding="utf-8").split() == [
            str(folder / f"ux.{i}.sol") for i in (0, bar_simu.num_iterations - 1)
        ]

    with subtests.test("needs a type per result"):
        with pytest.raises(ValueError, match="types"):
            io.vizir.save_simu(bar_simu, str(tmp_path), results=["ux"])

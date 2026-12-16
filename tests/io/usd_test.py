# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import os

import numpy as np
import pytest
from pxr import Usd

from easyfea import ElemType, io

from tests.io._checks import read_usd_points


def test__get_triangles(construct_mesh):
    mesh = construct_mesh(ElemType.HEXA8)

    triangles = io.usd._get_triangles(mesh)

    num_triangles = sum(
        group_elem.num_elements * np.size(group_elem.triangles) // 3
        for group_elem in mesh.get_list_group_elem(2)
    )
    assert triangles.shape == (num_triangles, 3)
    area = 0.5 * np.linalg.norm(
        np.cross(
            mesh.coord[triangles[:, 1]] - mesh.coord[triangles[:, 0]],
            mesh.coord[triangles[:, 2]] - mesh.coord[triangles[:, 0]],
        ),
        axis=1,
    )
    np.testing.assert_allclose(
        area.sum(), sum(group_elem.area for group_elem in mesh.get_list_group_elem(2))
    )


def test__get_lines(construct_mesh, subtests):
    for elem_type in (ElemType.TRI3, ElemType.TRI6):
        with subtests.test(
            "gives the element edges as segments", elem_type=str(elem_type)
        ):
            mesh = construct_mesh(elem_type, num_cells=(2, 1))

            lines = io.usd._get_lines(mesh)

            length = np.linalg.norm(
                mesh.coord[lines[:, 1]] - mesh.coord[lines[:, 0]], axis=1
            ).sum()
            # each element walks its own edges
            corners = mesh.coord[mesh.connect[:, :3]][:, [0, 1, 2, 0]]
            perimeter = np.linalg.norm(np.diff(corners, axis=1), axis=2).sum()
            np.testing.assert_allclose(length, perimeter)


def test_save_mesh(construct_mesh, translations, tmp_path, subtests):
    for elem_type in ElemType.get_list_elem_type(2) + ElemType.get_list_elem_type(3):
        mesh = construct_mesh(elem_type)
        for plot_mesh in (False, True):
            with subtests.test(
                "writes the mesh nodes", elem_type=str(elem_type), plotMesh=plot_mesh
            ):
                folder = tmp_path / f"{elem_type}_{plot_mesh}"

                path = io.usd.save_mesh(mesh, str(folder), "mesh", plot_mesh=plot_mesh)

                assert path == str(folder / "mesh.usdz")
                stage = Usd.Stage.Open(path)
                points = read_usd_points(stage, "/Mesh", Usd.TimeCode.Default())
                np.testing.assert_allclose(points, mesh.coord, rtol=1e-6)
                assert stage.GetPrimAtPath("/Lines").IsValid() == plot_mesh

    mesh = construct_mesh(ElemType.TRI3, num_cells=(2, 1))
    frames = translations(mesh)

    for plot_mesh in (False, True):
        with subtests.test("animates the displaced nodes", plotMesh=plot_mesh):
            folder = tmp_path / f"animated_{plot_mesh}"

            path = io.usd.save_mesh(
                mesh,
                str(folder),
                "mesh",
                list_displacement_matrix=frames,
                list_nodes_values_n=frames,
                plot_mesh=plot_mesh,
            )

            stage = Usd.Stage.Open(path)
            assert stage.GetEndTimeCode() == len(frames) - 1
            for i, frame in enumerate(frames):
                np.testing.assert_allclose(
                    read_usd_points(stage, "/Mesh", i), mesh.coord + frame, rtol=1e-6
                )
            assert (folder / "colorbar_mesh.png").exists()

        with subtests.test(
            "without smooth animation writes one frame prim per step",
            plotMesh=plot_mesh,
        ):
            path = io.usd.save_mesh(
                mesh,
                str(tmp_path / f"frames_{plot_mesh}"),
                "mesh",
                list_displacement_matrix=frames,
                smooth_animation=False,
                plot_mesh=plot_mesh,
            )

            stage = Usd.Stage.Open(path)
            for i, frame in enumerate(frames):
                np.testing.assert_allclose(
                    read_usd_points(
                        stage, f"/Frame_{i:03d}/Mesh", Usd.TimeCode.Default()
                    ),
                    mesh.coord + frame,
                    rtol=1e-6,
                )

    meshes = [
        construct_mesh(ElemType.TRI3, num_cells=(2, 1)),
        construct_mesh(ElemType.TRI3, num_cells=(3, 1)),
    ]
    values = [mesh.coord[:, 0] for mesh in meshes]
    for smooth_animation in (True, False):
        with subtests.test(
            "takes one mesh per frame", smoothAnimation=smooth_animation
        ):
            path = io.usd.save_mesh(
                meshes,
                str(tmp_path / f"meshes_{smooth_animation}"),
                "mesh",
                list_displacement_matrix=[
                    np.zeros((mesh.num_nodes, 3)) for mesh in meshes
                ],
                list_nodes_values_n=values,
                plot_mesh=True,
                smooth_animation=smooth_animation,
            )

            stage = Usd.Stage.Open(path)
            for i, mesh in enumerate(meshes):
                if smooth_animation:
                    points = read_usd_points(stage, "/Mesh", i)
                else:
                    time = Usd.TimeCode.Default()
                    points = read_usd_points(stage, f"/Frame_{i:03d}/Mesh", time)
                np.testing.assert_allclose(points, mesh.coord, rtol=1e-6)

    with subtests.test("is binary only"):
        with pytest.raises(ValueError):
            io.usd.save_mesh(mesh, str(tmp_path), "text", use_binary=False)


def test_save_simu(bar_simu, bar_simu_3d, construct_mesh, tmp_path, subtests):
    for simu in (bar_simu, bar_simu_3d):
        with subtests.test(
            "writes one usdz per component and the norm", dim=simu.mesh.dim
        ):
            folder = tmp_path / str(simu.mesh.dim)

            saved = io.usd.save_simu(simu, str(folder), results=["uy", "displacement"])

            assert saved == str(folder)
            components = [f"displacement_{d}" for d in range(simu.mesh.dim)]
            usdz_files = sorted(f for f in os.listdir(folder) if f.endswith(".usdz"))
            assert usdz_files == sorted(
                f"{name}.usdz" for name in ["uy", *components, "displacement_norm"]
            )
            stage = Usd.Stage.Open(str(folder / "uy.usdz"))
            assert stage.GetEndTimeCode() == simu.num_iterations - 1
            for i in range(simu.num_iterations):
                simu.set_iter(i)
                expected = simu.mesh.coord + simu.get_results_displacement_matrix()
                np.testing.assert_allclose(
                    read_usd_points(stage, "/Mesh", i), expected, rtol=1e-6, atol=1e-9
                )

    with subtests.test("needs a simulation"):
        mesh = construct_mesh(ElemType.TRI3)

        assert io.usd.save_simu(mesh, str(tmp_path), results=["uy"]) is None  # type: ignore [arg-type]

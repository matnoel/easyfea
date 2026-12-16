# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import os
import struct
from unittest import mock

import numpy as np
import pytest
from pygltflib import GLTF2
from pygltflib.validator import validate

from easyfea import ElemType, io
from easyfea.io.gltf import Data, Type, Component, StructFormat, Target

from tests.io._checks import read_gltf_accessor

# validate() warns that it is provisional on every call; any other warning still surfaces
pytestmark = pytest.mark.filterwarnings(
    "ignore:pygltf.utils.validator is a provisional function:UserWarning"
)


def test_Type():
    assert [t.value for t in Type] == [
        "SCALAR",
        "VEC2",
        "VEC3",
        "VEC4",
        "MAT2",
        "MAT3",
        "MAT4",
    ]


def test_Component():
    assert Component.FLOAT == 5126
    assert Component.UNSIGNED_INT == 5125
    assert Component.SIGNED_BYTE == 5120


def test_StructFormat():
    assert struct.calcsize(StructFormat.SIGNED_SHORT.value) == 2
    assert struct.calcsize(StructFormat.UNSIGNED_INT.value) == 4
    assert struct.calcsize(StructFormat.FLOAT.value) == 4


def test_Target():
    assert Target.ARRAY_BUFFER == 34962
    assert Target.ELEMENT_ARRAY_BUFFER == 34963


def test_Data(subtests):
    with subtests.test("packs consecutive buffer views"):
        Data._clear_all()

        first = Data(np.arange(3.0), 3, Type.SCALAR, Component.FLOAT)
        second = Data(np.ones((2, 3)), 2, Type.VEC3, Component.FLOAT)

        assert [(v.byteOffset, v.byteLength) for v in first._buffer_views] == [(0, 12)]
        assert [(v.byteOffset, v.byteLength) for v in second._buffer_views] == [
            (12, 24)
        ]
        assert first._accessors_index == [0]
        assert second._accessors_index == [1]
        assert second._accessors[0].max == [1.0, 1.0, 1.0]

    with subtests.test("gives a list one buffer view per array"):
        Data._clear_all()

        frames = Data(
            [np.arange(3.0), np.arange(3.0) + 1], 3, Type.SCALAR, Component.FLOAT
        )
        after = Data(np.arange(3.0), 3, Type.SCALAR, Component.FLOAT)

        assert [(v.byteOffset, v.byteLength) for v in frames._buffer_views] == [
            (0, 12),
            (12, 12),
        ]
        assert len(frames._buffer_data) == 24
        assert [(v.byteOffset, v.byteLength) for v in after._buffer_views] == [(24, 12)]
        assert after._buffer_views_index == [2]


def test_Data__get_list_data():
    Data._clear_all()

    first = Data(np.arange(3.0), 3, Type.SCALAR, Component.FLOAT)
    second = Data(np.arange(3.0), 3, Type.SCALAR, Component.FLOAT)

    assert Data._get_list_data() == [first, second]


def test_Data__clear_all():
    Data(np.arange(3.0), 3, Type.SCALAR, Component.FLOAT)

    Data._clear_all()
    data = Data(np.arange(3.0), 3, Type.SCALAR, Component.FLOAT)

    assert Data._get_list_data() == [data]
    assert data._buffer_views[0].byteOffset == 0
    assert data._accessors_index == [0]


def test__get_list_nodes_values():
    vectors = [np.array([[3.0, 4.0], [0.0, 1.0]])]
    scalars = [np.array([1.0, 2.0])]

    assert io.gltf._get_list_nodes_values(scalars) is scalars
    np.testing.assert_allclose(io.gltf._get_list_nodes_values(vectors)[0], [5, 1])
    with pytest.raises(NotImplementedError):
        io.gltf._get_list_nodes_values([np.zeros((2, 2, 2))])


def test_save_mesh(construct_mesh, translations, tmp_path, subtests):
    for elem_type in ElemType.get_list_elem_type(2) + ElemType.get_list_elem_type(3):
        mesh = construct_mesh(elem_type)
        for plot_mesh in (False, True):
            with subtests.test(
                "writes a valid glb with the mesh nodes",
                elem_type=str(elem_type),
                plotMesh=plot_mesh,
            ):
                path = io.gltf.save_mesh(
                    mesh, str(tmp_path), "mesh", plot_mesh=plot_mesh
                )

                gltf = GLTF2().load(path)
                validate(gltf)
                primitives = gltf.meshes[0].primitives
                assert len(primitives) == (2 if plot_mesh else 1)
                positions = read_gltf_accessor(gltf, primitives[0].attributes.POSITION)
                np.testing.assert_allclose(positions, mesh.coord, rtol=1e-6)
                assert gltf.animations == []

    mesh = construct_mesh(ElemType.TRI3, num_cells=(2, 1))

    with subtests.test("animates one node per frame at its displaced position"):
        frames = translations(mesh)

        path = io.gltf.save_mesh(
            mesh,
            str(tmp_path),
            "animated",
            list_displacement_matrix=frames,
            list_nodes_values_n=frames,
        )

        gltf = GLTF2().load(path)
        validate(gltf)
        assert len(gltf.nodes) == len(frames)
        assert len(gltf.animations[0].channels) == len(frames)
        for gltf_mesh, frame in zip(gltf.meshes, frames):
            positions = read_gltf_accessor(
                gltf, gltf_mesh.primitives[0].attributes.POSITION
            )
            np.testing.assert_allclose(positions, mesh.coord + frame, rtol=1e-6)
        assert (tmp_path / "colorbar_animated.png").exists()

    with subtests.test("takes one mesh per frame"):
        meshes = [mesh, construct_mesh(ElemType.TRI3, num_cells=(3, 1))]
        values = [m.coord[:, 0] for m in meshes]

        path = io.gltf.save_mesh(
            meshes, str(tmp_path), "frames", list_nodes_values_n=values
        )

        gltf = GLTF2().load(path)
        validate(gltf)
        for gltf_mesh, m in zip(gltf.meshes, meshes):
            positions = read_gltf_accessor(
                gltf, gltf_mesh.primitives[0].attributes.POSITION
            )
            np.testing.assert_allclose(positions, m.coord, rtol=1e-6)

    with subtests.test("is binary only"):
        with pytest.raises(ValueError):
            io.gltf.save_mesh(mesh, str(tmp_path), "text", use_binary=False)


def test_save_simu(bar_simu, bar_simu_3d, construct_mesh, tmp_path, subtests):
    for simu in (bar_simu, bar_simu_3d):
        with subtests.test(
            "writes one glb per component and the norm", dim=simu.mesh.dim
        ):
            folder = tmp_path / str(simu.mesh.dim)

            saved = io.gltf.save_simu(simu, str(folder), results=["uy", "displacement"])

            assert saved == str(folder)
            components = [f"displacement_{d}" for d in range(simu.mesh.dim)]
            glb_files = sorted(f for f in os.listdir(folder) if f.endswith(".glb"))
            assert glb_files == sorted(
                f"{name}.glb" for name in ["uy", *components, "displacement_norm"]
            )
            gltf = GLTF2().load(str(folder / "uy.glb"))
            validate(gltf)
            # the first iteration is repeated at the end, so the animation loops back
            assert len(gltf.nodes) == simu.num_iterations + 1
            for i in range(simu.num_iterations):
                simu.set_iter(i)
                positions = read_gltf_accessor(
                    gltf, gltf.meshes[i].primitives[0].attributes.POSITION
                )
                expected = simu.mesh.coord + simu.get_results_displacement_matrix()
                np.testing.assert_allclose(positions, expected, rtol=1e-6, atol=1e-9)

    with subtests.test("needs a simulation"):
        mesh = construct_mesh(ElemType.TRI3)

        assert io.gltf.save_simu(mesh, str(tmp_path), results=["uy"]) is None  # type: ignore [arg-type]


def test__write_file(tmp_path):
    path = str(tmp_path / "file.txt")

    assert io.gltf._write_file(path, "\n    a\n      b\n    ") == path
    with open(path, encoding="utf-8") as file:
        assert file.read() == "a\n  b"


def test__create_model_viewer_folder(tmp_path, subtests):
    cases = {
        "base": ({}, []),
        "animation": ({"use_animation": True}, ["animation.css", "animation.js"]),
        "colorbar": ({"use_colorbar": True}, ["colorbar.css"]),
        "modelSelector": (
            {"use_model_selector": True},
            ["model-selector.css", "model-selector.js"],
        ),
    }
    for name, (options, files) in cases.items():
        with subtests.test("writes the files of the option", option=name):
            folder = tmp_path / name
            folder.mkdir()

            io.gltf._create_model_viewer_folder(str(folder), **options)

            assert sorted(os.listdir(folder)) == sorted(
                ["reset.css", "model-viewer.css", *files]
            )


def test_create_html(construct_mesh, translations, tmp_path, subtests):
    mesh = construct_mesh(ElemType.TRI3, num_cells=(2, 1))

    with subtests.test("on a folder selects between its glb files"):
        folder = tmp_path / "folder"
        frames = translations(mesh)
        for name in ("ux", "uy"):
            io.gltf.save_mesh(
                mesh,
                str(folder),
                name,
                list_displacement_matrix=frames,
                list_nodes_values_n=frames,
            )

        html_file, model_viewer_dir = io.gltf.create_html(
            str(folder), default_result="uy"
        )

        with open(html_file, encoding="utf-8") as file:
            html = file.read()
        assert html_file == str(folder / "folder.html")
        assert 'src="uy.glb"' in html
        assert '<option value="ux.glb" data-colorbar="colorbar_ux.png" >' in html
        assert sorted(os.listdir(model_viewer_dir)) == sorted(
            [
                "reset.css",
                "model-viewer.css",
                "animation.css",
                "animation.js",
                "colorbar.css",
                "model-selector.css",
                "model-selector.js",
            ]
        )

    with subtests.test("on a file shows that file alone"):
        folder = tmp_path / "file"
        io.gltf.save_mesh(mesh, str(folder), "a")
        path = io.gltf.save_mesh(mesh, str(folder), "b")

        html_file, _ = io.gltf.create_html(path)

        with open(html_file, encoding="utf-8") as file:
            html = file.read()
        assert html_file == str(folder / "b.html")
        assert 'src="b.glb"' in html
        assert "model-selector" not in html
        assert "animation.js" not in html

    with subtests.test("needs a glb file"):
        empty = tmp_path / "empty"
        empty.mkdir()

        with pytest.raises(FileExistsError):
            io.gltf.create_html(str(empty))


def test_open_in_browser(construct_mesh, tmp_path, monkeypatch):
    mesh = construct_mesh(ElemType.TRI3, num_cells=(2, 1))
    path = io.gltf.save_mesh(mesh, str(tmp_path), "mesh")
    server = mock.MagicMock()
    server.return_value.server_address = ("localhost", 8123)
    browser_open = mock.MagicMock()

    monkeypatch.chdir(tmp_path)  # open_in_browser moves to the served root
    monkeypatch.setattr(io.gltf.http.server, "ThreadingHTTPServer", server)
    monkeypatch.setattr(io.gltf.threading, "Thread", mock.MagicMock())
    monkeypatch.setattr(io.gltf.webbrowser, "open", browser_open)

    io.gltf.open_in_browser(path)

    browser_open.assert_called_once_with("http://localhost:8123/mesh.html")

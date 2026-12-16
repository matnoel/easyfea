# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import pytest

from easyfea import io

from tests._checks import assert_same_state, assert_spelled_as, live_state

SAVERS = [io.gmsh, io.medit, io.ensight, io.usd, io.gltf]
LOADERS = [io.gmsh, io.medit, io.ensight]
SIMU_SAVERS = [io.gmsh, io.paraview, io.vizir, io.usd, io.gltf]


def test_MeshSaver(subtests):
    for module in SAVERS:
        with subtests.test("is implemented by the format", module=module.__name__):
            assert callable(module.save_mesh)


def test_MeshLoader(subtests):
    for module in LOADERS:
        with subtests.test("is implemented by the format", module=module.__name__):
            assert callable(module.load_mesh)


def test_SimuSaver(subtests):
    for module in SIMU_SAVERS:
        with subtests.test("is implemented by the format", module=module.__name__):
            assert callable(module.save_simu)


def test_MeshSaver_save_mesh(subtests):
    for module in SAVERS:
        with subtests.test("is spelled alike by the format", module=module.__name__):
            assert_spelled_as(io.MeshSaver.save_mesh, module.save_mesh)


def test_MeshLoader_load_mesh(subtests):
    for module in LOADERS:
        with subtests.test("is spelled alike by the format", module=module.__name__):
            assert_spelled_as(io.MeshLoader.load_mesh, module.load_mesh)


def test_SimuSaver_save_simu(bar_simu, moved_on, monkeypatch, tmp_path, subtests):
    for module in SIMU_SAVERS:
        with subtests.test("is spelled alike by the format", module=module.__name__):
            assert_spelled_as(io.SimuSaver.save_simu, module.save_simu)

    simu = moved_on(bar_simu)
    live = live_state(simu)
    for module in SIMU_SAVERS:
        with subtests.test("leaves the simulation where it is", module=module.__name__):
            options = {"types": [1]} if module is io.vizir else {}
            folder = str(tmp_path / module.__name__)

            module.save_simu(simu, folder, results=["ux"], **options)

            assert_same_state(live_state(simu), live)

    # rank 0 alone reading a partitioned simulation's results would hang on their collectives
    monkeypatch.setattr(type(simu), "is_gathered", property(lambda self: False))
    for module, kwargs in (
        (io.gltf, {}),
        (io.usd, {}),
        (io.vizir, {"results": ["ux"], "types": [1]}),
    ):
        with subtests.test("needs the gathered simulation", module=module.__name__):
            with pytest.raises(ValueError, match="_gather"):
                module.save_simu(simu, str(tmp_path), **kwargs)

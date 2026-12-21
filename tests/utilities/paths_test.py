# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import os
from pathlib import Path

import pytest

from easyfea import paths
from easyfea.utilities import mpi

HERE = str(Path(__file__).parent)


def test_dirname(gallery, tmp_path, subtests, monkeypatch):
    file = tmp_path / "a" / "b" / "file.py"
    for n in [1, 2]:
        with subtests.test("returns the nth parent", n=n):
            assert paths.dirname(str(file), n=n) == str(file.parents[n - 1])

    with subtests.test("ignores a trailing separator"):
        assert paths.dirname(str(tmp_path / "sub") + os.sep) == str(tmp_path)

    for path, n in [(123, 1), ("dir", 0), ("dir", -1), ("dir", 1.5)]:
        with subtests.test("rejects invalid arguments", path=path, n=n):
            with pytest.raises(AssertionError):
                paths.dirname(path, n=n)

    with subtests.test("fails outside a gallery frame while building the gallery"):
        with pytest.raises(AssertionError):
            paths.dirname()

    with subtests.test("defaults to the gallery script while building the gallery"):
        assert gallery({"src_file": str(tmp_path / "plot.py")}) == str(tmp_path)

    with subtests.test("fails when the gallery frame has no script"):
        with pytest.raises(Exception, match="sphinx_gallery may change"):
            gallery({})

    with subtests.test("defaults to the calling script"):
        monkeypatch.delenv("EASYFEA_BUILDING_GALLERY")
        assert paths.dirname() == HERE


def test_join(tmp_path, subtests):
    with subtests.test("joins without creating by default"):
        path = paths.join(str(tmp_path), "a", "b")
        assert path == os.path.join(str(tmp_path), "a", "b")
        assert not os.path.exists(path)

    with subtests.test("mkdir creates the parent of a file"):
        path = paths.join(str(tmp_path), "subdir", "file.txt", mkdir=True)
        assert os.path.isdir(tmp_path / "subdir")
        assert not os.path.exists(path)

    with subtests.test("mkdir creates the parent of a file without extension"):
        path = paths.join(str(tmp_path), "noext", "summary", mkdir=True)
        assert os.path.isdir(tmp_path / "noext")
        assert not os.path.exists(path)

    with subtests.test("mkdir creates the parent under a dotted directory"):
        path = paths.join(str(tmp_path), ".cache", "l0=0.01", "file", mkdir=True)
        assert os.path.isdir(tmp_path / ".cache" / "l0=0.01")
        assert not os.path.exists(path)

    with subtests.test("mkdir accepts a bare file name"):
        assert paths.join("file.txt", mkdir=True) == "file.txt"


def test__is_building_gallery(monkeypatch, subtests):
    monkeypatch.delenv("EASYFEA_BUILDING_GALLERY", raising=False)
    assert not paths._is_building_gallery()
    for value, expected in [("1", True), ("TRUE", True), ("0", False)]:
        with subtests.test("reads the environment at call time", value=value):
            monkeypatch.setenv("EASYFEA_BUILDING_GALLERY", value)
            assert paths._is_building_gallery() is expected


def test_get_results_dir():
    assert paths.get_results_dir() == os.path.join(HERE, "results", "paths_test")


def test_exists(tmp_path, subtests):
    with subtests.test("finds files and directories"):
        file = tmp_path / "file.txt"
        file.touch()
        assert paths.exists(str(file)) is True
        assert paths.exists(str(tmp_path)) is True
        assert paths.exists(str(tmp_path / "ghost.txt")) is False

    with subtests.test("is false for a broken symlink"):
        link = tmp_path / "link.txt"
        link.symlink_to(tmp_path / "target.txt")
        assert paths.exists(str(link)) is False


@pytest.mark.mpi(serial=True)
def test__get_rank_dir(subtests):
    with subtests.test("is the path in serial"):
        if mpi.SIZE == 1:
            assert paths._get_rank_dir("/some/path") == "/some/path"

    with subtests.test("adds the rank folder"):
        if mpi.SIZE > 1:
            assert paths._get_rank_dir("/some/path") == os.path.join(
                "/some/path", f"Rank{mpi.RANK}"
            )

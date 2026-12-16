# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import os
from types import SimpleNamespace

import numpy as np
import pytest

from easyfea.simulations import load_pickle, save_pickle
from easyfea.simulations._utils import get_strain_names, get_stress_names


def test_save_pickle(tmp_path, subtests):
    with subtests.test("writes folder/filename.pickle"):
        folder = str(tmp_path / "new")

        save_pickle([1, 2], folder, "obj")

        assert os.path.isfile(os.path.join(folder, "obj.pickle"))


def test_load_pickle(tmp_path, subtests):
    with subtests.test("restores what save_pickle wrote"):
        obj = {"u": np.arange(4.0), "name": "bar"}
        save_pickle(obj, str(tmp_path), "obj")

        loaded = load_pickle(str(tmp_path), "obj")

        assert loaded.keys() == obj.keys()
        assert np.array_equal(loaded["u"], obj["u"])
        assert loaded["name"] == "bar"

    with subtests.test("rejects a missing file"):
        with pytest.raises(AssertionError, match="does not exist"):
            load_pickle(str(tmp_path), "missing")


def test_get_stress_names(subtests):
    def model(has_zz):
        return SimpleNamespace(has_sigma3d=has_zz, has_epsilon3d=has_zz)

    with subtests.test("2D without zz"):
        assert get_stress_names(model(False), 2) == ["Sxx", "Syy", "Sxy"]
    with subtests.test("2D with zz"):
        assert get_stress_names(model(True), 2) == [
            "Sxx",
            "Syy",
            "Szz",
            "Sxy",
            "Svm",
            "stress",
        ]
    with subtests.test("3D"):
        names = get_stress_names(model(False), 3, "piola_kirchhoff")
        assert names[-1] == "piola_kirchhoff"
        assert len(get_stress_names(model(False), 3)) == 8


def test_get_strain_names(subtests):
    def model(has_zz):
        return SimpleNamespace(has_sigma3d=has_zz, has_epsilon3d=has_zz)

    with subtests.test("2D without zz"):
        assert get_strain_names(model(False), 2) == ["Exx", "Eyy", "Exy"]
    with subtests.test("2D with zz"):
        assert get_strain_names(model(True), 2)[2] == "Ezz"
    with subtests.test("3D"):
        names = get_strain_names(model(False), 3, "green_lagrange")
        assert names[-1] == "green_lagrange"

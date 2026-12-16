# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import os

import numpy as np
import pytest

from easyfea.simulations import load_pickle, save_pickle
from easyfea.simulations._utils import get_strain_names, get_stress_names


def test_save_pickle_writes_folder_filename_pickle(tmp_path):
    folder = str(tmp_path / "new")

    save_pickle([1, 2], folder, "obj")

    assert os.path.isfile(os.path.join(folder, "obj.pickle"))


def test_load_pickle_restores_what_save_pickle_wrote(tmp_path):
    obj = {"u": np.arange(4.0), "name": "bar"}
    save_pickle(obj, str(tmp_path), "obj")

    loaded = load_pickle(str(tmp_path), "obj")

    assert loaded.keys() == obj.keys()
    assert np.array_equal(loaded["u"], obj["u"])
    assert loaded["name"] == "bar"


def test_load_pickle_rejects_a_missing_file(tmp_path):
    with pytest.raises(AssertionError, match="does not exist"):
        load_pickle(str(tmp_path), "missing")


class _Zz:
    def __init__(self, has_zz: bool):
        self.has_sigma3d = has_zz
        self.has_epsilon3d = has_zz


def test_get_stress_names_are_given_by_the_dimension():
    assert get_stress_names(_Zz(False), 2) == ["Sxx", "Syy", "Sxy"]
    assert get_stress_names(_Zz(True), 2) == [
        "Sxx",
        "Syy",
        "Szz",
        "Sxy",
        "Svm",
        "stress",
    ]
    assert get_stress_names(_Zz(False), 3, "piola_kirchhoff")[-1] == "piola_kirchhoff"
    assert len(get_stress_names(_Zz(False), 3)) == 8


def test_get_strain_names_are_given_by_the_dimension():
    assert get_strain_names(_Zz(False), 2) == ["Exx", "Eyy", "Exy"]
    assert get_strain_names(_Zz(True), 2)[2] == "Ezz"
    assert get_strain_names(_Zz(False), 3, "green_lagrange")[-1] == "green_lagrange"

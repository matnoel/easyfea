# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import numpy as np

from easyfea.models import create_heterogeneous_array
from easyfea.models.mechanics.elastic import Isotropic


def test__IModel(subtests):
    material = Isotropic(is_plane_strain=False)
    with subtests.test("str shows is_plane_strain in 3d too"):
        assert "is_plane_strain = False" in str(material)


def test__IModel_is_heterogeneous(subtests):
    with subtests.test("scalars"):
        assert Isotropic().is_heterogeneous is False
    with subtests.test("a field parameter"):
        assert Isotropic(E=np.full(4, 210e3)).is_heterogeneous is True


def test__IModel__get_parameters(subtests):
    material = Isotropic(E=1.0, v=0.2, is_plane_strain=False)
    parameters = material._get_parameters()
    with subtests.test("declaration order"):
        assert list(parameters) == ["is_plane_strain", "E", "v"]
    with subtests.test("values"):
        assert parameters["is_plane_strain"] is False
        assert parameters["E"] == 1.0 and parameters["v"] == 0.2


def test__IModel_request_update():
    material = Isotropic()
    C = material.get_stiffness(3)
    # bypasses the setter, so only request_update refreshes C
    material.__dict__["E"] *= 2
    assert np.allclose(material.get_stiffness(3), C)
    material.request_update()
    assert np.allclose(material.get_stiffness(3), 2 * C)


def test_create_heterogeneous_array(subtests):
    with subtests.test("scalars give the matrix"):
        array = create_heterogeneous_array([[1, 2], [3, 4]])
        assert np.array_equal(array, [[1.0, 2], [3, 4]])
    with subtests.test("fields broadcast to the leading axis"):
        field = np.arange(4.0)
        array = create_heterogeneous_array([[1.0, field], [field, 0.0]])
        assert array.shape == (4, 2, 2)
        assert np.array_equal(array[:, 0, 1], field)
        assert np.array_equal(array[:, 0, 0], np.ones(4))

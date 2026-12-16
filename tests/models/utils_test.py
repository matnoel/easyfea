# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import numpy as np

from easyfea.models import create_heterogeneous_array
from easyfea.models.scalar import Heat
from easyfea.formulations import Planar
from easyfea.formulations.mechanics import PlaneStress
from easyfea.models.mechanics.elastic import Isotropic


def test_i_model_dim_is_the_model_dimension():
    assert Heat(1.0).dim == 1
    assert not hasattr(Isotropic(), "dim")


def test_i_model_thickness_is_the_given_one():
    assert Isotropic(formulation=PlaneStress(thickness=5.0)).thickness == 5.0
    assert Heat(1.0, formulation=Planar(thickness=2.0)).thickness == 2.0


def test_i_model_is_heterogeneous_when_a_parameter_is_a_field():
    assert Isotropic().is_heterogeneous is False
    assert Isotropic(E=np.full(4, 210e3)).is_heterogeneous is True


def test_i_model__get_parameters_in_declaration_order():
    formulation = PlaneStress(thickness=3.0)
    material = Isotropic(E=1.0, v=0.2, formulation=formulation)
    parameters = material._get_parameters()

    assert list(parameters) == ["formulation", "E", "v"]
    assert parameters["formulation"] is formulation
    assert parameters["E"] == 1.0 and parameters["v"] == 0.2


def test_i_model_str_shows_the_formulation_in_3d_too():
    text = str(Isotropic(formulation=PlaneStress(thickness=3.0)))
    assert "PlaneStress" in text and "thickness = 3.0" in text


def test_i_model_need_update_clears_what_was_cached():
    material = Isotropic()
    C = material.get_stiffness(3)
    material.__dict__["E"] *= (
        2  # bypasses the setter, so only request_update refreshes C
    )

    assert np.allclose(material.get_stiffness(3), C)
    material.request_update()
    assert np.allclose(material.get_stiffness(3), 2 * C)


def test_heterogeneous_array_of_scalars_is_the_matrix():
    assert np.array_equal(
        create_heterogeneous_array([[1, 2], [3, 4]]), [[1.0, 2], [3, 4]]
    )


def test_heterogeneous_array_broadcasts_fields_to_leading_axes():
    field = np.arange(4.0)
    array = create_heterogeneous_array([[1.0, field], [field, 0.0]])

    assert array.shape == (4, 2, 2)
    assert np.array_equal(array[:, 0, 1], field) and np.array_equal(
        array[:, 0, 0], np.ones(4)
    )

# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import numpy as np
import pytest

from easyfea.formulations import Planar
from easyfea.formulations.mechanics import PlaneStrain, PlaneStress
from easyfea.models.mechanics.elastic import Isotropic
from easyfea.models.scalar import Heat


def test_heat_holds_k_c_and_thickness():
    model = Heat(2.0, c=3.0, formulation=Planar(thickness=4.0))

    assert (model.k, model.c, model.thickness, model.dim) == (2.0, 3.0, 4.0, 1)


def test_heat_c_defaults_to_zero():
    assert Heat(1.0).c == 0.0


def test_heat_rejects_negative_coefficients():
    with pytest.raises(AssertionError):
        Heat(-1.0, 0.0)
    with pytest.raises(AssertionError):
        Heat(1.0, -1.0)


def test_heat_is_heterogeneous_when_k_or_c_is_a_field():
    assert Heat(1.0, 0.0).is_heterogeneous is False
    assert Heat(np.ones(3), 0.0).is_heterogeneous is True
    assert Heat(1.0, np.ones(3)).is_heterogeneous is True


def test_heat_formulation_defaults_to_a_new_planar_per_model():
    a, b = Heat(1.0), Heat(1.0)

    assert type(a.formulation) is Planar
    assert a.formulation.thickness == 1.0
    assert a.formulation is not b.formulation
    a.formulation.thickness = 5
    assert b.formulation.thickness == 1.0


def test_heat_takes_any_planar_formulation(subtests):
    for formulation in (Planar, PlaneStrain, PlaneStress):
        with subtests.test(formulation=formulation.__name__):
            model = Heat(1.0, formulation=formulation(thickness=3.0))
            assert model.thickness == 3.0
            assert model.dim == 1


def test_heat_rejects_what_is_not_a_planar():
    with pytest.raises(TypeError, match="Planar"):
        Heat(1.0, formulation=2.0)  # type: ignore[arg-type]


def test_heat_removed_keywords_raise():
    with pytest.raises(TypeError):
        Heat(1.0, thickness=2.0)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        Heat(1.0, 1.0, 2.0)  # type: ignore[misc]  # thickness as a positional argument


def test_heat_thickness_is_the_formulation_thickness_and_read_only():
    model = Heat(1.0, formulation=Planar(thickness=4))
    model.formulation.thickness = 6

    assert model.thickness == 6
    with pytest.raises(AttributeError):
        model.thickness = 2.0  # type: ignore[misc]


def test_heat_a_formulation_change_requests_an_update():
    model = Heat(1.0)
    model.request_update(False)
    model.formulation.thickness = 2
    assert model.needs_update

    model.request_update(False)
    old = model.formulation
    model.formulation = PlaneStress(thickness=3)
    assert model.needs_update
    assert model.thickness == 3

    # the old formulation no longer notifies the model
    model.request_update(False)
    old.thickness = 7
    assert not model.needs_update


def test_heat_a_formulation_shared_with_a_solid_law_updates_both():
    shared = PlaneStress()
    heat, solid = Heat(1.0, formulation=shared), Isotropic(formulation=shared)
    heat.request_update(False)
    solid.request_update(False)

    shared.thickness = 3

    assert heat.needs_update and solid.needs_update

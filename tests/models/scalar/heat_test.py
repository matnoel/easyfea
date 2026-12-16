# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import numpy as np
import pytest

from easyfea.models.scalar import Heat


def test_heat_holds_k_c_and_dim():
    model = Heat(2.0, c=3.0)

    assert (model.k, model.c, model.dim) == (2.0, 3.0, 1)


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


def test_heat_takes_neither_formulation_nor_thickness():
    with pytest.raises(TypeError):
        Heat(1.0, formulation=None)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        Heat(1.0, thickness=2.0)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        Heat(1.0, 1.0, 2.0)  # type: ignore[misc]

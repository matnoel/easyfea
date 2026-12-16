# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.


import numpy as np
import pytest

from easyfea.models.scalar import Heat


def test_Heat(subtests):
    with subtests.test("holds k and c"):
        model = Heat(2.0, c=3.0)
        assert (model.k, model.c) == (2.0, 3.0)
    with subtests.test("c defaults to zero"):
        assert Heat(1.0).c == 0.0
    with subtests.test("rejects negative coefficients"):
        with pytest.raises(AssertionError):
            Heat(-1.0, 0.0)
        with pytest.raises(AssertionError):
            Heat(1.0, -1.0)
    with subtests.test("takes neither formulation nor thickness"):
        with pytest.raises(TypeError):
            Heat(1.0, formulation=None)  # type: ignore[call-arg]
        with pytest.raises(TypeError):
            Heat(1.0, thickness=2.0)  # type: ignore[call-arg]
        with pytest.raises(TypeError):
            Heat(1.0, 1.0, 2.0)  # type: ignore[misc]


def test_Heat_is_heterogeneous(subtests):
    with subtests.test("scalars"):
        assert Heat(1.0, 0.0).is_heterogeneous is False
    with subtests.test("a field k"):
        assert Heat(np.ones(3), 0.0).is_heterogeneous is True
    with subtests.test("a field c"):
        assert Heat(1.0, np.ones(3)).is_heterogeneous is True

# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Type aliases shared by the package."""

from typing import Any

import numpy as np
from numpy.typing import NDArray

from easyfea.utilities import _types


def test_types(subtests):
    with subtests.test("the array aliases are numpy array types"):
        assert _types.FloatArray == NDArray[np.floating]
        assert _types.IntArray == NDArray[np.int_]
        assert _types.BoolArray == NDArray[np.bool_]
        assert _types.AnyArray == NDArray[Any]

    with subtests.test("Number covers int and float"):
        assert set(_types.Number.__args__) == {int, float}

# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Tests of the helpers shared by the operator modules."""

import numpy as np

from easyfea.fem.operators._utils import (
    compute_einsum,
    repeat,
    restrict,
    scatter,
)


def test_compute_einsum(subtests):
    with subtests.test("contracts to a plain array"):
        a, b = np.arange(6.0).reshape(2, 3), np.arange(3.0)
        out = compute_einsum("ij,j->i", a, b)
        assert type(out) is np.ndarray and np.allclose(out, a @ b)


def test_restrict(subtests):
    with subtests.test("returns the arrays untouched without elements"):
        a, b = np.arange(4.0), np.arange(4.0) * 2
        assert restrict(None, a) is a
        first, second = restrict(None, a, b)
        assert first is a and second is b
    with subtests.test("selects the rows of each array"):
        a, b = np.arange(5.0), np.arange(10.0).reshape(5, 2)
        elements = np.array([1, 3])
        assert np.array_equal(restrict(elements, a), [1, 3])
        first, second = restrict(elements, a, b)
        assert np.array_equal(first, [1, 3]) and np.array_equal(second, b[[1, 3]])
    with subtests.test("leaves a scalar coefficient alone"):
        coef, restricted = restrict(np.array([0, 2]), 2.5, np.arange(5.0))
        assert coef == 2.5 and np.array_equal(restricted, [0, 2])


def test_scatter(subtests):
    with subtests.test("puts the rows back in a full group of zeros"):
        values = np.ones((2, 3))
        out = scatter(values, 5, np.array([1, 4]))
        assert out.shape == (5, 3)
        assert np.array_equal(out[[1, 4]], values) and not out[[0, 2, 3]].any()
        assert scatter(values, 2, None) is values


def test_repeat(subtests):
    with subtests.test("places the block on each uncoupled component"):
        block = np.arange(8.0).reshape(2, 2, 2)
        assert repeat(block, 1) is block
        out = repeat(block, 3)
        assert out.shape == (2, 6, 6)
        assert np.array_equal(out[:, 0::3, 0::3], block)
        assert np.array_equal(out[:, 1::3, 1::3], block)
        assert not out[:, 0::3, 1::3].any()

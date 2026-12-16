# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""cache_computed_values: keyed by call, read-only arrays, clearing."""

import copy

from easyfea.utilities._cache import (
    cached_computed_values,
    clear_cached_computed_values,
)


def test_cache_computed_values(counter, subtests):
    with subtests.test("computes once per arguments"):
        counter.twice(1)
        counter.twice(1)
        assert counter.calls == 1
        counter.twice(2)
        counter.twice(1, scale=3)
        assert counter.calls == 3

    with subtests.test("returns the same read-only array"):
        first = counter.twice(1)
        assert counter.twice(1) is first
        assert not first.flags.writeable


def test_cached_computed_values(counter, subtests):
    with subtests.test("is empty before any call"):
        assert cached_computed_values(counter) == {}

    with subtests.test("holds one entry per distinct call"):
        counter.twice(1)
        counter.twice(1)
        counter.twice(2)
        assert len(cached_computed_values(counter)) == 2


def test_clear_cached_computed_values(counter, subtests):
    with subtests.test("recomputes after a clear"):
        counter.twice(1)
        clear_cached_computed_values(counter)
        assert cached_computed_values(counter) == {}
        counter.twice(1)
        assert counter.calls == 2

    with subtests.test("leaves a shallow copy untouched"):
        other = copy.copy(counter)
        clear_cached_computed_values(other)
        assert len(cached_computed_values(counter)) == 1

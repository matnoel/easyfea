# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""create_requires_decorator: runs when the modules exist, raises ImportError otherwise."""

import pytest

from easyfea.utilities._requires import _is_available, create_requires_decorator


def test__is_available(subtests):
    with subtests.test("is true for an installed module"):
        assert _is_available("numpy")

    with subtests.test("is false for a missing module"):
        assert not _is_available("no_such_module_xyz")
        assert not _is_available("no_such_pkg_xyz.sub")


def test_create_requires_decorator(subtests):
    with subtests.test("runs the function when available"):

        @create_requires_decorator("numpy")
        def func(x):
            return x + 1

        assert func(1) == 2 and func.__name__ == "func"

    with subtests.test("names the missing module"):

        @create_requires_decorator("no_such_module_xyz", libraries=["pkg"])
        def missing(): ...

        with pytest.raises(
            ImportError,
            match="(?s)no_such_module_xyz is required for missing function.*pip install pkg",
        ):
            missing()

    with subtests.test("lists several modules"):

        @create_requires_decorator("no_a", "no_b", "no_c")
        def several(): ...

        with pytest.raises(ImportError, match="no_a, no_b and no_c are required"):
            several()

# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Tests of the package version."""

from importlib import metadata

from easyfea import __about__


def test___version__(subtests):
    with subtests.test("is a non-empty string"):
        assert isinstance(__about__.__version__, str) and __about__.__version__

    with subtests.test("is the installed distribution version"):
        assert __about__.__version__ == metadata.version("EasyFEA")

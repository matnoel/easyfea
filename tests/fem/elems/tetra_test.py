# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

from easyfea.fem import ElemType

from tests.fem.elems._checks import assert_spans, complete


def test_TETRA4(reference_element):
    assert_spans(reference_element(ElemType.TETRA4), complete(3, 1))


def test_TETRA10(reference_element):
    assert_spans(reference_element(ElemType.TETRA10), complete(3, 2))

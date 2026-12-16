# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

from easyfea.fem import ElemType

from tests._checks import assert_spans, complete


def test_tri3(reference_element):
    assert_spans(reference_element(ElemType.TRI3), complete(2, 1))


def test_tri6(reference_element):
    assert_spans(reference_element(ElemType.TRI6), complete(2, 2))


def test_tri10(reference_element):
    assert_spans(reference_element(ElemType.TRI10), complete(2, 3))


def test_tri15(reference_element):
    assert_spans(reference_element(ElemType.TRI15), complete(2, 4))

# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

from easyfea.fem import ElemType

from tests.fem.elems._checks import assert_spans, complete


def test_SEG2(reference_element):
    assert_spans(reference_element(ElemType.SEG2), complete(1, 1))


def test_SEG3(reference_element):
    assert_spans(reference_element(ElemType.SEG3), complete(1, 2))


def test_SEG4(reference_element):
    assert_spans(reference_element(ElemType.SEG4), complete(1, 3))


def test_SEG5(reference_element):
    assert_spans(reference_element(ElemType.SEG5), complete(1, 4))

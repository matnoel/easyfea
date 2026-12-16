# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

from easyfea.fem import ElemType

from tests.fem.elems._checks import assert_spans, complete, tensor


def test_QUAD4(reference_element):
    assert_spans(reference_element(ElemType.QUAD4), tensor(2, 1))


def test_QUAD8(reference_element):
    # quadratics plus ξ²η and ξη²
    space = complete(2, 2) + [(2, 1), (1, 2)]
    assert_spans(reference_element(ElemType.QUAD8), space)


def test_QUAD9(reference_element):
    assert_spans(reference_element(ElemType.QUAD9), tensor(2, 2))

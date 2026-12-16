# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

from easyfea.fem import ElemType

from tests.fem.elems._checks import assert_spans, complete

# triangle polynomials of total degree ≤ 1 or 2 in (ξ, η) times degree ≤ 1 or 2 in ζ
WEDGE_1 = [(a, b, c) for a, b in complete(2, 1) for c in range(2)]
WEDGE_2 = [(a, b, c) for a, b in complete(2, 2) for c in range(3)]


def test_PRISM6(reference_element):
    assert_spans(reference_element(ElemType.PRISM6), WEDGE_1)


def test_PRISM15(reference_element):
    # quadratics plus ξ²ζ, ξηζ, η²ζ, ξζ² and ηζ²
    extra = [(2, 0, 1), (1, 1, 1), (0, 2, 1), (1, 0, 2), (0, 1, 2)]
    assert_spans(reference_element(ElemType.PRISM15), complete(3, 2) + extra)


def test_PRISM18(reference_element):
    assert_spans(reference_element(ElemType.PRISM18), WEDGE_2)

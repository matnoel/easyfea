# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import pytest

from easyfea.fem import ElemType, MatrixType


def test_ElemType(subtests):
    with subtests.test("prints its name"):
        assert str(ElemType.HEXA27) == "HEXA27"
        assert ElemType("TRI3") is ElemType.TRI3


def test_ElemType_topology(subtests):
    for elem_type, topology in [
        (ElemType.POINT, "POINT"),
        (ElemType.SEG5, "SEG"),
        (ElemType.TRI15, "TRI"),
        (ElemType.QUAD9, "QUAD"),
        (ElemType.TETRA10, "TETRA"),
        (ElemType.HEXA27, "HEXA"),
        (ElemType.PRISM18, "PRISM"),
    ]:
        with subtests.test("drops the node count", elem_type=str(elem_type)):
            assert elem_type.topology == topology


def test_ElemType_get_list_elem_type(subtests):
    def topologies(dim: int) -> set[str]:
        return {e.topology for e in ElemType.get_list_elem_type(dim)}

    with subtests.test("1D lists the segments"):
        assert topologies(1) == {"SEG"}
    with subtests.test("2D lists the triangles and quadrangles"):
        assert topologies(2) == {"TRI", "QUAD"}
    with subtests.test("3D lists the volumes"):
        assert topologies(3) == {"TETRA", "HEXA", "PRISM"}
    with subtests.test("with the point, every type once"):
        listed = [ElemType.POINT] + [
            e for dim in (1, 2, 3) for e in ElemType.get_list_elem_type(dim)
        ]
        assert sorted(listed) == sorted(ElemType)


def test_MatrixType(subtests):
    with subtests.test("prints its name"):
        assert str(MatrixType.BEAM_SHEAR) == "BEAM_SHEAR"


def test_MatrixType_get_types(subtests):
    with subtests.test("lists every type"):
        assert MatrixType.get_types() == list(MatrixType)


def test_MatrixType_order(subtests):
    with subtests.test("is explicit whatever the element"):
        order = MatrixType.order(5)

        assert order._get_order(1, "TRI") == order._get_order(2, "HEXA") == 5


def test_MatrixType__get_order(subtests):
    for matrix_type, order, topology, expected in [
        (MatrixType.MASS, 2, "TRI", 4),
        (MatrixType.MASS, 1, "QUAD", 2),
        (MatrixType.RIGI, 2, "TRI", 2),
        (MatrixType.RIGI, 2, "TETRA", 2),
        (MatrixType.RIGI, 2, "SEG", 2),
        (MatrixType.RIGI, 2, "QUAD", 4),
        (MatrixType.RIGI, 1, "HEXA", 2),
        (MatrixType.RIGI, 1, "PRISM", 2),
        (MatrixType.BEAM, 2, "SEG", 6),
        (MatrixType.BEAM_SHEAR, 2, "SEG", 2),
    ]:
        with subtests.test(
            f"is the degree of the integrand: {matrix_type} P{order} on {topology}"
        ):
            assert matrix_type._get_order(order, topology) == expected
    for matrix_type in (MatrixType.BEAM, MatrixType.BEAM_SHEAR):
        with subtests.test(f"{matrix_type} needs a segment"):
            with pytest.raises(ValueError, match="segments"):
                matrix_type._get_order(1, "TRI")

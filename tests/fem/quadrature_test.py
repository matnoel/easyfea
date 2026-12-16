# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import numpy as np
import pytest

from easyfea.fem import ElemType, MatrixType, Quadrature

from tests.fem._checks import (
    REFERENCE_MEASURES,
    assert_rule_exact,
    segment_integral,
    simplex_integral,
)

NOT_POINT = [e for e in ElemType if e != ElemType.POINT]


def test_Quadrature(subtests):
    with subtests.test("rejects an unknown matrix type"):
        with pytest.raises(NotImplementedError):
            Quadrature(ElemType.TRI3, 1.5)  # type: ignore [arg-type]

    with subtests.test("order takes the smallest exact rule"):
        for elem_type, order, nq in [
            (ElemType.SEG3, 13, 7),
            (ElemType.TRI6, 6, 12),
            (ElemType.QUAD4, 5, 9),
            (ElemType.TETRA4, 5, 15),
            (ElemType.HEXA8, 5, 27),
            (ElemType.PRISM6, 5, 21),
        ]:
            with subtests.test(elem_type=str(elem_type)):
                quadrature = Quadrature(elem_type, MatrixType.order(order))  # type: ignore [arg-type]

                assert quadrature.num_quadrature_points == nq
                assert quadrature.coord.shape[0] == nq
                measure = REFERENCE_MEASURES[elem_type.topology]
                assert abs(quadrature.weights.sum() - measure) / measure < 1e-12


def test_Quadrature_coord(subtests):
    for elem_type in NOT_POINT:
        with subtests.test(elem_type=str(elem_type)):
            coord = Quadrature(elem_type, MatrixType.MASS).coord

            topology = elem_type.topology
            if topology in ["SEG", "QUAD", "HEXA"]:
                assert np.all(np.abs(coord) <= 1)
            elif topology in ["TRI", "TETRA"]:
                assert np.all(coord >= 0) and np.all(coord.sum(1) <= 1)
            else:
                assert np.all(coord[:, :2] >= 0) and np.all(coord[:, :2].sum(1) <= 1)
                assert np.all(np.abs(coord[:, 2]) <= 1)


def test_Quadrature_weights(subtests):
    for elem_type in NOT_POINT:
        for matrix_type in [MatrixType.RIGI, MatrixType.MASS]:
            with subtests.test(elem_type=str(elem_type), matrix_type=str(matrix_type)):
                quadrature = Quadrature(elem_type, matrix_type)

                measure = REFERENCE_MEASURES[elem_type.topology]

                assert abs(quadrature.weights.sum() - measure) / measure < 1e-14


def test_Quadrature_num_quadrature_points():
    quadrature = Quadrature(ElemType.HEXA27, MatrixType.RIGI)

    assert quadrature.num_quadrature_points == 27 == quadrature.coord.shape[0]


def test_Quadrature__get_triangle_quadrature(subtests):
    with subtests.test("integrates its order exactly"):
        for nq, order in [(1, 1), (3, 2), (6, 3), (7, 4), (12, 5)]:
            with subtests.test(Nq=nq):
                ksis, etas, weights = Quadrature._get_triangle_quadrature(nq)

                assert_rule_exact([ksis, etas], weights, simplex_integral, order)

    with subtests.test("rejects an unknown number of points"):
        with pytest.raises(NotImplementedError):
            Quadrature._get_triangle_quadrature(2)


def test_Quadrature__get_quadrangle_quadrature(subtests):
    with subtests.test("integrates its order exactly"):
        for nq, order in [(4, 3), (9, 5)]:
            with subtests.test(Nq=nq):
                ksis, etas, weights = Quadrature._get_quadrangle_quadrature(nq)

                assert_rule_exact(
                    [ksis, etas],
                    weights,
                    lambda a, b: segment_integral(a) * segment_integral(b),
                    order,
                )

    with subtests.test("rejects an unknown number of points"):
        with pytest.raises(NotImplementedError):
            Quadrature._get_quadrangle_quadrature(2)


def test_Quadrature__get_tetrahedron_quadrature(subtests):
    with subtests.test("integrates its order exactly"):
        for nq, order in [(1, 1), (4, 2), (5, 3), (15, 5)]:
            with subtests.test(Nq=nq):
                x, y, z, weights = Quadrature._get_tetrahedron_quadrature(nq)

                assert_rule_exact([x, y, z], weights, simplex_integral, order)

    with subtests.test("rejects an unknown number of points"):
        with pytest.raises(NotImplementedError):
            Quadrature._get_tetrahedron_quadrature(2)


def test_Quadrature__get_hexahedron_quadrature(subtests):
    with subtests.test("integrates its order exactly"):
        for nq, order in [(8, 3), (27, 5)]:
            with subtests.test(Nq=nq):
                x, y, z, weights = Quadrature._get_hexahedron_quadrature(nq)

                assert_rule_exact(
                    [x, y, z],
                    weights,
                    lambda a, b, c: (
                        segment_integral(a) * segment_integral(b) * segment_integral(c)
                    ),
                    order,
                )

    with subtests.test("rejects an unknown number of points"):
        with pytest.raises(NotImplementedError):
            Quadrature._get_hexahedron_quadrature(2)


def test_Quadrature__get_prism_quadrature(subtests):
    with subtests.test("integrates its order exactly"):
        # a triangle in (x, y) times a segment in z
        for nq, order in [(6, 2), (8, 3), (21, 5)]:
            with subtests.test(Nq=nq):
                x, y, z, weights = Quadrature._get_prism_quadrature(nq)

                assert_rule_exact(
                    [x, y, z],
                    weights,
                    lambda a, b, c: simplex_integral(a, b) * segment_integral(c),
                    order,
                )

    with subtests.test("rejects an unknown number of points"):
        with pytest.raises(NotImplementedError):
            Quadrature._get_prism_quadrature(2)


def test_Quadrature_create(subtests):
    with subtests.test("reduces beam shear to one point less"):
        # SEGn: n - 1 points for the Timoshenko shear term
        for elem_type in ElemType.get_list_elem_type(1):
            with subtests.test(elem_type=str(elem_type)):
                coord, weights = Quadrature.create(elem_type, MatrixType.BEAM_SHEAR)

                nn = int(elem_type.name.removeprefix("SEG"))
                assert weights.size == coord.shape[0] == nn - 1

    with subtests.test("segments are Gauss-Legendre"):
        for elem_type in ElemType.get_list_elem_type(1):
            for matrix_type in MatrixType.get_types():
                with subtests.test(
                    elem_type=str(elem_type), matrix_type=str(matrix_type)
                ):
                    coord, weights = Quadrature.create(elem_type, matrix_type)

                    expected = np.polynomial.legendre.leggauss(weights.size)
                    assert np.array_equal(coord.ravel(), expected[0])
                    assert np.array_equal(weights, expected[1])

    with subtests.test("rejects a beam matrix on a non-beam element"):
        for elem_type in [
            ElemType.TRI3,
            ElemType.TRI6,
            ElemType.QUAD8,
            ElemType.TETRA4,
        ]:
            with subtests.test(elem_type=str(elem_type)):
                with pytest.raises(ValueError):
                    Quadrature.create(elem_type, MatrixType.BEAM)

    with subtests.test("rejects a point"):
        with pytest.raises(NotImplementedError):
            Quadrature.create(ElemType.POINT, MatrixType.RIGI)


def test_Quadrature__create_num_quadrature_points():
    with pytest.raises(NotImplementedError):
        Quadrature._create_num_quadrature_points(ElemType.POINT, 1)


def test_Quadrature__get_num_quadrature_points(subtests):
    with subtests.test("is the smallest rule exact at the order"):
        for topology, order, nq in [
            ("SEG", 5, 3),
            ("SEG", 6, 4),
            ("TRI", 3, 6),
            ("QUAD", 3, 4),
            ("TETRA", 4, 15),
            ("HEXA", 4, 27),
            ("PRISM", 1, 6),
        ]:
            with subtests.test(topology=topology, order=order):
                assert Quadrature._get_num_quadrature_points(topology, order) == nq

    with subtests.test("raises without a rule"):
        for topology, order in [("TRI", 7), ("POINT", 1)]:
            with subtests.test(topology=topology):
                with pytest.raises(NotImplementedError, match=topology):
                    Quadrature._get_num_quadrature_points(topology, order)

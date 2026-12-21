# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import numpy as np
import pytest

from easyfea.fem import ElemType, MatrixType, operators

from tests._checks import affine, mandel, rel_error
from tests.fem._checks import H3
from tests.fem.operators._checks import assert_restricts, element_dot

TYPES = [ElemType.TRI3, ElemType.TETRA4]


def test_form(subtests):
    linear = operators.linear

    with subtests.test("works as a plain call"):
        assert linear.form(lambda v: 2 * v)(3) == 6
    with subtests.test("matrix type is mass by default and settable"):
        assert linear.form(lambda v: v).matrix_type is MatrixType.MASS
        form = linear.form(lambda v: v, matrix_type=MatrixType.RIGI)
        assert form.matrix_type is MatrixType.RIGI
    for fn in [lambda v, k: v, lambda *args: 0, lambda v, **kwargs: v]:
        with subtests.test("rejects a wrong arity"):
            with pytest.raises(TypeError, match="form"):
                linear.form(fn)


def test_v(construct_mesh, subtests):
    for elem_type in TYPES:
        group_elem = construct_mesh(elem_type, num_cells=2).group_elem
        measure = 2.0**group_elem.dim
        for dpn in [1, 2]:
            with subtests.test(
                "of a constant sums to its integral",
                elem_type=str(elem_type),
                num_dofs_per_node=dpn,
            ):
                values_e = operators.linear.v(group_elem, 3.0, dpn)

                assert values_e.shape == (
                    group_elem.num_elements,
                    group_elem.num_nodes_per_element * dpn,
                )
                assert rel_error(values_e.sum(), 3.0 * measure * dpn) < 1e-12
        with subtests.test("per element and restricted", elem_type=str(elem_type)):
            f_e = np.arange(group_elem.num_elements, dtype=float)
            elements = np.arange(0, group_elem.num_elements, 2)

            values_e = operators.linear.v(group_elem, f_e, elements=elements)

            element_volumes = group_elem.integrate_over_elements()
            expected = f_e[elements] * element_volumes[elements]
            assert rel_error(values_e.sum(1)[elements], expected) < 1e-12
            assert not np.any(np.delete(values_e, elements, axis=0))


def test_linearized_elasticity(construct_mesh, subtests):
    for elem_type in TYPES:
        mesh = construct_mesh(elem_type, num_cells=2)
        group_elem = mesh.group_elem
        dim = group_elem.dim
        H = H3[:dim, :dim]
        sigma = np.array([1.0, -2.0, 0.5, 0.3, -0.7, 1.1])[: 3 if dim == 2 else 6]
        with subtests.test(
            "of a constant stress does its virtual work: F · δu = volume σ : sym(H)",
            elem_type=str(elem_type),
        ):
            du = affine(mesh.coord, H)  # δu = H x

            F_e = operators.linear.linearized_elasticity(group_elem, sigma)

            work = element_dot(group_elem, F_e, du)
            expected = 2.0**dim * sigma @ mandel(H)
            assert rel_error(work, expected) < 1e-10
        with subtests.test("restricted to elements", elem_type=str(elem_type)):
            assert_restricts(
                lambda e: operators.linear.linearized_elasticity(group_elem, sigma, e),
                np.array([0]),
            )

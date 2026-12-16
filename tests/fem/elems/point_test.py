# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

from easyfea.fem import MatrixType


def test_point(point_group, subtests):
    with subtests.test("is a point"):
        assert point_group.dim == 0
    with subtests.test("has no shape functions"):
        assert point_group._get_shape_functions() is None
        assert point_group.get_shape_functions(MatrixType.RIGI) is None
        assert point_group.get_reference_shape_derivatives(MatrixType.RIGI, 1) is None

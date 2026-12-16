# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Moved to `tests/_checks.py`; removed with its last user."""

from tests._checks import (  # noqa: F401
    FD_TOL,
    G3,
    H3,
    R2,
    affine,
    assert_operator_tangent_matches_fd,
    assert_tangent_matches_fd,
    element_dot,
    isotropic_stiffness,
    mandel,
    nearest_rows,
    node_dofs,
    quadratic_form,
    rel_error,
    scatter,
    unmandel,
)

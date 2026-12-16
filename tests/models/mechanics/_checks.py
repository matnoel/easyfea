# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Checks the mechanics model tests share: material frames and values at every quadrature point. Builds no mesh and no simulation."""

import numpy as np

from tests._checks import rel_error


def random_frame(dim: int, lead: tuple) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Random rotations R (…lead, dim, dim) whose columns are the material axes, with the first two axes."""
    rng = np.random.default_rng(dim + len(lead))
    Q, _ = np.linalg.qr(rng.standard_normal((*lead, dim, dim)))
    return Q, Q[..., :, 0], Q[..., :, 1]


def random_symmetric(dim: int, lead: tuple) -> np.ndarray:
    """A random symmetric (…lead, dim, dim) matrix."""
    S = np.random.default_rng(1).standard_normal((*lead, dim, dim))
    return S + np.swapaxes(S, -1, -2)


def at_every_point(actual, expected: np.ndarray) -> float:
    """`rel_error` of a (ne, nq, ...) field against one point value; absolute where `expected` vanishes."""
    actual = np.asarray(actual)
    scale = None if np.any(expected) else 1.0
    return rel_error(actual, np.broadcast_to(expected, actual.shape), scale)

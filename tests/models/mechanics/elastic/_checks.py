# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Checks of the elastic law tests: Voigt and Kelvin matrices and rotations. Builds no mesh and no simulation."""

import numpy as np


def voigt_scale(dim: int) -> np.ndarray:
    """Kelvin = Voigt · outer(w, w): √2 on the shear rows."""
    n = 3 if dim == 2 else 6
    return np.array([1.0] * dim + [np.sqrt(2)] * (n - dim))


def kelvin_of(c_voigt: np.ndarray) -> np.ndarray:
    """The Kelvin–Mandel matrix of a (3, 3) or (6, 6) Voigt one."""
    w = voigt_scale(2 if c_voigt.shape[-1] == 3 else 3)
    return c_voigt * np.outer(w, w)


def rotation(theta, phi) -> np.ndarray:
    """Rz(theta) @ Rx(phi), with leading axes of theta."""
    theta, phi = np.broadcast_arrays(theta, phi)
    c, s = np.cos(theta), np.sin(theta)
    cp, sp = np.cos(phi), np.sin(phi)
    zero, one = np.zeros_like(theta), np.ones_like(theta)
    Rz = np.stack([c, -s, zero, s, c, zero, zero, zero, one], -1)
    Rx = np.stack([one, zero, zero, zero, cp, -sp, zero, sp, cp], -1)
    shape = theta.shape + (3, 3)
    return Rz.reshape(shape) @ Rx.reshape(shape)

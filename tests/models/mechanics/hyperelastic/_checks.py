# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Checks of the hyperelastic law tests: a deformation gradient and the von Mises stress. Builds no mesh and no simulation."""

import numpy as np

from tests.models._checks import GRAD_U


F_3D = np.eye(3) + GRAD_U
"""F of the 3D affine kinematics."""


def von_mises(sigma) -> np.ndarray:
    """√(3/2 s:s) of a (…, 6) Kelvin-Mandel `sigma`, s its deviator."""
    sigma = np.asarray(sigma)
    trace = sigma[..., :3].sum(-1, keepdims=True)
    deviator = sigma - trace / 3 * np.array([1, 1, 1, 0, 0, 0])
    return np.sqrt(1.5) * np.linalg.norm(deviator, axis=-1)

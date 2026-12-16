# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Checks of the inelastic behavior tests: the material-point tangent against finite differences. Builds no mesh and no simulation."""

import numpy as np

from easyfea.models.mechanics.inelastic import MaterialPoint, PointUpdate

from tests._checks import assert_tangent_matches_fd


def assert_point_tangent_matches_fd(
    point: MaterialPoint,
    strain: np.ndarray,
    internals: dict[str, np.ndarray] | None = None,
    dt: float = 0.0,
) -> PointUpdate:
    """Asserts the tangent of `point.update` at `strain` is its stress derivative by `assert_tangent_matches_fd`; returns that update."""
    update = point.update(strain, internals, dt)
    assert_tangent_matches_fd(
        lambda e: point.update(e, internals, dt).stress[None],
        strain,
        update.tangent[None],
        np.arange(strain.size)[None],
    )
    return update

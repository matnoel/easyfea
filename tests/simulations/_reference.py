# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Supports for the affine bar solutions; the closed forms moved to `tests/_checks.py`, which the first import re-exports until its last user is gone."""

from tests._checks import (  # noqa: F401
    AxialFields,
    BeamFields,
    Field,
    axial_bar,
    bar_displacement,
    bar_stress,
    cantilever_distributed,
    cantilever_tip,
    fixed_fixed,
    homogeneous_damage,
    rect_iz,
    simply_supported,
    simply_supported_distributed,
    slab_temperature,
    timoshenko,
)

SYMMETRY_PLANES = {
    "x": lambda x, y, z: x == 0,
    "y": lambda x, y, z: y == 0,
    "z": lambda x, y, z: z == 0,
}


def add_bar_supports(simu) -> None:
    """Rollers on the x=0, y=0 (and z=0) planes: the bar expands freely, so any homogeneous state is exact."""
    mesh = simu.mesh
    for unknown in ("x", "y", "z")[: mesh.dim]:
        nodes_symmetry = mesh.get_nodes_where(SYMMETRY_PLANES[unknown])
        simu.add_dirichlet(nodes_symmetry, [0], [unknown])


def pull_bar(simu, ud: float) -> None:
    """Supports of `add_bar_supports`, and ux = `ud` on the far end x=L."""
    mesh = simu.mesh
    L = mesh.coord[:, 0].max()
    add_bar_supports(simu)
    nodes_pulled = mesh.get_nodes_where(lambda x, y, z: x == L)
    simu.add_dirichlet(nodes_pulled, [ud], ["x"])

# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Checks of the split tests: the laws a split accepts and a finite-difference derivative. Builds no mesh and no simulation."""

import numpy as np

from easyfea.fem import FeArray
from easyfea.models.mechanics.elastic import Isotropic, TransverselyIsotropic
from easyfea.models.mechanics.fracture import phasefield

ISOTROPIC_ONLY = [
    phasefield.split.Amor(),
    phasefield.split.Miehe(),
    phasefield.split.MieheStress(),
]
"""The splits that accept only an isotropic law."""


def _law(dim: int, plane_stress: bool = False):
    if dim == 3:
        return Isotropic(210e9, 0.3)
    return Isotropic(210e9, 0.3, is_plane_strain=not plane_stress)


def _laws_of(split, is_plane_strain: bool | None) -> dict[str, object]:
    """The laws the split accepts: isotropic, heterogeneous (one E per element of a random strain) and transversely isotropic."""
    plane = {} if is_plane_strain is None else {"is_plane_strain": is_plane_strain}
    laws = {
        "isotropic": Isotropic(210e9, 0.3, **plane),
        "heterogeneous": Isotropic(E=np.array([1.0, 2.0, 3.0]) * 210e9, v=0.3, **plane),
        "transversely isotropic": TransverselyIsotropic(
            El=11580, Et=500, Gl=450, vl=0.02, vt=0.44, **plane
        ),
    }
    if any(split == other for other in ISOTROPIC_ONLY):
        del laws["transversely isotropic"]
    return laws


def _finite_difference(function, x: FeArray, component: int) -> np.ndarray:
    h = 1e-6 * max(1.0, float(np.abs(np.asarray(x)).max()))
    xp, xm = x.copy(), x.copy()
    xp[..., component] += h
    xm[..., component] -= h
    return (np.asarray(function(xp)) - np.asarray(function(xm))) / (2 * h)

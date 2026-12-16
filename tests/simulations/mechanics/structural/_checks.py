# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Checks of the beam simulation tests: the closed-form beam deflections and an axial bar. Builds no mesh and no simulation."""

from typing import Callable, NamedTuple

import numpy as np


Field = Callable[[np.ndarray], np.ndarray]


def rect_iz(b: float, h: float) -> float:
    """Second moment of a b×h rectangle about its z axis."""
    return b * h**3 / 12


class BeamFields(NamedTuple):
    """Deflection, rotation, bending moment and shear force along x; F, q < 0 point down, Mz > 0 sags."""

    uy: Field
    rz: Field
    Mz: Field
    Ty: Field


def _macaulay(x: np.ndarray, a: float, n: int) -> np.ndarray:
    return np.where(x > a, (x - a) ** n, 0.0)


def cantilever_tip(L: float, F: float, EI: float) -> BeamFields:
    """Clamped at x=0, point force F at the free tip x=L."""
    return BeamFields(
        uy=lambda x: F * (L * x**2 / 2 - x**3 / 6) / EI,
        rz=lambda x: F * (L * x - x**2 / 2) / EI,
        Mz=lambda x: F * (L - x),
        Ty=lambda x: np.full_like(x, F, dtype=float),
    )


def cantilever_distributed(L: float, q: float, EI: float) -> BeamFields:
    """Clamped at x=0, free at x=L, uniform load q."""
    return BeamFields(
        uy=lambda x: q * x**2 * (6 * L**2 - 4 * L * x + x**2) / (24 * EI),
        rz=lambda x: q * (x**3 / 6 - L * x**2 / 2 + L**2 * x / 2) / EI,
        Mz=lambda x: q * (x - L) ** 2 / 2,
        Ty=lambda x: q * (L - x),
    )


def simply_supported(L: float, a: float, F: float, EI: float) -> BeamFields:
    """Pinned at x=0, roller at x=L, point force F at x=a."""
    Ra = -F * (L - a) / L
    Rb = -F * a / L
    C1 = -(Ra * L**2 / 6 + F * (L - a) ** 3 / (6 * L))
    return BeamFields(
        uy=lambda x: (Ra * x**3 / 6 + F * _macaulay(x, a, 3) / 6 + C1 * x) / EI,
        rz=lambda x: (Ra * x**2 / 2 + F * _macaulay(x, a, 2) / 2 + C1) / EI,
        Mz=lambda x: Ra * x + F * _macaulay(x, a, 1),
        Ty=lambda x: np.where(x < a, -Ra, Rb),
    )


def simply_supported_distributed(L: float, q: float, EI: float) -> BeamFields:
    """Pinned at x=0, roller at x=L, uniform load q."""
    return BeamFields(
        uy=lambda x: q * x * (L**3 - 2 * L * x**2 + x**3) / (24 * EI),
        rz=lambda x: q * (L**3 - 6 * L * x**2 + 4 * x**3) / (24 * EI),
        Mz=lambda x: q * x * (x - L) / 2,
        Ty=lambda x: q * (L / 2 - x),
    )


def fixed_fixed(L: float, a: float, F: float, EI: float) -> BeamFields:
    """Clamped at both ends, point force F at x=a."""
    b = L - a
    Ra = -F * b**2 * (3 * a + b) / L**3
    Rb = -F * a**2 * (a + 3 * b) / L**3
    Ma = F * a * b**2 / L**2
    return BeamFields(
        uy=lambda x: (Ma * x**2 / 2 + Ra * x**3 / 6 + F * _macaulay(x, a, 3) / 6) / EI,
        rz=lambda x: (Ma * x + Ra * x**2 / 2 + F * _macaulay(x, a, 2) / 2) / EI,
        Mz=lambda x: Ma + Ra * x + F * _macaulay(x, a, 1),
        Ty=lambda x: np.where(x < a, -Ra, Rb),
    )


def timoshenko(fields: BeamFields, kGA: float) -> BeamFields:
    """Adds the shear deflection ∫Ty/kGA to a statically determinate Euler-Bernoulli beam clamped or pinned at x=0; rz is the section rotation, unchanged."""
    return BeamFields(
        uy=lambda x: fields.uy(x) + (fields.Mz(0.0) - fields.Mz(x)) / kGA,
        rz=fields.rz,
        Mz=fields.Mz,
        Ty=fields.Ty,
    )


class AxialFields(NamedTuple):
    """Axial displacement and normal force along x."""

    ux: Field
    N: Field


def axial_bar(L: float, P: float, q: float, EA: float) -> AxialFields:
    """Clamped at x=0, axial force P at x=L, uniform axial load q."""
    return AxialFields(
        ux=lambda x: (P * x + q * x * (2 * L - x) / 2) / EA,
        N=lambda x: P + q * (L - x),
    )


def x_nodes_and_centers(mesh) -> tuple[np.ndarray, np.ndarray]:
    """x of the nodes and of the element centers."""
    x_n = mesh.coord[:, 0]
    return x_n, x_n[mesh.connect].mean(1)

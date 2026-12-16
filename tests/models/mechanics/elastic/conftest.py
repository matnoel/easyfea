# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

from typing import Callable

import numpy as np
import pytest

from easyfea.models.mechanics.elastic import (
    Anisotropic,
    Isotropic,
    Orthotropic,
    TransverselyIsotropic,
    _Elastic,
)

from tests.models.mechanics.elastic._checks import rotation

NE = 4
"""Elements of a heterogeneous modulus or of per-element axes."""

TI = dict(El=11580, Et=500, Gl=450, vl=0.02, vt=0.44)
"""A unidirectional composite."""

AXES = ("none", "in-plane", "out-of-plane", "(Ne,3)")


@pytest.fixture
def axes_of() -> Callable[[str], tuple[np.ndarray, np.ndarray]]:
    """`axes_of(name)`: the two first material axes, 'none' (x, y), 'in-plane', 'out-of-plane' or '(Ne,3)' (one frame per element)."""

    def construct(name: str) -> tuple[np.ndarray, np.ndarray]:
        if name == "none":
            R = np.eye(3)
        elif name == "in-plane":
            R = rotation(0.4, 0.0)
        elif name == "out-of-plane":
            R = rotation(0.4, 0.7)
        elif name == "(Ne,3)":
            R = rotation(np.linspace(0, np.pi, NE), np.linspace(0, 1, NE))
        else:
            raise ValueError(name)
        return R[..., 0], R[..., 1]

    return construct


@pytest.fixture
def elastic_law(axes_of) -> Callable[..., _Elastic]:
    """`elastic_law(law, axes='none', plane_stress=False, E=1.0)`: `law` on the named axes, its Young modulus scaled by `E`, in plane stress or plane strain."""

    def construct(
        law: type,
        axes: str = "none",
        plane_stress: bool = False,
        E: float | np.ndarray = 1.0,
    ) -> _Elastic:
        if law is Isotropic:
            return Isotropic(E=210e3 * E, v=0.3, is_plane_strain=not plane_stress)
        axis1, axis2 = axes_of(axes)
        if law is TransverselyIsotropic:
            return TransverselyIsotropic(
                **TI | {"El": TI["El"] * E},
                axis_l=axis1,
                axis_t=axis2,
                is_plane_strain=not plane_stress,
            )
        if law is Anisotropic:
            C3 = construct(Orthotropic, "out-of-plane", E=E).get_stiffness(3)
            return Anisotropic(C3, False, is_plane_strain=not plane_stress)
        return Orthotropic(
            11580 * E,
            800,
            500,
            200,
            450,
            400,
            0.3,
            0.02,
            0.03,
            axis_1=axis1,
            axis_2=axis2,
            is_plane_strain=not plane_stress,
        )

    return construct


@pytest.fixture
def elastic_cases() -> Callable[..., list[tuple]]:
    """`elastic_cases(dims=(2, 3), anisotropic=False)`: (id, law, dim, plane_stress, axes) over every law, hypothesis and axes."""

    def construct(dims=(2, 3), anisotropic: bool = False) -> list[tuple]:
        laws = [Isotropic, TransverselyIsotropic, Orthotropic]
        if anisotropic:
            laws.append(Anisotropic)
        cases = []
        for law in laws:
            for dim in dims:
                for plane_stress in (False, True) if dim == 2 else (False,):
                    axes_list = ("none",)
                    if law in (TransverselyIsotropic, Orthotropic):
                        axes_list = AXES
                    for axes in axes_list:
                        hypothesis = "stress" if plane_stress else "strain"
                        name = f"{law.__name__}-{dim}D-{hypothesis}-{axes}"
                        cases.append((name, law, dim, plane_stress, axes))
        return cases

    return construct


@pytest.fixture
def every_law() -> dict[str, Callable[..., _Elastic]]:
    """Every law, as `law(**keywords)`."""
    return {
        "Isotropic": lambda **kw: Isotropic(**kw),
        "TransverselyIsotropic": lambda **kw: TransverselyIsotropic(**TI, **kw),
        "Orthotropic": lambda **kw: Orthotropic(
            11580, 800, 500, 200, 450, 400, 0.3, 0.02, 0.03, **kw
        ),
        "Anisotropic": lambda **kw: Anisotropic(
            Isotropic().get_stiffness(3), False, **kw
        ),
    }

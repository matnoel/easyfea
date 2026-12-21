# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import os

from ..utilities import paths, _types
from ..fem._fearray import FeArray
from ..fem import _kelvin_mandel

import numpy as np
import pickle

# ----------------------------------------------
# Save obj in pickle file
# ----------------------------------------------


def save_pickle(obj, folder: str, filename: str) -> None:
    """Saves the object in folder/filename.pickle."""

    file = paths.join(folder, f"{filename}.pickle")

    os.makedirs(folder, exist_ok=True)

    with open(file, "wb") as f:
        pickle.dump(obj, f)


def load_pickle(folder: str, filename: str):
    """Returns folder/filename.pickle object."""

    file = paths.join(folder, f"{filename}.pickle")

    short_name = file.replace(paths.EASYFEA_DIR, "")
    error = f"{short_name} does not exist"
    assert paths.exists(file), error

    with open(file, "rb") as f:
        obj = pickle.load(f)

    return obj


# ----------------------------------------------
# Strain and stress results
# ----------------------------------------------


def _concatenate(per_group: dict) -> _types.FloatArray:
    """The per-element values of ``{group_elem: (ne, ...)}``, groups in order."""
    return np.concatenate([np.asarray(values) for values in per_group.values()])


ROWS = tuple(i + j for i in "xyz" for j in "xyz")
"""Component names of a (…, 9) non-symmetric tensor, row by row."""


def __get_result_at_quadrature_points(
    field_e_q: FeArray.FeArrayALike, component: str | None
) -> _types.FloatArray:
    """(ne, nq, …) ``component`` of a strain or stress field, or the whole field when ``None``: a (ne, nq, 6) Kelvin–Mandel field gives ``xx``… or ``vm`` and its 6 plain components (√2 removed), a (ne, nq, 9) one its ``ROWS`` components."""
    assert (
        isinstance(field_e_q, FeArray)
        and field_e_q._ndim == 1
        and field_e_q.shape[-1] in (6, 9)
    ), "must be a (ne, nq, 6) or (ne, nq, 9) FeArray"
    if field_e_q.shape[-1] == 9:
        if component is None:
            return np.asarray(field_e_q)
        return np.asarray(field_e_q)[..., ROWS.index(component)]
    values = _kelvin_mandel.get_components(np.asarray(field_e_q))
    if component is None:
        return np.stack(list(values.values()), -1)
    if component == "vm":
        xx, yy, zz, yz, xz, xy = (values[name] for name in _kelvin_mandel.ORDER)
        return np.sqrt(
            0.5
            * (
                (xx - yy) ** 2
                + (yy - zz) ** 2
                + (zz - xx) ** 2
                + 6 * (xy**2 + yz**2 + xz**2)
            )
        )
    return values[component]


def get_tensor_results(
    name: str,
    dim: int,
    prefix: str | None = None,
    symmetric: bool = True,
    has_zz: bool = True,
    vm: bool = False,
) -> list[str]:
    """Results of the 3D tensor ``name`` in ``dim``: its components ``<prefix>xx``… (``prefix`` defaults to ``name``), ``<prefix>vm`` with ``vm``, then ``name`` itself. Symmetric in Kelvin–Mandel order, otherwise row by row (``xy`` the force along x on a face of normal y). On a strain, ``vm`` is the von Mises formula on ε, √(3/2 e:e), not the equivalent strain √(2/3 e:e). In 2D the in-plane components and ``zz``; without ``has_zz``, only the in-plane components."""
    prefix = name if prefix is None else prefix
    if symmetric:
        components = [_kelvin_mandel.ORDER[i] for i in _kelvin_mandel.IDX[dim]]
    else:
        components = [c for c in ROWS if dim == 3 or "z" not in c]
    if dim == 2:
        if not has_zz:
            return [prefix + c for c in components]
        components.insert(2 if symmetric else 4, "zz")
    return [*(prefix + c for c in components), *([f"{prefix}vm"] if vm else []), name]


def get_result_field(field: dict, result: str) -> _types.FloatArray:
    """Per-element ``result`` of a strain/stress ``{group_elem: FeArray}`` field, groups concatenated in order, quadrature points averaged; ``result`` a name of `get_tensor_results`."""
    # "Sxx" → "xx", "Svm" → "vm", "pk1yx" → "yx"; a name without a component ("stress", "pk2"…) is the whole tensor
    suffix = result[-2:]
    component = suffix if suffix in (*ROWS, "vm") and len(result) > 2 else None
    return np.concatenate(
        [
            __get_result_at_quadrature_points(field_e_q, component).mean(1)
            for field_e_q in field.values()
        ]
    )

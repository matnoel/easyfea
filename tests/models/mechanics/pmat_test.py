# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.


import numpy as np
import pytest

from easyfea.models.mechanics import apply_pmat, get_pmat

from tests._checks import isotropic_stiffness, mandel, rel_error
from tests.models.mechanics._checks import random_frame, random_symmetric

LEADS = [(), (4,), (4, 3)]


def test_get_pmat(subtests):
    for dim in (2, 3):
        for lead in LEADS:
            R, axis_1, axis_2 = random_frame(dim, lead)
            if dim == 3:
                # the third axis is axis_1 × axis_2
                R[..., :, 2] = np.cross(axis_1, axis_2)
            S = random_symmetric(dim, lead)
            Pm = get_pmat(axis_1, axis_2)
            with subtests.test(
                "rotates a Mandel vector like its tensor", dim=dim, lead=lead
            ):
                expected = mandel(R @ S @ np.swapaxes(R, -1, -2))
                assert (
                    rel_error(np.einsum("...ij,...j->...i", Pm, mandel(S)), expected)
                    < 1e-12
                )

        _, axis_1, axis_2 = random_frame(dim, (5,))
        Pm = get_pmat(axis_1, axis_2)
        with subtests.test("Mandel is orthogonal", dim=dim):
            identity = np.broadcast_to(np.eye(Pm.shape[-1]), Pm.shape)
            assert rel_error(Pm @ np.swapaxes(Pm, -1, -2), identity) < 1e-12

        _, axis_1, axis_2 = random_frame(dim, ())
        Ps, Pe = get_pmat(axis_1, axis_2, use_mandel=False)
        with subtests.test("Voigt: the inverse of Ps is Pe transposed", dim=dim):
            assert rel_error(Ps @ Pe.T, np.eye(Ps.shape[-1])) < 1e-12

    with subtests.test("the global frame is the identity"):
        assert np.array_equal(get_pmat([2, 0, 0], [0, 3, 0]), np.eye(6))

    for name, axis_1, axis_2 in [
        ("axes not perpendicular", [1, 0, 0], [1, 1, 0]),
        ("axes of different shapes", [1, 0], [0, 1, 0]),
        ("4d axes", [1, 0, 0, 0], [0, 1, 0, 0]),
    ]:
        with subtests.test(f"rejects {name}"):
            with pytest.raises(ValueError):
                get_pmat(axis_1, axis_2)


def test_apply_pmat(subtests):
    _, axis_1, axis_2 = random_frame(3, (4,))
    P = get_pmat(axis_1, axis_2)
    C = isotropic_stiffness()
    with subtests.test("an isotropic stiffness is unchanged"):
        C_global = apply_pmat(P, C)
        assert C_global.shape == (4, 6, 6)
        assert rel_error(C_global, np.broadcast_to(C, (4, 6, 6))) < 1e-12

    for lead in LEADS:
        _, axis_1, axis_2 = random_frame(3, lead)
        P = get_pmat(axis_1, axis_2)
        M = np.random.default_rng(2).standard_normal((*lead, 6, 6))
        M_global = apply_pmat(P, M)
        with subtests.test("back to the material frame undoes it", lead=lead):
            assert rel_error(apply_pmat(P, M_global, to_global=False), M) < 1e-12
            assert rel_error(M_global, P @ M @ np.swapaxes(P, -1, -2)) < 1e-12

    with subtests.test("a per-point matrix with a constant rotation"):
        _, axis_1, axis_2 = random_frame(3, ())
        P = get_pmat(axis_1, axis_2)
        M = np.random.default_rng(3).standard_normal((4, 3, 6, 6))
        assert rel_error(apply_pmat(P, M), P @ M @ P.T) < 1e-12

    with subtests.test("rejects a higher-rank matrix"):
        P = get_pmat([1, 0, 0], [0, 1, 0])
        with pytest.raises(Exception):
            apply_pmat(P, np.ones((2, 2, 2, 6, 6)))

# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Tests of the element frame and rotation shared by the structural formulations."""

import numpy as np
import pytest

from easyfea.fem._structural import get_frame, get_rotation


def test_get_frame(polyline, subtests):
    frame = get_frame(polyline, (0, 0, 1))
    with subtests.test("is orthonormal with i along the element"):
        assert frame.shape == (2, 3, 3)
        for frame_e in frame:
            assert np.allclose(frame_e.T @ frame_e, np.eye(3))
            assert np.isclose(np.linalg.det(frame_e), 1.0)
        assert np.allclose(frame[:, :, 0], [[0, 1, 0], [1, 0, 0]])
    with subtests.test("j is the y axis made orthogonal to i"):
        frame_j = get_frame(polyline, (1, 1, 0))
        assert np.allclose(frame_j[0, :, 1], [1, 0, 0])
        assert np.allclose(frame_j[1, :, 1], [0, 1, 0])
    with subtests.test("restricts to the given elements"):
        restricted = get_frame(polyline, (0, 0, 1), np.array([1]))
        assert np.allclose(restricted, frame[[1]])
    with subtests.test("known bug: NaN for an element parallel to the y axis"):
        # Pins today's behaviour: cross(i, y) = 0 is normalised by 0, so j and k are
        # NaN (with a warning) while i stays valid.
        with pytest.warns(RuntimeWarning):
            nan_frame = get_frame(polyline, (0, 1, 0))
        assert np.allclose(nan_frame[0, :, 0], [0, 1, 0])  # element 0 runs along y
        assert np.isnan(nan_frame[0, :, 1:]).all()
        assert np.isfinite(nan_frame[1]).all()  # element 1 runs along x, unaffected


def test_get_rotation(polyline, subtests):
    with subtests.test("repeats the transposed frame on the diagonal"):
        frame = get_frame(polyline, (0, 0, 1))
        rotation = get_rotation(frame, 2)
        assert rotation.shape == (2, 6, 6)
        for e in range(2):
            for b in range(2):
                block = rotation[e, 3 * b : 3 * b + 3, 3 * b : 3 * b + 3]
                assert np.array_equal(block, frame[e].T)
            assert np.count_nonzero(rotation[e, :3, 3:]) == 0
            assert np.allclose(rotation[e] @ rotation[e].T, np.eye(6))
    with subtests.test("of one frame has no element axis"):
        assert np.array_equal(get_rotation(np.eye(3), 3), np.eye(9))

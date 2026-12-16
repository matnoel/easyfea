# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Tests of the colours of exported values."""

import numpy as np
import pytest

from easyfea.io._colors import _get_colors_for_values, _save_colorbar

pytest.importorskip("matplotlib")


def test__get_colors_for_values(subtests):
    with subtests.test("maps the extremes to the colormap ends"):
        colors = _get_colors_for_values(np.array([0.0, 0.5, 1.0]), cmap="viridis")
        assert colors.shape == (3, 3)
        assert ((colors >= 0) & (colors <= 1)).all()
        assert not np.allclose(colors[0], colors[2])

    with subtests.test("honours the given bounds"):
        inside = _get_colors_for_values(np.array([0.5]), 0.0, 1.0)
        clipped = _get_colors_for_values(np.array([5.0]), 0.0, 1.0)
        assert np.allclose(clipped, _get_colors_for_values(np.array([1.0]), 0.0, 1.0))
        assert not np.allclose(inside, clipped)

    with subtests.test("gives a constant field one colour"):
        colors = _get_colors_for_values(np.full(4, 2.0))
        assert colors.shape == (4, 3) and np.allclose(colors, colors[0])

    with subtests.test("refuses a non-1D array"):
        with pytest.raises(AssertionError):
            _get_colors_for_values(np.zeros((2, 2)))


def test__save_colorbar(tmp_path):
    _save_colorbar(0.0, 1.0, str(tmp_path), "bar", label="u")
    assert (tmp_path / "bar.png").stat().st_size > 0

# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import numpy as np
import pytest

from easyfea.geoms import Domain, Line

from tests.geoms._checks import assert_marks_points, pad

L, H = 2.0, 1.0


def test_Domain(subtests):
    with subtests.test("is never open"):
        domain = Domain((0, 0), (L, H), mesh_size=0.5, is_filled=True)

        assert not domain.is_open
        assert domain.is_filled
        assert domain.mesh_size == 0.5


def test_Domain__init_ninstance():
    Domain._init_ninstance()
    assert Domain((0, 0), (1, 1)).name == "Domain1"
    assert Domain((0, 0), (1, 1)).name == "Domain2"


def test_Domain_pt1():
    """pt1/pt2 are views on points: assigning them would desync the meshed shape from the plotted one."""
    domain = Domain((1, 2), (L, H))
    assert domain.pt1.check((1, 2))

    with pytest.raises(AttributeError):
        domain.pt1 = (9, 9)  # type: ignore [misc]


def test_Domain_pt2():
    domain = Domain((0, 0), (L, H))
    assert domain.pt2.check((L, H))

    with pytest.raises(AttributeError):
        domain.pt2 = (9, 9)  # type: ignore [misc]


def test_Domain_get_contour():
    domain = Domain((0, 0, 1), (L, H, 3), mesh_size=0.5, is_filled=True)
    contour = domain.get_contour()

    assert [type(geom) for geom in contour.geoms] == [Line] * 4
    assert np.array_equal(contour.coord, [(0, 0, 1), (L, 0, 1), (L, H, 1), (0, H, 1)])
    assert contour.length == pytest.approx(2 * (L + H))
    assert contour.is_filled
    assert contour.mesh_size == 0.5


def test_Domain_contains():
    domain = Domain((0, 0), (2, 2))

    assert np.all(domain.contains(pad([(1, 0), (0, 1), (2, 2)])))
    assert not np.any(domain.contains(pad([(1, 1), (3, 1), (1, 1, 1)])))


def test_Domain_encloses():
    domain = Domain((0, 0), (2, 2))

    assert np.all(domain.encloses(pad([(1, 0), (0, 1), (2, 2), (1, 1)])))
    assert not np.any(domain.encloses(pad([(3, 1), (1, -1), (1, 1, 1)])))


def test_Domain_get_coord_for_plot():
    assert_marks_points(Domain((0, 0), (2, 1)))

# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Helpers shared by the viewers."""

from types import SimpleNamespace

import numpy as np
import pytest

from easyfea import ElemType
from easyfea.viz import _utils


def test__get_movie_fps(subtests):
    for filename, fps in [("a.gif", 10), ("a.mp4", 24)]:
        with subtests.test(
            "defaults to 10 for a gif and 24 otherwise", filename=filename
        ):
            assert _utils._get_movie_fps(filename, None) == fps
    with subtests.test("keeps the given fps"):
        assert _utils._get_movie_fps("a.gif", 5) == 5


def test__flatten_geoms(geoms):
    a, b, c = geoms.point, geoms.line, geoms.circle
    assert _utils._flatten_geoms((a, [b, c])) == [a, b, c]


def test__check_kwargs():
    _utils._check_kwargs({"x": 1}, {"color": ("c",)})
    with pytest.raises(ValueError, match="'c' is set through 'color'"):
        _utils._check_kwargs({"c": 1}, {"color": ("c",)})


def test__merge_bounds():
    coord = np.array([[0.0, 0, 0], [1, 2, 3]])
    box = _utils._merge_bounds(None, coord)
    assert box.tolist() == [[0, 0, 0], [1, 2, 3]]
    assert _utils._merge_bounds(box, np.array([[-1.0, 1, 1]])).tolist() == [
        [-1, 0, 0],
        [1, 2, 3],
    ]


def test__get_view_box():
    assert _utils._get_view_box((0, 1, 2, 3)).tolist() == [[0, 1], [2, 3], [0, 0]]
    assert _utils._get_view_box((0, 1, 2, 3, 4, 5)).shape == (3, 2)
    with pytest.raises(ValueError):
        _utils._get_view_box((0, 1, 2))


def test__average_quadrature_points(grid, subtests):
    with subtests.test("means an (ne, nq) array"):
        result = np.arange(grid.num_elements * 4.0).reshape(-1, 4)
        assert np.allclose(
            _utils._average_quadrature_points(grid, result), result.mean(1)
        )

    with subtests.test("keeps other results"):
        assert _utils._average_quadrature_points(grid, "ux") == "ux"
        assert _utils._average_quadrature_points(grid, None) is None

    with subtests.test("flattens a dict by group"):
        out = _utils._average_quadrature_points(grid, {grid.group_elem: 2.0})
        assert out.shape == (grid.num_elements,) and np.all(out == 2.0)
        with pytest.raises(KeyError):
            _utils._average_quadrature_points(grid, {})


def test__get_bc_vectors(grid_simu, grid, subtests):
    simu, right = grid_simu

    with subtests.test("scales the translation by its largest norm"):
        vector, rotation = _utils._get_bc_vectors(
            simu, simu.list_bc_dirichlet[0], right
        )

        assert vector.shape == rotation.shape == (right.size, 3)
        assert np.allclose(
            vector, np.tile([0.2, 0.1, 0.0], (right.size, 1)) / np.hypot(0.2, 0.1)
        )
        assert np.linalg.norm(vector, axis=1).max() == pytest.approx(1.0)
        assert not rotation.any()

    with subtests.test("sums a distributed load per dof"):
        # a surface load spreads as nodal forces, the corner nodes holding half
        nodes_y = simu.mesh.coord[right, 1]

        vector, _ = _utils._get_bc_vectors(simu, simu.list_bc_neumann[0], right)

        corner = (nodes_y == 0) | (nodes_y == 3)
        assert np.allclose(vector[corner, 0], 0.5)
        assert np.allclose(vector[~corner, 0], 1.0)
        assert not vector[:, 1:].any()

    with subtests.test("leaves a null condition null"):
        simu.reset_bc()
        simu.add_dirichlet(right, [0.0], ["y"])

        vector, rotation = _utils._get_bc_vectors(
            simu, simu.list_bc_dirichlet[0], right
        )

        assert not vector.any() and not rotation.any()


def test__get_outward_face_normals(grid, inner_face, subtests):
    with subtests.test("point away from the element holding them"):
        sides = grid.dict_group_elem[ElemType.SEG2]

        normals = _utils._get_outward_face_normals(sides, [grid.group_elem], grid.coord)

        assert normals.shape == (sides.num_elements, 3)
        center = grid.coord[sides.connect].mean(1)
        assert np.allclose(np.linalg.norm(normals, axis=1), 1.0)
        for tag, expected in (
            ("L0", (0, -1)),
            ("L1", (1, 0)),
            ("L2", (0, 1)),
            ("L3", (-1, 0)),
        ):
            elements = sides.get_elements_tag(tag)
            assert np.allclose(normals[elements][:, :2], expected), tag
        assert np.all(np.sum(normals * (center - grid.coord.mean(0)), axis=1) > -1.5)

    with subtests.test("are zero on a face two elements hold"):
        normals = _utils._get_outward_face_normals(
            inner_face, [grid.group_elem], grid.coord
        )

        assert normals.shape == (1, 3) and not normals.any()


def test__get_tag_name_positions(grid, subtests):
    with subtests.test("of a surface is the element furthest from the sides"):
        positions = _utils._get_tag_name_positions(grid, grid.group_elem, grid.coord)

        assert list(positions) == ["S0"]
        centers = grid.coord[grid.group_elem.connect].mean(1)
        assert any(np.allclose(positions["S0"], c) for c in centers)
        boundary = grid.coord[
            grid.get_nodes_where(
                lambda x, y, z: (x == 0) | (x == 4) | (y == 0) | (y == 3)
            )
        ]

        def distance(point):
            return np.linalg.norm(boundary - point, axis=1).min()

        assert distance(positions["S0"]) == pytest.approx(
            max(distance(c) for c in centers)
        )

    with subtests.test("of a line is the spot nearest its mean"):
        lines = grid.dict_group_elem[ElemType.SEG2]

        positions = _utils._get_tag_name_positions(grid, lines, grid.coord)

        assert list(positions) == ["L0", "L1", "L2", "L3"]
        assert np.allclose(positions["L0"], (2, 0, 0))
        assert np.allclose(positions["L1"], (4, 1.5, 0))
        assert np.allclose(positions["L2"], (2, 3, 0))
        assert np.allclose(positions["L3"], (0, 1.5, 0))


def test__get_tags_to_draw(grid, subtests):
    with subtests.test("takes the two highest dimensions by default"):
        tags = _utils._get_tags_to_draw(grid, grid.coord, 0.8, False, None)

        assert [tag.name for tag in tags] == ["L0", "L1", "L2", "L3", "S0"]
        lines, surface = tags[:4], tags[4]
        assert all(tag.color == tag.name_color == "black" for tag in lines)
        assert all(tag.name_position is not None for tag in tags)
        assert surface.color == "#d9d9d3" and surface.opacity == 0.8
        assert surface.elements.size == grid.num_elements
        assert np.array_equal(surface.nodes, np.unique(grid.group_elem.connect))

    with subtests.test("keeps lines without their names when not asked for"):
        tags = _utils._get_tags_to_draw(grid, grid.coord, 1.0, False, [2])

        names = {tag.name: tag.name_position for tag in tags}
        assert set(names) == {"L0", "L1", "L2", "L3", "S0"}  # no point: dimension 0
        assert all(names[line] is None for line in ("L0", "L1", "L2", "L3"))
        assert names["S0"] is not None

    with subtests.test("cycles colors and fades the surfaces"):
        tags = _utils._get_tags_to_draw(grid, grid.coord, 1.0, True, [2])

        surface = tags[-1]
        assert surface.color == surface.name_color == "#1f77b4"
        assert surface.opacity == pytest.approx(0.3)


def test__get_arrow_tails(grid_simu, subtests):
    with subtests.test(
        "end an inward arrow on the point and start an outward one there"
    ):
        simu, right = grid_simu
        points = simu.mesh.coord[right, :2]
        pulling_out = np.tile([1.0, 0.0], (right.size, 1))

        out = _utils._get_arrow_tails(
            simu, simu.list_bc_neumann[0], right, points, pulling_out
        )
        into = _utils._get_arrow_tails(
            simu, simu.list_bc_neumann[0], right, points, -pulling_out
        )

        assert np.allclose(out, points)  # on the surface, pointing out
        assert np.allclose(into, points + pulling_out)  # ends on the surface

    with subtests.test("of a line mesh always end on the points"):
        simu = SimpleNamespace(mesh=SimpleNamespace(dim=1))
        points = np.array([[1.0, 0, 0], [2, 0, 0]])
        arrows = np.array([[1.0, 0, 0], [-1, 0, 0]])

        tails = _utils._get_arrow_tails(simu, None, np.array([0, 1]), points, arrows)

        assert np.allclose(tails, points - arrows)

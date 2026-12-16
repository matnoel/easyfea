# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import inspect

import pytest

from easyfea import viz
from easyfea.viz import Viewer
from easyfea.viz._utils import PlotOptions

from tests._checks import assert_same_state, assert_spelled_as, live_state

VIEWERS = (viz.matplotlib, viz.pyvista)


def test_Viewer(subtests):
    members = [name for name in vars(Viewer) if not name.startswith("_")]
    for module in VIEWERS:
        with subtests.test("is implemented by the viewer", module=module.__name__):
            assert all(callable(getattr(module, name, None)) for name in members)


def test_movie_simu_options_are_the_options_of_plot(subtests):
    for module in VIEWERS:
        with subtests.test(module=module.__name__):
            assert set(PlotOptions.__annotations__) <= set(
                inspect.signature(module.plot).parameters
            )


def test_Viewer_plot(subtests):
    for module in VIEWERS:
        with subtests.test("is spelled alike by the viewer", module=module.__name__):
            assert_spelled_as(Viewer.plot, module.plot)


def test_Viewer_plot_mesh(subtests):
    for module in VIEWERS:
        with subtests.test("is spelled alike by the viewer", module=module.__name__):
            assert_spelled_as(Viewer.plot_mesh, module.plot_mesh)


def test_Viewer_plot_nodes(subtests):
    for module in VIEWERS:
        with subtests.test("is spelled alike by the viewer", module=module.__name__):
            assert_spelled_as(Viewer.plot_nodes, module.plot_nodes)


def test_Viewer_plot_elements(subtests):
    for module in VIEWERS:
        with subtests.test("is spelled alike by the viewer", module=module.__name__):
            assert_spelled_as(Viewer.plot_elements, module.plot_elements)


def test_Viewer_plot_boundary_conditions(subtests):
    for module in VIEWERS:
        with subtests.test("is spelled alike by the viewer", module=module.__name__):
            assert_spelled_as(
                Viewer.plot_boundary_conditions, module.plot_boundary_conditions
            )


def test_Viewer_plot_tags(subtests):
    for module in VIEWERS:
        with subtests.test("is spelled alike by the viewer", module=module.__name__):
            assert_spelled_as(Viewer.plot_tags, module.plot_tags)


def test_Viewer_plot_geoms(subtests):
    for module in VIEWERS:
        with subtests.test("is spelled alike by the viewer", module=module.__name__):
            assert_spelled_as(Viewer.plot_geoms, module.plot_geoms)


@pytest.mark.filterwarnings("ignore:FigureCanvasAgg is non-interactive")
def test_Viewer_create_movie_simu(bar_simu, moved_on, tmp_path, subtests):
    for module in VIEWERS:
        with subtests.test("is spelled alike by the viewer", module=module.__name__):
            assert_spelled_as(Viewer.create_movie_simu, module.create_movie_simu)

    simu = moved_on(bar_simu)
    live = live_state(simu)
    for module in VIEWERS:
        with subtests.test("leaves the simulation where it is", module=module.__name__):
            folder = str(tmp_path / module.__name__)

            module.create_movie_simu(simu, "ux", folder, num_samples=2)

            assert_same_state(live_state(simu), live)


def test_Viewer_create_movie_func(subtests):
    for module in VIEWERS:
        with subtests.test("is spelled alike by the viewer", module=module.__name__):
            assert_spelled_as(Viewer.create_movie_func, module.create_movie_func)

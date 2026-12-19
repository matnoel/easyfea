# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Checks the viz tests share: what a matplotlib axes or a pyvista plotter drew. Builds no mesh and no simulation."""

import numpy as np

from easyfea.fem import Mesh


def drawn(ax, kind) -> list:
    """The collections of exactly the type `kind` drawn on the matplotlib axes."""
    return [c for c in ax.collections if type(c) is kind]


def n_drawn(collection) -> int:
    """Number of polygons or segments in a collection, 3D ones included."""
    collection.axes.figure.canvas.draw()
    return len(collection.get_paths())


def line_points(line) -> np.ndarray:
    """(n, 2) points of a matplotlib line."""
    return np.column_stack(line.get_data())


def texts(ax) -> list[str]:
    """Texts written on the matplotlib axes."""
    return [text.get_text() for text in ax.texts]


def markers(ax) -> dict[str, str]:
    """Marker of each labelled line of the axes."""
    return {line.get_label(): line.get_marker() for line in ax.lines}


def arrow_ends(ax) -> list[np.ndarray]:
    """Where the arrows of each `ax.quiver` end, one array per call."""
    from matplotlib.quiver import Quiver

    return [
        np.column_stack([quiver.X + quiver.U, quiver.Y + quiver.V])
        for quiver in drawn(ax, Quiver)
    ]


def element_tag_names(mesh: Mesh) -> list[str]:
    """Element tags holding at least one element, over every group."""
    return [
        tag
        for group_elem in mesh._get_all_list_group_elem()
        for tag in group_elem.element_tags
        if len(group_elem.get_elements_tag(tag)) > 0
    ]


def pv_meshes(plotter, kind=None) -> list:
    """The datasets of the pyvista plotter, of the type `kind` (any dataset by default)."""
    import pyvista as pv

    return [m for m in plotter.meshes if isinstance(m, kind or pv.DataSet)]


def pv_actor(plotter, dataset):
    """The actor of the pyvista plotter drawing `dataset`."""
    import pyvista as pv

    for actor in plotter.renderer.actors.values():
        if isinstance(actor, pv.Actor) and actor.mapper.dataset is dataset:
            return actor
    raise KeyError("dataset not drawn")


def pv_num_legend_entries(plotter) -> int:
    """Number of entries of the plotter's legend."""
    return plotter.legend.GetNumberOfEntries() if plotter.legend else 0


def pv_legend_labels(plotter) -> set[str]:
    """Labels of the plotter's legend."""
    legend = plotter.legend
    return {legend.GetEntryString(i) for i in range(pv_num_legend_entries(plotter))}


def pv_has_title(plotter) -> bool:
    """Whether the plotter shows a title."""
    return "title" in plotter.renderer.actors

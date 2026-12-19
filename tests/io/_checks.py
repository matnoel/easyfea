# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Checks the io tests share: saved meshes and tags, and the readers of each writer's files. Builds no mesh and no simulation."""

import gmsh
import numpy as np

from easyfea.fem import Mesh

from tests._checks import rel_error


def assert_same_mesh(mesh1: Mesh, mesh2: Mesh) -> None:
    """Same element and node counts, same length, area and volume."""
    assert mesh1.num_elements == mesh2.num_elements
    assert mesh1.num_nodes == mesh2.num_nodes
    if mesh1.dim >= 1:
        assert rel_error(mesh1.length, mesh2.length) < 1e-12
    if mesh1.dim >= 2:
        assert rel_error(mesh1.area, mesh2.area) < 1e-12
    if mesh1.dim >= 3:
        assert rel_error(mesh1.volume, mesh2.volume) < 1e-12


def tag_names(mesh: Mesh) -> list[str]:
    """Sorted names of the node tags of every group."""
    return sorted(
        {
            tag
            for group_elem in mesh._get_all_list_group_elem()
            for tag in group_elem.node_tags
        }
    )


def assert_same_tags(mesh1: Mesh, mesh2: Mesh) -> None:
    """Every tag comes back holding the same nodes, and the main group's tags the same elements."""
    tags = tag_names(mesh1)
    assert tags == tag_names(mesh2), "tag names differ"
    for tag in tags:
        assert np.array_equal(
            np.sort(mesh1.get_nodes_tags(tag)), np.sort(mesh2.get_nodes_tags(tag))
        ), f"nodes of {tag} differ"
    for tag in mesh1.group_elem.element_tags:
        assert np.array_equal(
            np.sort(mesh1.get_elements_tags(tag)), np.sort(mesh2.get_elements_tags(tag))
        ), f"elements of {tag} differ"


def boundary_area(mesh: Mesh) -> float:
    """Total area of the surface groups of a 3D mesh."""
    return sum(group_elem.area for group_elem in mesh.get_list_group_elem(2))


def read_gmsh_views(path: str) -> tuple[list[int], dict[str, np.ndarray]]:
    """(gmsh element types of the mesh, {view name: nodal values (steps, nn)}) of a .msh file."""
    gmsh.initialize()
    gmsh.option.setNumber("General.Verbosity", 0)
    gmsh.open(path)
    element_types = list(gmsh.model.mesh.getElementTypes())
    views = {}
    for tag in gmsh.view.getTags():
        index = gmsh.view.getIndex(tag)
        name = gmsh.option.getString(f"View[{index}].Name")
        num_steps = int(gmsh.option.getNumber(f"View[{index}].NbTimeStep"))
        steps = []
        for step in range(num_steps):
            _, node_tags, data, _, _ = gmsh.view.getHomogeneousModelData(tag, step)
            values = np.empty(len(node_tags))
            values[np.asarray(node_tags) - 1] = data
            steps.append(values)
        views[name] = np.asarray(steps)
    gmsh.finalize()
    return element_types, views


def read_paraview_steps(pvd_file: str) -> list:
    """Every .vtu of the .pvd in timestep order, via VTK (meshio misreads raw appended data)."""
    import xml.etree.ElementTree as ET
    from pathlib import Path

    import pyvista as pv

    folder = Path(pvd_file).parent
    data_sets = ET.parse(pvd_file).getroot().iter("DataSet")
    return [pv.read(folder / data_set.attrib["file"]) for data_set in data_sets]


def read_vizir_solution(
    path: str, keyword: str, num_rows: int, num_header: int = 3
) -> np.ndarray:
    """The `num_rows` value rows after `keyword` and its `num_header` lines (count, type, order) of a .sol file."""
    from pathlib import Path

    lines = Path(path).read_text(encoding="utf-8").splitlines()
    start = lines.index(keyword) + 1 + num_header
    return np.loadtxt(lines[start : start + num_rows], ndmin=2)


def read_gltf_accessor(gltf, index: int) -> np.ndarray:
    """The (count, components) array the accessor `index` of a loaded glTF points at."""
    from easyfea.io.gltf import Component

    accessor = gltf.accessors[index]
    buffer_view = gltf.bufferViews[accessor.bufferView]
    data = gltf.binary_blob()[
        buffer_view.byteOffset : buffer_view.byteOffset + buffer_view.byteLength
    ]
    dtype = np.float32 if accessor.componentType == Component.FLOAT else np.uint32
    return np.frombuffer(data, dtype=dtype).reshape(accessor.count, -1)


def read_usd_points(stage, prim_path: str, time) -> np.ndarray:
    """The points of the mesh prim `prim_path` of a USD stage at `time`."""
    from pxr import UsdGeom

    mesh = UsdGeom.Mesh(stage.GetPrimAtPath(prim_path))
    return np.asarray(mesh.GetPointsAttr().Get(time))

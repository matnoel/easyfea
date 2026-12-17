# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import inspect

import numpy as np
import pytest
import pyvista as pv
from PIL import Image

from easyfea import ElemType, viz

from tests.viz._checks import (
    element_tag_names,
    pv_actor,
    pv_has_title,
    pv_legend_labels,
    pv_meshes,
    pv_num_legend_entries,
)

# the bar of the `bar_simu` fixtures spans [0, 4] × [0, 2]
L = 4
H = 2


def test_plot(bar_simu, subtests):
    mesh = bar_simu.mesh

    with subtests.test("colors the nodes by the result times coef"):
        plotter = viz.pyvista.plot(bar_simu, "ux", coef=2.0)

        (grid,) = pv_meshes(plotter)
        assert np.allclose(grid.point_data["ux"], 2 * bar_simu.get_result("ux"))
        assert list(plotter.scalar_bars.keys()) == ["ux"]

    with subtests.test("colors the elements by the result"):
        plotter = viz.pyvista.plot(bar_simu, "Svm", at_nodes=False)

        (grid,) = pv_meshes(plotter)
        expected = bar_simu.get_result("Svm", at_nodes=False)
        assert np.allclose(grid.cell_data["Svm"], expected)

    with subtests.test("averages the quadrature points of an element array"):
        ne = mesh.num_elements
        values = np.arange(ne)[:, None] + np.array([-1.0, 0.0, 0.0, 1.0])

        plotter = viz.pyvista.plot(bar_simu, values, at_nodes=False)

        (grid,) = pv_meshes(plotter)
        assert np.allclose(grid.cell_data["array"], np.arange(ne))

    with subtests.test("spreads a per-group value over its elements"):
        plotter = viz.pyvista.plot(mesh, {mesh.group_elem: 3.0}, at_nodes=False)

        (grid,) = pv_meshes(plotter)
        assert np.allclose(grid.cell_data["array"], 3.0)

    with subtests.test("colorbar_title and scalar_bar_kwargs name the colorbar"):
        plotter = viz.pyvista.plot(
            bar_simu,
            "ux",
            colorbar_title="u",
            vertical_colorbar=False,
            scalar_bar_kwargs={"title": "u_x"},
        )

        (bar,) = plotter.scalar_bars.values()
        assert list(plotter.scalar_bars.keys()) == ["u_x"]
        assert bar.GetOrientation() == 0  # horizontal

    with subtests.test("plot_colorbar False draws no colorbar"):
        plotter = viz.pyvista.plot(bar_simu, "ux", plot_colorbar=False)

        assert len(plotter.scalar_bars) == 0

    with subtests.test("without result draws solid edged faces"):
        plotter = viz.pyvista.plot(
            mesh,
            color="red",
            plot_mesh=True,
            alpha=0.5,
            linewidth=3,
            title="mesh",
        )

        (grid,) = pv_meshes(plotter, pv.UnstructuredGrid)
        (edges,) = pv_meshes(plotter, pv.PolyData)
        prop = pv_actor(plotter, grid).prop
        assert grid.n_cells == mesh.num_elements
        assert prop.color == pv.Color("red")
        assert prop.opacity == 0.5
        assert pv_actor(plotter, edges).prop.line_width == 3
        assert pv_has_title(plotter)
        assert len(plotter.scalar_bars) == 0

    with subtests.test("colors a pyvista dataset by its named array"):
        sphere = pv.Sphere()
        sphere["z"] = sphere.points[:, 2]

        plotter = viz.pyvista.plot(sphere, "z")

        assert list(plotter.scalar_bars.keys()) == ["z"]

    with subtests.test("draws a pyvista dataset solid for an unknown array"):
        plotter = viz.pyvista.plot(pv.Sphere(), "z")

        assert len(plotter.scalar_bars) == 0

    with subtests.test("plot_mesh keeps the VTK edges of a pyvista dataset"):
        plotter = viz.pyvista.plot(pv.Sphere(), plot_mesh=True)

        (sphere,) = pv_meshes(plotter)
        assert pv_actor(plotter, sphere).prop.show_edges

    with subtests.test("draws on the given plotter"):
        plotter = viz.pyvista.plot(mesh)

        assert viz.pyvista.plot(bar_simu, "ux", plotter=plotter) is plotter
        assert len(pv_meshes(plotter)) == 2

    with subtests.test("show_grid adds the axes grid"):
        plotter = viz.pyvista.plot(mesh, show_grid=True)

        assert plotter.renderer.cube_axes_actor is not None

    with subtests.test("refuses line_width"):
        with pytest.raises(ValueError, match="linewidth"):
            viz.pyvista.plot(mesh, line_width=2)

    with subtests.test("refuses every pyvista spelling of its options"):
        options = inspect.signature(viz.pyvista.plot).parameters
        for option, spellings in viz.pyvista._KWARGS_ALIASES.items():
            assert option in options
            for spelling in spellings:
                with pytest.raises(
                    ValueError, match=f"'{spelling}' is set through '{option}'"
                ):
                    viz.pyvista.plot(mesh, **{spelling: 1})

    with subtests.test("refuses the options spelled as before the rename"):
        for name in ("plotMesh", "nColors", "showGrid", "deformFactor", "nodeValues"):
            with pytest.raises((AttributeError, TypeError, ValueError)):
                viz.pyvista.plot(mesh, **{name: 1})

    with subtests.test("forwards other kwargs to add_mesh"):
        plotter = viz.pyvista.plot(mesh, ambient=0.25)

        (grid,) = pv_meshes(plotter)
        assert pv_actor(plotter, grid).prop.ambient == 0.25

    with subtests.test("bounds of four values fix a parallel 2D view"):
        plotter = viz.pyvista.plot(mesh, bounds=(0, 1, 0, 0.5))

        assert plotter.camera.parallel_projection
        assert np.allclose(plotter.camera.focal_point, (0.5, 0.25, 0))


def test_plot_mesh(bar_simu, far_meshes, construct_mesh, tetra_on_prism, subtests):
    for elem_type in (ElemType.TRI3, ElemType.HEXA8):
        with subtests.test("draws one cell per element", elem_type=elem_type):
            mesh = construct_mesh(elem_type)

            plotter = viz.pyvista.plot_mesh(mesh)

            (grid,) = pv_meshes(plotter, pv.UnstructuredGrid)
            assert grid.n_cells == mesh.num_elements
            assert pv_actor(plotter, grid).prop.color == pv.Color("cyan")

    # loops per element: 1 in 2D; in 3D, only the boundary faces
    for elem_type in (ElemType.TRI6, ElemType.QUAD8, ElemType.TETRA10, ElemType.HEXA8):
        with subtests.test(
            "draws each element outline, not the VTK edges", elem_type=elem_type
        ):
            mesh = construct_mesh(elem_type)
            group_elem = mesh.group_elem

            plotter = viz.pyvista.plot(mesh, plot_mesh=True)

            (grid,) = pv_meshes(plotter, pv.UnstructuredGrid)
            (edges,) = pv_meshes(plotter, pv.PolyData)
            assert not pv_actor(plotter, grid).prop.show_edges
            # every loop goes through all the nodes of its face, mid-side nodes included
            num_poly = group_elem.surfaces.shape[1]
            assert (
                edges.lines.reshape(-1, num_poly + 2)[:, 0].tolist()
                == [num_poly + 1] * edges.n_lines
            )
            if mesh.dim == 2:
                assert edges.n_lines == mesh.num_elements
            else:
                surface = grid.extract_surface(
                    nonlinear_subdivision=0, algorithm="dataset_surface"
                )
                assert edges.n_lines == surface.n_cells

    with subtests.test("hides the face between a tetra and a prism"):
        plotter = viz.pyvista.plot(tetra_on_prism, plot_mesh=True)

        (edges,) = pv_meshes(plotter, pv.PolyData)
        assert edges.n_lines == 5 + 4 - 2

    with subtests.test("draws the deformed mesh"):
        ux = bar_simu.get_result("ux")

        plotter = viz.pyvista.plot_mesh(bar_simu, deform_factor=10)

        (grid,) = pv_meshes(plotter, pv.UnstructuredGrid)
        (edges,) = pv_meshes(plotter, pv.PolyData)
        assert np.isclose(grid.bounds[1], L + 10 * ux.max())
        assert np.isclose(edges.bounds[1], grid.bounds[1])

    with subtests.test("the view covers every mesh drawn"):
        mesh_big, mesh_small = far_meshes

        plotter = viz.pyvista.plot_mesh(mesh_big)
        viz.pyvista.plot_mesh(mesh_small, plotter=plotter)

        focal = np.asarray(plotter.camera.focal_point)
        assert np.allclose(focal[:2], 10.5, atol=0.5)


def test_plot_nodes(bar_simu, subtests):
    mesh = bar_simu.mesh

    with subtests.test("marks the given nodes"):
        nodes = mesh.get_nodes_where(lambda x, y, z: x == 0)

        plotter = viz.pyvista.plot_nodes(mesh, nodes, color="blue")

        points = pv_meshes(plotter, pv.PolyData)[-1]
        assert np.allclose(points.points, mesh.coord[nodes])
        assert pv_actor(plotter, points).prop.color == pv.Color("blue")

    with subtests.test("marks every node by default"):
        plotter = viz.pyvista.plot_nodes(mesh, title="nodes")

        points = pv_meshes(plotter, pv.PolyData)[-1]
        assert np.allclose(points.points, mesh.coord)
        assert pv_has_title(plotter)

    with subtests.test("marks points given by their coordinates"):
        points = np.array([[0.5, 0.5, 0.0], [1.0, 0.25, 0.0]])

        plotter = viz.pyvista.plot_nodes(mesh, points)

        assert np.allclose(pv_meshes(plotter, pv.PolyData)[-1].points, points)

    with subtests.test("show_id labels each node"):
        plotter = viz.pyvista.plot_nodes(mesh, np.array([0, 3, 5]), show_id=True)

        labelled = [m for m in plotter.meshes if "myLabels" in m.array_names]
        assert list(labelled[0]["myLabels"]) == ["0", "3", "5"]

    unusable = {
        "empty": [],
        "too many": np.arange(1000),
        "not 3D points": np.zeros((2, 2)),
    }
    for case, nodes in unusable.items():
        with subtests.test("returns None for unusable nodes", case=case):
            assert viz.pyvista.plot_nodes(mesh, nodes) is None


def test_plot_elements(bar_simu, subtests):
    mesh = bar_simu.mesh

    with subtests.test("draws the elements made of the nodes"):
        # the first column of the 4 × 2 grid
        nodes = mesh.get_nodes_where(lambda x, y, z: x <= 1)

        plotter = viz.pyvista.plot_elements(
            mesh, nodes, show_id=True, title="first column"
        )

        (grid,) = pv_meshes(plotter, pv.UnstructuredGrid)
        assert grid.n_cells == 2
        labelled = [m for m in plotter.meshes if "myLabels" in m.array_names]
        assert len(labelled[0]["myLabels"]) == 2

    with subtests.test("dim_elem 1 draws the edges"):
        plotter = viz.pyvista.plot_elements(mesh, dim_elem=1)

        (grid,) = pv_meshes(plotter, pv.UnstructuredGrid)
        assert grid.n_cells == mesh.get_list_group_elem(1)[0].num_elements

    with subtests.test("draws nothing when no element is made of the nodes"):
        nodes_right = mesh.get_nodes_where(lambda x, y, z: x == L)

        plotter = viz.pyvista.plot_elements(mesh, nodes_right)

        assert pv_meshes(plotter) == []


def test_plot_arrows(bar_simu, subtests):
    mesh = bar_simu.mesh

    with subtests.test("draws each vector from its node"):
        nodes_right = mesh.get_nodes_where(lambda x, y, z: x == L)
        vectors = np.tile([1.0, 0, 0], (nodes_right.size, 1))

        plotter = viz.pyvista.plot_arrows(
            mesh, nodes_right, vectors, magnitude_coef=0.2
        )

        (arrows,) = pv_meshes(plotter)
        magnitude = mesh._get_realistic_vector_magnitude(0.2)
        assert np.isclose(arrows.bounds[0], L)
        assert np.isclose(arrows.bounds[1], L + magnitude)

    with subtests.test("needs one vector per node"):
        with pytest.raises(AssertionError):
            viz.pyvista.plot_arrows(mesh, [0, 1], np.ones((3, 3)))


def test_plot_boundary_conditions(bar_simu, heat_simu, frame_simu, subtests):
    mesh = bar_simu.mesh

    with subtests.test("starts an outward load arrow on its nodes"):
        plotter = viz.pyvista.plot_boundary_conditions(bar_simu, title="bar")

        *_, clamp, load = pv_meshes(plotter, pv.PolyData)
        nodes_left = mesh.get_nodes_where(lambda x, y, z: x == 0)
        assert np.allclose(
            np.sort(clamp.points[:, 1]), np.sort(mesh.coord[nodes_left, 1])
        )
        assert np.isclose(load.bounds[0], L)
        assert load.bounds[1] > L
        assert pv_num_legend_entries(plotter) == 2

    with subtests.test("draws one arrow for a load on every node"):
        bar_simu.reset_bc()
        bar_simu.add_volume_load(mesh.nodes, [1], ["y"])

        plotter = viz.pyvista.plot_boundary_conditions(bar_simu, plot_legend=False)

        arrow = pv_meshes(plotter, pv.PolyData)[-1]
        assert np.isclose(arrow.bounds[3], H / 2)
        assert np.isclose(arrow.center[0], L / 2)
        assert pv_num_legend_entries(plotter) == 0

    with subtests.test("marks a temperature with points"):
        nodes_left = heat_simu.mesh.get_nodes_where(lambda x, y, z: x == 0)
        heat_simu.add_dirichlet(nodes_left, [1.0], ["t"])

        plotter = viz.pyvista.plot_boundary_conditions(heat_simu)

        points = pv_meshes(plotter, pv.PolyData)[-1]
        assert np.allclose(points.points[:, 0], 0)
        assert points.n_points == nodes_left.size

    with subtests.test("draws a moment as a rotation arrow"):
        plotter = viz.pyvista.plot_boundary_conditions(frame_simu)

        # rz → along z, starting at the tip (2, 2)
        (moment,) = [m for m in pv_meshes(plotter, pv.PolyData) if m.bounds[5] > 0]
        assert np.isclose(moment.bounds[4], 0, atol=1e-9)
        assert np.allclose(moment.center[:2], (2, 2), atol=0.1)
        assert pv_legend_labels(plotter) == {
            "Dirichlet  [x, y, rz]",
            "Neumann  [rz]",
            "Connection Hinged [x, y]",
        }

    with subtests.test("needs a simulation"):
        assert viz.pyvista.plot_boundary_conditions(mesh) is None


def test_plot_tags(bar_simu, construct_mesh, untagged, subtests):
    for elem_type in (ElemType.QUAD4, ElemType.HEXA8):
        with subtests.test("draws and labels each tag", elem_type=elem_type):
            mesh = construct_mesh(elem_type)

            plotter = viz.pyvista.plot_tags(
                mesh, title="tags", show_grid=True, dim_elems=list(range(mesh.dim + 1))
            )

            assert len(pv_meshes(plotter, pv.UnstructuredGrid)) == 1 + len(
                element_tag_names(mesh)
            )

    with subtests.test("use_color_cycler colors each tag from tab10"):
        mesh = construct_mesh(ElemType.QUAD4, num_cells=(2, 1))

        plotter = viz.pyvista.plot_tags(mesh, use_color_cycler=True, show_id=False)

        tagged = pv_meshes(plotter, pv.UnstructuredGrid)[1:]
        colors = {pv_actor(plotter, grid).prop.color.hex_rgb for grid in tagged}
        assert colors - {"#000000"} <= set(viz.pyvista.tab10_colors)
        assert pv_num_legend_entries(plotter) == 0

    with subtests.test("returns None without element tags"):
        assert viz.pyvista.plot_tags(untagged(bar_simu.mesh)) is None


def test_plot_geoms(geoms, subtests):
    with subtests.test("draws each geom with its own color and name"):
        plotter = viz.pyvista.plot_geoms(
            [geoms.line, geoms.circle], geoms.rectangle, title="geoms"
        )

        meshes = pv_meshes(plotter)
        assert len(meshes) == 7  # the circle is two arcs, the rectangle four lines
        colors = {pv_actor(plotter, m).prop.color.hex_rgb for m in meshes}
        assert len(colors) == 3
        assert pv_num_legend_entries(plotter) == 3

    with subtests.test("color and label apply to every geom"):
        plotter = viz.pyvista.plot_geoms(
            geoms.arc, geoms.rounded_one, color="red", label="geom", plot_legend=False
        )

        colors = {pv_actor(plotter, m).prop.color for m in pv_meshes(plotter)}
        assert colors == {pv.Color("red")}

    with subtests.test("draws a point and a contour"):
        plotter = viz.pyvista.plot_geoms(geoms.point, geoms.contour)

        assert len(pv_meshes(plotter)) == 1 + 3


@pytest.mark.filterwarnings("ignore:FigureCanvasAgg is non-interactive")
def test_create_movie_simu(bar_simu, monkeypatch, tmp_path, subtests):
    with subtests.test("writes one frame per iteration up to num_samples"):
        viz.pyvista.create_movie_simu(
            bar_simu, "ux", str(tmp_path), "ux.gif", num_samples=2, plot_mesh=True
        )

        with Image.open(tmp_path / "ux.gif") as gif:
            assert gif.n_frames == 2

    with subtests.test("needs a simulation"):
        folder = tmp_path / "mesh"

        viz.pyvista.create_movie_simu(bar_simu.mesh, "ux", str(folder))

        assert not folder.exists() or list(folder.iterdir()) == []

    with subtests.test("needs the gathered simulation"):
        # rank 0 alone reading a partitioned simulation's results would hang on their collectives
        monkeypatch.setattr(type(bar_simu), "is_gathered", property(lambda self: False))

        with pytest.raises(ValueError, match="_gather"):
            viz.pyvista.create_movie_simu(bar_simu, "Svm", str(tmp_path))


def test_create_movie_func(tmp_path, subtests):
    with subtests.test("calls func once per frame"):
        calls = []

        def func(plotter, i):
            calls.append(i)
            plotter.add_mesh(pv.Sphere(center=(i, 0, 0)))

        viz.pyvista.create_movie_func(func, 3, str(tmp_path), "f.gif", fps=5)

        assert calls == [0, 1, 2]
        with Image.open(tmp_path / "f.gif") as gif:
            assert gif.n_frames == 3

    with subtests.test("keeps the view of the first frame"):
        positions = []

        def func_moving(plotter, i):
            sphere = pv.Sphere(center=(10 * i, 0, 0))
            viz.pyvista.plot(sphere, plotter=plotter)
            positions.append(plotter.camera_position)

        viz.pyvista.create_movie_func(func_moving, 3, str(tmp_path), "view.gif")

        assert positions[1] == positions[0] and positions[2] == positions[0]

    with subtests.test("writes an mp4"):
        imageio = pytest.importorskip("imageio", reason="needs imageio-ffmpeg")
        pytest.importorskip("imageio_ffmpeg")

        viz.pyvista.create_movie_func(
            lambda plotter, i: plotter.add_mesh(pv.Sphere()), 2, str(tmp_path), "f.mp4"
        )

        with imageio.get_reader(tmp_path / "f.mp4") as video:
            assert video.count_frames() == 2


def test__get_plotter(monkeypatch, subtests):
    with subtests.test("honours off_screen"):
        monkeypatch.setattr(pv, "OFF_SCREEN", False)

        plotter = viz.pyvista._get_plotter(off_screen=True)

        assert plotter.off_screen
        plotter.close()

    with subtests.test("opens the given subplots"):
        plotter = viz.pyvista._get_plotter(
            shape=(1, 2), add_axes=False, link_views=False
        )

        assert len(plotter.renderers) == 2
        plotter.close()


def test__annotate(bar_simu):
    plotter = viz.pyvista.plot(bar_simu.mesh)

    viz.pyvista._annotate(plotter, 2, "title", True)

    assert pv_has_title(plotter)
    assert plotter.renderer.cube_axes_actor is not None


def test__set_camera_position(bar_simu, bar_simu_3d, subtests):
    with subtests.test("looks at a 2D scene from z"):
        plotter = viz.pyvista.plot(bar_simu.mesh)

        viz.pyvista._set_camera_position(plotter, 2)

        position, focal, _ = plotter.camera_position
        assert np.allclose(np.subtract(position, focal)[:2], 0)

    with subtests.test("tilts a 3D scene"):
        plotter = viz.pyvista.plot(bar_simu_3d.mesh)

        viz.pyvista._set_camera_position(plotter, 3, elevation=30, azimuth=0)

        assert plotter.camera.elevation == 30

    with subtests.test("bounds frame the camera"):
        plotter = viz.pyvista.plot(bar_simu.mesh)

        viz.pyvista._set_camera_position(plotter, 2, bounds=(0, 1, 0, 1, 0, 0))

        assert plotter.camera.parallel_projection
        assert np.allclose(plotter.camera.focal_point, (0.5, 0.5, 0))


def test__create_pv_mesh(bar_simu, subtests):
    with subtests.test("holds the result on nodes or elements"):
        nodal = viz.pyvista._create_pv_mesh(bar_simu, "ux")
        per_element = viz.pyvista._create_pv_mesh(bar_simu, "Svm", at_nodes=False)

        assert np.allclose(nodal.point_data["ux"], bar_simu.get_result("ux"))
        assert np.allclose(
            per_element.cell_data["Svm"], bar_simu.get_result("Svm", at_nodes=False)
        )

    with subtests.test("names an array result array"):
        values = np.arange(bar_simu.mesh.num_nodes, dtype=float)

        grid = viz.pyvista._create_pv_mesh(bar_simu.mesh, values)

        assert grid.active_scalars_name == "array"
        assert np.allclose(grid["array"], values)

    with subtests.test("clip_axis keeps the half behind the center"):
        grid = viz.pyvista._create_pv_mesh(bar_simu.mesh, clip_axis="x")

        assert np.isclose(grid.bounds[1], L / 2)


def test__create_pv_edges(construct_mesh, tetra_on_prism, subtests):
    with subtests.test("outlines each element through its mid-side nodes"):
        mesh = construct_mesh(ElemType.QUAD9, num_cells=(2, 1))

        edges = viz.pyvista._create_pv_edges(mesh, mesh.coord)

        # closed loops: [count, nodes..., first node]
        loops = edges.lines.reshape(mesh.num_elements, -1)
        assert np.all(loops[:, 0] == loops.shape[1] - 1)
        assert np.array_equal(loops[:, 1], loops[:, -1])
        for loop, connect in zip(loops, mesh.connect):
            assert set(loop[1:]) == set(connect[:8])

    hexas = construct_mesh(ElemType.HEXA8, num_cells=(2, 1, 1))
    for name, mesh, num_faces in (
        ("HEXA8", hexas, 2 * 6 - 2),
        ("PRISM6+TETRA4, padded differently", tetra_on_prism, 5 + 4 - 2),
    ):
        with subtests.test("keeps the boundary faces of a volume", mesh=name):
            assert viz.pyvista._create_pv_edges(mesh, mesh.coord).n_lines == num_faces

    with subtests.test("is None for a line mesh"):
        mesh = construct_mesh(ElemType.SEG2)

        assert viz.pyvista._create_pv_edges(mesh, mesh.coord) is None


def test__create_pv_geom(geoms, subtests):
    cases = [
        (geoms.line, 1),
        (geoms.arc, 1),
        (geoms.point, 1),
        (geoms.rectangle, 4),
        (geoms.circle, 2),
        (geoms.corners, 2),  # open, as in Matplotlib
        (geoms.contour, 3),
    ]
    for geom, num_data in cases:
        with subtests.test(
            "turns each geom into pyvista data", geom=type(geom).__name__
        ):
            data = viz.pyvista._create_pv_geom(geom)

            data = data if isinstance(data, list) else [data]
            assert len(data) == num_data
            assert all(isinstance(d, pv.DataSet) for d in data)

    with subtests.test("returns None for an unknown object"):
        assert viz.pyvista._create_pv_geom("circle") is None

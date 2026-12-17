# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import inspect

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib import colors
from matplotlib.collections import LineCollection, PolyCollection
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from PIL import Image

from easyfea import ElemType, Tic, viz

from tests._checks import owned_nodes, assert_same_state, live_state
from tests.viz._checks import (
    arrow_ends,
    drawn,
    element_tag_names,
    line_points,
    markers,
    n_drawn,
    texts,
)

# the bar of the `bar_simu` fixtures spans [0, 4] × [0, 2]
L = 4
H = 2


def test__node_to_element_values(construct_mesh):
    mesh = construct_mesh(ElemType.TRI3, num_cells=(2, 1))
    x = mesh.coord[:, 0]

    values = viz.matplotlib._node_to_element_values(mesh, 2 * x + 1, 2)

    centroids = mesh.coord[mesh.connect].mean(1)
    assert np.allclose(values, 2 * centroids[:, 0] + 1)


def test_plot(
    bar_simu,
    bar_simu_3d,
    phasefield_simu,
    pressure_simu,
    construct_mesh,
    tmp_path,
    subtests,
):
    mesh = bar_simu.mesh

    with subtests.test("colors each element by the result times coef"):
        ax = viz.matplotlib.plot(bar_simu, "Svm", at_nodes=False, coef=2.0)

        (pc,) = drawn(ax, PolyCollection)
        expected = 2 * bar_simu.get_result("Svm", at_nodes=False)
        assert np.allclose(pc.get_array(), expected)

    with subtests.test("contours a nodal result over its whole range"):
        ux = bar_simu.get_result("ux")

        ax = viz.matplotlib.plot(bar_simu, "ux", num_colors=11)

        levels = ax.collections[-1].levels
        assert levels.size == 11
        assert levels[0] <= ux.min() and levels[-1] >= ux.max()

    with subtests.test("contours the pressure on the cells of a compact space"):
        simu = pressure_simu
        space = simu._get_function_space(simu.P)
        simu._set_dofs_values(simu.P, space.coord[owned_nodes(space), 0])

        ax = viz.matplotlib.plot(simu, "pressure", num_colors=11)

        levels = ax.collections[-1].levels
        assert levels[0] <= 0 and levels[-1] >= 2

    with subtests.test("num_colors splits the colorbar into as many levels"):
        ax = viz.matplotlib.plot(bar_simu, "Svm", at_nodes=False, num_colors=5)

        (pc,) = drawn(ax, PolyCollection)
        assert isinstance(pc.norm, colors.BoundaryNorm)
        assert pc.norm.boundaries.size == 5

    with subtests.test("clim fixes the color range"):
        ax = viz.matplotlib.plot(bar_simu, "Svm", at_nodes=False, clim=(0, 100))

        (pc,) = drawn(ax, PolyCollection)
        assert pc.get_clim() == (0, 100)
        assert pc.colorbar.ax.get_ylim() == (0, 100)

    with subtests.test("clim takes one bound and fits the other to the values"):
        ax = viz.matplotlib.plot(bar_simu, "Svm", at_nodes=False, clim=(0, None))
        (pc,) = drawn(ax, PolyCollection)
        assert pc.get_clim()[0] == 0 and pc.get_clim()[1] > 0

        ax = viz.matplotlib.plot(bar_simu, "Svm", at_nodes=False, clim=(None, 1e9))
        (pc,) = drawn(ax, PolyCollection)
        assert pc.get_clim()[1] == 1e9 and pc.get_clim()[0] < 1e9

    with subtests.test("averages the quadrature points of an element array"):
        ne = mesh.num_elements
        values = np.arange(ne)[:, None] + np.array([-1.0, 0.0, 0.0, 1.0])

        ax = viz.matplotlib.plot(bar_simu, values, at_nodes=False)

        (pc,) = drawn(ax, PolyCollection)
        assert np.allclose(pc.get_array(), np.arange(ne))

    with subtests.test("spreads a per-group value over its elements"):
        ax = viz.matplotlib.plot(mesh, {mesh.group_elem: 3.0}, at_nodes=False)

        (pc,) = drawn(ax, PolyCollection)
        assert np.allclose(pc.get_array(), 3.0)

    with subtests.test("colors the faces of a 3D mesh with their nodal mean"):
        mesh_3d = bar_simu_3d.mesh
        ux = bar_simu_3d.get_result("ux")

        ax = viz.matplotlib.plot(bar_simu_3d, "ux", plot_mesh=True)

        (pc,) = drawn(ax, Poly3DCollection)
        assert pc.get_array().size == sum(
            group_elem.num_elements for group_elem in mesh_3d.get_list_group_elem(2)
        )
        expected = viz.matplotlib._node_to_element_values(mesh_3d, ux, 2)
        assert np.allclose(pc.get_array(), expected)

    with subtests.test("colors an inclined 2D mesh with element values"):
        inclined = construct_mesh(ElemType.QUAD4, num_cells=(2, 1))
        inclined.rotate(30, direction=(1, 0, 0))

        ax = viz.matplotlib.plot(
            inclined, np.arange(inclined.num_elements, dtype=float), at_nodes=False
        )

        (pc,) = drawn(ax, Poly3DCollection)
        assert np.allclose(pc.get_array(), np.arange(inclined.num_elements))

    with subtests.test("without result draws solid faces"):
        ax = viz.matplotlib.plot(mesh, color="red", plot_mesh=True)

        (pc,) = drawn(ax, PolyCollection)
        assert np.allclose(pc.get_facecolor(), colors.to_rgba("red"))
        assert pc.get_array() is None

    with subtests.test("alpha fades the faces but not the edges"):
        ax = viz.matplotlib.plot(mesh, color="red", alpha=0.3, plot_mesh=True)

        (pc,) = drawn(ax, PolyCollection)
        assert np.allclose(pc.get_facecolor()[:, 3], 0.3)
        assert np.allclose(pc.get_edgecolor()[:, 3], 1.0)

    with subtests.test("without result draws solid faces in 3D"):
        ax = viz.matplotlib.plot(bar_simu_3d.mesh, color="red")

        (pc,) = drawn(ax, Poly3DCollection)
        assert pc.get_array() is None

    with subtests.test("plot_mesh adds the element edges under a result"):
        ax = viz.matplotlib.plot(bar_simu, "ux", plot_mesh=True)

        (edges,) = drawn(ax, LineCollection)
        assert len(edges.get_segments()) == mesh.num_elements

    with subtests.test("plot_nodes marks every node"):
        ax = viz.matplotlib.plot(mesh, plot_nodes=True)

        (line,) = ax.lines
        assert np.allclose(line_points(line), mesh.coord[:, :2])

    for elem_type in ElemType.get_list_elem_type(1):
        with subtests.test("colors each segment of a 1D mesh", elem_type=elem_type):
            line_mesh = construct_mesh(elem_type, num_cells=3)

            ax = viz.matplotlib.plot(
                line_mesh,
                np.arange(line_mesh.num_elements, dtype=float),
                plot_mesh=True,
            )

            (pc,) = drawn(ax, LineCollection)
            assert np.allclose(pc.get_array(), np.arange(line_mesh.num_elements))
            assert len(ax.lines[0].get_xdata()) == line_mesh.num_nodes

    with subtests.test("marks the nodes of a 1D mesh lying in 3D"):
        line_mesh = construct_mesh(ElemType.SEG2, num_cells=4)
        line_mesh.rotate(45, direction=(0, 1, 0))

        ax = viz.matplotlib.plot(line_mesh, plot_mesh=True)

        assert ax.name == "3d"
        assert len(ax.lines[0].get_xdata()) == line_mesh.num_nodes

    for result, at_nodes, title in [
        ("Svm", True, r"$\sigma_{vm}$"),
        ("Exx", False, r"$\epsilon_{xx}^{e}$"),
        ("ux", True, "$ux$"),
    ]:
        with subtests.test("titles the figure after the result", result=result):
            ax = viz.matplotlib.plot(bar_simu, result, at_nodes=at_nodes)

            assert ax.get_title() == title

    with subtests.test("titles a damage phi with a colorbar reaching 1"):
        ax = viz.matplotlib.plot(phasefield_simu, "damage", at_nodes=False)

        (pc,) = drawn(ax, PolyCollection)
        assert ax.get_title() == r"$\phi^{e}$"
        assert pc.colorbar.ax.get_ylim()[1] >= 1

    with subtests.test("title replaces the result name"):
        ax = viz.matplotlib.plot(bar_simu, "Svm", title="stress")

        assert ax.get_title() == "stress"

    with subtests.test("a horizontal colorbar can sit close to the axes"):
        ax = viz.matplotlib.plot(
            bar_simu,
            "Svm",
            at_nodes=False,
            vertical_colorbar=False,
            colorbar_is_close=True,
        )

        (pc,) = drawn(ax, PolyCollection)
        assert pc.colorbar.orientation == "horizontal"

    with subtests.test("plot_colorbar False draws no colorbar"):
        ax = viz.matplotlib.plot(bar_simu, "Svm", at_nodes=False, plot_colorbar=False)

        (pc,) = drawn(ax, PolyCollection)
        assert pc.colorbar is None

    with subtests.test("show_grid shows the grid"):
        ax = viz.matplotlib.plot(mesh, show_grid=True)

        assert all(line.get_visible() for line in ax.get_xgridlines())

    with subtests.test("on 3D axes draws a 2D mesh in 3D"):
        ax = viz.matplotlib.init_axes(3)

        viz.matplotlib.plot(mesh, ax=ax)

        assert len(drawn(ax, Poly3DCollection)) == 1

    for result, filename in [("Svm", "Svm"), (None, "mesh")]:
        with subtests.test("folder saves the figure after the result", result=result):
            viz.matplotlib.plot(bar_simu, result, folder=str(tmp_path))

            assert (tmp_path / f"{filename}.pdf").is_file()

    with subtests.test("refuses lw"):
        with pytest.raises(ValueError, match="linewidth"):
            viz.matplotlib.plot(mesh, lw=2)

    with subtests.test("refuses every matplotlib spelling of its options"):
        options = inspect.signature(viz.matplotlib.plot).parameters
        for option, spellings in viz.matplotlib._KWARGS_ALIASES.items():
            assert option in options
            for spelling in spellings:
                with pytest.raises(
                    ValueError, match=f"'{spelling}' is set through '{option}'"
                ):
                    viz.matplotlib.plot(mesh, **{spelling: 1})

    with subtests.test("refuses the options spelled as before the rename"):
        for name in ("plotMesh", "nColors", "showGrid", "deformFactor", "nodeValues"):
            with pytest.raises((AttributeError, TypeError, ValueError)):
                viz.matplotlib.plot(mesh, **{name: 1})

    with subtests.test("forwards other kwargs to matplotlib"):
        ax = viz.matplotlib.plot(mesh, color="c", hatch="/")

        assert ax.collections[0].get_hatch() == "/"

    with subtests.test("bounds of four values fix a 2D view"):
        ax = viz.matplotlib.plot(mesh, bounds=(0, 1, 0, 0.5))

        assert ax.get_xlim() == (0, 1)
        assert ax.get_ylim() == (0, 0.5)

    with subtests.test("bounds of five values are refused"):
        with pytest.raises(ValueError, match="bounds"):
            viz.matplotlib.plot(mesh, bounds=(0, 1, 0, 1, 0))


def test_plot_mesh(
    bar_simu, bar_simu_3d, far_meshes, construct_mesh, tmp_path, subtests
):
    mesh = bar_simu.mesh

    for elem_type in (
        ElemType.get_list_elem_type(1)
        + ElemType.get_list_elem_type(2)
        + ElemType.get_list_elem_type(3)
    ):
        with subtests.test("draws one shape per element", elem_type=elem_type):
            elem_mesh = construct_mesh(elem_type)
            dim = 2 if elem_mesh.dim == 3 else elem_mesh.dim
            ne = sum(
                group_elem.num_elements
                for group_elem in elem_mesh.get_list_group_elem(dim)
            )

            ax = viz.matplotlib.plot_mesh(elem_mesh)

            assert n_drawn(ax.collections[0]) == ne

    with subtests.test("titles the figure with the mesh"):
        ax = viz.matplotlib.plot_mesh(mesh)

        assert ax.get_title() == str(mesh).replace("\n", ", ")

    with subtests.test("marks the nodes of a 1D mesh"):
        line_mesh = construct_mesh(ElemType.SEG2, num_cells=4)

        ax = viz.matplotlib.plot_mesh(line_mesh)

        assert np.allclose(line_points(ax.lines[0]), line_mesh.coord[:, :2])

    with subtests.test("draws the deformed mesh in red over the undeformed"):
        ux = bar_simu.get_result("ux")

        ax = viz.matplotlib.plot_mesh(bar_simu, deform_factor=10, plot_nodes=True)

        deformed, undeformed = drawn(ax, LineCollection)
        assert np.allclose(deformed.get_color(), colors.to_rgba("red"))
        x_def = np.concatenate(deformed.get_segments())[:, 0]
        x = np.concatenate(undeformed.get_segments())[:, 0]
        assert np.isclose(x.max(), L)
        assert np.isclose(x_def.max(), L + 10 * ux.max())
        nodes, nodes_def = ax.lines
        assert np.isclose(nodes_def.get_xdata().max(), L + 10 * ux.max())

    with subtests.test("draws a deformed 3D mesh in 3D"):
        ax = viz.matplotlib.plot_mesh(bar_simu_3d, deform_factor=10)

        assert ax.name == "3d"
        assert len(ax.collections) == 2

    with subtests.test("folder saves mesh.pdf"):
        viz.matplotlib.plot_mesh(mesh, folder=str(tmp_path))

        assert (tmp_path / "mesh.pdf").is_file()

    with subtests.test("the 3D view covers every mesh drawn"):
        mesh_big, mesh_small = far_meshes

        ax = viz.matplotlib.plot_mesh(mesh_big)
        viz.matplotlib.plot_mesh(mesh_small, ax=ax)

        xmin, xmax = ax.get_xlim()
        assert xmin <= 0 and xmax >= 21

    with subtests.test("bounds fix the 3D view"):
        ax = viz.matplotlib.plot_mesh(far_meshes[0], bounds=(0, 5, 0, 5, 0, 5))

        assert ax.get_xlim() == (0, 5)
        assert ax.get_zlim() == (0, 5)


def test__plot_obj(bar_simu):
    ax = viz.matplotlib._plot_obj(bar_simu, alpha=0.5)

    (pc,) = drawn(ax, PolyCollection)
    assert np.allclose(pc.get_facecolor(), colors.to_rgba("gray", 0.5))


def test_plot_nodes(bar_simu, far_meshes, subtests):
    mesh = bar_simu.mesh

    with subtests.test("marks each given node once"):
        nodes = mesh.get_nodes_where(lambda x, y, z: x == 0)

        ax = viz.matplotlib.plot_nodes(mesh, np.concatenate([nodes, nodes]))

        points = line_points(ax.lines[0])
        assert len(points) == len(nodes)
        assert np.allclose(points[:, 0], 0)

    with subtests.test("marks every node by default"):
        ax = viz.matplotlib.plot_nodes(mesh)

        assert np.allclose(line_points(ax.lines[0]), mesh.coord[:, :2])

    with subtests.test("show_id writes each node number"):
        ax = viz.matplotlib.plot_nodes(mesh, np.array([0, 3, 5]), show_id=True)

        assert sorted(texts(ax)) == ["0", "3", "5"]

    with subtests.test("marks the displaced nodes"):
        ux = bar_simu.get_result("ux")

        ax = viz.matplotlib.plot_nodes(bar_simu, deform_factor=10)

        assert np.isclose(ax.lines[0].get_xdata().max(), L + 10 * ux.max())

    with subtests.test("draws nothing for no node"):
        ax = viz.matplotlib.plot_nodes(mesh, [])

        assert len(ax.lines) == 0

    with subtests.test("on 3D axes marks the nodes in 3D"):
        ax = viz.matplotlib.init_axes(3)

        viz.matplotlib.plot_nodes(mesh, ax=ax)

        assert np.allclose(np.column_stack(ax.lines[0].get_data_3d()), mesh.coord)

    with subtests.test("the 3D view covers every mesh drawn"):
        mesh_big, mesh_small = far_meshes

        ax = viz.matplotlib.plot_mesh(mesh_big)
        viz.matplotlib.plot_nodes(mesh_small, ax=ax)

        xmin, xmax = ax.get_xlim()
        assert xmin <= 0 and xmax >= 21


def test_plot_elements(bar_simu, far_meshes, subtests):
    mesh = bar_simu.mesh

    with subtests.test("draws the elements made of the nodes"):
        # the first column of the 4 × 2 grid
        nodes = mesh.get_nodes_where(lambda x, y, z: x <= 1)

        ax = viz.matplotlib.plot_elements(mesh, nodes, show_id=True, plot_nodes=True)

        (pc,) = drawn(ax, PolyCollection)
        assert len(pc.get_paths()) == 2
        assert len(ax.texts) == 2
        assert np.allclose(ax.lines[0].get_xdata().max(), 1)

    with subtests.test("dim_elem 1 draws the edges"):
        ax = viz.matplotlib.plot_elements(mesh, dim_elem=1)

        (lines,) = drawn(ax, LineCollection)
        assert len(lines.get_segments()) == mesh.get_list_group_elem(1)[0].num_elements

    with subtests.test("returns None without elements of that dimension"):
        assert viz.matplotlib.plot_elements(mesh, dim_elem=3) is None

    with subtests.test("draws nothing when no element is made of the nodes"):
        nodes_right = mesh.get_nodes_where(lambda x, y, z: x == L)

        ax = viz.matplotlib.plot_elements(mesh, nodes_right)

        assert len(ax.collections) == 0

    with subtests.test("the 3D view covers every mesh drawn"):
        mesh_big, mesh_small = far_meshes

        ax = viz.matplotlib.plot_mesh(mesh_big)
        viz.matplotlib.plot_elements(mesh_small, ax=ax)

        xmin, xmax = ax.get_xlim()
        assert xmin <= 0 and xmax >= 21


def test_plot_boundary_conditions(
    bar_simu,
    bar_simu_3d,
    elastic_p2,
    heat_simu,
    frame_simu,
    beam_3d_simu,
    subtests,
):
    mesh = bar_simu.mesh

    with subtests.test("draws the nodes a space adds"):
        simu = elastic_p2
        U = simu.U
        space_mesh = simu.mesh
        nodes_left = space_mesh.get_nodes_where(lambda x, y, z: x == 0, problem_type=U)
        nodes_right = space_mesh.get_nodes_where(lambda x, y, z: x == 1, problem_type=U)
        simu.add_dirichlet(nodes_left, [0.1, 0], ["x", "y"])
        simu.add_dirichlet(nodes_right, [0, 0], ["x", "y"])
        space = space_mesh._get_function_space(U)
        u_n = np.zeros((space.num_nodes, 2))
        u_n[:, 0] = 0.1 * (1 - space.coord[:, 0])
        simu._set_dofs_values(U, u_n.ravel())

        ax = viz.matplotlib.plot_boundary_conditions(simu)
        (ends,) = arrow_ends(ax)
        assert np.allclose(ends[:, 0], 0)
        assert sorted(ends[:, 1].tolist()) == [0, 0.5, 1]

        # each moves by its own displacement, the mid node too
        ax = viz.matplotlib.plot_boundary_conditions(simu, deform_factor=2.0)
        (ends,) = arrow_ends(ax)
        assert np.allclose(ends[:, 0], 0.2)
        assert sorted(ends[:, 1].tolist()) == [0, 0.5, 1]

    with subtests.test("marks each condition by its direction"):
        nodes_left = mesh.get_nodes_where(lambda x, y, z: x == 0)
        nodes_right = mesh.get_nodes_where(lambda x, y, z: x == L)
        nodes_top = mesh.get_nodes_where(lambda x, y, z: y == H)
        nodes_bottom = mesh.get_nodes_where(lambda x, y, z: y == 0)
        bar_simu.reset_bc()
        bar_simu.add_dirichlet(nodes_left, [0, 0], ["x", "y"], description="clamp")
        bar_simu.add_point_load(nodes_right, [-1], ["x"], description="left")
        bar_simu.add_point_load(nodes_right, [1], ["x"], description="right")
        bar_simu.add_point_load(nodes_top, [-1], ["y"], description="down")
        bar_simu.add_point_load(nodes_bottom, [1], ["y"], description="up")

        ax = viz.matplotlib.plot_boundary_conditions(bar_simu)

        assert markers(ax) == {
            "Dirichlet clamp [x, y]": "X",
            "Neumann left [x]": "<",
            "Neumann right [x]": ">",
            "Neumann down [y]": "v",
            "Neumann up [y]": "^",
        }
        assert [t.get_text() for t in ax.get_legend().get_texts()] == list(markers(ax))

    with subtests.test("marks z and 3D conditions"):
        mesh_3d = bar_simu_3d.mesh
        nodes_left = mesh_3d.get_nodes_where(lambda x, y, z: x == 0)
        nodes_right = mesh_3d.get_nodes_where(lambda x, y, z: x == L)
        bar_simu_3d.reset_bc()
        bar_simu_3d.add_dirichlet(
            nodes_left, [0, 0, 0], ["x", "y", "z"], description="a"
        )
        bar_simu_3d.add_point_load(nodes_right, [1], ["z"], description="b")

        ax = viz.matplotlib.plot_boundary_conditions(bar_simu_3d)

        assert markers(ax) == {"Dirichlet a [x, y, z]": "s", "Neumann b [z]": "d"}

    with subtests.test("draws one arrow for a load on every node"):
        bar_simu.reset_bc()
        bar_simu.add_volume_load(mesh.nodes, [1], ["y"])

        ax = viz.matplotlib.plot_boundary_conditions(bar_simu, alpha=0.5)

        (ends,) = arrow_ends(ax)
        assert np.allclose(ends, [[L / 2, H / 2]])
        assert len(drawn(ax, PolyCollection)) == 1

    with subtests.test("marks a temperature with a dot"):
        nodes_left = heat_simu.mesh.get_nodes_where(lambda x, y, z: x == 0)
        heat_simu.add_dirichlet(nodes_left, [1.0], ["t"], description="hot")

        ax = viz.matplotlib.plot_boundary_conditions(heat_simu)

        assert markers(ax) == {"Dirichlet hot [t]": "o"}

    with subtests.test("marks a beam connection with a dot"):
        ax = viz.matplotlib.plot_boundary_conditions(frame_simu)

        assert markers(ax)["Connection Hinged [x, y]"] == "o"

    with subtests.test("draws the z load of a 3D beam in a plane"):
        # planar geometry, 3D axes
        beam_mesh = beam_3d_simu.mesh
        beam_3d_simu.add_point_load(
            beam_mesh.get_nodes_point((0, 2)), [-1.0, 1.0], ["y", "z"]
        )

        ax = viz.matplotlib.plot_boundary_conditions(beam_3d_simu)

        assert ax.name == "3d"
        arrows = np.asarray(ax.collections[-1]._segments3d)
        assert np.ptp(arrows[..., 2]) > 0


def test_plot_geoms(geoms, subtests):
    for geom in (
        geoms.slanted,
        geoms.rectangle,
        geoms.big_circle,
        geoms.arc_3d,
        geoms.rounded,
        geoms.rounded.get_contour(),
    ):
        with subtests.test("draws on the given axes", geom=type(geom).__name__):
            ax = viz.matplotlib.plot_geoms(geom)
            num_lines = len(ax.lines)

            moved = geom.translate(10, copy=True)
            assert viz.matplotlib.plot_geoms(moved, ax=ax) is ax
            assert len(ax.lines) > num_lines

    with subtests.test("label replaces each name"):
        ax = viz.matplotlib.plot_geoms(
            [geoms.line, geoms.circle], label="geom", plot_points=False
        )

        assert [line.get_label() for line in ax.lines] == ["geom", "geom"]

    with subtests.test("skips points"):
        ax = viz.matplotlib.plot_geoms(geoms.point, plot_legend=False)

        assert ax.name == "rectilinear"
        assert len(ax.lines) == 0

    with subtests.test("out of plane opens 3D axes"):
        ax = viz.matplotlib.plot_geoms(geoms.line_3d)

        assert ax.name == "3d"


def test_plot_tags(bar_simu, construct_mesh, untagged, tmp_path, subtests):
    for elem_type in (ElemType.QUAD4, ElemType.HEXA8):
        with subtests.test("writes each tag", elem_type=elem_type):
            mesh = construct_mesh(elem_type)

            ax = viz.matplotlib.plot_tags(mesh, dim_elems=list(range(mesh.dim + 1)))

            assert sorted(texts(ax)) == sorted(element_tag_names(mesh))

    with subtests.test("use_color_cycler colors the surfaces from tab10"):
        mesh = construct_mesh(ElemType.QUAD4, num_cells=(2, 1))

        ax = viz.matplotlib.plot_tags(mesh, use_color_cycler=True, show_id=False)

        surfaces = [pc for pc in drawn(ax, PolyCollection) if pc.get_label() == "S0"]
        tab10 = [colors.to_rgb(c) for c in plt.get_cmap("tab10").colors]
        assert tuple(surfaces[0].get_facecolor()[0][:3]) in tab10
        assert len(ax.texts) == 0

    with subtests.test("returns None without element tags"):
        assert viz.matplotlib.plot_tags(untagged(bar_simu.mesh)) is None

    with subtests.test("folder saves geom.pdf"):
        viz.matplotlib.plot_tags(bar_simu.mesh, folder=str(tmp_path))

        assert (tmp_path / "geom.pdf").is_file()


def test_plot_energy(bar_simu, heat_simu, moved_on, tmp_path, subtests):
    with subtests.test("draws the energy of each saved iteration"):
        energies = []
        for i in range(bar_simu.num_iterations):
            bar_simu.set_iter(i)
            energies.extend(bar_simu.get_results_dict_energy().values())
        bar_simu.set_iter(-1)

        viz.matplotlib.plot_energy(bar_simu, plot_sol_max=False)

        (ax,) = plt.gcf().axes
        assert np.allclose(ax.lines[0].get_ydata(), energies)
        assert ax.get_xlabel() == "iter"

    with subtests.test("num_samples caps the iterations drawn"):
        viz.matplotlib.plot_energy(bar_simu, plot_sol_max=False, num_samples=2)

        (ax,) = plt.gcf().axes
        assert list(ax.lines[0].get_xdata()) == [0, 2]

    with subtests.test("adds the max solution and the load"):
        load = np.array([10.0, 20.0, 30.0])
        displacement = np.array([0.1, 0.2, 0.3])

        viz.matplotlib.plot_energy(bar_simu, load, displacement, folder=str(tmp_path))

        ax_energy, ax_sol_max, ax_load = plt.gcf().axes
        assert np.allclose(ax_energy.lines[0].get_xdata(), displacement)
        assert np.allclose(ax_load.lines[0].get_ydata(), load * 1e-3)
        assert (tmp_path / "Energy.pdf").is_file()

    with subtests.test("leaves the simulation where it is"):
        simu = moved_on(bar_simu)
        live = live_state(simu)

        viz.matplotlib.plot_energy(simu)

        assert_same_state(live_state(simu), live)

    with subtests.test("draws nothing for a simulation without energy"):
        plt.close("all")

        viz.matplotlib.plot_energy(heat_simu)

        assert plt.get_fignums() == []


def test_plot_iter_summary(phasefield_simu, bar_simu, tmp_path, subtests):
    with subtests.test("draws one graph per summary value"):
        iterations, list_label_values = phasefield_simu.get_results_iter_summary()

        viz.matplotlib.plot_iter_summary(phasefield_simu, folder=str(tmp_path))

        axs = plt.gcf().axes
        assert [ax.get_ylabel() for ax in axs] == [lv[0] for lv in list_label_values]
        for ax, (_, values) in zip(axs, list_label_values):
            assert np.allclose(ax.lines[0].get_ydata(), values)
        assert (tmp_path / "resumeConvergence.pdf").is_file()

    with subtests.test("keeps the iterations between iter_min and iter_max"):
        viz.matplotlib.plot_iter_summary(phasefield_simu, iter_min=1, iter_max=1)

        assert list(plt.gcf().axes[0].lines[0].get_xdata()) == [1]

    with subtests.test("draws nothing without a summary"):
        plt.close("all")

        viz.matplotlib.plot_iter_summary(bar_simu)

        assert plt.get_fignums() == []


def test_plot_tic_history(tic_history, tmp_path, subtests):
    with subtests.test("draws one bar per category"):
        viz.matplotlib.plot_tic_history(str(tmp_path))

        (ax,) = plt.gcf().axes
        assert sorted(c.get_label() for c in ax.containers) == ["Assembly", "Solve"]
        assert (tmp_path / "TicTac_Summary.pdf").is_file()

    with subtests.test("details adds a figure per category with subcategories"):
        plt.close("all")

        viz.matplotlib.plot_tic_history(str(tmp_path), details=True)

        assert len(plt.get_fignums()) == 2
        assert len(list(tmp_path.glob("TicTac*_Assembly.pdf"))) == 1

    with subtests.test("draws nothing without history"):
        plt.close("all")
        Tic.clear()

        viz.matplotlib.plot_tic_history()

        assert plt.get_fignums() == []


def test__plot_bar():
    ax = plt.subplots()[1]

    viz.matplotlib._plot_bar(ax, ["long", "short"], [1.0, 0.1], [2, 1], "times")

    assert [p.get_width() for p in ax.patches] == [1.0, 0.1]
    long, short = ax.texts
    assert "(2 x " in long.get_text() and long.get_color() == "white"
    assert "(2 x " not in short.get_text() and short.get_color() == "black"
    assert ax.get_title() == "times"


@pytest.mark.filterwarnings("ignore:FigureCanvasAgg is non-interactive")
def test_create_movie_simu(bar_simu, monkeypatch, tmp_path, subtests):
    with subtests.test("writes one frame per iteration up to num_samples"):
        viz.matplotlib.create_movie_simu(
            bar_simu, "ux", str(tmp_path), "ux.gif", num_samples=2, plot_mesh=True
        )

        with Image.open(tmp_path / "ux.gif") as gif:
            assert gif.n_frames == 2
            assert gif.info["duration"] == 100  # 10 fps

    with subtests.test("needs a simulation"):
        folder = tmp_path / "mesh"

        viz.matplotlib.create_movie_simu(bar_simu.mesh, "ux", str(folder))

        assert not folder.exists() or list(folder.iterdir()) == []

    with subtests.test("needs the gathered simulation"):
        # rank 0 alone reading a partitioned simulation's results would hang on their collectives
        monkeypatch.setattr(type(bar_simu), "is_gathered", property(lambda self: False))

        with pytest.raises(ValueError, match="_gather"):
            viz.matplotlib.create_movie_simu(bar_simu, "Svm", str(tmp_path))


def test_create_movie_func(tmp_path):
    calls = []

    def func(fig, i):
        calls.append(i)
        assert len(fig.axes) == 1
        fig.axes[0].plot([0, i])

    viz.matplotlib.create_movie_func(func, 3, str(tmp_path), "f.gif", fps=5, show=False)

    assert calls == [0, 1, 2]
    with Image.open(tmp_path / "f.gif") as gif:
        assert gif.n_frames == 3
        assert gif.info["duration"] == 200


def test_save_fig(tmp_path, monkeypatch, subtests):
    with subtests.test("strips the characters a filename cannot hold"):
        plt.plot([0, 1])

        viz.matplotlib.save_fig(str(tmp_path), ' a:b?"c. ', extension="png")

        assert [p.name for p in tmp_path.iterdir()] == ["abc.png"]

    with subtests.test("without folder saves nothing"):
        folder = tmp_path / "cwd"
        folder.mkdir()
        monkeypatch.chdir(folder)
        plt.plot([0, 1])

        viz.matplotlib.save_fig("", "figure")

        assert list(folder.iterdir()) == []


def test__get_list_surfaces(construct_mesh):
    mesh = construct_mesh(ElemType.PRISM6)

    list_surfaces = viz.matplotlib._get_list_surfaces(mesh, 2)

    tri, quad = list_surfaces
    assert len(tri) == len(quad) == 5
    assert tri[-1] == tri[0]


def test__remove_colorbar(bar_simu):
    ax = viz.matplotlib.plot(bar_simu, "Svm", at_nodes=False)
    assert len(ax.figure.axes) == 2

    viz.matplotlib._remove_colorbar(ax)

    assert len(ax.figure.axes) == 1


def test_init_axes(subtests):
    with subtests.test("opens axes of the dimension"):
        names = [viz.matplotlib.init_axes(dim).name for dim in (1, 2, 3)]

        assert names == ["rectilinear", "rectilinear", "3d"]

    with subtests.test("orients 3D axes"):
        ax = viz.matplotlib.init_axes(3, elev=30, azim=45)

        assert (ax.elev, ax.azim) == (30, 45)

    with subtests.test("refuses a fourth dimension"):
        with pytest.raises(ValueError):
            viz.matplotlib.init_axes(4)


def test__set_axis_equal_3d():
    ax = viz.matplotlib.init_axes(3)
    coord = np.array([[0, 0, 0], [2, 1, 4]], dtype=float)

    viz.matplotlib._set_axis_equal_3d(ax, coord)

    half = 0.55 * 4
    assert np.allclose(ax.get_xlim(), (1 - half, 1 + half))
    assert np.allclose(ax.get_ylim(), (0.5 - half, 0.5 + half))
    assert np.allclose(ax.get_zlim(), (2 - half, 2 + half))


def test__fit_view(subtests):
    with subtests.test("keeps every 3D point drawn in view"):
        ax = viz.matplotlib.init_axes(3)

        viz.matplotlib._fit_view(ax, np.array([[0.0, 0, 0], [1, 1, 1]]))
        viz.matplotlib._fit_view(ax, np.array([[9.0, 9, 9], [10, 10, 10]]))

        xmin, xmax = ax.get_xlim()
        assert xmin <= 0 and xmax >= 10

    with subtests.test("bounds fix the view"):
        ax = viz.matplotlib.init_axes(2)

        viz.matplotlib._fit_view(ax, np.zeros((1, 3)), bounds=(-1, 1, -2, 2))

        assert ax.get_xlim() == (-1, 1) and ax.get_ylim() == (-2, 2)

    with subtests.test("frames 2D axes on what they hold"):
        ax = viz.matplotlib.init_axes(2)
        ax.plot([0, 4], [0, 1])

        viz.matplotlib._fit_view(ax, np.zeros((1, 3)))

        xmin, xmax = ax.get_xlim()
        assert xmin <= 0 and xmax >= 4


def test__annotate():
    ax = viz.matplotlib.init_axes(2)
    ax.plot([0, 1], label="line")

    viz.matplotlib._annotate(ax, np.zeros((1, 3)), "title", True, None, True)

    assert ax.get_title() == "title"
    assert all(line.get_visible() for line in ax.get_xgridlines())
    assert ax.get_legend() is not None

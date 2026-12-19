"""One PRISM18 mesh drawn as its element groups, side by side, highest dimension first."""

import numpy as np

from easyfea import geoms, viz, ElemType

L = 1
h = 0.7
b = 0.5
domain = geoms.Rectangle((0, 0), (L, h), h / 3)
mesh = domain.create_mesh_extrusion(
    [],
    (0, 0, b),
    [2],
    ElemType.PRISM18,
    is_organised=True,
)

angle = np.radians(20)
step = 1.35 * L * np.array([np.cos(angle), np.sin(angle), 0])
list_group_elem = sorted(
    [group for dim in range(mesh.dim + 1) for group in mesh.get_list_group_elem(dim)],
    key=lambda group: -group.dim,
)
plotter = None
for i, group in enumerate(list_group_elem):
    color = viz.pyvista.tab10_colors[i]
    copy = mesh.copy()
    copy.translate(*(step * i))
    plotter = viz.pyvista.plot(
        copy.get_group_elem(group.elem_type),
        color=color,
        plot_mesh=True,
        edgecolor="k",
        linewidth=4 if group.dim == 1 else None,
        node_size=20 if group.dim == 0 else None,
        plot_nodes=group.dim == 0,
        plotter=plotter,
    )
    plotter.add_point_labels(
        np.array([step * i + (L / 2, -0.4 * h, -0.4 * b)]),
        [str(group.elem_type)],
        text_color=color,
        font_size=44,
        shape=None,
        show_points=False,
        always_visible=True,
        justification_horizontal="center",
        justification_vertical="top",
        name=str(group.elem_type),
    )
center = 1.5 * step + (L / 2, h / 2, b / 2)
plotter.camera_position = [center + (0, -6, 7), center, (0, 0, 1)]
plotter.camera.azimuth = 20
plotter.enable_parallel_projection()
plotter.hide_axes()
plotter.window_size = [1600, 420]
plotter.reset_camera()
plotter.camera.zoom(3.0)
plotter.show(jupyter_backend="static")

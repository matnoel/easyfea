# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
mesh12
======

Meshing of a part designed by cad software.
"""

from easyfea import paths, terminal, viz, ElemType, Mesher

if __name__ == "__main__":
    terminal.clear()

    parts_dir = paths.join(paths.dirname(), "parts")

    # An igs file will provide a contour mesh only.
    for file, elem_type in [
        ("beam.stp", ElemType.TETRA4),
        ("beam.igs", ElemType.TETRA10),
    ]:
        mesh = Mesher().create_mesh_from_part(
            paths.join(parts_dir, file),
            3,
            13 / 5,
            elem_type,
        )

        plotter = viz.pyvista.plot_mesh(mesh)
        plotter.add_title(file)
        plotter.show()

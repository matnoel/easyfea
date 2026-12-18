# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.


"""
dic1
====

Performs digital image correlation analyses on images obtained experimentally in this scientific article: https://univ-eiffel.hal.science/hal-05115523.

The images were downloaded from `Recherche Data Gouv <https://doi.org/10.57745/NGOKFP>`_ and are distributed under the `Etalab Open License 2.0 <https://spdx.org/licenses/etalab-2.0.html>`_. For further details, see the `DATA_LICENSE.md <https://gitlab.univ-eiffel.fr/collaboration-msme-fcba/spruce-params/-/blob/V5.1/DATA_LICENSE.md?ref_type=tags>`_ file.

Further implementation details are available in my `PhD thesis <https://hal.univ-lorraine.fr/MSME_MECA/tel-04866760v1>`_ (Section 2, Chapter 2, written in French).
"""

import os

# sphinx_gallery_thumbnail_number = -2

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image  # matplotlib dependency

from easyfea import paths, models, simulations, viz
from easyfea.geoms import Circle, Rectangle
from easyfea.inverse import dic


def plot(
    simu: simulations.mechanics.Elastic,
    result: str,
    img=None,
    title="",
    plot_mesh=True,
):
    ax = viz.matplotlib.init_axes()
    if img is not None:
        ax.imshow(img, cmap="gray")
    viz.matplotlib.plot(
        simu,
        result,
        title=title,
        plot_mesh=plot_mesh,
        ax=ax,
    )


if __name__ == "__main__":
    # ----------------------------------------------
    # Config
    # ----------------------------------------------

    use_regularization = True

    images_dir = paths.join(paths.dirname(), "_images1")

    # ----------------------------------------------
    # Load images
    # ----------------------------------------------

    images = [
        paths.join(images_dir, image)
        for image in sorted(os.listdir(images_dir))
        if image.endswith(".png")
    ]

    img_ref = np.asarray(Image.open(images[0]), dtype=int)

    ax = viz.matplotlib.init_axes()
    ax.imshow(img_ref, cmap="gray")

    # ----------------------------------------------
    # Create Mesh
    # ----------------------------------------------

    img_scale = 0.11479591836734694  # mm/px

    x0, y0 = 35, 25
    x1, y1 = 423, 814
    mesh_size = (x1 - x0) / 6
    contour = Rectangle((x0, y0), (x1, y1), mesh_size)
    viz.matplotlib.plot_geoms(contour, ax=ax)

    x_c, y_c, radius = dic.DIC.get_circle(img_ref, 30.0, [(150, 350), (350, 500)])
    circle = Circle((x_c, y_c), 2 * radius, mesh_size)
    viz.matplotlib.plot_geoms(circle, ax=ax)

    mesh = contour.create_mesh_2d([circle])

    viz.matplotlib.plot_mesh(mesh, alpha=0, edgecolor="black", ax=ax)
    ax.legend()

    # ----------------------------------------------
    # Conduct DIC analyses
    # ----------------------------------------------

    lr = int(np.sqrt(0.25) * 8 * mesh_size) if use_regularization else 0
    dic_simu = dic.DIC(mesh, img_ref, lr, verbosity=True)

    # Generate an elastic simulation to streamline the visualization of results.
    simu = simulations.mechanics.Elastic(
        mesh,
        models.mechanics.elastic.Isotropic(E=1, v=0.3, is_plane_strain=False),
    )

    for image in images[1:]:
        img_str = image.removeprefix(images_dir)
        print(f"\n {img_str}")
        img = np.asarray(Image.open(image), dtype=int)

        u = dic_simu.solve(img)

        simu._set_dofs_values(simu.field, u * img_scale)
        simu.save_iter()

        if image == images[-1]:
            plot(simu, "ux", img, f"{img_str} ux")
            plot(simu, "uy", img, f"{img_str} uy")
            plot(simu, "Exx", img, f"{img_str} Exx")

    plt.show()

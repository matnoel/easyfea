# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
k_means
=======

KMeans using scikit-learn according to https://www.youtube.com/watch?v=i-gxm_ofjBo.
"""

# sphinx_gallery_thumbnail_number = 2

import matplotlib.pyplot as plt
import numpy as np

try:
    import sklearn  # noqa: F401
except ModuleNotFoundError as err:
    raise Exception("sklearn must be installed!") from err

from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import silhouette_score

from easyfea import terminal, viz

if __name__ == "__main__":
    terminal.clear()

    N = 1000
    K = 5

    data = make_blobs(N, 2, centers=K, cluster_std=1, random_state=101)[0]

    kmeans = KMeans(K, n_init="auto")
    clusters = kmeans.fit_predict(data)

    ax = viz.matplotlib.init_axes()
    ax.plot(*data.T, "bo")
    ax.set_title("data")

    ax_c = viz.matplotlib.init_axes()
    for k in range(K):
        idx = np.where(clusters == k)
        ax_c.plot(*data[idx].T, "o")
        ax_c.plot(*kmeans.cluster_centers_[k], ls="", marker="+", c="black", zorder=10)

    sil_score = []
    sse = []
    array_k = np.arange(2, 20)

    for k in array_k:
        kmeans = KMeans(k, n_init="auto")
        clusters = kmeans.fit_predict(data)
        sse.append(kmeans.inertia_)
        sil_score.append(silhouette_score(data, clusters))

    ax_sse = viz.matplotlib.init_axes()
    ax_sse.plot(array_k, sse)
    ax_sse.set_title("sse")

    ax_sil = viz.matplotlib.init_axes()
    ax_sil.plot(array_k, sil_score)
    ax_sil.set_title("silhouette score")

    plt.show()

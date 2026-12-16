# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import pytest
import numpy as np

from easyfea.fem import _kelvin_mandel
from easyfea.fem._fearray import FeArray


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_expand_vector_is_the_inverse_of_reduce_vector(dim: int):
    idx = _kelvin_mandel.IDX[dim]
    x = np.random.default_rng(dim).standard_normal((4, 3, idx.size))

    x6 = _kelvin_mandel.expand_vector(x, dim)

    assert x6.shape == (4, 3, 6)
    assert np.array_equal(_kelvin_mandel.reduce_vector(x6, dim), x)
    assert not np.any(np.delete(x6, idx, axis=-1))


def test_expand_vector_keeps_a_fe_array():
    x = FeArray.asfearray(np.ones((4, 3, 3)))
    assert isinstance(_kelvin_mandel.expand_vector(x, 2), FeArray)


@pytest.mark.parametrize("dim", [2, 3])
def test_compute_eigen_values_vectors_projectors_rebuild_the_tensor(dim: int):
    rng = np.random.default_rng(dim)
    A = rng.standard_normal((4, 5, dim, dim))
    A = A + np.swapaxes(A, -1, -2)
    a = FeArray.asfearray(_kelvin_mandel.matrix_to_vector(A))

    eigs, list_m, _ = _kelvin_mandel.compute_eigen_values_vectors_projectors(
        a, verif=True
    )

    identity = np.array([1.0] * dim + [0.0] * (a.shape[-1] - dim))
    rebuilt = sum(eigs[..., i, None] * m for i, m in enumerate(list_m))
    np.testing.assert_allclose(np.asarray(rebuilt), np.asarray(a), atol=1e-12)
    np.testing.assert_allclose(
        np.asarray(sum(list_m)), np.broadcast_to(identity, a.shape), atol=1e-12
    )

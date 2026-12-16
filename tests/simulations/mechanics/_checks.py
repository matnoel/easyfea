# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Checks the mechanics simulation tests share: results of a simulation on its elements, affine and uniaxial states, incompressibility. Builds no mesh and no simulation."""

import numpy as np
from scipy import linalg, sparse

from easyfea.fem import FeArray, MatrixType

from tests._checks import affine


def scatter(
    A_e: np.ndarray, rows_e: np.ndarray, cols_e: np.ndarray, shape: tuple[int, int]
) -> sparse.csr_matrix:
    """Element matrices (ne, nRows, nCols) summed at their global rows and columns."""
    rows = np.repeat(rows_e, cols_e.shape[1], axis=1).ravel()
    cols = np.tile(cols_e, (1, rows_e.shape[1])).ravel()
    return sparse.csr_matrix((np.ravel(A_e), (rows, cols)), shape=shape)


def bar_stress(E: float, L: float, ud: float) -> float:
    """Uniform σxx of that bar; every other stress component is zero."""
    return E * ud / L


GRAD = np.array([[0.010, 0.004], [0.002, -0.006]])
"""In-plane displacement gradient: tension along x, compression along y, shear."""


STRESS_NAMES = ("Sxx", "Syy", "Szz", "Sxy", "Svm")


STRAIN_NAMES = ("Exx", "Eyy", "Ezz", "Exy", "Evm")


def component(
    field, mesh, index: int, matrix_type: MatrixType = MatrixType.RIGI
) -> np.ndarray:
    """Component `index` at every quadrature point, after checking `field` is {group_elem: FeArray} over the mesh's groups, one entry per group even for one."""
    groups = mesh.get_list_group_elem()
    assert isinstance(field, dict) and list(field) == groups
    for group_elem, field_e_q in field.items():
        assert isinstance(field_e_q, FeArray)
        nq = group_elem.get_quadrature(matrix_type).num_quadrature_points
        assert field_e_q.shape[:2] == (group_elem.num_elements, nq)
    return np.concatenate([np.ravel(f[..., index]) for f in field.values()])


def affine_u(coord: np.ndarray, dim: int, grad: np.ndarray = GRAD) -> np.ndarray:
    """``u = grad · x`` in plane, uz = 0: a plane strain state in 3D."""
    grad3 = np.zeros((3, 3))
    grad3[:2, :2] = grad
    return affine(coord, grad3[:dim, :dim])


def result_e(simu, result: str) -> np.ndarray:
    """`result` of `simu` at the elements."""
    return np.asarray(simu.get_result(result, at_nodes=False))


def assert_same_results(simu_2d, simu_3d, names, rtol: float = 1e-10) -> None:
    """``names[0]`` the whole tensor, which scales the tolerance."""
    scale = np.abs(result_e(simu_3d, names[0])).max()
    for name in names:
        error = np.abs(result_e(simu_2d, name) - result_e(simu_3d, name)).max()
        assert error <= rtol * scale, name


def uniaxial_stretch(dim: int, stretch: float, K: float) -> tuple[float, float, float]:
    """Transverse stretch, pressure and S_xx of the free uniaxial state of a NeoHookean (K = mu / 2) stretched by `stretch` along x, S_yy = 0."""
    t = 1 / stretch if dim == 2 else stretch**-0.5
    I1 = stretch**2 + t**2 + (1 if dim == 2 else t**2)
    p = 2 * K * (t**2 - I1 / 3)
    Sxx = 2 * K * (1 - I1 / 3 * stretch**-2) - p * stretch**-2
    return t, p, Sxx


def uniaxial_stretch_u(
    coord: np.ndarray, dim: int, stretch: float, K: float
) -> np.ndarray:
    """u at `coord` of that free uniaxial state, whatever the law: fixed by J = 1 and the symmetry."""
    coord = coord[:, :dim]
    expected = (uniaxial_stretch(dim, stretch, K)[0] - 1) * coord
    expected[:, 0] = (stretch - 1) * coord[:, 0]
    return expected.ravel()


def inf_sup_beta(
    B: sparse.csr_matrix, K: sparse.csr_matrix, M: sparse.csr_matrix, free: np.ndarray
) -> tuple[float, int]:
    """beta_h = sqrt(first non-zero eigenvalue of B K^-1 B^T against M_p) on the free u DOFs, and the number of zero eigenvalues."""
    B_free = B[:, free].toarray()
    S = B_free @ linalg.solve(K[free][:, free].toarray(), B_free.T, assume_a="sym")
    eigenvalues = linalg.eigh(S, M.toarray(), eigvals_only=True)
    zeros = int((eigenvalues < 1e-8 * eigenvalues.max()).sum())
    return float(np.sqrt(eigenvalues[zeros])), zeros


def green_lagrange_xx(strain: float) -> float:
    """Green-Lagrange Exx of a stretch `strain` along x, its only non-zero component."""
    return strain + strain**2 / 2

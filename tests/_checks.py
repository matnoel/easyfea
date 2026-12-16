# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Plain computations and assertions the tests share: errors, finite-difference tangent checks, Kelvin–Mandel, closed forms, owned and held rows, the signature check. Builds no mesh and no simulation."""

import inspect
from typing import Callable, NamedTuple

import numpy as np
from scipy import linalg, sparse

from easyfea.fem import FeArray, MatrixType, _GroupElem
from easyfea.utilities import mpi

Field = Callable[[np.ndarray], np.ndarray]


# --- numerics ---


def rel_error(actual, expected, scale: float | None = None) -> float:
    """Largest |actual - expected| over `scale` (default: largest |expected|); pass `scale` where `expected` may vanish. Shapes must match unless `expected` is a scalar."""
    actual, expected = np.asarray(actual), np.asarray(expected)
    assert expected.ndim == 0 or actual.shape == expected.shape, (
        f"shape {actual.shape} != expected {expected.shape}"
    )
    if scale is None:
        scale = float(np.abs(expected).max())
    return float(np.abs(actual - expected).max() / scale)


FD_TOL = 1e-6
"""Relative tolerance of every finite-difference tangent check."""


def assert_tangent_matches_fd(
    residual: Callable[[np.ndarray], np.ndarray],
    u: np.ndarray,
    tangent: np.ndarray,
    assembly: np.ndarray,
    tol: float = FD_TOL,
) -> None:
    """`tangent` (ne, ndof, ndof) is ∂residual/∂u by central differences, to `tol`; `residual(u)` gives (ne, ndof), `assembly` (ne, ndof) the global dof of each element column."""
    eps = 1e-6
    fd = np.zeros_like(tangent, dtype=float)
    for dof in np.unique(assembly):
        du = np.zeros_like(u, dtype=float)
        du[dof] = eps
        diff = (residual(u + du) - residual(u - du)) / (2 * eps)
        for e, j in zip(*np.nonzero(assembly == dof)):
            fd[e, :, j] = diff[e]
    assert rel_error(tangent, fd) < tol


G3 = np.array([[0.1, 0.2, -0.05], [0.03, -0.1, 0.07], [0.02, 0.05, 0.15]])
"""A full, non-symmetric displacement gradient: no strain component vanishes."""

H3 = np.array([[0.3, -0.1, 0.2], [0.4, 0.1, -0.2], [-0.1, 0.25, 0.05]])
"""A second one, for virtual displacements and velocities."""

R2 = np.sqrt(2)

_PAIRS = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]
_KEEP = {1: [0], 2: [0, 1, 5], 3: [0, 1, 2, 3, 4, 5]}


def mandel(A, dim: int | None = None) -> np.ndarray:
    """Kelvin–Mandel `[xx, yy, zz, √2 yz, √2 xz, √2 xy]` of the symmetric part of a (…, n, n) `A`, its `dim` components (`n` by default); written apart from `easyfea.fem` so it can check it."""
    A = np.asarray(A, dtype=float)
    n = A.shape[-1]
    S = np.zeros((*A.shape[:-2], 3, 3))
    S[..., :n, :n] = (A + np.swapaxes(A, -1, -2)) / 2
    vector = np.stack([(1 if i == j else R2) * S[..., i, j] for i, j in _PAIRS], -1)
    return vector[..., _KEEP[dim or n]]


def unmandel(vector) -> np.ndarray:
    """Inverse of `mandel`: a (…, 1), (…, 3) or (…, 6) vector → its symmetric (…, 3, 3), zero out of plane."""
    vector = np.asarray(vector, dtype=float)
    dim = {1: 1, 3: 2, 6: 3}[vector.shape[-1]]
    S = np.zeros((*vector.shape[:-1], 3, 3))
    for k, a in enumerate(_KEEP[dim]):
        i, j = _PAIRS[a]
        S[..., i, j] = S[..., j, i] = vector[..., k] / (1 if i == j else R2)
    return S


def isotropic_stiffness(dim: int = 3) -> np.ndarray:
    """Kelvin–Mandel λ I⊗I + 2μ 𝕀 (λ = 1.2, μ = 0.8): (3, 3) in 2D, plane strain, or (6, 6) in 3D."""
    lmbda, mu = 1.2, 0.8
    n = 3 if dim == 2 else 6
    C = 2 * mu * np.eye(n)
    C[:dim, :dim] += lmbda
    return C


def affine(coord: np.ndarray, G) -> np.ndarray:
    """Nodal values of x ↦ G x, node by node; a (n,) `G` gives the scalar x ↦ G · x."""
    G = np.asarray(G)
    if G.ndim == 1:
        return coord[:, : G.size] @ G
    return (coord[:, : G.shape[1]] @ G.T).ravel()


def nearest_rows(coord: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Row of `points` nearest to each row of `coord`."""
    return np.argmin(np.linalg.norm(coord[:, None] - points, axis=2), axis=1)


def node_dofs(rows: np.ndarray, dof_n: int) -> np.ndarray:
    """DOFs of the nodes `rows`, node by node."""
    return (rows[:, None] * dof_n + np.arange(dof_n)).ravel()


def scatter(
    A_e: np.ndarray, rows_e: np.ndarray, cols_e: np.ndarray, shape: tuple[int, int]
) -> sparse.csr_matrix:
    """Element matrices (ne, nRows, nCols) summed at their global rows and columns."""
    rows = np.repeat(rows_e, cols_e.shape[1], axis=1).ravel()
    cols = np.tile(cols_e, (1, rows_e.shape[1])).ravel()
    return sparse.csr_matrix((np.ravel(A_e), (rows, cols)), shape=shape)


def element_dot(group_elem, R_e: np.ndarray, u: np.ndarray) -> float:
    """Σₑ R_e · u_e, `u` gathered on each element: the work of element vectors against a global field."""
    dof_n = R_e.shape[-1] // group_elem.num_nodes_per_element
    return float(np.einsum("ei,ei->", R_e, u[group_elem.get_assembly(dof_n)]))


def quadratic_form(group_elem, K_e: np.ndarray, u: np.ndarray) -> float:
    """Σₑ u_eᵀ K_e u_e, `u` gathered on each element."""
    dof_n = K_e.shape[-1] // group_elem.num_nodes_per_element
    u_e = u[group_elem.get_assembly(dof_n)]
    return float(np.einsum("ei,eij,ej->", u_e, K_e, u_e))


def assert_operator_tangent_matches_fd(
    operator: Callable[[np.ndarray], tuple],
    u: np.ndarray,
    group_elem: _GroupElem,
    tol: float = FD_TOL,
) -> None:
    """`operator(u)` returns `(K, R, …)`: `K` is ∂R/∂u at `u`, by `assert_tangent_matches_fd`."""
    K = operator(u)[0]
    assembly = group_elem.get_assembly(K.shape[-1] // group_elem.num_nodes_per_element)
    assert_tangent_matches_fd(
        lambda u_: operator(u_)[1],
        u,
        K,
        assembly,
        tol=tol,
    )


# --- owned and held rows ---


def owned_elements(group_elem) -> np.ndarray:
    """Rows of the elements this rank owns."""
    return np.arange(group_elem.num_elements)[
        mpi._get_owned(group_elem._element_owners, group_elem.rank)
    ]


def owned_nodes(space) -> np.ndarray:
    """Node ids of the DOF rows this rank owns."""
    return space._dof_nodes[mpi._get_owned(space._dof_owners, space.rank)]


def held_nodes(space) -> np.ndarray:
    """Node ids of this rank's main-dimension elements, ghosts included."""
    return np.unique(
        np.concatenate([group_elem.nodes for group_elem in space.get_list_group_elem()])
    )


# --- signatures ---


VARIADIC = (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)


def _named(func) -> list[tuple[str, inspect._ParameterKind]]:
    params = inspect.signature(func).parameters.values()
    return [(p.name, p.kind) for p in params if p.kind not in VARIADIC]


def assert_spelled_as(protocol_method, func) -> None:
    """`func` takes every parameter of `protocol_method`, positional ones at the same place; mypy checks neither positional names nor keywords a `**kwargs` would swallow."""
    expected = _named(protocol_method)[1:]  # without self
    got = dict(_named(func))
    positional = [n for n, k in _named(func) if k != k.KEYWORD_ONLY]
    for i, (name, kind) in enumerate(expected):
        assert name in got, f"{func.__qualname__} lacks '{name}'"
        if kind != kind.KEYWORD_ONLY:
            assert positional[i] == name, f"{func.__qualname__}: '{name}' at {i}"


# --- closed forms ---


REFERENCE_MEASURES = {
    "SEG": 2.0,
    "TRI": 1 / 2,
    "QUAD": 4.0,
    "TETRA": 1 / 6,
    "HEXA": 8.0,
    "PRISM": 1.0,
}
"""Length, area or volume of each reference element"""


def bar_displacement(
    coord: np.ndarray, L: float, ud: float, v: float, dim: int
) -> np.ndarray:
    """(nn, dim) displacement of a bar pulled by `ud` at x=L, held by symmetry on x=0, y=0, z=0: uniaxial stress (plane stress in 2D)."""
    strain = ud / L
    return strain * coord[:, :dim] * np.array([1.0, -v, -v])[:dim]


def bar_stress(E: float, L: float, ud: float) -> float:
    """Uniform σxx of that bar; every other stress component is zero."""
    return E * ud / L


def homogeneous_damage(psip: float, Gc: float, l0: float, regularization: str) -> float:
    """Uniform phase-field damage driven by a uniform history `psip`: the gradient term vanishes, leaving d = f / r."""
    if regularization == "AT1":
        return max(2 * psip - 3 * Gc / (8 * l0), 0.0) / (2 * psip)
    return 2 * psip / (2 * psip + Gc / l0)


def slab_temperature(x: np.ndarray, L: float, T0: float, TL: float) -> np.ndarray:
    """Steady temperature of a slab held at T0 on x=0 and TL on x=L, insulated elsewhere."""
    return T0 + (TL - T0) * x / L


def rect_iz(b: float, h: float) -> float:
    """Second moment of a b×h rectangle about its z axis."""
    return b * h**3 / 12


class BeamFields(NamedTuple):
    """Deflection, rotation, bending moment and shear force along x; F, q < 0 point down, Mz > 0 sags."""

    uy: Field
    rz: Field
    Mz: Field
    Ty: Field


def _macaulay(x: np.ndarray, a: float, n: int) -> np.ndarray:
    return np.where(x > a, (x - a) ** n, 0.0)


def cantilever_tip(L: float, F: float, EI: float) -> BeamFields:
    """Clamped at x=0, point force F at the free tip x=L."""
    return BeamFields(
        uy=lambda x: F * (L * x**2 / 2 - x**3 / 6) / EI,
        rz=lambda x: F * (L * x - x**2 / 2) / EI,
        Mz=lambda x: F * (L - x),
        Ty=lambda x: np.full_like(x, F, dtype=float),
    )


def cantilever_distributed(L: float, q: float, EI: float) -> BeamFields:
    """Clamped at x=0, free at x=L, uniform load q."""
    return BeamFields(
        uy=lambda x: q * x**2 * (6 * L**2 - 4 * L * x + x**2) / (24 * EI),
        rz=lambda x: q * (x**3 / 6 - L * x**2 / 2 + L**2 * x / 2) / EI,
        Mz=lambda x: q * (x - L) ** 2 / 2,
        Ty=lambda x: q * (L - x),
    )


def simply_supported(L: float, a: float, F: float, EI: float) -> BeamFields:
    """Pinned at x=0, roller at x=L, point force F at x=a."""
    Ra = -F * (L - a) / L
    Rb = -F * a / L
    C1 = -(Ra * L**2 / 6 + F * (L - a) ** 3 / (6 * L))
    return BeamFields(
        uy=lambda x: (Ra * x**3 / 6 + F * _macaulay(x, a, 3) / 6 + C1 * x) / EI,
        rz=lambda x: (Ra * x**2 / 2 + F * _macaulay(x, a, 2) / 2 + C1) / EI,
        Mz=lambda x: Ra * x + F * _macaulay(x, a, 1),
        Ty=lambda x: np.where(x < a, -Ra, Rb),
    )


def simply_supported_distributed(L: float, q: float, EI: float) -> BeamFields:
    """Pinned at x=0, roller at x=L, uniform load q."""
    return BeamFields(
        uy=lambda x: q * x * (L**3 - 2 * L * x**2 + x**3) / (24 * EI),
        rz=lambda x: q * (L**3 - 6 * L * x**2 + 4 * x**3) / (24 * EI),
        Mz=lambda x: q * x * (x - L) / 2,
        Ty=lambda x: q * (L / 2 - x),
    )


def fixed_fixed(L: float, a: float, F: float, EI: float) -> BeamFields:
    """Clamped at both ends, point force F at x=a."""
    b = L - a
    Ra = -F * b**2 * (3 * a + b) / L**3
    Rb = -F * a**2 * (a + 3 * b) / L**3
    Ma = F * a * b**2 / L**2
    return BeamFields(
        uy=lambda x: (Ma * x**2 / 2 + Ra * x**3 / 6 + F * _macaulay(x, a, 3) / 6) / EI,
        rz=lambda x: (Ma * x + Ra * x**2 / 2 + F * _macaulay(x, a, 2) / 2) / EI,
        Mz=lambda x: Ma + Ra * x + F * _macaulay(x, a, 1),
        Ty=lambda x: np.where(x < a, -Ra, Rb),
    )


def timoshenko(fields: BeamFields, kGA: float) -> BeamFields:
    """Adds the shear deflection ∫Ty/kGA to a statically determinate Euler-Bernoulli beam clamped or pinned at x=0; rz is the section rotation, unchanged."""
    return BeamFields(
        uy=lambda x: fields.uy(x) + (fields.Mz(0.0) - fields.Mz(x)) / kGA,
        rz=fields.rz,
        Mz=fields.Mz,
        Ty=fields.Ty,
    )


class AxialFields(NamedTuple):
    """Axial displacement and normal force along x."""

    ux: Field
    N: Field


def axial_bar(L: float, P: float, q: float, EA: float) -> AxialFields:
    """Clamped at x=0, axial force P at x=L, uniform axial load q."""
    return AxialFields(
        ux=lambda x: (P * x + q * x * (2 * L - x) / 2) / EA,
        N=lambda x: P + q * (L - x),
    )


# --- results of a simulation on its elements ---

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


# --- incompressible hyperelasticity ---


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


def x_nodes_and_centers(mesh) -> tuple[np.ndarray, np.ndarray]:
    """x of the nodes and of the element centers."""
    x_n = mesh.coord[:, 0]
    return x_n, x_n[mesh.connect].mean(1)

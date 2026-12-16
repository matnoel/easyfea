# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Plain computations and assertions the tests share: errors, finite-difference tangent checks, Kelvin–Mandel, closed forms, owned and held rows, the signature check. Builds no mesh and no simulation."""

import inspect
from itertools import product
from math import factorial
from typing import Callable, NamedTuple

import gmsh
import numpy as np
from scipy import linalg, sparse
from scipy.spatial import cKDTree

from easyfea.fem import FeArray, Kinematics, MatrixType, Mesh, Quadrature, _GroupElem
from easyfea.models.mechanics.inelastic import MaterialPoint, PointUpdate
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


def active_shape_function(field) -> np.ndarray:
    """N of the active node of a `_Field` at the quadrature points, (ne, nq)."""
    group_elem = field.group_elem
    N_q = group_elem.get_shape_functions(field.matrix_type)[
        :, 0, field._get_current_active_node()
    ]
    return np.broadcast_to(N_q, (group_elem.num_elements, N_q.size))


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


class Partition(NamedTuple):
    """Global ids of a piece's main group."""

    elements: np.ndarray
    """owned elements"""
    ghosts: np.ndarray
    """ghost elements"""
    nodes: np.ndarray
    """owned nodes"""


def partition_of(mesh: Mesh) -> Partition:
    """The owned and ghost elements and the owned nodes of a piece, in global ids."""
    group_elem = mesh.group_elem
    owned = np.zeros(group_elem.num_elements, dtype=bool)
    owned[owned_elements(group_elem)] = True
    elements = group_elem._global_elements
    nodes = mesh.global_nodes[owned_nodes(mesh._get_function_space())]
    return Partition(elements[owned], elements[~owned], nodes)


# --- gmsh and meshes ---


def gmsh_mass(dim: int, tags) -> float:
    """Length, area or volume of the gmsh entities `tags` of dimension `dim` in the current model."""
    gmsh.model.occ.synchronize()
    return sum(gmsh.model.occ.getMass(dim, tag) for tag in tags)


def nodes_at(mesh: Mesh, xyz) -> np.ndarray:
    """Nodes of `mesh` at the point `xyz`."""
    return np.flatnonzero(np.linalg.norm(mesh.coord - np.asarray(xyz), axis=1) < 1e-9)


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


# --- reference elements ---


AFFINE_MAPS = {
    1: np.array([[2.0], [0], [0]]),
    2: np.array([[2.0, 1], [0.5, 3], [0, 0]]),
    3: np.array([[2.0, 1, 0], [0.5, 3, 0], [0, 1, -4]]),
}
"""A (3, dim) matrix `A` of an affine element x = A ξ + b, by dimension"""


def complete(dim: int, degree: int) -> list[tuple]:
    """Every monomial of total degree ≤ `degree`: triangles, tetrahedra, segments. A monomial is its exponents: `(2, 1)` is ξ²η."""
    return [p for p in product(range(degree + 1), repeat=dim) if sum(p) <= degree]


def tensor(dim: int, degree: int) -> list[tuple]:
    """Every monomial of degree ≤ `degree` in each variable: quadrangles, hexahedra."""
    return list(product(range(degree + 1), repeat=dim))


def _monomial(xi: np.ndarray, powers: tuple, d: int = 0, k: int = 0) -> np.ndarray:
    """∂ᵏ/∂ξ_dᵏ of the monomial at the points `xi` (n, dim); `k = 0` is the monomial itself."""
    if powers[d] < k:
        return np.zeros(xi.shape[0])
    coef = factorial(powers[d]) / factorial(powers[d] - k)
    lowered = list(powers)
    lowered[d] -= k
    return coef * np.prod(xi ** np.array(lowered), axis=1)


def _power(base: str, p: int) -> str:
    """`("η", 2)` → `η²`; nothing for `p = 0`, no exponent for `p = 1`."""
    if p <= 1:
        return base * p
    return base + str(p).translate(str.maketrans("23456789", "²³⁴⁵⁶⁷⁸⁹"))


def _label(powers: tuple) -> str:
    """`(2, 1)` → `ξ²η`."""
    return "".join(_power(v, p) for v, p in zip("ξηζ", powers)) or "1"


def _derivative_label(d: int, k: int) -> str:
    """`(1, 2)` → `∂²/∂η²`, `k = 0` → `value`."""
    return f"∂{_power('', k)}/∂{_power('ξηζ'[d], k)}" if k else "value"


def assert_spans(group_elem: _GroupElem, space: list[tuple]) -> None:
    """The shape functions of the reference element `group_elem` span exactly `space`.

    Interpolating a monomial p from its nodal values, Σᵢ p(ξᵢ) Nᵢ, must give p back, and
    Σᵢ p(ξᵢ) ∂ᵏNᵢ/∂ξ_dᵏ its derivatives, k ≤ 4, at every quadrature point. With as many
    monomials as nodes, no other basis passes: one wrong term of N or dN fails. Partition
    of unity, zero-sum derivatives and Nᵢ(ξⱼ) = δᵢⱼ all follow.
    """
    assert len(space) == group_elem.num_nodes_per_element, (
        f"{len(space)} monomials, {group_elem.num_nodes_per_element} nodes"
    )

    matrix_type = MatrixType.MASS
    xi_n = group_elem.get_local_coords()
    xi_q = group_elem.get_quadrature(matrix_type).coord
    # k-th pure derivatives of the shape functions at the quadrature points, (nq, dim, npe); k = 0 has dim 1
    derivatives = [
        group_elem.get_shape_functions(matrix_type),
        group_elem.get_reference_shape_derivatives(matrix_type, 1),
        group_elem.get_reference_shape_derivatives(matrix_type, 2),
        group_elem.get_reference_shape_derivatives(matrix_type, 3),
        group_elem.get_reference_shape_derivatives(matrix_type, 4),
    ]

    for powers in space:
        p_n = _monomial(xi_n, powers)
        for k, D_q in enumerate(derivatives):
            interpolated = D_q @ p_n
            for d in range(interpolated.shape[1]):
                error = np.abs(interpolated[:, d] - _monomial(xi_q, powers, d, k)).max()
                where = f"{_label(powers)}, {_derivative_label(d, k)}"
                assert error < 1e-10, f"{where} off by {error:.0e}"


def face_normal(local: np.ndarray, face) -> np.ndarray:
    """Normal of the face through its first three nodes, its vertices."""
    a, b, c = local[list(face[:3])]
    return np.cross(b - a, c - a)


def polygon_normal(local: np.ndarray, contour) -> np.ndarray:
    """Newell normal of the closed polygon through `contour`, whatever its edge nodes."""
    points = local[list(contour)]
    return np.cross(points, np.roll(points, -1, axis=0)).sum(0) / 2


def enclosed_measure(mesh: Mesh, displacement: np.ndarray | None = None) -> float:
    """Measure enclosed by the in_dim - 1 groups, from the divergence theorem: ∫ x·n dΓ / in_dim."""
    measure = 0.0
    for group_elem in mesh.get_list_group_elem(mesh.in_dim - 1):
        x_e_q = group_elem.get_quadrature_coordinates(
            MatrixType.MASS, displacement_matrix=displacement
        )
        normal_e_q = group_elem.get_normals(
            MatrixType.MASS, displacement, normalize=False
        )
        weight_e_q = FeArray.from_quadrature_values(
            group_elem.get_quadrature_weights(MatrixType.MASS), group_elem.num_elements
        )
        measure += float((x_e_q.dot(normal_e_q) * weight_e_q).integrate().sum())
    return measure / mesh.in_dim


def assert_second_derivative_of_x2(group_elem: _GroupElem) -> None:
    """∂²(x²)/∂x² = 2 at every point, 0 in the other second derivatives."""
    x_n = group_elem.coord[:, 0]

    values = group_elem.get_shape_derivatives(MatrixType.MASS, 2) @ x_n**2

    expected = np.zeros(group_elem.dim)
    expected[0] = 2
    expected = np.broadcast_to(expected, values.shape)
    assert rel_error(values, expected, scale=2.0) < 1e-10


def quadrature_points(mesh: Mesh) -> tuple[_GroupElem, np.ndarray, np.ndarray]:
    """The main group of `mesh`, its interior points (n, 3) and their reference coordinates: the mass rule of each element, or 8 points for prisms, whose 6-point rule sits on the edges."""
    group_elem = mesh.group_elem
    matrix_type = (
        MatrixType.order(3) if group_elem.topology == "PRISM" else MatrixType.MASS
    )
    xi_q = Quadrature(group_elem.elem_type, matrix_type).coord  # type: ignore [arg-type]
    N_q = _GroupElem._eval_functions(group_elem._get_shape_functions(), xi_q)[:, 0]
    x_e_q = np.einsum("qn,end->eqd", N_q, mesh.coord[group_elem.connect])
    return group_elem, x_e_q.reshape(-1, 3), xi_q


def segment_integral(a: int) -> float:
    """∫ x^a over [-1, 1]"""
    return 0.0 if a % 2 else 2 / (a + 1)


def simplex_integral(*powers: int) -> float:
    """∫ x^a y^b (z^c) over the unit simplex"""
    num = np.prod([factorial(p) for p in powers])
    return num / factorial(sum(powers) + len(powers))


def assert_rule_exact(points, weights, exact: Callable, order: int) -> None:
    """The rule (`points` is one coordinate array per direction) integrates every monomial of total degree ≤ `order` as `exact(*powers)` says."""
    dim = len(points)
    coords = np.asarray(points).reshape(dim, -1)
    for powers in product(range(order + 1), repeat=dim):
        if sum(powers) > order:
            continue
        monomial = np.prod([c**p for c, p in zip(coords, powers)], axis=0)
        assert abs(np.dot(weights, monomial) - exact(*powers)) < 1e-12, powers


# --- meshes ---


def same_measures(mesh: Mesh, other: Mesh) -> None:
    """`other` has the dimension, the counts and the length, area and volume of `mesh`."""
    assert (mesh.dim, mesh.num_nodes, mesh.num_elements) == (
        other.dim,
        other.num_nodes,
        other.num_elements,
    )
    for name in ["length", "area", "volume"]:
        value = getattr(mesh, name)
        if value is None:
            assert getattr(other, name) is None
        else:
            assert rel_error(getattr(other, name), value) < 1e-12


def moved(mesh: Mesh) -> Mesh:
    """A copy of `mesh` rotated twice and translated, its measures untouched."""
    copy = mesh.copy()
    copy.rotate(45, direction=(1, 0, 0))
    copy.rotate(45, direction=(0, 1, 0))
    copy.translate(-1, 2, 3)
    return copy


def has_no_duplicate_coords(mesh: Mesh, atol: float = 1e-12) -> bool:
    """Whether no two nodes of `mesh` share a position."""
    return len(cKDTree(mesh.coord).query_pairs(atol)) == 0


def tagged_elements(group_elem) -> dict[str, set[tuple]]:
    """Each element tag's elements of `group_elem`, as sets of sorted node tuples."""
    return {
        tag: {
            tuple(sorted(e))
            for e in group_elem.connect[group_elem.get_elements_tag(tag)]
        }
        for tag in group_elem.element_tags
    }


def assert_same_numbering(mesh: Mesh, other: Mesh, problem_type) -> None:
    """The spaces of `problem_type` of both meshes number their nodes alike, group by group."""
    space = mesh._get_function_space(problem_type)
    other_space = other._get_function_space(problem_type)
    assert space.num_nodes == other_space.num_nodes
    for elem_type, group_elem in mesh.dict_group_elem.items():
        other_group = other.dict_group_elem[elem_type]
        assert np.array_equal(
            space.get_connect(group_elem), other_space.get_connect(other_group)
        )


def on_radius(radius: float) -> Callable:
    """A node condition: the nodes at `radius` from the z axis."""
    return lambda x, y, z: np.isclose(np.hypot(x, y), radius, atol=1e-8)


def nodes_of_elements_on(mesh: Mesh, problem_type, condition: Callable) -> set[int]:
    """Every node, in the space of `problem_type`, of the elements one dimension below the mesh whose vertices all meet `condition`."""
    space = mesh._get_function_space(problem_type)
    nodes: set[int] = set()
    for partner in space.get_list_group_elem(mesh.dim - 1):
        vertices = space.coord[partner.connect[:, : partner.num_vertices]]
        is_on = condition(*vertices.transpose(2, 0, 1)).all(axis=1)
        nodes.update(partner.connect[is_on].ravel().tolist())
    return nodes


def assert_all_ranks_hold(
    mesh: Mesh, space, nodes: np.ndarray, expected: np.ndarray
) -> None:
    """Every rank holds, among `nodes`, exactly the `expected` coordinates; agreed across ranks first, so that one rank failing does not leave the others waiting."""
    held = nodes[np.isin(nodes, held_nodes(space))]
    held_rows = {tuple(row) for row in np.round(space.coord[held], 9).tolist()}
    gap = held_rows ^ {tuple(row) for row in np.round(expected, 9).tolist()}
    assert max(mpi.allgather(len(gap), mesh.comm)) == 0


# --- FeArray ---

TENSOR_SHAPES = {"scalar": (), "vector": (3,), "matrix": (3, 3), "tensor": (3,) * 4}
"""The tensor shape of each rank the FeArray tests walk."""

COLLIDING = 6
"""`ne`, `nq` and the tensor width of `colliding_fields`: every shape coincidence is exercised, not avoided."""


def colliding_fields() -> tuple[FeArray, FeArray, FeArray]:
    """Scalar, vector and matrix fields on a (6, 6) mesh whose tensors are also 6 wide."""
    rng = np.random.default_rng(0)
    return tuple(  # type: ignore [return-value]
        FeArray.asfearray(rng.random(shape))
        for shape in [(COLLIDING,) * 2, (COLLIDING,) * 3, (COLLIDING,) * 4]
    )


_RNG = np.random.default_rng(0)


def random_field(rank: str, ne: int = 5, nq: int = 4) -> FeArray:
    """A random `rank` field (a key of `TENSOR_SHAPES`) on `ne` elements and `nq` points, new at each call."""
    return FeArray.asfearray(_RNG.random((ne, nq, *TENSOR_SHAPES[rank])) + 0.5)


def random_plain(rank: str) -> np.ndarray:
    """A random plain `rank` tensor, a constant to a FeArray, new at each call."""
    return _RNG.random(TENSOR_SHAPES[rank]) + 0.5


def padded(value, rank: int) -> np.ndarray:
    """`value` with a field's tensor rank padded to `rank`, tensor axes right-aligned; plain arrays are left as is."""
    if not isinstance(value, FeArray):
        return np.asarray(value)
    return np.asarray(value)[
        (slice(None), slice(None)) + (None,) * (rank - value._ndim)
    ]


def shape_of(spec: str, ne: int, nq: int, n: int) -> tuple:
    """The shape a spec such as "Ne, Nq, n" names at these sizes; "" is ()."""
    return eval(f"({spec},)", {}, dict(Ne=ne, Nq=nq, n=n)) if spec else ()


# --- kinematics ---


def pad(A: np.ndarray, dim: int, diagonal: float = 0.0) -> np.ndarray:
    """`A[:dim, :dim]` in a 3 × 3 whose other diagonal entries are `diagonal`."""
    padded = diagonal * np.eye(3)
    padded[:dim, :dim] = A[:dim, :dim]
    return padded


def mandel_matrix(dim: int, func: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """Matrix of the linear map `func` on symmetric 3 × 3 tensors, in Kelvin–Mandel components."""
    n = {1: 1, 2: 3, 3: 6}[dim]
    basis = []
    for i in range(n):
        e = np.zeros(n)
        e[i] = 1
        basis.append(unmandel(e))
    return np.array([mandel(func(B), dim) for B in basis]).T


def cofactor(C: np.ndarray) -> np.ndarray:
    return np.linalg.det(C) * np.linalg.inv(C).T


def in_dim(T: np.ndarray, dim: int) -> np.ndarray:
    """`T` with its components above `dim` zeroed."""
    T = T.copy()
    T[dim:] = 0
    return T


# --- operators ---


def assert_restricts(operator: Callable, elements: np.ndarray) -> None:
    """`operator(elements)` keeps the rows of `operator(None)` on `elements` and zeros every other."""
    full, restricted = operator(None), operator(elements)
    assert rel_error(restricted[elements], full[elements]) < 1e-14
    assert not np.any(np.delete(restricted, elements, axis=0))


def assembled(group_elem: _GroupElem, A_e: np.ndarray, size: int) -> np.ndarray:
    """Element vectors (ne, ndof) or matrices (ne, ndof, ndof) summed into a global (size,) or (size, size) array."""
    dofs = group_elem.get_assembly(A_e.shape[-1] // group_elem.num_nodes_per_element)
    if A_e.ndim == 2:
        out = np.zeros(size)
        np.add.at(out, dofs, A_e)
    else:
        out = np.zeros((size, size))
        np.add.at(out, (dofs[:, :, None], dofs[:, None, :]), A_e)
    return out


# --- material frames ---


def random_frame(dim: int, lead: tuple) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Random rotations R (…lead, dim, dim) whose columns are the material axes, with the first two axes."""
    rng = np.random.default_rng(dim + len(lead))
    Q, _ = np.linalg.qr(rng.standard_normal((*lead, dim, dim)))
    return Q, Q[..., :, 0], Q[..., :, 1]


def random_symmetric(dim: int, lead: tuple) -> np.ndarray:
    """A random symmetric (…lead, dim, dim) matrix."""
    S = np.random.default_rng(1).standard_normal((*lead, dim, dim))
    return S + np.swapaxes(S, -1, -2)


# --- material points and affine kinematics ---

# fully populated and non-symmetric, so no component of ε or F is trivially zero
GRAD_U = np.array([[0.02, -0.01, 0.03], [0.015, -0.025, 0.01], [-0.02, 0.005, 0.04]])
F_3D = np.eye(3) + GRAD_U
"""F of the 3D affine kinematics."""


class AffineKinematics(NamedTuple):
    """Kinematics of an affine `u = ∇u·x`, with the ε (Kelvin-Mandel) and F (3×3) it must yield."""

    kinematics: Kinematics
    epsilon: np.ndarray
    F: np.ndarray


def at_every_point(actual, expected: np.ndarray) -> float:
    """`rel_error` of a (ne, nq, ...) field against one point value; absolute where `expected` vanishes."""
    actual = np.asarray(actual)
    scale = None if np.any(expected) else 1.0
    return rel_error(actual, np.broadcast_to(expected, actual.shape), scale)


def assert_point_tangent_matches_fd(
    point: MaterialPoint,
    strain: np.ndarray,
    internals: dict[str, np.ndarray] | None = None,
    dt: float = 0.0,
) -> PointUpdate:
    """Asserts the tangent of `point.update` at `strain` is its stress derivative by `assert_tangent_matches_fd`; returns that update."""
    update = point.update(strain, internals, dt)
    assert_tangent_matches_fd(
        lambda e: point.update(e, internals, dt).stress[None],
        strain,
        update.tangent[None],
        np.arange(strain.size)[None],
    )
    return update


# --- material frames: Voigt, Kelvin and rotations ---


def voigt_scale(dim: int) -> np.ndarray:
    """Kelvin = Voigt · outer(w, w): √2 on the shear rows."""
    n = 3 if dim == 2 else 6
    return np.array([1.0] * dim + [np.sqrt(2)] * (n - dim))


def kelvin_of(c_voigt: np.ndarray) -> np.ndarray:
    """The Kelvin–Mandel matrix of a (3, 3) or (6, 6) Voigt one."""
    w = voigt_scale(2 if c_voigt.shape[-1] == 3 else 3)
    return c_voigt * np.outer(w, w)


def rotation(theta, phi) -> np.ndarray:
    """Rz(theta) @ Rx(phi), with leading axes of theta."""
    theta, phi = np.broadcast_arrays(theta, phi)
    c, s = np.cos(theta), np.sin(theta)
    cp, sp = np.cos(phi), np.sin(phi)
    zero, one = np.zeros_like(theta), np.ones_like(theta)
    Rz = np.stack([c, -s, zero, s, c, zero, zero, zero, one], -1)
    Rx = np.stack([one, zero, zero, zero, cp, -sp, zero, sp, cp], -1)
    shape = theta.shape + (3, 3)
    return Rz.reshape(shape) @ Rx.reshape(shape)


def von_mises(sigma) -> np.ndarray:
    """√(3/2 s:s) of a (…, 6) Kelvin-Mandel `sigma`, s its deviator."""
    sigma = np.asarray(sigma)
    trace = sigma[..., :3].sum(-1, keepdims=True)
    deviator = sigma - trace / 3 * np.array([1, 1, 1, 0, 0, 0])
    return np.sqrt(1.5) * np.linalg.norm(deviator, axis=-1)


# --- beam formulations ---

TIMOSHENKO_STRAINS = {
    1: [[(0, "dN", 1.0)]],
    2: [[(0, "dN", 1.0)], [(2, "dN", 1.0)], [(1, "dN", 1.0), (2, "N", -1.0)]],
    3: [
        [(0, "dN", 1.0)],
        [(3, "dN", 1.0)],
        [(4, "dN", -1.0)],
        [(5, "dN", 1.0)],
        [(1, "dN", 1.0), (5, "N", -1.0)],
        [(2, "dN", 1.0), (4, "N", 1.0)],
    ],
}
"""Timoshenko strains as (unknown, N or dN, sign) terms: 1D [u'], 2D [u', rz', v' - rz], 3D [u', rx', -ry', rz', v' - rz, w' + ry]."""


def integrate_bt_db(group_elem, B_e_q, D: np.ndarray, matrix_type) -> np.ndarray:
    """``∫ Bᵀ D B`` at `matrix_type`'s points, (ne, n, n)."""
    wj_e_q = group_elem.get_weighted_jacobian(matrix_type)
    ne, nq = wj_e_q.shape
    D_e_q = FeArray.broadcast(D, ne, nq, tensor_shape=D.shape)
    return (wj_e_q * (B_e_q.T @ D_e_q @ B_e_q)).integrate()


def selective_reduced_k_e(group_elem, D: np.ndarray, space_dim: int) -> np.ndarray:
    """Local Timoshenko K with the strains taken straight from N and dN: bending rows at ``MatrixType.BEAM``, shear rows at ``MatrixType.BEAM_SHEAR``."""
    strains = TIMOSHENKO_STRAINS[space_dim]
    dpn = len(strains)
    num_bending = {1: 1, 2: 2, 3: 4}[space_dim]
    parts = {
        MatrixType.BEAM: list(range(num_bending)),
        MatrixType.BEAM_SHEAR: list(range(num_bending, dpn)),
    }
    size = dpn * group_elem.num_nodes_per_element
    k_e = np.zeros((group_elem.num_elements, size, size))
    for matrix_type, rows in parts.items():
        if not rows:
            continue
        values = {
            "N": group_elem.get_shape_functions(matrix_type)[np.newaxis, :, 0],
            "dN": np.asarray(group_elem.get_shape_derivatives(matrix_type, 1))[:, :, 0],
        }
        nq = values["dN"].shape[1]
        B_e_q = np.zeros((group_elem.num_elements, nq, len(rows), k_e.shape[-1]))
        for r, row in enumerate(rows):
            for unknown, name, sign in strains[row]:
                B_e_q[:, :, r, unknown::dpn] += sign * values[name]
        B_e_q = FeArray.asfearray(B_e_q)
        k_e += integrate_bt_db(group_elem, B_e_q, D[np.ix_(rows, rows)], matrix_type)
    return k_e


BEAM_UNKNOWNS = {1: ["x"], 2: ["x", "y", "rz"], 3: ["x", "y", "z", "rx", "ry", "rz"]}


def beam_fields(space_dim: int) -> list[tuple[str, int | None, dict]]:
    """(name, strained row or None, {unknown: function of x}) of each rigid body motion and constant strain state."""
    if space_dim == 1:
        return [
            ("x translation", None, {"x": np.ones_like}),
            ("constant ux'", 0, {"x": lambda x: x}),
        ]
    elif space_dim == 2:
        return [
            ("x translation", None, {"x": np.ones_like}),
            ("y translation", None, {"y": np.ones_like}),
            ("z rotation", None, {"y": lambda x: x, "rz": np.ones_like}),
            ("constant ux'", 0, {"x": lambda x: x}),
            ("constant rz'", 1, {"y": lambda x: x**2 / 2, "rz": lambda x: x}),
            ("constant gy", 2, {"y": lambda x: x}),
        ]
    return [
        ("x translation", None, {"x": np.ones_like}),
        ("y translation", None, {"y": np.ones_like}),
        ("z translation", None, {"z": np.ones_like}),
        ("x rotation", None, {"rx": np.ones_like}),
        ("y rotation", None, {"z": lambda x: -x, "ry": np.ones_like}),
        ("z rotation", None, {"y": lambda x: x, "rz": np.ones_like}),
        ("constant ux'", 0, {"x": lambda x: x}),
        ("constant rx'", 1, {"rx": lambda x: x}),
        ("constant ry'", 2, {"z": lambda x: x**2 / 2, "ry": lambda x: -x}),
        ("constant rz'", 3, {"y": lambda x: x**2 / 2, "rz": lambda x: x}),
        ("constant gy", 4, {"y": lambda x: x}),
        ("constant gz", 5, {"z": lambda x: x}),
    ]


# --- saved meshes and simulation state ---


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
            for group_elem in mesh.dict_group_elem.values()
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


def every_result(simu) -> dict[tuple[str, bool], np.ndarray]:
    """Every available result of `simu`, at nodes and elements."""
    return {
        (result, node_values): np.asarray(simu.get_result(result, node_values))
        for result in simu.get_results_available()
        for node_values in (True, False)
    }


def live_state(simu) -> dict[tuple, np.ndarray]:
    """u, v, a of every problem and every result of `simu`, at nodes and elements."""
    state = {
        (problem_type, role): np.copy(get(problem_type))
        for problem_type in simu.problem_types
        for role, get in (
            ("u", simu._get_u),
            ("v", simu._get_v),
            ("a", simu._get_a),
        )
    }
    state.update(every_result(simu))
    return state


def assert_same_state(actual: dict, expected: dict) -> None:
    """`live_state` unchanged, NaN included."""
    assert actual.keys() == expected.keys()
    for key, value in expected.items():
        assert np.array_equal(actual[key], value, equal_nan=True), key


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


# --- drawings ---


def drawn(ax, kind) -> list:
    """The collections of exactly the type `kind` drawn on the matplotlib axes."""
    return [c for c in ax.collections if type(c) is kind]


def n_drawn(collection) -> int:
    """Number of polygons or segments in a collection, 3D ones included."""
    collection.axes.figure.canvas.draw()
    return len(collection.get_paths())


def line_points(line) -> np.ndarray:
    """(n, 2) points of a matplotlib line."""
    return np.column_stack(line.get_data())


def texts(ax) -> list[str]:
    """Texts written on the matplotlib axes."""
    return [text.get_text() for text in ax.texts]


def markers(ax) -> dict[str, str]:
    """Marker of each labelled line of the axes."""
    return {line.get_label(): line.get_marker() for line in ax.lines}


def arrow_ends(ax) -> list[np.ndarray]:
    """Where the arrows of each `ax.quiver` end, one array per call."""
    from matplotlib.quiver import Quiver

    return [
        np.column_stack([quiver.X + quiver.U, quiver.Y + quiver.V])
        for quiver in drawn(ax, Quiver)
    ]


def element_tag_names(mesh: Mesh) -> list[str]:
    """Element tags holding at least one element, over every group."""
    return [
        tag
        for group_elem in mesh.dict_group_elem.values()
        for tag in group_elem.element_tags
        if len(group_elem.get_elements_tag(tag)) > 0
    ]


def pv_meshes(plotter, kind=None) -> list:
    """The datasets of the pyvista plotter, of the type `kind` (any dataset by default)."""
    import pyvista as pv

    return [m for m in plotter.meshes if isinstance(m, kind or pv.DataSet)]


def pv_actor(plotter, dataset):
    """The actor of the pyvista plotter drawing `dataset`."""
    import pyvista as pv

    for actor in plotter.renderer.actors.values():
        if isinstance(actor, pv.Actor) and actor.mapper.dataset is dataset:
            return actor
    raise KeyError("dataset not drawn")


def pv_num_legend_entries(plotter) -> int:
    """Number of entries of the plotter's legend."""
    return plotter.legend.GetNumberOfEntries() if plotter.legend else 0


def pv_legend_labels(plotter) -> set[str]:
    """Labels of the plotter's legend."""
    legend = plotter.legend
    return {legend.GetEntryString(i) for i in range(pv_num_legend_entries(plotter))}


def pv_has_title(plotter) -> bool:
    """Whether the plotter shows a title."""
    return "title" in plotter.renderer.actors

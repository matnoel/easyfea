# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Plain computations and assertions the tests share: errors, finite-difference tangent checks, Kelvin–Mandel, closed forms, owned and held rows, the signature check. Builds no mesh and no simulation."""

import inspect
from typing import Callable

import numpy as np

from easyfea.utilities import mpi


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


def quadratic_form(group_elem, K_e: np.ndarray, u: np.ndarray) -> float:
    """Σₑ u_eᵀ K_e u_e, `u` gathered on each element."""
    dof_n = K_e.shape[-1] // group_elem.num_nodes_per_element
    u_e = u[group_elem.get_assembly(dof_n)]
    return float(np.einsum("ei,eij,ej->", u_e, K_e, u_e))


# --- owned and held rows ---


def owned_nodes(space) -> np.ndarray:
    """Node ids of the DOF rows this rank owns."""
    return space._dof_nodes[mpi._get_owned(space._dof_owners, space.rank)]


# --- gmsh and meshes ---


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


def bar_displacement(
    coord: np.ndarray, L: float, ud: float, v: float, dim: int
) -> np.ndarray:
    """(nn, dim) displacement of a bar pulled by `ud` at x=L, held by symmetry on x=0, y=0, z=0: uniaxial stress (plane stress in 2D)."""
    strain = ud / L
    return strain * coord[:, :dim] * np.array([1.0, -v, -v])[:dim]


# --- results of a simulation on its elements ---


# --- incompressible hyperelasticity ---


# --- reference elements ---


# --- meshes ---


# --- FeArray ---


# --- kinematics ---


# --- operators ---


# --- material frames ---


# --- material points and affine kinematics ---


# --- material frames: Voigt, Kelvin and rotations ---


# --- beam formulations ---


# --- saved meshes and simulation state ---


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


# --- drawings ---

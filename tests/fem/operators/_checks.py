# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Checks of the operator tests: element energies, tangents and assembled matrices. Builds no mesh and no simulation."""

from typing import Callable

import numpy as np

from easyfea.fem import _GroupElem

from tests._checks import FD_TOL, assert_tangent_matches_fd, rel_error


def element_dot(group_elem, R_e: np.ndarray, u: np.ndarray) -> float:
    """Σₑ R_e · u_e, `u` gathered on each element: the work of element vectors against a global field."""
    dof_n = R_e.shape[-1] // group_elem.num_nodes_per_element
    return float(np.einsum("ei,ei->", R_e, u[group_elem.get_assembly(dof_n)]))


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

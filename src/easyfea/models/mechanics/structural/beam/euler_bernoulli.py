# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Euler-Bernoulli beam element: Hermite deflection, no shear strain."""

from functools import cache
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from numpy.polynomial import legendre

from .....fem import ElemType, FeArray, MatrixType
from .....fem._group_elem import GroupElemFactory
from .....utilities import _types
from ._beam_formulation import _BeamFormulation, _get_dofs

if TYPE_CHECKING:
    from .....fem import _GroupElem


class EulerBernoulli(_BeamFormulation):
    """Euler-Bernoulli beam: plane sections stay normal to the axis, so θ = v' and there is no shear strain.

    Axial u and torsion rx Lagrange, transverse v, w Hermite (C¹), rotations their slopes. Strains ux', rx' and the curvatures; gy, gz are 0, and Ty, Tz are recovered from ``-dM/dx``. Valid for slender beams (L/h ≫ 1).
    """

    def get_local_shape_functions(
        self,
        group_elem: "_GroupElem",
        space_dim: int,
        matrix_type: MatrixType,
    ) -> FeArray:
        return _get_euler_bernoulli_shape_functions(group_elem, space_dim, matrix_type)

    def get_local_strain_matrix(
        self,
        group_elem: "_GroupElem",
        space_dim: int,
        matrix_type: MatrixType,
    ) -> FeArray:
        return _get_euler_bernoulli_strain_matrix(group_elem, space_dim, matrix_type)


class _Deflection(NamedTuple):
    """A Hermite deflection: unknown `v`, its rotation unknown `theta` (θ = `sign`·v'), and the strain row of its curvature."""

    v: int
    theta: int
    sign: float
    row: int


_HERMITE = {
    1: [],
    2: [_Deflection(1, 2, 1.0, 1)],
    3: [_Deflection(1, 5, 1.0, 3), _Deflection(2, 4, -1.0, 2)],
}
"""deflections per space dimension: v with rz, w with ry = -w'"""

_LAGRANGE = {
    1: [(0, 0)],
    2: [(0, 0)],
    3: [(0, 0), (3, 1)],
}
"""Lagrange-interpolated unknowns per space dimension, as (dof index, strain row of its derivative): u with ux', rx with rx'"""


def _get_hermite_coefs(xi_n: _types.FloatArray) -> _types.FloatArray:
    """Legendre coefficients of the Hermite functions ``[φ₁ ψ₁ ⋯ φₙ ψₙ]`` on the nodes `xi_n`, one function per column.

    ```
    φᵢ(ξⱼ) = δᵢⱼ    2 φᵢ'(ξⱼ) = 0
    ψᵢ(ξⱼ) = 0      2 ψᵢ'(ξⱼ) = δᵢⱼ      (2 because dv/dx = 2/Lₑ dv/dξ)
    ```
    Each one combines the Legendre polynomials ``P = [P₀ ⋯ P₂ₙ₋₁]``. With the rows ``V[2j] = P(ξⱼ)`` and ``V[2j+1] = 2 P'(ξⱼ)``, the conditions read ``V C = I``: the columns of ``C = V⁻¹`` are the coefficients.
    """
    num_functions = 2 * len(xi_n)
    dP = legendre.legder(np.eye(num_functions))  # column k: the coefficients of Pₖ'

    V = np.empty((num_functions, num_functions))
    V[0::2] = legendre.legvander(xi_n, num_functions - 1)
    V[1::2] = 2 * legendre.legvander(xi_n, num_functions - 2) @ dP
    return np.linalg.inv(V)


@cache
def _get_hermite_shape_functions_ref(
    elem_type: ElemType, matrix_type: MatrixType, derivative: int
) -> _types.FloatArray:
    """Hermite functions ``[φ₁ ψ₁ ⋯ φₙ ψₙ]`` at the quadrature points, differentiated ``derivative`` times in ξ, read-only.

    They interpolate the deflection from its value ``vᵢ`` and slope ``θᵢ = dv/dx`` at each node:

    ```
    v(ξ) = Σᵢ φᵢ(ξ) vᵢ + ψᵢ(ξ) Lₑ θᵢ
    ```

    Shape: ``(nq, 1, 2·npe)``. ``Lₑ`` is applied to ψ by :func:`_get_hermite_shape_functions`.
    """
    reference = GroupElemFactory._get_reference_element(elem_type)
    coefs = _get_hermite_coefs(reference.get_local_coords()[:, 0])
    xi_q = reference.get_quadrature(matrix_type).coord[:, 0]
    values = legendre.legval(xi_q, legendre.legder(coefs, derivative)).T
    values_q = values[:, np.newaxis]
    values_q.flags.writeable = False
    return values_q


def _get_hermite_shape_functions(
    group_elem, derivative: int, matrix_type: MatrixType = MatrixType.BEAM
) -> FeArray:
    """Hermite functions differentiated ``derivative`` times in x (ne, nq, 1, 2·npe), ψ scaled by ``Lₑ`` so ``dψᵢ/dx`` is 1 at node i."""
    H_q = _get_hermite_shape_functions_ref(
        group_elem.elem_type, matrix_type, derivative
    )
    scale_e = np.ones(
        (group_elem.num_elements, 1, 2 * group_elem.num_nodes_per_element)
    )
    scale_e[:, 0, 1::2] = group_elem.element_lengths[:, np.newaxis]
    H_e_q = FeArray.from_quadrature_values(
        H_q, group_elem.num_elements
    ) * FeArray.from_element_values(scale_e, len(H_q))
    if derivative > 0:
        invJ_e_q = group_elem._get_inverse_jacobian_matrix(matrix_type)[:, :, 0, 0]
        H_e_q = invJ_e_q**derivative * H_e_q
    return H_e_q


def _get_hermite(H_e_q: FeArray, sign: float) -> FeArray:
    """`H_e_q` (ne, nq, 1, 2·npe) with its ψ columns times `sign`."""
    signs = np.ones(H_e_q.shape[-1])
    signs[1::2] = sign
    return FeArray.asfearray(H_e_q[:, :, 0] * signs)


def _get_euler_bernoulli_shape_functions(
    group_elem, space_dim: int, matrix_type: MatrixType
) -> FeArray:
    """Euler-Bernoulli N: u, rx Lagrange, v, w Hermite and the rotations their slopes."""
    dofs = _get_dofs(space_dim, group_elem.num_nodes_per_element)
    N_q = group_elem.get_shape_functions(matrix_type)[:, 0]
    N_e_q = np.zeros((group_elem.num_elements, len(N_q), dofs.shape[1], dofs.size))
    for unknown, _ in _LAGRANGE[space_dim]:
        N_e_q[:, :, unknown, dofs[:, unknown]] = N_q
    if space_dim > 1:
        H_e_q = _get_hermite_shape_functions(group_elem, 0, matrix_type)
        dH_e_q = _get_hermite_shape_functions(group_elem, 1, matrix_type)
        for v, theta, sign, _ in _HERMITE[space_dim]:
            cols = dofs[:, [v, theta]].ravel()
            N_e_q[:, :, v, cols] = _get_hermite(H_e_q, sign)
            N_e_q[:, :, theta, cols] = sign * _get_hermite(dH_e_q, sign)
    return FeArray.asfearray(N_e_q)


def _get_euler_bernoulli_strain_matrix(
    group_elem, space_dim: int, matrix_type: MatrixType
) -> FeArray:
    """Euler-Bernoulli B: ux', rx' and the curvatures κz = v'', κy = w''; shear rows 0."""
    dofs = _get_dofs(space_dim, group_elem.num_nodes_per_element)
    dN_e_q = group_elem.get_shape_derivatives(matrix_type, 1)[:, :, 0]
    ne, nq = dN_e_q.shape[:2]
    B_e_q = np.zeros((ne, nq, len(_BeamFormulation.STRAINS[space_dim]), dofs.size))
    for unknown, row in _LAGRANGE[space_dim]:
        B_e_q[:, :, row, dofs[:, unknown]] = dN_e_q
    if space_dim > 1:
        H_e_q = _get_hermite_shape_functions(group_elem, 2, matrix_type)
        for v, theta, sign, row in _HERMITE[space_dim]:
            cols = dofs[:, [v, theta]].ravel()
            B_e_q[:, :, row, cols] = _get_hermite(H_e_q, sign)
    return FeArray.asfearray(B_e_q)

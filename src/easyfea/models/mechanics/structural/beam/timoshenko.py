# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Timoshenko beam element: Lagrange unknowns, assumed shear strain."""

from functools import cache
from typing import TYPE_CHECKING

import numpy as np
from numpy.polynomial import legendre

from .....fem import ElemType, FeArray, MatrixType
from .....fem._group_elem import GroupElemFactory
from .....utilities import _types
from ._beam_formulation import _BeamFormulation, _get_dofs

if TYPE_CHECKING:
    from .....fem import _GroupElem


class Timoshenko(_BeamFormulation):
    """Timoshenko beam: sections rotate independently of the slope, shear strain γ = v' - θ.

    Every unknown Lagrange of degree n-1 on SEGn. γ is an assumed strain, the standard cure for shear locking: sampled at the n-1 ``MatrixType.BEAM_SHEAR`` points and interpolated at degree n-2, so one rule gives the selective reduced K. SEG2 converges in O(h²); SEG3+ are exact under a tip load.
    """

    def get_local_shape_functions(
        self,
        group_elem: "_GroupElem",
        space_dim: int,
        matrix_type: MatrixType,
    ) -> FeArray:
        return _get_timoshenko_shape_functions(group_elem, space_dim, matrix_type)

    def get_local_strain_matrix(
        self,
        group_elem: "_GroupElem",
        space_dim: int,
        matrix_type: MatrixType,
    ) -> FeArray:
        return _get_timoshenko_strain_matrix(group_elem, space_dim, matrix_type)


@cache
def _get_tying_ref(elem_type: ElemType, matrix_type: MatrixType) -> _types.FloatArray:
    """Lagrange functions of degree n-2 on the n-1 ``MatrixType.BEAM_SHEAR`` points (the tying points), at `matrix_type`'s points: (nq, n-1), read-only."""
    reference = GroupElemFactory._get_reference_element(elem_type)
    xi_t = reference.get_quadrature(MatrixType.BEAM_SHEAR).coord[:, 0]
    xi_q = reference.get_quadrature(matrix_type).coord[:, 0]
    degree = xi_t.size - 1
    values_q = legendre.legvander(xi_q, degree) @ np.linalg.inv(
        legendre.legvander(xi_t, degree)
    )
    values_q.flags.writeable = False
    return values_q


def _interpolate_tying(
    group_elem, tying_e_q: FeArray.FeArrayALike, matrix_type: MatrixType
) -> FeArray:
    """`tying_e_q`, given at the tying points, interpolated at `matrix_type`'s points."""
    L_q = _get_tying_ref(group_elem.elem_type, matrix_type)
    ne, nq = group_elem.num_elements, len(L_q)
    values_e_q = FeArray.zeros(ne, nq, *tying_e_q.shape[2:])
    for t in range(L_q.shape[1]):
        values_e_q += FeArray.from_quadrature_values(
            L_q[:, t], ne
        ) * FeArray.from_element_values(tying_e_q[:, t], nq)
    return values_e_q


def _get_lagrange_strain_matrix(
    group_elem, space_dim: int, matrix_type: MatrixType
) -> FeArray:
    """Every Timoshenko strain row at `matrix_type`, straight from N: 1D [ux'], 2D [ux', rz', v'-rz], 3D [ux', rx', -ry', rz', v'-rz, w'+ry]."""
    dofs = _get_dofs(space_dim, group_elem.num_nodes_per_element)
    N_q = group_elem.get_shape_functions(matrix_type)[:, 0]
    dN_e_q = group_elem.get_shape_derivatives(matrix_type, 1)[:, :, 0]
    ne, nq = dN_e_q.shape[:2]
    # one strain per unknown
    B_e_q = np.zeros((ne, nq, dofs.shape[1], dofs.size))
    B_e_q[:, :, 0, dofs[:, 0]] = dN_e_q
    if space_dim == 2:
        _, v, rz = dofs.T
        B_e_q[:, :, 1, rz] = dN_e_q
        B_e_q[:, :, 2, v] = dN_e_q
        B_e_q[:, :, 2, rz] -= N_q
    elif space_dim == 3:
        _, v, w, rx, ry, rz = dofs.T
        B_e_q[:, :, 1, rx] = dN_e_q
        B_e_q[:, :, 2, ry] = -dN_e_q
        B_e_q[:, :, 3, rz] = dN_e_q
        B_e_q[:, :, 4, v] = dN_e_q
        B_e_q[:, :, 4, rz] -= N_q
        B_e_q[:, :, 5, w] = dN_e_q
        B_e_q[:, :, 5, ry] += N_q
    return FeArray.asfearray(B_e_q)


def _get_timoshenko_shape_functions(
    group_elem, space_dim: int, matrix_type: MatrixType
) -> FeArray:
    """Timoshenko N: every unknown Lagrange."""
    dpn = len(_BeamFormulation.COMPONENTS[space_dim])
    N_q = group_elem.get_shape_functions_matrix(matrix_type, dpn)
    return FeArray.from_quadrature_values(N_q, group_elem.num_elements)


def _get_timoshenko_strain_matrix(
    group_elem, space_dim: int, matrix_type: MatrixType
) -> FeArray:
    """Timoshenko B: straight from N, but gy, gz assumed, sampled at the tying points."""
    B_e_q = _get_lagrange_strain_matrix(group_elem, space_dim, matrix_type)
    if space_dim > 1:
        shear = slice(_BeamFormulation.STRAINS[space_dim].index("gy"), None)
        tying_e_q = _get_lagrange_strain_matrix(
            group_elem, space_dim, MatrixType.BEAM_SHEAR
        )
        B_e_q[:, :, shear] = _interpolate_tying(
            group_elem, tying_e_q[:, :, shear], matrix_type
        )
    return B_e_q

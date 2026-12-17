# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Beam formulations: the ``_BeamFormulation`` family and its shared integration.

Every formulation works on a plain ``SEGn`` group, in the beam's local frame (i along the element, j the beam's ``y_axis``, k = i × j), with the node components ``_BeamFormulation.COMPONENTS``::

    1D [u]    2D [u, v, rz]    3D [u, v, w, rx, ry, rz]

and the generalized strains ``_BeamFormulation.STRAINS``, rows of the beam's ``get_stiffness_matrix()``::

    1D [ux']    2D [ux', rz', gy]    3D [ux', rx', ry', rz', gy, gz]

``g`` is the shear angle γ; ``ry'`` holds the curvature w'' = -dry/dx.
"""

from abc import ABC, abstractmethod
from functools import cache
from typing import TYPE_CHECKING, ClassVar

import numpy as np
from numpy.polynomial import legendre

from .....fem import ElemType, FeArray, MatrixType
from .....fem._group_elem import GroupElemFactory
from .....fem._structural import get_rotation
from .....fem.operators._utils import restrict, scatter
from .....utilities import _types
from .....utilities._observers import Observable

if TYPE_CHECKING:
    from .....fem import _GroupElem


class _BeamFormulation(Observable, ABC):
    """A beam element: its local N and B, valid at any rule, and the shared integration.

    N gives the components at the rule's points, B every generalized strain, 0 on a strain the element lacks; a locking cure is an assumed strain inside B. The family hands both out on global dofs and integrates K and M at ``MatrixType.BEAM``. Subclasses implement the two local methods.
    """

    COMPONENTS: ClassVar[dict[int, list[str]]] = {
        1: ["x"],
        2: ["x", "y", "rz"],
        3: ["x", "y", "z", "rx", "ry", "rz"],
    }
    """components per node, per space dimension"""
    STRAINS: ClassVar[dict[int, list[str]]] = {
        1: ["ux'"],
        2: ["ux'", "rz'", "gy"],
        3: ["ux'", "rx'", "ry'", "rz'", "gy", "gz"],
    }
    """generalized strains per space dimension: rows of ``D``, of B and of the internal forces"""

    @abstractmethod
    def get_local_shape_functions(
        self,
        group_elem: "_GroupElem",
        space_dim: int,
        matrix_type: MatrixType,
    ) -> FeArray.FeArrayALike:
        """local N (ne, nq, dpn, dpn·npe), rows ``COMPONENTS``, in the beam's frame."""
        raise NotImplementedError

    @abstractmethod
    def get_local_strain_matrix(
        self,
        group_elem: "_GroupElem",
        space_dim: int,
        matrix_type: MatrixType,
    ) -> FeArray.FeArrayALike:
        """local B (ne, nq, dpn, dpn·npe), rows ``STRAINS``, in the beam's frame."""
        raise NotImplementedError

    def get_shape_functions(
        self,
        group_elem: "_GroupElem",
        frame_e: _types.FloatArray,
        space_dim: int,
        matrix_type: MatrixType = MatrixType.BEAM,
    ) -> FeArray.FeArrayALike:
        """N on global dofs, in global components (ne, nq, dpn, dpn·npe): ``Rₙᵀ N R``, `frame_e` (ne, 3, 3)."""
        N_e_q = _get_on_global_dofs(
            self.get_local_shape_functions(group_elem, space_dim, matrix_type),
            frame_e,
            space_dim,
        )
        if space_dim == 1:
            return N_e_q
        Rn_e = get_rotation(frame_e, len(self.COMPONENTS[space_dim]) // 3)
        return FeArray.from_element_values(Rn_e, N_e_q.shape[1]).T @ N_e_q

    def get_strain_matrix(
        self,
        group_elem: "_GroupElem",
        frame_e: _types.FloatArray,
        space_dim: int,
        matrix_type: MatrixType = MatrixType.BEAM,
    ) -> FeArray.FeArrayALike:
        """B on global dofs (ne, nq, dpn, dpn·npe): ``B R``, `frame_e` (ne, 3, 3)."""
        return _get_on_global_dofs(
            self.get_local_strain_matrix(group_elem, space_dim, matrix_type),
            frame_e,
            space_dim,
        )

    def compute_element_stiffness(
        self,
        group_elem: "_GroupElem",
        D_e: _types.FloatArray,
        frame_e: _types.FloatArray,
        elements: _types.IntArray | None = None,
    ) -> np.ndarray:
        """``∫ Bᵀ D B`` on global dofs (ne, n, n), 0 outside `elements`; `D_e` (dpn, dpn) or per element, `frame_e` (ne, 3, 3)."""
        space_dim = _SPACE_DIM_FROM_DOF_N[np.shape(D_e)[-1]]
        B_e_q = self.get_local_strain_matrix(group_elem, space_dim, MatrixType.BEAM)
        return _integrate(
            group_elem,
            B_e_q,
            D_e,
            1.0,
            frame_e,
            space_dim,
            elements,
        )

    def compute_element_mass(
        self,
        group_elem: "_GroupElem",
        M_e: _types.FloatArray,
        frame_e: _types.FloatArray,
        rho: _types.Number | FeArray.FeArrayALike = 1.0,
        elements: _types.IntArray | None = None,
    ) -> np.ndarray:
        """``∫ ρ Nᵀ M N`` on global dofs (ne, n, n), 0 outside `elements`; `M_e` in the local frame."""
        space_dim = _SPACE_DIM_FROM_DOF_N[np.shape(M_e)[-1]]
        N_e_q = self.get_local_shape_functions(group_elem, space_dim, MatrixType.BEAM)
        return _integrate(
            group_elem,
            N_e_q,
            M_e,
            rho,
            frame_e,
            space_dim,
            elements,
        )

    def compute_internal_forces(
        self,
        group_elem: "_GroupElem",
        D_e: _types.FloatArray,
        frame_e: _types.FloatArray,
        u_e_q: FeArray.FeArrayALike,
        matrix_type: MatrixType = MatrixType.BEAM,
    ) -> FeArray:
        """Internal forces ``D · B · u`` (ne, nq, dpn), rows ``STRAINS``; `u_e_q` (ne, nq, dpn·npe, 1) in global components.

        Where B's shear rows are identically zero (Euler-Bernoulli), ``Ty = -dMz/dx`` and ``Tz = -dMy/dx``: the moment at the rule's points is fitted with a Legendre polynomial of degree nq-1, then differentiated; raises ``ValueError`` if nq < 2.
        """
        space_dim = _SPACE_DIM_FROM_DOF_N[np.shape(D_e)[-1]]
        B_e_q = self.get_strain_matrix(group_elem, frame_e, space_dim, matrix_type)
        ne, nq, num_rows = B_e_q.shape[:3]
        D_e_q = FeArray.broadcast(D_e, ne, nq, tensor_shape=(num_rows, num_rows))
        forces_e_q = D_e_q @ (B_e_q @ u_e_q)
        if space_dim == 1:
            return forces_e_q
        strains = self.STRAINS[space_dim]
        shear = [strains.index(name) for name in ("gy", "gz") if name in strains]
        if np.any(np.asarray(B_e_q)[:, :, shear]):
            return forces_e_q
        if nq < 2:
            raise ValueError(
                f"The shear recovery T = -dM/dx needs at least 2 points, {matrix_type} gives {nq} on {group_elem.elem_type}: use MatrixType.BEAM."
            )
        # (shear row, moment it is recovered from)
        for T, M in (("gy", "rz'"), ("gz", "ry'")):
            if T in strains:
                dM_dx = _differentiate(
                    group_elem, forces_e_q[:, :, strains.index(M)], matrix_type
                )
                forces_e_q[:, :, strains.index(T)] = -dM_dx
        return forces_e_q

    def __str__(self) -> str:
        return type(self).__name__


_SPACE_DIM_FROM_DOF_N = {
    len(components): space_dim
    for space_dim, components in _BeamFormulation.COMPONENTS.items()
}
"""beam space dimension from the size of its ``D`` (= components per node)"""


@cache
def _get_derivative_ref(
    elem_type: ElemType, matrix_type: MatrixType
) -> _types.FloatArray:
    """Matrix (nq, nq) giving d/dξ at `matrix_type`'s points of the Legendre polynomial of degree nq-1 through its values there, read-only."""
    xi_q = (
        GroupElemFactory._get_reference_element(elem_type)
        .get_quadrature(matrix_type)
        .coord[:, 0]
    )
    nq = xi_q.size
    dP = legendre.legder(np.eye(nq))
    dV = legendre.legvander(xi_q, max(nq - 2, 0)) @ dP[: max(nq - 1, 1)]
    derivative_q = dV @ np.linalg.inv(legendre.legvander(xi_q, nq - 1))
    derivative_q.flags.writeable = False
    return derivative_q


def _differentiate(
    group_elem: "_GroupElem", values_e_q: FeArray.FeArrayALike, matrix_type: MatrixType
) -> FeArray:
    """d/dx of `values_e_q` (ne, nq) given at `matrix_type`'s points, through their Legendre fit."""
    D_q = _get_derivative_ref(group_elem.elem_type, matrix_type)
    dvalues_e_q = np.asarray(values_e_q) @ D_q.T
    invJ_e_q = np.asarray(group_elem._get_inverse_jacobian_matrix(matrix_type))[
        :, :, 0, 0
    ]
    return FeArray.asfearray(invJ_e_q * dvalues_e_q)


def _get_on_global_dofs(
    local_e_q: FeArray.FeArrayALike, frame_e: _types.FloatArray, space_dim: int
) -> FeArray.FeArrayALike:
    """`local_e_q` (…, dpn·npe) on global dofs: ``· R``, R each element's frameᵀ on every node block; 1D beams have no rotation."""
    if space_dim == 1:
        return local_e_q
    r_e = get_rotation(frame_e, local_e_q.shape[-1] // 3)
    return local_e_q @ FeArray.from_element_values(r_e, local_e_q.shape[1])


def _integrate(
    group_elem: "_GroupElem",
    local_e_q: FeArray.FeArrayALike,
    X_e: _types.FloatArray,
    coef: _types.Number | FeArray.FeArrayALike,
    frame_e: _types.FloatArray,
    space_dim: int,
    elements: _types.IntArray | None,
) -> np.ndarray:
    """``∫ coef Aᵀ X A`` at ``MatrixType.BEAM`` (ne, n, n), A `local_e_q` on global dofs, 0 outside `elements`; `X_e` constant along each element."""
    wj_e_q = group_elem.get_weighted_jacobian(MatrixType.BEAM)
    ne, nq, num_rows = local_e_q.shape[:3]
    X_e_q = FeArray.broadcast(X_e, ne, nq, tensor_shape=(num_rows, num_rows))
    coef_e_q = FeArray.broadcast_coef(coef, ne, nq)
    coef_e_q, wj_e_q, local_e_q, X_e_q, frame_e = restrict(
        elements,
        coef_e_q,
        wj_e_q,
        local_e_q,
        X_e_q,
        frame_e,
    )
    A_e_q = _get_on_global_dofs(local_e_q, frame_e, space_dim)
    values_e = (coef_e_q * wj_e_q * (A_e_q.T @ X_e_q @ A_e_q)).integrate()
    return scatter(values_e, ne, elements)


def _get_dofs(space_dim: int, npe: int) -> _types.IntArray:
    """Element dofs (npe, dpn), node-major."""
    dpn = len(_BeamFormulation.COMPONENTS[space_dim])
    return np.arange(dpn * npe).reshape(npe, dpn)

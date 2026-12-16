# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

from functools import partialmethod
from typing import TYPE_CHECKING

# utilities
import numpy as np

# fem
if TYPE_CHECKING:
    from .....fem import Kinematics
from .....fem import FeArray
from .....fem._kelvin_mandel import (
    IDX,
    INDEX,
    expand_vector,
    reduce_matrix,
    reduce_vector,
)
from .....utilities import _params, _types

# others
from ...._utils import _IModel

from . import regularization as regularizations
from . import split as splits

# ----------------------------------------------
# Elasticity
# ----------------------------------------------
from ...elastic._laws import Isotropic, _Elastic

# ----------------------------------------------
# Phase field
# ----------------------------------------------


def expand_matrix(x: FeArray, dim: int) -> FeArray:
    """A (…, n, n) matrix of the ``dim`` components as a (…, 6, 6) Kelvin-Mandel one, zero elsewhere."""
    idx = IDX[dim]
    values = np.asarray(x)
    result = FeArray.zeros(*x.shape[:2], 6, 6)
    for i, a in enumerate(idx):
        for j, b in enumerate(idx):
            result[..., a, b] = values[..., i, j]
    return result


class PhaseField(_IModel):
    """Damage model of phase-field fracture: a split of the elastic energy and a crack regularization.

    The elastic law is not part of it: the simulation holds it.
    """

    def __check_split(self, value):
        if not isinstance(value, splits._Split):
            raise TypeError(
                f"split must be a {splits._Split.__name__} (e.g. {splits.Miehe()}), got {value!r}"
            )

    split: splits._Split = _params.InstanceParameter([partialmethod(__check_split)])
    """split used to decompose the elastic energy density"""

    def __check_regularization(self, value):
        if not isinstance(value, regularizations._Regularization):
            raise TypeError(
                f"regularization must be a {regularizations._Regularization.__name__} (e.g. {regularizations.AT2()}), got {value!r}"
            )

    regularization: regularizations._Regularization = _params.InstanceParameter(
        [partialmethod(__check_regularization)]
    )
    """crack regularization model"""

    Gc: float = _params.PositiveParameter()
    """critical energy release rate"""

    l0: float = _params.PositiveScalarParameter()
    """half crack width"""

    def __check_a(self, array: np.ndarray | None):
        if array is None:
            return
        if not isinstance(array, np.ndarray):
            raise TypeError("A must be a numpy array")
        if array.shape[-2:] not in ((2, 2), (3, 3)):
            raise ValueError("A must be a (2, 2) or (3, 3) array")

    A = _params.InstanceParameter([partialmethod(__check_a)])
    """matrix characterizing the weak anisotropy in the crack surface density function, None for the identity in the mesh's dimension"""

    def __init__(
        self,
        Gc: float | _types.FloatArray,
        l0: float,
        *,
        split: splits._Split,
        regularization: regularizations._Regularization,
        A: _types.FloatArray | None = None,
    ):
        """Creates a phase-field damage model.

        Parameters
        ----------
        Gc : float | np.ndarray
            critical energy release rate in J.m^-2
        l0 : float
            half crack width
        split : _Split
            split used to decompose the elastic energy density (see split)
        regularization : _Regularization
            AT1 or AT2 crack regularization model (see regularization)
        A : _types.FloatArray, optional
            matrix characterizing the weak anisotropy in the crack surface density function, by default the identity in the mesh's dimension.
        """
        self.Gc = Gc
        self.l0 = l0
        self.split = split
        self.regularization = regularization
        self.A = A

    def __str__(self) -> str:
        return super().__str__()

    @property
    def is_heterogeneous(self) -> bool:
        return isinstance(self.Gc, np.ndarray)

    @property
    def k(self) -> float | _types.FloatArray:
        """get diffusion therm, in J/m"""
        return 2 * self.Gc * self.l0 / self.cw

    @property
    def cw(self) -> float:
        """scaling parameter for accurate dissipation of crack energy"""
        return self.regularization.cw

    def get_reaction(self, psip_e_q: FeArray) -> FeArray:
        """Returns reaction therm"""
        return self.regularization.get_reaction(psip_e_q, self.Gc, self.l0)

    def get_source(self, psip_e_q: FeArray) -> FeArray:
        """Returns source therm"""
        return self.regularization.get_source(psip_e_q, self.Gc, self.l0)

    def get_degradation(
        self,
        kinematics: "Kinematics",
        d_n: _types.FloatArray,
        k_res=1e-12,
    ) -> FeArray:
        """Returns degradation function"""
        group_elem = kinematics.group_elem
        matrix_type = kinematics.matrix_type

        d_e_q = group_elem.interpolate_at_quadrature_points(d_n, matrix_type)
        g_e_q = FeArray.asfearray((1 - d_e_q) ** 2 + k_res)

        assert group_elem.num_elements == g_e_q.shape[0]
        assert (
            group_elem.get_quadrature(matrix_type).num_quadrature_points
            == g_e_q.shape[1]
        )

        return g_e_q

    def __get_strain_6(
        self, law: _Elastic, kinematics: "Kinematics", e_e_q: FeArray
    ) -> FeArray:
        """The Kelvin-Mandel 6 strain of the kinematics: ``e`` in 3D, else ε6 from the law's 2D hypothesis."""
        if e_e_q.shape[-1] == 6:
            return e_e_q
        if law.is_plane_strain:
            return kinematics.compute_epsilon_3d()
        return law.compute_epsilon_3d(kinematics)

    def _get_split_response(
        self, law: _Elastic, kinematics: "Kinematics"
    ) -> splits.SplitResponse:
        """The split response at the kinematics: on a 2D mesh the private in-plane path keeps the 9.0.0 numbers, otherwise the stiffness the staggered scheme freezes."""
        e_e_q = kinematics.compute_epsilon()
        if kinematics.dim == 2 and isinstance(self.split, splits._InPlaneSplit):
            return self.split._compute_in_plane(law, e_e_q)
        e6_e_q = self.__get_strain_6(law, kinematics, e_e_q)
        return self.split.compute_frozen(law, e6_e_q)

    def __compute_sigma_zz(
        self,
        law: _Elastic,
        kinematics: "Kinematics",
        response: splits.SplitResponse,
    ) -> tuple[FeArray, FeArray]:
        """The out-of-plane parts (σzz+, σzz-) of the in-plane response under plane strain, today's rule."""
        ne, nq = response.sp.shape[:2]
        zeros = FeArray.zeros(ne, nq)
        if not law.has_sigma3d:
            return zeros, zeros

        split = self.split

        if isinstance(split, splits.Bourdin):
            sigma3_e_q = law.compute_sigma_3d(kinematics)
            return sigma3_e_q[..., INDEX["zz"]], zeros

        if isinstance(split, splits.Zhang):
            sigma_zz = law.compute_sigma_3d(kinematics)[..., INDEX["zz"]]
            return FeArray.asfearray(np.maximum(sigma_zz, 0)), FeArray.asfearray(
                np.minimum(sigma_zz, 0)
            )

        assert isinstance(law, Isotropic)
        lamb = kinematics.broadcast_coef(law.get_lambda())

        if isinstance(split, splits.Miehe):
            epsilon_e_q = kinematics.compute_epsilon()
            trace = epsilon_e_q[..., 0] + epsilon_e_q[..., 1]
            return lamb * np.maximum(trace, 0), lamb * np.minimum(trace, 0)

        if isinstance(split, splits.MieheStress):
            S_e_q = kinematics.broadcast(law.get_compliance(2), tensor_shape=(3, 3))
            ep_e_q = S_e_q @ response.sp
            em_e_q = S_e_q @ response.sm
            return lamb * (ep_e_q[..., 0] + ep_e_q[..., 1]), lamb * (
                em_e_q[..., 0] + em_e_q[..., 1]
            )

        return zeros, zeros

    def __expand_in_plane(
        self,
        response: splits.SplitResponse,
        law: _Elastic,
        kinematics: "Kinematics",
    ) -> splits.SplitResponse:
        """The in-plane response as a Kelvin-Mandel 6 one: the in-plane block of the stiffnesses, the zz of the stresses under plane strain."""
        sp_e_q = expand_vector(response.sp, 2)
        sm_e_q = expand_vector(response.sm, 2)
        if law.is_plane_strain:
            sp_zz, sm_zz = self.__compute_sigma_zz(law, kinematics, response)
            sp_e_q[..., INDEX["zz"]] = sp_zz
            sm_e_q[..., INDEX["zz"]] = sm_zz
        return splits.SplitResponse(
            psip=response.psip,
            psim=response.psim,
            sp=sp_e_q,
            sm=sm_e_q,
            cp=expand_matrix(response.cp, 2),
            cm=expand_matrix(response.cm, 2),
        )

    def compute_split(
        self, law: _Elastic, kinematics: "Kinematics"
    ) -> splits.SplitResponse:
        """The split response in Kelvin-Mandel 6 (2D meshes included), from the frozen stiffness.

        On a 2D mesh the in-plane response is expanded: the stiffnesses keep their in-plane
        block, the stresses their in-plane parts plus today's zz rule under plane strain.
        """
        response = self._get_split_response(law, kinematics)
        if kinematics.dim == 3 or response.sp.shape[-1] == 6:
            return response
        return self.__expand_in_plane(response, law, kinematics)

    def compute_psi(
        self, law: _Elastic, kinematics: "Kinematics"
    ) -> tuple[FeArray, FeArray]:
        """Undegraded elastic energy densities ``(ψ⁺, ψ⁻)`` with ``ψ± = 1/2 σ± : ε``, shape (ne, nq)."""
        response = self._get_split_response(law, kinematics)
        return response.psip, response.psim

    def compute_sigma(
        self, law: _Elastic, kinematics: "Kinematics", d: _types.FloatArray
    ) -> FeArray:
        """Damaged stress ``σ = g(d)·σ⁺ + σ⁻`` for the nodal damage `d`, shape (ne, nq, 3 on a 2D mesh else 6)."""
        response = self._get_split_response(law, kinematics)
        g_e_q = self.get_degradation(kinematics, d)
        sigma_e_q = FeArray.asfearray(g_e_q * response.sp + response.sm)
        if kinematics.dim == 2 and sigma_e_q.shape[-1] == 6:
            return FeArray.asfearray(reduce_vector(sigma_e_q, 2))
        return sigma_e_q

    def compute_damaged_stiffness(
        self, law: _Elastic, kinematics: "Kinematics", d: _types.FloatArray
    ) -> FeArray:
        """Damaged stiffness ``c = g(d)·cP + cM`` for the nodal damage `d`, the in-plane block on a 2D mesh."""
        response = self._get_split_response(law, kinematics)
        g_e_q = self.get_degradation(kinematics, d)
        c_e_q = FeArray.asfearray(g_e_q * response.cp + response.cm)
        if kinematics.dim == 2 and c_e_q.shape[-1] == 6:
            return FeArray.asfearray(reduce_matrix(c_e_q, 2))
        return c_e_q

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
    INDEX,
    expand_vector,
    reduce_matrix,
)
from .....utilities import _params, _types

# others
from ...._utils import _IModel

from .regularization import AT2, _Regularization
from .split import Miehe, _InPlaneSplit, _Split

# ----------------------------------------------
# Elasticity
# ----------------------------------------------
from ...elastic._laws import _Elastic

# ----------------------------------------------
# Phase field
# ----------------------------------------------


class PhaseField(_IModel):
    """Damage model of phase-field fracture: a split of the elastic energy and a crack regularization.

    The elastic law is not part of it: the simulation holds it.
    """

    def __check_split(self, value):
        if not isinstance(value, _Split):
            raise TypeError(
                f"split must be a {_Split.__name__} (e.g. {Miehe()}), got {value!r}"
            )

    split: _Split = _params.InstanceParameter([partialmethod(__check_split)])
    """split used to decompose the elastic energy density"""

    def __check_regularization(self, value):
        if not isinstance(value, _Regularization):
            raise TypeError(
                f"regularization must be a {_Regularization.__name__} (e.g. {AT2()}), got {value!r}"
            )

    regularization: _Regularization = _params.InstanceParameter(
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
        split: _Split,
        regularization: _Regularization,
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

    def __compute_split(
        self, law: _Elastic, kinematics: "Kinematics"
    ) -> tuple[FeArray, FeArray, FeArray]:
        """(ε, cp, cm) at the kinematics: on a 2D mesh the private in-plane path keeps the 9.0.0 numbers, otherwise ``split.compute`` on the Kelvin-Mandel 6 strain."""
        e_e_q = kinematics.compute_epsilon()
        if kinematics.dim == 2 and isinstance(self.split, _InPlaneSplit):
            return e_e_q, *self.split._compute_in_plane(law, e_e_q)
        e6_e_q = self.__get_strain_6(law, kinematics, e_e_q)
        return e6_e_q, *self.split.compute(law, e6_e_q)

    def __expand_in_plane(
        self,
        law: _Elastic,
        e_e_q: FeArray,
        cp_e_q: FeArray,
        cm_e_q: FeArray,
    ) -> tuple[FeArray, FeArray]:
        """(σ⁺, σ⁻) of the in-plane stiffnesses in Kelvin-Mandel 6: the split's σzz rule under plane strain, 0 where it has none."""
        split = self.split
        assert isinstance(split, _InPlaneSplit)
        sp_e_q = expand_vector(cp_e_q @ e_e_q, 2)
        sm_e_q = expand_vector(cm_e_q @ e_e_q, 2)
        if law.is_plane_strain and split._has_sigma_zz(law):
            sp_zz, sm_zz = split._compute_in_plane_sigma_zz(law, e_e_q, cp_e_q, cm_e_q)
            sp_e_q[..., INDEX["zz"]] = sp_zz
            sm_e_q[..., INDEX["zz"]] = sm_zz
        return sp_e_q, sm_e_q

    def compute_psi(
        self, law: _Elastic, kinematics: "Kinematics"
    ) -> tuple[FeArray, FeArray]:
        """Undegraded elastic energy densities ``(ψ⁺, ψ⁻)`` with ``ψ± = 1/2 ε : c± : ε``, shape (ne, nq)."""
        e_e_q, cp_e_q, cm_e_q = self.__compute_split(law, kinematics)
        psip_e_q = FeArray.asfearray(0.5 * (e_e_q @ (cp_e_q @ e_e_q)))
        psim_e_q = FeArray.asfearray(0.5 * (e_e_q @ (cm_e_q @ e_e_q)))
        return psip_e_q, psim_e_q

    def compute_sigma(
        self, law: _Elastic, kinematics: "Kinematics", d: _types.FloatArray
    ) -> FeArray:
        """Damaged stress ``σ = g(d)·σ⁺ + σ⁻``, ``σ± = c± : ε``, for the nodal damage `d`, Kelvin-Mandel 6 (ne, nq, 6).

        On a 2D mesh a built-in split gives its in-plane parts and, under plane strain,
        its σzz rule (0 where it has none).
        """
        e_e_q, cp_e_q, cm_e_q = self.__compute_split(law, kinematics)
        if e_e_q.shape[-1] == 3:
            sp_e_q, sm_e_q = self.__expand_in_plane(law, e_e_q, cp_e_q, cm_e_q)
        else:
            sp_e_q, sm_e_q = cp_e_q @ e_e_q, cm_e_q @ e_e_q
        g_e_q = self.get_degradation(kinematics, d)
        return FeArray.asfearray(g_e_q * sp_e_q + sm_e_q)

    def compute_sigma_3d(
        self, law: _Elastic, kinematics: "Kinematics", d: _types.FloatArray
    ) -> FeArray:
        """Damaged stress (ne, nq, 6) in Kelvin-Mandel form, for results; plane stress σzz = 0, plane strain ``g(d)·σzz⁺ + σzz⁻`` where :meth:`_has_sigma3d`, else 0."""
        sigma_e_q = self.compute_sigma(law, kinematics, d)
        if kinematics.dim == 2 and not law.is_plane_strain:
            sigma_e_q[..., INDEX["zz"]] = 0
        return sigma_e_q

    def _has_sigma3d(self, law: _Elastic) -> bool:
        """The split defines σzz on a 2D mesh under plane strain."""
        split = self.split
        return not isinstance(split, _InPlaneSplit) or split._has_sigma_zz(law)

    def _has_epsilon3d(self, law: _Elastic) -> bool:
        """The split defines εzz on a 2D mesh under plane stress."""
        split = self.split
        return not isinstance(split, _InPlaneSplit) or split._has_epsilon_zz(law)

    def compute_damaged_stiffness(
        self, law: _Elastic, kinematics: "Kinematics", d: _types.FloatArray
    ) -> FeArray:
        """Damaged stiffness ``c = g(d)·cP + cM`` for the nodal damage `d`, the in-plane block on a 2D mesh."""
        _, cp_e_q, cm_e_q = self.__compute_split(law, kinematics)
        g_e_q = self.get_degradation(kinematics, d)
        c_e_q = FeArray.asfearray(g_e_q * cp_e_q + cm_e_q)
        if kinematics.dim == 2 and c_e_q.shape[-1] == 6:
            return FeArray.asfearray(reduce_matrix(c_e_q, 2))
        return c_e_q

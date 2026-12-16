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
from .....fem._kelvin_mandel import INDEX, expand_vector
from .....utilities import _params, _types

# others
from ...._utils import _IModel

from .regularization import AT2, _Regularization
from .split import Miehe, _Split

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

    def compute_psi(
        self, law: _Elastic, kinematics: "Kinematics"
    ) -> tuple[FeArray, FeArray]:
        """Undegraded elastic energy densities ``(ψ⁺, ψ⁻)`` with ``ψ± = 1/2 ε : c± : ε``, shape (ne, nq)."""
        epsilon_e_q = kinematics.compute_epsilon()
        cp_e_q, cm_e_q = self.split.compute(law, epsilon_e_q)
        psip_e_q = FeArray.asfearray(0.5 * (epsilon_e_q @ (cp_e_q @ epsilon_e_q)))
        psim_e_q = FeArray.asfearray(0.5 * (epsilon_e_q @ (cm_e_q @ epsilon_e_q)))
        return psip_e_q, psim_e_q

    def compute_sigma(
        self, law: _Elastic, kinematics: "Kinematics", d: _types.FloatArray
    ) -> FeArray:
        """Damaged stress ``σ = g(d)·σ⁺ + σ⁻``, ``σ± = c± : ε``, for the nodal damage `d`, in the kinematics' dimension (ne, nq, 3 or 6)."""
        epsilon_e_q = kinematics.compute_epsilon()
        cp_e_q, cm_e_q = self.split.compute(law, epsilon_e_q)
        g_e_q = self.get_degradation(kinematics, d)
        return FeArray.asfearray(g_e_q * (cp_e_q @ epsilon_e_q) + cm_e_q @ epsilon_e_q)

    def compute_sigma_3d(
        self, law: _Elastic, kinematics: "Kinematics", d: _types.FloatArray
    ) -> FeArray:
        """Damaged stress (ne, nq, 6) in Kelvin-Mandel form, for results; plane stress σzz = 0, plane strain ``g(d)·σzz⁺ + σzz⁻`` where :meth:`_has_sigma3d`, else 0."""
        dim = kinematics.dim
        epsilon_e_q = kinematics.compute_epsilon()
        cp_e_q, cm_e_q = self.split.compute(law, epsilon_e_q)
        g_e_q = self.get_degradation(kinematics, d)
        sigma_e_q = g_e_q * (cp_e_q @ epsilon_e_q) + cm_e_q @ epsilon_e_q
        sigma_e_q = FeArray.asfearray(expand_vector(sigma_e_q, dim))
        if dim == 2 and law.is_plane_strain and self._has_sigma3d(law):
            sp_zz_e_q, sm_zz_e_q = self.split._compute_sigma_zz(
                law, epsilon_e_q, cp_e_q, cm_e_q
            )
            sigma_e_q[..., INDEX["zz"]] = g_e_q * sp_zz_e_q + sm_zz_e_q
        return sigma_e_q

    def _has_sigma3d(self, law: _Elastic) -> bool:
        """The split defines σzz on a 2D mesh under plane strain."""
        return self.split._has_sigma_zz(law)

    def _has_epsilon3d(self, law: _Elastic) -> bool:
        """The split defines εzz on a 2D mesh under plane stress."""
        return self.split._has_epsilon_zz(law)

    def compute_damaged_stiffness(
        self, law: _Elastic, kinematics: "Kinematics", d: _types.FloatArray
    ) -> FeArray:
        """Damaged stiffness ``c = g(d)·cP + cM`` for the nodal damage `d`, in the kinematics' dimension."""
        epsilon_e_q = kinematics.compute_epsilon()
        cp_e_q, cm_e_q = self.split.compute(law, epsilon_e_q)
        g_e_q = self.get_degradation(kinematics, d)
        return FeArray.asfearray(g_e_q * cp_e_q + cm_e_q)

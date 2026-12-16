# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Isotropic energy splits: Bourdin, Amor, Miehe and MieheStress."""

import numpy as np

from ......fem import FeArray
from ......fem._kelvin_mandel import (
    compute_ixi,
    compute_spectral_projectors,
    compute_trace_signs,
)
from ......utilities import _types

from ....elastic._laws import Isotropic, _Elastic

from ._split import _InPlaneSplit


class _IsotropicSplit(_InPlaneSplit):
    """A split implemented for isotropic laws only."""

    def check(self, law: _Elastic) -> None:
        self._check_isotropic(law)

    def _check_isotropic(self, law: _Elastic) -> Isotropic:
        """Raises ``TypeError`` unless ``law`` is isotropic; returns it narrowed."""
        if not isinstance(law, Isotropic):
            raise TypeError(f"{self} is only implemented for Isotropic laws.")
        return law

    def _get_lambda_bulk(
        self, law: Isotropic, dim: int
    ) -> tuple[float | _types.FloatArray, float | _types.FloatArray]:
        """(lambda, bulk) in ``dim``: the 3D coefficients in 3D, the reduced stiffness' ones in 2D (lambda2 = C[0, 1], bulk2 = lambda2 + mu), whatever the 2D hypothesis."""
        if dim == 3:
            return law.get_lambda(), law.get_bulk()
        lamb = law.get_stiffness(2)[..., 0, 1]
        return lamb, lamb + law.get_mu()


class Bourdin(_InPlaneSplit):
    """[Bourdin 2000] DOI : 10.1016/S0022-5096(99)00028-9

    The whole undamaged energy is tensile: psi+ = psi0, psi- = 0; any law.
    """

    def _compute(
        self, law: _Elastic, epsilon: FeArray, dim: int
    ) -> tuple[FeArray, FeArray]:
        cp = self._get_stiffness(law, epsilon, dim)
        cm = FeArray.zeros(*cp.shape)
        return cp, cm

    def _has_sigma_zz(self, law: _Elastic) -> bool:
        return law.has_sigma3d

    def _has_epsilon_zz(self, law: _Elastic) -> bool:
        return True

    def _compute_in_plane_sigma_zz(
        self, law: _Elastic, epsilon: FeArray, cp: FeArray, cm: FeArray
    ) -> tuple[FeArray, FeArray]:
        """All of σzz is tensile."""
        return self._compute_elastic_sigma_zz(law, epsilon), FeArray.zeros(
            *epsilon.shape[:2]
        )


class Amor(_IsotropicSplit):
    """[Amor 2009] DOI : 10.1016/j.jmps.2009.04.011

    Derived from a potential; the compressive part is driven by the sign of the trace.
    """

    def _compute(
        self, law: _Elastic, epsilon: FeArray, dim: int
    ) -> tuple[FeArray, FeArray]:
        law = self._check_isotropic(law)
        rp, rm = compute_trace_signs(epsilon)

        ixi = compute_ixi(dim)

        mu = self._broadcast_coef(law.get_mu(), epsilon)
        _, bulk = self._get_lambda_bulk(law, dim)
        bulk = self._broadcast_coef(bulk, epsilon)

        cp = bulk * (rp * ixi) + 2 * mu * (np.eye(ixi.shape[0]) - 1 / dim * ixi)
        cm = bulk * (rm * ixi)
        return cp, cm


class Miehe(_IsotropicSplit):
    """[Miehe 2010] DOI : 10.1016/j.cma.2010.04.011

    Derived from a potential; the spectral split of the strain.
    """

    def _compute(
        self, law: _Elastic, epsilon: FeArray, dim: int
    ) -> tuple[FeArray, FeArray]:
        law = self._check_isotropic(law)
        projP, projM = compute_spectral_projectors(epsilon)
        rp, rm = compute_trace_signs(epsilon)

        ixi = compute_ixi(dim)

        mu = self._broadcast_coef(law.get_mu(), epsilon)
        lamb, _ = self._get_lambda_bulk(law, dim)
        lamb = self._broadcast_coef(lamb, epsilon)

        cp = lamb * (rp * ixi) + 2 * mu * projP
        cm = lamb * (rm * ixi) + 2 * mu * projM
        return cp, cm

    def _has_sigma_zz(self, law: _Elastic) -> bool:
        return law.has_sigma3d

    def _compute_in_plane_sigma_zz(
        self, law: _Elastic, epsilon: FeArray, cp: FeArray, cm: FeArray
    ) -> tuple[FeArray, FeArray]:
        """λ <tr ε>±, with εzz = 0."""
        lamb = self._broadcast_coef(self._check_isotropic(law).get_lambda(), epsilon)
        trace = epsilon[..., 0] + epsilon[..., 1]
        return lamb * np.maximum(trace, 0), lamb * np.minimum(trace, 0)


class MieheStress(_IsotropicSplit):
    """Miehe's split in stress.

    Derived from a potential for an isotropic law; the spectral split of the stress.
    """

    def _compute(
        self, law: _Elastic, epsilon: FeArray, dim: int
    ) -> tuple[FeArray, FeArray]:
        law = self._check_isotropic(law)
        C = self._get_stiffness(law, epsilon, dim)
        sigma = C @ epsilon

        projP, projM = compute_spectral_projectors(sigma)

        rp, rm = compute_trace_signs(sigma)

        ixi = compute_ixi(dim)

        E = self._broadcast_coef(law.E, epsilon)
        v = self._broadcast_coef(law.v, epsilon)
        mu = self._broadcast_coef(law.get_mu(), epsilon)

        if dim == 2:
            if not law.is_plane_strain:
                sP = ((1 + v) / E * projP) - (v / E * rp * ixi)
                sM = ((1 + v) / E * projM) - (v / E * rm * ixi)
            else:
                sP = ((1 + v) / E * projP) - (v * (1 + v) / E * rp * ixi)
                sM = ((1 + v) / E * projM) - (v * (1 + v) / E * rm * ixi)

        elif dim == 3:
            sP = (1 / (2 * mu) * projP) - (v / E * rp * ixi)
            sM = (1 / (2 * mu) * projM) - (v / E * rm * ixi)
        else:
            raise TypeError("dim error")

        cp = C.T @ sP @ C
        cm = C.T @ sM @ C
        return cp, cm

    def _has_sigma_zz(self, law: _Elastic) -> bool:
        """Only for ν ≥ 0."""
        law = self._check_isotropic(law)
        return law.has_sigma3d and bool(np.all(np.asarray(law.v) >= 0))

    def _compute_in_plane_sigma_zz(
        self, law: _Elastic, epsilon: FeArray, cp: FeArray, cm: FeArray
    ) -> tuple[FeArray, FeArray]:
        """λ tr(ε±), with ε± = S2 : σ± the strains of the in-plane stresses σ± = c±:ε."""
        law = self._check_isotropic(law)
        lamb = self._broadcast_coef(law.get_lambda(), epsilon)
        S = self._get_compliance(law, epsilon, 2)
        ep = S @ (cp @ epsilon)
        em = S @ (cm @ epsilon)
        return lamb * (ep[..., 0] + ep[..., 1]), lamb * (em[..., 0] + em[..., 1])

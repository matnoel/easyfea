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

from ....elastic._laws import Isotropic, _Elastic
from ......utilities import _types

from ._split import (
    _Split,
    SplitResponse,
    _InPlaneSplit,
    broadcast_coef,
    build_response,
    check_kelvin_6,
    get_stiffness,
    zeros_like_stiffness,
)


def get_lambda_bulk(
    law: Isotropic, dim: int
) -> tuple[float | _types.FloatArray, float | _types.FloatArray]:
    """(lambda, bulk) in ``dim``: the 3D coefficients in 3D, the reduced stiffness' ones in 2D (lambda2 = C[0, 1], bulk2 = lambda2 + mu), whatever the 2D hypothesis."""
    if dim == 3:
        return law.get_lambda(), law.get_bulk()
    lamb = law.get_stiffness(2)[..., 0, 1]
    return lamb, lamb + law.get_mu()


def check_isotropic(split: _Split, law: _Elastic) -> Isotropic:
    """Raises ``TypeError`` unless ``law`` is isotropic; returns it narrowed."""
    if not isinstance(law, Isotropic):
        raise TypeError(f"{split} is only implemented for Isotropic laws.")
    return law


class _IsotropicSplit(_InPlaneSplit):
    """A built-in split shared in-plane and 3D code path, selected by ``dim``."""

    def _compute(self, law: _Elastic, e: FeArray, dim: int) -> SplitResponse:
        raise NotImplementedError

    def compute(self, law: _Elastic, e: FeArray) -> SplitResponse:
        check_kelvin_6(e)
        self.check(law)
        return self._compute(law, e, 3)

    def _compute_in_plane(self, law: _Elastic, e: FeArray) -> SplitResponse:
        if e.shape[-1] != 3:
            raise ValueError("e must be a Kelvin-Mandel 3 vector in 2D.")
        self.check(law)
        return self._compute(law, e, 2)


class Bourdin(_IsotropicSplit):
    """[Bourdin 2000] DOI : 10.1016/S0022-5096(99)00028-9

    The whole undamaged energy is tensile: psi+ = psi0, psi- = 0.
    """

    def _compute(self, law: _Elastic, e: FeArray, dim: int) -> SplitResponse:
        cp = get_stiffness(law, e, dim)
        cm = zeros_like_stiffness(cp)
        return build_response(e, cp, cm)


class Amor(_IsotropicSplit):
    """[Amor 2009] DOI : 10.1016/j.jmps.2009.04.011

    Derived from a potential; the compressive part is driven by the sign of the trace.
    """

    def check(self, law: _Elastic) -> None:
        check_isotropic(self, law)

    def _compute(self, law: _Elastic, e: FeArray, dim: int) -> SplitResponse:
        law = check_isotropic(self, law)
        rp, rm = compute_trace_signs(e)

        ixi = compute_ixi(dim)

        mu = broadcast_coef(law.get_mu(), e)
        _, bulk = get_lambda_bulk(law, dim)
        bulk = broadcast_coef(bulk, e)

        cp = bulk * (rp * ixi) + 2 * mu * (np.eye(ixi.shape[0]) - 1 / dim * ixi)
        cm = bulk * (rm * ixi)
        return build_response(e, FeArray.asfearray(cp), FeArray.asfearray(cm))


class Miehe(_IsotropicSplit):
    """[Miehe 2010] DOI : 10.1016/j.cma.2010.04.011

    Derived from a potential; the spectral split of the strain.
    """

    def check(self, law: _Elastic) -> None:
        check_isotropic(self, law)

    def _compute(self, law: _Elastic, e: FeArray, dim: int) -> SplitResponse:
        law = check_isotropic(self, law)
        projP, projM = compute_spectral_projectors(e)
        rp, rm = compute_trace_signs(e)

        ixi = compute_ixi(dim)

        mu = broadcast_coef(law.get_mu(), e)
        lamb, _ = get_lambda_bulk(law, dim)
        lamb = broadcast_coef(lamb, e)

        cp = lamb * (rp * ixi) + 2 * mu * projP
        cm = lamb * (rm * ixi) + 2 * mu * projM
        return build_response(e, FeArray.asfearray(cp), FeArray.asfearray(cm))


class MieheStress(_IsotropicSplit):
    """Miehe's split in stress (the former ``STRESS``).

    Derived from a potential for an isotropic law; the spectral split of the stress.
    """

    def check(self, law: _Elastic) -> None:
        check_isotropic(self, law)

    def _compute(self, law: _Elastic, e: FeArray, dim: int) -> SplitResponse:
        law = check_isotropic(self, law)
        C = get_stiffness(law, e, dim)
        sigma = C @ e

        projP, projM = compute_spectral_projectors(sigma)

        rp, rm = compute_trace_signs(sigma)

        ixi = compute_ixi(dim)

        E = broadcast_coef(law.E, e)
        v = broadcast_coef(law.v, e)
        mu = broadcast_coef(law.get_mu(), e)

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
        return build_response(e, FeArray.asfearray(cp), FeArray.asfearray(cm))

# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Anisotropic and spectral energy splits: He, Zhang, SpectralStrain and SpectralStress."""

from ......fem import FeArray
from ......fem._kelvin_mandel import compute_spectral_projectors

from ....elastic._laws import _Elastic

from ._split import (
    SplitResponse,
    _InPlaneSplit,
    build_response,
    check_kelvin_6,
    get_compliance,
    get_stiffness,
)


class He(_InPlaneSplit):
    """[He Shao 2019] DOI : 10.1115/1.4042217

    Derived from a potential: the spectral split of the strain in the C^(1/2) metric.
    """

    def _compute(self, law: _Elastic, e: FeArray, dim: int) -> SplitResponse:
        sqrtC, inv_sqrtC = law.get_sqrt_stiffness_compliance(dim)
        C = get_stiffness(law, e, dim)

        sqrtC = FeArray.broadcast(sqrtC, *e.shape[:2], tensor_shape=sqrtC.shape[-2:])
        inv_sqrtC = FeArray.broadcast(
            inv_sqrtC, *e.shape[:2], tensor_shape=inv_sqrtC.shape[-2:]
        )

        epsilont = sqrtC @ e
        projPt, projMt = compute_spectral_projectors(epsilont)

        projP = inv_sqrtC @ projPt @ sqrtC
        projM = inv_sqrtC @ projMt @ sqrtC

        cp = C @ projP
        cm = C @ projM
        return build_response(e, FeArray.asfearray(cp), FeArray.asfearray(cm))

    def compute(self, law: _Elastic, e: FeArray) -> SplitResponse:
        check_kelvin_6(e)
        return self._compute(law, e, 3)

    def _compute_in_plane(self, law: _Elastic, e: FeArray) -> SplitResponse:
        if e.shape[-1] != 3:
            raise ValueError("e must be a Kelvin-Mandel 3 vector in 2D.")
        return self._compute(law, e, 2)


class Zhang(_InPlaneSplit):
    """[Zhang 2020] DOI : 10.1016/j.cma.2019.112643

    A stress split without a potential: sigma+ is not the derivative of psi+
    (finite differences, 2026-12-11).
    """

    def _compute(self, law: _Elastic, e: FeArray, dim: int) -> SplitResponse:
        C = get_stiffness(law, e, dim)
        sigma = C @ e
        projP, projM = compute_spectral_projectors(sigma)
        cp = projP @ C
        cm = projM @ C
        return build_response(e, FeArray.asfearray(cp), FeArray.asfearray(cm))

    def compute(self, law: _Elastic, e: FeArray) -> SplitResponse:
        check_kelvin_6(e)
        return self._compute(law, e, 3)

    def _compute_in_plane(self, law: _Elastic, e: FeArray) -> SplitResponse:
        if e.shape[-1] != 3:
            raise ValueError("e must be a Kelvin-Mandel 3 vector in 2D.")
        return self._compute(law, e, 2)


class _Spectral(_InPlaneSplit):
    """A spectral split with the cross terms either in the tensile part (True) or in the compressive one (False).

    The name says where the cross terms eps+:C:eps- + eps-:C:eps+ go; they are never
    dropped, so psi+ + psi- = psi0 either way. Derived from a potential.
    """

    _default_options = {"degrade_cross_terms": True}

    def __init__(self, degrade_cross_terms: bool = True):
        self.degrade_cross_terms = bool(degrade_cross_terms)

    def compute(self, law: _Elastic, e: FeArray) -> SplitResponse:
        raise NotImplementedError(
            "The exact tangent of a spectral split comes in 9.x; the simulation uses compute_frozen."
        )

    def compute_frozen(self, law: _Elastic, e: FeArray) -> SplitResponse:
        check_kelvin_6(e)
        return self._compute(law, e, 3)

    def _compute_in_plane(self, law: _Elastic, e: FeArray) -> SplitResponse:
        if e.shape[-1] != 3:
            raise ValueError("e must be a Kelvin-Mandel 3 vector in 2D.")
        return self._compute(law, e, 2)

    def _compute(self, law: _Elastic, e: FeArray, dim: int) -> SplitResponse:
        raise NotImplementedError


class SpectralStrain(_Spectral):
    """The spectral split of the strain (the former ``ANISOT_STRAIN`` / ``ANISOT_STRAIN_NO_CROSS``)."""

    def _compute(self, law: _Elastic, e: FeArray, dim: int) -> SplitResponse:
        C = get_stiffness(law, e, dim)
        projP, projM = compute_spectral_projectors(e)

        projPTC = projP.T @ C
        projMTc = projM.T @ C

        Cpp = projPTC @ projP
        Cpm = projPTC @ projM
        Cmm = projMTc @ projM
        Cmp = projMTc @ projP

        if self.degrade_cross_terms:
            cp = Cpp + Cpm + Cmp
            cm = Cmm
        else:
            cp = Cpp
            cm = Cmm + Cpm + Cmp

        return build_response(e, FeArray.asfearray(cp), FeArray.asfearray(cm))


class SpectralStress(_Spectral):
    """The spectral split of the stress (the former ``ANISOT_STRESS`` / ``ANISOT_STRESS_NO_CROSS``)."""

    def _compute(self, law: _Elastic, e: FeArray, dim: int) -> SplitResponse:
        C = get_stiffness(law, e, dim)
        sigma = C @ e
        projP, projM = compute_spectral_projectors(sigma)

        Cp = projP @ C
        Cm = projM @ C

        S = get_compliance(law, e, dim)

        ps = Cp.T @ S
        ms = Cm.T @ S

        Cpp = ps @ Cp
        Cpm = ps @ Cm
        Cmm = ms @ Cm
        Cmp = ms @ Cp

        if self.degrade_cross_terms:
            cp = Cpp + Cpm + Cmp
            cm = Cmm
        else:
            cp = Cpp
            cm = Cmm + Cpm + Cmp

        return build_response(e, FeArray.asfearray(cp), FeArray.asfearray(cm))

# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Anisotropic and spectral energy splits: He, Zhang, SpectralStrain and SpectralStress."""

import numpy as np

from ......fem import FeArray
from ......fem._kelvin_mandel import compute_spectral_projectors

from ....elastic._laws import _Elastic

from ._split import _InPlaneSplit


class He(_InPlaneSplit):
    """[He Shao 2019] DOI : 10.1115/1.4042217

    Derived from a potential: the spectral split of the strain in the C^(1/2) metric.
    """

    def _compute(
        self, law: _Elastic, epsilon: FeArray, dim: int
    ) -> tuple[FeArray, FeArray]:
        sqrtC, inv_sqrtC = law.get_sqrt_stiffness_compliance(dim)
        C = self._get_stiffness(law, epsilon, dim)

        tensor_shape = sqrtC.shape[-2:]
        sqrtC = self._broadcast(sqrtC, epsilon, tensor_shape=tensor_shape)
        inv_sqrtC = self._broadcast(inv_sqrtC, epsilon, tensor_shape=tensor_shape)

        epsilont = sqrtC @ epsilon
        projPt, projMt = compute_spectral_projectors(epsilont)

        projP = inv_sqrtC @ projPt @ sqrtC
        projM = inv_sqrtC @ projMt @ sqrtC

        cp = C @ projP
        cm = C @ projM
        return cp, cm


class Zhang(_InPlaneSplit):
    """[Zhang 2020] DOI : 10.1016/j.cma.2019.112643

    A stress split without a potential: sigma+ is not the derivative of psi+
    (finite differences, 2026-12-11).
    """

    def _compute(
        self, law: _Elastic, epsilon: FeArray, dim: int
    ) -> tuple[FeArray, FeArray]:
        C = self._get_stiffness(law, epsilon, dim)
        sigma = C @ epsilon
        projP, projM = compute_spectral_projectors(sigma)
        cp = projP @ C
        cm = projM @ C
        return cp, cm

    def _has_sigma_zz(self, law: _Elastic) -> bool:
        return law.has_sigma3d and self._is_z_a_symmetry_axis(law)

    def _has_epsilon_zz(self, law: _Elastic) -> bool:
        return self._is_z_a_symmetry_axis(law)

    def _compute_in_plane_sigma_zz(
        self, law: _Elastic, epsilon: FeArray, cp: FeArray, cm: FeArray
    ) -> tuple[FeArray, FeArray]:
        """<σzz>±."""
        sigma_zz = self._compute_elastic_sigma_zz(law, epsilon)
        return FeArray.asfearray(np.maximum(sigma_zz, 0)), FeArray.asfearray(
            np.minimum(sigma_zz, 0)
        )


class _Spectral(_InPlaneSplit):
    """A spectral split with the cross terms either in the tensile part (True) or in the compressive one (False).

    The name says where the cross terms eps+:C:eps- + eps-:C:eps+ go; they are never
    dropped, so psi+ + psi- = psi0 either way. Derived from a potential.

    cp and cm are not yet the tangents of sp = cp:epsilon and sm = cm:epsilon: they
    lack the (dP+/d epsilon)^T:(C eps+) term of the derivative of the spectral
    projectors (9.x, with the split evaluated on the current iterate). That term
    vanishes on epsilon, so the stresses are right and the frozen-stiffness staggered
    scheme is unaffected; ``_check_contract`` fails on the tangent until then.
    """

    _default_options = {"degrade_cross_terms": True}

    def __init__(self, degrade_cross_terms: bool = True):
        self.degrade_cross_terms = bool(degrade_cross_terms)


class SpectralStrain(_Spectral):
    """The spectral split of the strain (the former ``ANISOT_STRAIN`` / ``ANISOT_STRAIN_NO_CROSS``)."""

    def _compute(
        self, law: _Elastic, epsilon: FeArray, dim: int
    ) -> tuple[FeArray, FeArray]:
        C = self._get_stiffness(law, epsilon, dim)
        projP, projM = compute_spectral_projectors(epsilon)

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

        return cp, cm


class SpectralStress(_Spectral):
    """The spectral split of the stress (the former ``ANISOT_STRESS`` / ``ANISOT_STRESS_NO_CROSS``)."""

    def _compute(
        self, law: _Elastic, epsilon: FeArray, dim: int
    ) -> tuple[FeArray, FeArray]:
        C = self._get_stiffness(law, epsilon, dim)
        sigma = C @ epsilon
        projP, projM = compute_spectral_projectors(sigma)

        Cp = projP @ C
        Cm = projM @ C

        S = self._get_compliance(law, epsilon, dim)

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

        return cp, cm

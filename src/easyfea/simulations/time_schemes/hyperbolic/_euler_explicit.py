# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

from ._hyperbolic import _Hyperbolic


class EulerExplicit(_Hyperbolic):
    r"""Symplectic (semi-implicit) Euler (first order, linear only, conditionally stable for :math:`\dt < 2 / \omega_{max}`): solves :math:`\Mrm\,\arm^n = \Frm^n - \Crm\vrm^n - \Krm\urm^n`, then :math:`\vrm^{n+1} = \vrm^n + \dt\arm^n`, :math:`\urm^{n+1} = \urm^n + \dt\vrm^{n+1}`."""

    solves_for = "a"

    def evaluate_t(self, x, u_tn, v_tn, a_tn):
        return u_tn, v_tn, x

    def evaluate_tnp1(self, x, u_tn, v_tn, a_tn):
        dt = self.dt
        v_tnp1 = v_tn + dt * x
        return u_tn + dt * v_tnp1, v_tnp1, x

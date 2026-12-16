# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""The split contract: the tensile and compressive stiffnesses of the undamaged elastic energy."""

from abc import ABC, abstractmethod

import numpy as np

from ......fem import FeArray
from ......fem._kelvin_mandel import IDX, INDEX, expand_vector
from ......utilities import _types

from ....elastic._laws import _Elastic


class _Split(ABC):
    """A split of the undamaged elastic energy into a tensile part, degraded by the damage, and a compressive part.

    :meth:`compute` returns the stiffnesses (cp, cm) at the Kelvin-Mandel strain ε, 3 components on a 2D mesh, 6 in 3D, with cp + cm = C, the law's stiffness in that dimension, and c± the tangent of σ± = c±:ε; then ψ± = 1/2 ε:σ±. A split must handle both dimensions (9.x sends only 6). Override :meth:`check` to refuse a law; test with :meth:`_check_contract`.
    """

    _default_options: dict[str, object] = {}
    """Options whose default value is not shown by ``str``."""

    @abstractmethod
    def compute(self, law: _Elastic, epsilon: FeArray) -> tuple[FeArray, FeArray]:
        """(cp, cm), (ne, nq, n, n), at the Kelvin-Mandel strain ``epsilon`` (ne, nq, n), n = 3 in 2D, 6 in 3D; cp + cm = the law's stiffness in that dimension."""

    def check(self, law: _Elastic) -> None:
        """Raise ``TypeError`` for a law the split cannot handle; accepts any law by default."""
        return None

    # ----------------------------------------------
    # Contract checks
    # ----------------------------------------------

    _CONTRACT_TOL = 1e-10
    """Relative tolerance of the exact identity cp + cm = C."""

    _TANGENT_TOL = 1e-5
    """Relative tolerance of the tangents against their finite difference."""

    def _check_contract(self, law: _Elastic, epsilon: FeArray) -> None:
        """Raises ``AssertionError`` unless cp + cm = C and c± is the tangent of c±:ε at ``epsilon`` (central difference along one direction), away from the split's kinks."""
        cp, cm = self.compute(law, epsilon)
        C = self._get_stiffness(law, epsilon)
        v = np.cos(np.arange(1, epsilon.shape[-1] + 1))
        h = 1e-6 * max(1.0, float(np.abs(np.asarray(epsilon)).max()))
        epsilon_forward = FeArray.asfearray(epsilon + h * v)
        epsilon_backward = FeArray.asfearray(epsilon - h * v)
        cp_forward, cm_forward = self.compute(law, epsilon_forward)
        cp_backward, cm_backward = self.compute(law, epsilon_backward)
        self.__check_close("cp + cm = C", cp + cm, C, self._CONTRACT_TOL)
        self.__check_close(
            "cp the tangent of cp:ε",
            cp @ v,
            (cp_forward @ epsilon_forward - cp_backward @ epsilon_backward) / (2 * h),
            self._TANGENT_TOL,
        )
        self.__check_close(
            "cm the tangent of cm:ε",
            cm @ v,
            (cm_forward @ epsilon_forward - cm_backward @ epsilon_backward) / (2 * h),
            self._TANGENT_TOL,
        )

    def __check_close(self, identity: str, actual, expected, tol: float) -> None:
        """Raises ``AssertionError`` naming the split and the identity when the relative error exceeds ``tol``."""
        actual, expected = np.asarray(actual), np.asarray(expected)
        scale = max(float(np.linalg.norm(expected)), float(np.linalg.norm(actual)))
        error = float(np.linalg.norm(actual - expected)) / scale if scale > 0 else 0.0
        if not error <= tol:
            raise AssertionError(
                f"{self} breaks {identity}: relative error {error:.1e} > {tol:.0e}"
            )

    # ----------------------------------------------
    # zz on a 2D mesh: the 8.1.0 rules, results only (deleted by 9.x)
    # ----------------------------------------------

    def _has_sigma_zz(self, law: _Elastic) -> bool:
        """σzz is defined on a 2D mesh under plane strain: no, unless the split overrides it."""
        return False

    def _compute_sigma_zz(
        self, law: _Elastic, epsilon: FeArray, cp: FeArray, cm: FeArray
    ) -> tuple[FeArray, FeArray]:
        """(σzz+, σzz-) of the 2D stiffnesses ``cp``, ``cm`` at ``epsilon`` under plane strain, where :meth:`_has_sigma_zz`; 0 by default."""
        zeros = FeArray.zeros(*epsilon.shape[:2])
        return zeros, zeros

    def _has_epsilon_zz(self, law: _Elastic) -> bool:
        """εzz is defined on a 2D mesh under plane stress, as the undamaged Poisson contraction (the 8.1.0 value): no, unless the split overrides it."""
        return False

    @classmethod
    def _compute_elastic_sigma_zz(cls, law: _Elastic, epsilon: FeArray) -> FeArray:
        """The undamaged elastic σzz = (C3 : ε6)zz of the in-plane strain ``epsilon`` under plane strain (εzz = 0)."""
        epsilon_6 = expand_vector(epsilon, 2)
        return (cls._get_stiffness(law, epsilon_6) @ epsilon_6)[..., INDEX["zz"]]

    @staticmethod
    def _is_z_a_symmetry_axis(law: _Elastic) -> bool:
        """z is normal to a symmetry plane of C3: in-plane ε and εzz never shear the thickness."""
        C3 = law.get_stiffness(3)
        shears = [INDEX["yz"], INDEX["xz"]]
        coupling = C3[..., shears, :][..., [*IDX[2], INDEX["zz"]]]
        return bool(np.all(np.abs(coupling) <= 1e-12 * np.abs(C3).max()))

    # ----------------------------------------------
    # Helpers
    # ----------------------------------------------

    @staticmethod
    def _get_dim(epsilon: FeArray) -> int:
        """The dimension of the Kelvin-Mandel strain ``epsilon``: 2 for 3 components, 3 for 6."""
        num_strains = epsilon.shape[-1]
        if num_strains not in (3, 6):
            raise ValueError(
                f"epsilon must be a Kelvin-Mandel 3 or 6 vector, got {num_strains}."
            )
        return 2 if num_strains == 3 else 3

    @staticmethod
    def _broadcast(
        value, epsilon: FeArray, *, tensor_shape: tuple[int, ...] = ()
    ) -> FeArray:
        """``value`` held at the points of ``epsilon``, ``(ne, nq, *tensor_shape)``."""
        return FeArray.broadcast(value, *epsilon.shape[:2], tensor_shape=tensor_shape)

    @staticmethod
    def _broadcast_coef(value: float | _types.FloatArray, epsilon: FeArray):
        """A modulus at the points of ``epsilon``: a uniform value stays a float, a heterogeneous one is (ne, nq)."""
        return FeArray.broadcast_coef(value, *epsilon.shape[:2])

    @classmethod
    def _get_stiffness(cls, law: _Elastic, epsilon: FeArray) -> FeArray:
        """The law's stiffness in the dimension of ``epsilon``, at its points, (ne, nq, n, n)."""
        n = epsilon.shape[-1]
        C = law.get_stiffness(cls._get_dim(epsilon))
        return cls._broadcast(C, epsilon, tensor_shape=(n, n))

    @classmethod
    def _get_compliance(cls, law: _Elastic, epsilon: FeArray) -> FeArray:
        """The law's compliance in the dimension of ``epsilon``, at its points, (ne, nq, n, n)."""
        n = epsilon.shape[-1]
        S = law.get_compliance(cls._get_dim(epsilon))
        return cls._broadcast(S, epsilon, tensor_shape=(n, n))

    def _get_options(self) -> dict[str, object]:
        return {
            key: value
            for key, value in vars(self).items()
            if self._default_options.get(key) != value
        }

    def __str__(self) -> str:
        options = self._get_options()
        if not options:
            return type(self).__name__
        inner = ", ".join(f"{key}={value}" for key, value in options.items())
        return f"{type(self).__name__}({inner})"

    def __eq__(self, other: object) -> bool:
        return type(self) is type(other) and vars(self) == vars(other)

    def __hash__(self) -> int:
        return hash((type(self), tuple(sorted(vars(self).items()))))

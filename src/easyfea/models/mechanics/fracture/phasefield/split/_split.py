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

    :meth:`compute` returns the stiffnesses (cp, cm), with cp + cm = C and c± the tangent of σ± = c±:ε; then ψ± = 1/2 ε:σ±. Override :meth:`check` to refuse a law; test with :meth:`_check_contract`.
    """

    _default_options: dict[str, object] = {}
    """Options whose default value is not shown by ``str``."""

    @abstractmethod
    def compute(self, law: _Elastic, epsilon: FeArray) -> tuple[FeArray, FeArray]:
        """(cp, cm), (ne, nq, 6, 6), at the Kelvin-Mandel 6 strain ``epsilon``."""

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
        num_strains = epsilon.shape[-1]
        dim = 3 if num_strains == 6 else 2
        cp, cm = self.compute(law, epsilon)
        C = self._get_stiffness(law, epsilon, dim)
        v = np.cos(np.arange(1, num_strains + 1))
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

    @staticmethod
    def _check_kelvin_6(epsilon: FeArray) -> None:
        """Raises ``ValueError`` unless ``epsilon`` is a Kelvin-Mandel 6 vector."""
        if epsilon.shape[-1] != 6:
            raise ValueError(
                "epsilon must be a Kelvin-Mandel 6 vector, "
                f"got {epsilon.shape[-1]} components."
            )

    @staticmethod
    def _broadcast(
        value, epsilon: FeArray, *, tensor_shape: tuple[int, ...] = ()
    ) -> FeArray:
        """``value`` held at the points of ``epsilon``, (ne, nq, *tensor_shape)."""
        return FeArray.broadcast(value, *epsilon.shape[:2], tensor_shape=tensor_shape)

    @staticmethod
    def _broadcast_coef(value: float | _types.FloatArray, epsilon: FeArray):
        """A modulus at the points of ``epsilon``: a uniform value stays a float, a heterogeneous one is (ne, nq)."""
        return FeArray.broadcast_coef(value, *epsilon.shape[:2])

    @classmethod
    def _get_stiffness(cls, law: _Elastic, epsilon: FeArray, dim: int) -> FeArray:
        """The law's stiffness in ``dim`` at the points of ``epsilon``, (ne, nq, n, n)."""
        num_strains = epsilon.shape[-1]
        return cls._broadcast(
            law.get_stiffness(dim), epsilon, tensor_shape=(num_strains, num_strains)
        )

    @classmethod
    def _get_compliance(cls, law: _Elastic, epsilon: FeArray, dim: int) -> FeArray:
        """The law's compliance in ``dim`` at the points of ``epsilon``, (ne, nq, n, n)."""
        num_strains = epsilon.shape[-1]
        return cls._broadcast(
            law.get_compliance(dim), epsilon, tensor_shape=(num_strains, num_strains)
        )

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


class _InPlaneSplit(_Split):
    """A split computed by one code path for the 2D in-plane strain (3 components) and for 3D, keeping the numbers of the 9.0.0 phase-field model.

    The phase-field model calls :meth:`_compute_in_plane` on a 2D mesh and expands the
    stresses to Kelvin-Mandel 6, with :meth:`_compute_in_plane_sigma_zz` under plane strain.
    This private path is deleted by the 9.x engine.
    """

    @abstractmethod
    def _compute(
        self, law: _Elastic, epsilon: FeArray, dim: int
    ) -> tuple[FeArray, FeArray]:
        """(cp, cm) at the Kelvin-Mandel ``dim`` strain ``epsilon`` (3 in-plane, 6 in 3D)."""

    def compute(self, law: _Elastic, epsilon: FeArray) -> tuple[FeArray, FeArray]:
        self._check_kelvin_6(epsilon)
        self.check(law)
        return self._compute(law, epsilon, 3)

    def _compute_in_plane(
        self, law: _Elastic, epsilon: FeArray
    ) -> tuple[FeArray, FeArray]:
        """(cp, cm), (ne, nq, 3, 3), at the in-plane Kelvin-Mandel 3 strain ``epsilon``, shape (ne, nq, 3)."""
        if epsilon.shape[-1] != 3:
            raise ValueError("epsilon must be a Kelvin-Mandel 3 vector in 2D.")
        self.check(law)
        return self._compute(law, epsilon, 2)

    def _has_sigma_zz(self, law: _Elastic) -> bool:
        """σzz is defined in 2D under plane strain: no, unless the split overrides it."""
        return False

    def _has_epsilon_zz(self, law: _Elastic) -> bool:
        """εzz is defined in 2D under plane stress: no, unless the split overrides it."""
        return False

    def _compute_in_plane_sigma_zz(
        self, law: _Elastic, epsilon: FeArray, cp: FeArray, cm: FeArray
    ) -> tuple[FeArray, FeArray]:
        """(σzz+, σzz-) of the in-plane stiffnesses ``cp``, ``cm`` at ``epsilon`` under plane strain, where :meth:`_has_sigma_zz`; 0 by default."""
        zeros = FeArray.zeros(*epsilon.shape[:2])
        return zeros, zeros

    @classmethod
    def _compute_elastic_sigma_zz(cls, law: _Elastic, epsilon: FeArray) -> FeArray:
        """The undamaged elastic σzz = (C3 : ε6)zz of the in-plane strain ``epsilon`` under plane strain (εzz = 0)."""
        epsilon_6 = expand_vector(epsilon, 2)
        return (cls._get_stiffness(law, epsilon_6, 3) @ epsilon_6)[..., INDEX["zz"]]

    @staticmethod
    def _is_z_a_symmetry_axis(law: _Elastic) -> bool:
        """z is normal to a symmetry plane of C3: in-plane ε and εzz never shear the thickness."""
        C3 = law.get_stiffness(3)
        shears = [INDEX["yz"], INDEX["xz"]]
        coupling = C3[..., shears, :][..., [*IDX[2], INDEX["zz"]]]
        return bool(np.all(np.abs(coupling) <= 1e-12 * np.abs(C3).max()))

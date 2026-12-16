# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""The split contract: what a split of the undamaged elastic energy returns."""

from abc import ABC, abstractmethod
from typing import NamedTuple

import numpy as np

from ......fem import FeArray
from ......fem._kelvin_mandel import IDX, INDEX, expand_vector
from ......utilities import _types

from ....elastic._laws import _Elastic


class SplitResponse(NamedTuple):
    """The parts of the undamaged elastic energy density, their stresses and their tangents.

    psi0 = psip + psim is the undamaged energy density, 1/2 e:C:e, and psip drives the
    damage. sp + sm is the undamaged stress, C:e; the damaged stress is g(d)*sp + sm.
    cp = d sp/de and cm = d sm/de are the tangents of those stresses, so cp + cm = C and
    the damaged tangent is g(d)*cp + cm.

    cp:e = sp and cm:e = sm always: the stresses are positively homogeneous of degree 1
    in e (sp(t*e) = t*sp(e) for t > 0), so their tangent satisfies it (Euler), and the
    staggered scheme freezes cp and cm from the previous iterate.

    For a split derived from a potential, sp = d psip/de and sm = d psim/de; a split
    without one says so in its docstring. Every array is in Kelvin-Mandel notation,
    6 components (2D meshes included), e being (ne, nq, 6).
    """

    psip: FeArray
    psim: FeArray
    sp: FeArray
    sm: FeArray
    cp: FeArray
    cm: FeArray

    @classmethod
    def from_stiffnesses(cls, e: FeArray, cp: FeArray, cm: FeArray) -> "SplitResponse":
        """The response of the stiffnesses cp and cm: sp = cp:e, sm = cm:e, psip = 1/2 e:sp, psim = 1/2 e:sm, all FeArray.

        It honours cp:e = sp by construction; cp and cm must be the tangents of sp and sm
        for the response to honour the whole contract (see :meth:`_Split._check_contract`).
        """
        cp = FeArray.asfearray(cp)
        cm = FeArray.asfearray(cm)
        sp = FeArray.asfearray(cp @ e)
        sm = FeArray.asfearray(cm @ e)
        psip = FeArray.asfearray(0.5 * (e @ sp))
        psim = FeArray.asfearray(0.5 * (e @ sm))
        return cls(psip, psim, sp, sm, cp, cm)


class _Split(ABC):
    """A split of the undamaged elastic energy density into a tensile part, degraded by the damage, and a compressive part.

    Subclass it and implement :meth:`compute`; override :meth:`check` to refuse the
    laws the split does not support. Call :meth:`_check_contract` in the tests of a
    split to check that it honours the :class:`SplitResponse` contract.
    """

    _default_options: dict[str, object] = {}
    """Options whose default value is not shown by ``str``."""

    @abstractmethod
    def compute(self, law: _Elastic, e: FeArray) -> SplitResponse:
        """The split of the undamaged energy at the Kelvin-Mandel 6 strain ``e``, shape (ne, nq, 6)."""

    def check(self, law: _Elastic) -> None:
        """Raise ``TypeError`` for a law the split cannot handle; accepts any law by default."""
        return None

    # ----------------------------------------------
    # Contract checks
    # ----------------------------------------------

    _CONTRACT_TOL = 1e-10
    """Relative tolerance of the exact identities of the contract."""

    def _check_contract(self, law: _Elastic, e: FeArray) -> None:
        """Raises ``AssertionError`` unless :meth:`compute` honours the :class:`SplitResponse` contract at ``e``.

        Checked in order: psip + psim = 1/2 e:C:e, sp + sm = C:e, cp + cm = C, cp:e = sp
        and cm:e = sm (machine precision), then cp = d sp/de and cm = d sm/de against
        central finite differences (tol 1e-5). ``e`` is a Kelvin-Mandel 6 strain with the
        (ne, nq) of the law's heterogeneous parameters, away from the kinks of the split
        (a zero eigenvalue or trace).
        """
        self.__check_energy(law, e)
        self.__check_stress(law, e)
        self.__check_stiffness(law, e)
        self.__check_secant(law, e)
        self.__check_tangent(law, e)

    def __check_energy(self, law: _Elastic, e: FeArray) -> None:
        """psip + psim = 1/2 e:C:e."""
        response = self.compute(law, e)
        C = self._get_stiffness(law, e, 3)
        self.__check_close(
            "psip + psim = 1/2 e:C:e",
            response.psip + response.psim,
            0.5 * (e @ (C @ e)),
            self._CONTRACT_TOL,
        )

    def __check_stress(self, law: _Elastic, e: FeArray) -> None:
        """sp + sm = C:e."""
        response = self.compute(law, e)
        C = self._get_stiffness(law, e, 3)
        self.__check_close(
            "sp + sm = C:e", response.sp + response.sm, C @ e, self._CONTRACT_TOL
        )

    def __check_stiffness(self, law: _Elastic, e: FeArray) -> None:
        """cp + cm = C."""
        response = self.compute(law, e)
        C = self._get_stiffness(law, e, 3)
        self.__check_close(
            "cp + cm = C", response.cp + response.cm, C, self._CONTRACT_TOL
        )

    def __check_secant(self, law: _Elastic, e: FeArray) -> None:
        """cp:e = sp and cm:e = sm, which the staggered scheme needs."""
        response = self.compute(law, e)
        self.__check_close(
            "cp:e = sp", response.cp @ e, response.sp, self._CONTRACT_TOL
        )
        self.__check_close(
            "cm:e = sm", response.cm @ e, response.sm, self._CONTRACT_TOL
        )

    def __check_tangent(self, law: _Elastic, e: FeArray, *, tol: float = 1e-5) -> None:
        """cp = d sp/de and cm = d sm/de, against central finite differences."""
        response = self.compute(law, e)
        h = 1e-6 * max(1.0, float(np.abs(np.asarray(e)).max()))
        for j in range(e.shape[-1]):
            ep, em = e.copy(), e.copy()
            ep[..., j] += h
            em[..., j] -= h
            plus, minus = self.compute(law, ep), self.compute(law, em)
            self.__check_close(
                f"cp[:, {j}] = d sp/de_{j}",
                response.cp[..., :, j],
                (plus.sp - minus.sp) / (2 * h),
                tol,
            )
            self.__check_close(
                f"cm[:, {j}] = d sm/de_{j}",
                response.cm[..., :, j],
                (plus.sm - minus.sm) / (2 * h),
                tol,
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
    def _check_kelvin_6(e: FeArray) -> None:
        """Raises ``ValueError`` unless ``e`` is a Kelvin-Mandel 6 vector."""
        if e.shape[-1] != 6:
            raise ValueError(
                f"e must be a Kelvin-Mandel 6 vector, got {e.shape[-1]} components."
            )

    @staticmethod
    def _broadcast(value, e: FeArray, *, tensor_shape: tuple[int, ...] = ()) -> FeArray:
        """``value`` held at the points of ``e``, (ne, nq, *tensor_shape)."""
        return FeArray.broadcast(value, *e.shape[:2], tensor_shape=tensor_shape)

    @staticmethod
    def _broadcast_coef(value: float | _types.FloatArray, e: FeArray):
        """A modulus at the points of ``e``: a uniform value stays a float, a heterogeneous one is (ne, nq)."""
        return FeArray.broadcast_coef(value, *e.shape[:2])

    @classmethod
    def _get_stiffness(cls, law: _Elastic, e: FeArray, dim: int) -> FeArray:
        """The law's stiffness in ``dim`` at the points of ``e``, (ne, nq, n, n)."""
        num_strains = e.shape[-1]
        return cls._broadcast(
            law.get_stiffness(dim), e, tensor_shape=(num_strains, num_strains)
        )

    @classmethod
    def _get_compliance(cls, law: _Elastic, e: FeArray, dim: int) -> FeArray:
        """The law's compliance in ``dim`` at the points of ``e``, (ne, nq, n, n)."""
        num_strains = e.shape[-1]
        return cls._broadcast(
            law.get_compliance(dim), e, tensor_shape=(num_strains, num_strains)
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
    result to Kelvin-Mandel 6, with :meth:`_compute_in_plane_sigma_zz` under plane strain.
    This private path is deleted by the 9.x engine.
    """

    @abstractmethod
    def _compute(self, law: _Elastic, e: FeArray, dim: int) -> SplitResponse:
        """The split on the Kelvin-Mandel ``dim`` strain ``e`` (3 in-plane, 6 in 3D)."""

    def compute(self, law: _Elastic, e: FeArray) -> SplitResponse:
        self._check_kelvin_6(e)
        self.check(law)
        return self._compute(law, e, 3)

    def _compute_in_plane(self, law: _Elastic, e: FeArray) -> SplitResponse:
        """The split on the in-plane Kelvin-Mandel 3 strain ``e``, shape (ne, nq, 3)."""
        if e.shape[-1] != 3:
            raise ValueError("e must be a Kelvin-Mandel 3 vector in 2D.")
        self.check(law)
        return self._compute(law, e, 2)

    def _has_sigma_zz(self, law: _Elastic) -> bool:
        """σzz is defined in 2D under plane strain: no, unless the split overrides it."""
        return False

    def _has_epsilon_zz(self, law: _Elastic) -> bool:
        """εzz is defined in 2D under plane stress: no, unless the split overrides it."""
        return False

    def _compute_in_plane_sigma_zz(
        self, law: _Elastic, e: FeArray, response: SplitResponse
    ) -> tuple[FeArray, FeArray]:
        """(σzz+, σzz-) of the in-plane ``response`` at ``e`` under plane strain, where :meth:`_has_sigma_zz`; 0 by default."""
        zeros = FeArray.zeros(*e.shape[:2])
        return zeros, zeros

    @classmethod
    def _compute_elastic_sigma_zz(cls, law: _Elastic, e: FeArray) -> FeArray:
        """The undamaged elastic σzz = (C3 : ε6)zz of the in-plane strain ``e`` under plane strain (εzz = 0)."""
        e6 = expand_vector(e, 2)
        return (cls._get_stiffness(law, e6, 3) @ e6)[..., INDEX["zz"]]

    @staticmethod
    def _is_z_a_symmetry_axis(law: _Elastic) -> bool:
        """z is normal to a symmetry plane of C3: in-plane ε and εzz never shear the thickness."""
        C3 = law.get_stiffness(3)
        shears = [INDEX["yz"], INDEX["xz"]]
        coupling = C3[..., shears, :][..., [*IDX[2], INDEX["zz"]]]
        return bool(np.all(np.abs(coupling) <= 1e-12 * np.abs(C3).max()))

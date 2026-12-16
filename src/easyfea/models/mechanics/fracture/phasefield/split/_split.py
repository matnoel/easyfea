# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""The split contract: what a split of the undamaged elastic energy returns."""

from abc import ABC, abstractmethod
from typing import NamedTuple


from ......fem import FeArray
from ......utilities import _types

from ....elastic._laws import _Elastic


class SplitResponse(NamedTuple):
    """The parts of the undamaged elastic energy density, their stresses and their tangents.

    psi0 = psip + psim is the undamaged energy density (1/2 e:C:e for an elastic law) and
    psip drives the damage. sp + sm is the undamaged stress (C:e); the damaged stress is
    g(d)*sp + sm. cp = d sp/de and cm = d sm/de are the tangents of those stresses, so
    cp + cm = C for an elastic law and the damaged tangent is g(d)*cp + cm.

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
        """The secant response of the stiffnesses cp and cm: sp = cp:e, sm = cm:e, psip = 1/2 e:sp, psim = 1/2 e:sm, all FeArray.

        This is what compute_frozen must return, cp:e = sp. A split whose exact tangent is
        not its secant builds its SplitResponse directly.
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

    Subclass it and implement :meth:`compute`. Override :meth:`compute_frozen` when
    the tangent is not a good frozen stiffness for the staggered scheme, and
    :meth:`check` to refuse the laws the split does not support.
    """

    _default_options: dict[str, object] = {}
    """Options whose default value is not shown by ``str``."""

    @abstractmethod
    def compute(self, law: _Elastic, e: FeArray) -> SplitResponse:
        """The split of the undamaged energy at the Kelvin-Mandel 6 strain ``e``, shape (ne, nq, 6)."""

    def compute_frozen(self, law: _Elastic, e: FeArray) -> SplitResponse:
        """The stiffness the staggered scheme freezes from the previous iterate; defaults to :meth:`compute`."""
        return self.compute(law, e)

    def check(self, law: _Elastic) -> None:
        """Raise ``TypeError`` for a law the split cannot handle; accepts any law by default."""
        return None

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
    result to Kelvin-Mandel 6. This private path is deleted by the 9.x engine.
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

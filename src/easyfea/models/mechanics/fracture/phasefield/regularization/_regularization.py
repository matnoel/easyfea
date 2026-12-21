# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""The crack regularization contract."""

from abc import ABC, abstractmethod

import numpy as np

from ......fem import FeArray
from ......utilities import _types


class _Regularization(ABC):
    """The crack density function w(d), its scale cw, and the damage reaction and source it gives."""

    @property
    @abstractmethod
    def cw(self) -> float:
        """Scaling parameter for accurate dissipation of crack energy."""

    @abstractmethod
    def compute_crack_density(self, d: FeArray) -> FeArray:
        """The crack density function w(d)."""

    def get_reaction(self, psip: FeArray, Gc: float | _types.FloatArray, l0: float):
        """The damage reaction, in J/m3."""
        raise NotImplementedError

    def get_source(self, psip: FeArray, Gc: float | _types.FloatArray, l0: float):
        """The damage source, in J/m3."""
        raise NotImplementedError

    def __str__(self) -> str:
        return type(self).__name__

    def __eq__(self, other: object) -> bool:
        return type(self) is type(other) and vars(self) == vars(other)

    def __hash__(self) -> int:
        return hash((type(self), tuple(sorted(vars(self).items()))))


def broadcast_gc(Gc: float | _types.FloatArray, psip: FeArray) -> FeArray | float:
    """Gc at the points of ``psip``: a uniform value stays a float."""
    return FeArray.broadcast_coef(Gc, *psip.shape[:2])


class AT1(_Regularization):
    """The linear crack density w(d) = d, cw = 8/3, with an elastic threshold psi_c."""

    @property
    def cw(self) -> float:
        return 8 / 3

    def compute_crack_density(self, d: FeArray) -> FeArray:
        return FeArray.asfearray(d)

    @staticmethod
    def get_elastic_threshold(
        Gc: float | _types.FloatArray, l0: float
    ) -> float | _types.FloatArray:
        """psi_c = 3 Gc / (16 l0), the psi+ below which no damage starts, in J/m3."""
        return 3 * Gc / (16 * l0)

    def get_reaction(
        self, psip: FeArray, Gc: float | _types.FloatArray, l0: float
    ) -> FeArray:
        """2 max(psi+, psi_c): below psi_c, the damage decays over √2 l0 instead of filling the body."""
        psic = self.get_elastic_threshold(broadcast_gc(Gc, psip), l0)
        return FeArray.asfearray(2 * np.maximum(psip, psic))

    def get_source(
        self, psip: FeArray, Gc: float | _types.FloatArray, l0: float
    ) -> FeArray:
        """max(2 (psi+ - psi_c), 0)."""
        psic = self.get_elastic_threshold(broadcast_gc(Gc, psip), l0)
        f = 2 * (psip - psic)
        abs_f = abs(f)
        return FeArray.asfearray((f + abs_f) / 2)


class AT2(_Regularization):
    """The quadratic crack density w(d) = d^2, cw = 2."""

    @property
    def cw(self) -> float:
        return 2

    def compute_crack_density(self, d: FeArray) -> FeArray:
        return FeArray.asfearray(d**2)

    def get_reaction(
        self, psip: FeArray, Gc: float | _types.FloatArray, l0: float
    ) -> FeArray:
        Gc_e_q = broadcast_gc(Gc, psip)
        return FeArray.asfearray(2 * psip + (Gc_e_q / l0))

    def get_source(
        self, psip: FeArray, Gc: float | _types.FloatArray, l0: float
    ) -> FeArray:
        return FeArray.asfearray(2 * psip)

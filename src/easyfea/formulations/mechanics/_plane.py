# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

from abc import ABC, abstractmethod

from ...fem import FeArray, inv
from ...fem._kelvin_mandel import reduce_matrix
from .._planar import Planar


class _Plane(Planar, ABC):
    """A planar solid: reduces a (…, 6, 6) Kelvin–Mandel stiffness or compliance to its (…, 3, 3) in-plane form."""

    @abstractmethod
    def reduce_stiffness(self, C3: FeArray.FeArrayALike) -> FeArray.FeArrayALike:
        """The (…, 3, 3) in-plane stiffness of the (…, 6, 6) stiffness ``C3``."""

    @abstractmethod
    def reduce_compliance(self, S3: FeArray.FeArrayALike) -> FeArray.FeArrayALike:
        """The (…, 3, 3) in-plane compliance of the (…, 6, 6) compliance ``S3``."""


class PlaneStrain(_Plane):
    """Plane strain (εzz = 0): restricts the stiffness."""

    def reduce_stiffness(self, C3: FeArray.FeArrayALike) -> FeArray.FeArrayALike:
        return reduce_matrix(C3, 2)

    def reduce_compliance(self, S3: FeArray.FeArrayALike) -> FeArray.FeArrayALike:
        return inv(self.reduce_stiffness(inv(S3)))


class PlaneStress(_Plane):
    """Plane stress (σzz = 0): restricts the compliance."""

    def reduce_compliance(self, S3: FeArray.FeArrayALike) -> FeArray.FeArrayALike:
        return reduce_matrix(S3, 2)

    def reduce_stiffness(self, C3: FeArray.FeArrayALike) -> FeArray.FeArrayALike:
        return inv(self.reduce_compliance(inv(C3)))

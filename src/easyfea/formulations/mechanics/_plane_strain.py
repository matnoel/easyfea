# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.


from ...fem import FeArray, inv
from ...fem._kelvin_mandel import reduce_matrix
from ...utilities import _types
from .._planar import Planar


class PlaneStrain(Planar):
    """Plane strain (εzz = 0)."""

    def reduce_stiffness(self, C3: _types.AnyArray) -> FeArray.FeArrayALike:
        """The in-plane (…, 3, 3) Kelvin–Mandel components of a (…, 6, 6) stiffness."""
        return reduce_matrix(C3, 2)

    def reduce_compliance(self, S3: _types.AnyArray) -> FeArray.FeArrayALike:
        """The (…, 3, 3) in-plane compliance: the inverse of the reduced stiffness of the (…, 6, 6) compliance ``S3``."""
        return inv(self.reduce_stiffness(inv(S3)))

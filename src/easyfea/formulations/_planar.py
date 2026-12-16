# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

from ..utilities import _params
from ._formulation import _Formulation


class Planar(_Formulation):
    """A 2D mesh extruded over a thickness."""

    thickness: float = _params.StrictlyPositiveScalarParameter()
    """out-of-plane thickness"""

    def __init__(self, thickness: float = 1.0):
        """Creates a planar formulation.

        Parameters
        ----------
        thickness : float, optional
            out-of-plane thickness (strictly positive), by default 1.0
        """
        self.thickness = thickness

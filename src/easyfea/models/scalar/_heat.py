# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

# utilities
import numpy as np

from .._utils import _IModel
from ...utilities import _params

# ----------------------------------------------
# Heat
# ----------------------------------------------


class Heat(_IModel):
    """Heat class."""

    dim: int = _params.ParameterInValues([1])

    # Heat anisot with different diffusion coefficients for each direction! k becomes a matrix
    k = _params.PositiveParameter()
    """conductivity [W m^-1]"""

    c = _params.PositiveParameter()
    """mass heat capacity [J K^-1 kg^-1]"""

    thickness: float = _params.PositiveScalarParameter()

    def __init__(self, k: float, c=0.0, thickness: float = 1.0):
        """Creates a heat model.

        Parameters
        ----------
        k : float
            conductivity [W m^-1]
        c : float, optional
            mass heat capacity [J K^-1 kg^-1], by default 0.0
        thickness : float, optional
            thickness of part, by default 1.0
        """
        self.dim = 1
        self.k = k
        self.c = c
        self.thickness = thickness

    @property
    def is_heterogeneous(self) -> bool:
        return isinstance(self.k, np.ndarray) or isinstance(self.c, np.ndarray)

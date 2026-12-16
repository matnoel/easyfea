# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

# utilities
import numpy as np

from .._utils import _IModel
from ...formulations import Planar
from ...utilities import _params
from ...utilities._observers import Event, Observable, _IObserver

# ----------------------------------------------
# Heat
# ----------------------------------------------


class Heat(_IModel, _IObserver):
    """Heat class."""

    dim: int = _params.ParameterInValues([1])

    # anisotropic conduction (one coefficient per direction) would make k a matrix
    k = _params.PositiveParameter()
    """conductivity [W m^-1 K^-1]"""

    c = _params.PositiveParameter()
    """mass heat capacity [J K^-1 kg^-1]"""

    formulation: Planar = _params.ObservedParameter(Planar)
    """what a 2D mesh leaves out of the 3D body: any ``Planar``, a ``PlaneStrain`` or ``PlaneStress`` too, so one object can carry the thickness of a solid and of its heat model"""

    @property
    def thickness(self) -> float:  # type: ignore[override]
        """the formulation's thickness, read-only (until simu-container)"""
        return self.formulation.thickness

    def __init__(self, k: float, c=0.0, *, formulation: Planar | None = None):
        """Creates a heat model.

        Parameters
        ----------
        k : float
            conductivity [W m^-1 K^-1]
        c : float, optional
            mass heat capacity [J K^-1 kg^-1], by default 0.0
        formulation : Planar, optional
            what a 2D mesh leaves out of the 3D body, holding the thickness, by default a new ``Planar()``
        """
        self.dim = 1
        self.k = k
        self.c = c
        if formulation is None:
            formulation = Planar()
        self.formulation = formulation

    def _update(self, observable: Observable, event: Event) -> None:
        if event is Event.FORMULATION_MODIFIED:
            self.request_update()
        else:
            self._raise_unhandled(event)

    @property
    def is_heterogeneous(self) -> bool:
        return isinstance(self.k, np.ndarray) or isinstance(self.c, np.ndarray)

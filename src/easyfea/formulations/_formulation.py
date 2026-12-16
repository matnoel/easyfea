# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

from abc import ABC

from ..utilities import Event, Observable, _params


class _Formulation(Observable, _params.Updatable, ABC):
    """A formulation: what a reduced mesh leaves out of the 3D body: the assumption replacing the missing dimension and, for a planar body, its thickness. Mutable: a change notifies the models that hold it."""

    def request_update(self, value=True) -> None:
        super().request_update(value)
        if value:
            self._notify(Event.FORMULATION_MODIFIED)

    def _get_parameters(self) -> dict[str, object]:
        """Parameters declared as ``_params`` descriptors, base classes first."""
        parameters: dict[str, object] = {}
        for cls in reversed(type(self).__mro__):
            for name, attr in vars(cls).items():
                if isinstance(attr, _params._Parameter) and name in self.__dict__:
                    parameters[name] = getattr(self, name)
        return parameters

    def __str__(self) -> str:
        text = f"{type(self).__name__}:"
        for name, value in self._get_parameters().items():
            text += f"\n{name} = {value}"
        return text

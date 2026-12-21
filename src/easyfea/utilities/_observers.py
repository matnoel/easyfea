# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

from abc import ABC, abstractmethod
from enum import Enum
from typing import NoReturn


class Event(str, Enum):
    """What changed, sent by an observable to its observers."""

    MESH_MODIFIED = "MESH_MODIFIED"
    """The mesh's geometry changed."""
    MODEL_MODIFIED = "MODEL_MODIFIED"
    """A model requested an update."""
    SIMULATION_MODIFIED = "SIMULATION_MODIFIED"
    """One of a simulation's own parameters was written."""

    def __str__(self) -> str:
        return self.value


class Observable:
    """The observable interface"""

    @property
    def observers(self):
        """Oberservers looking for the observable obect"""
        try:
            return self.__observers.copy()
        except AttributeError:
            # here self.__observers has not been created yet
            self.__observers: list[_IObserver] = []
            return self.__observers.copy()

    def _get_state_without_observers(self) -> dict:
        """The instance's state with no observers, for a `__getstate__`: a copy or a pickle does not carry the objects observing it."""
        state = self.__dict__.copy()
        state.pop("_Observable__observers", None)
        return state

    def _add_observer(self, observer) -> None:
        """Add observer."""

        if not isinstance(observer, _IObserver):
            from .terminal import print_error

            print_error(f"observer must be an {_IObserver.__name__}")
            return

        if observer not in self.observers:
            self.__observers.append(observer)

    def _remove_observer(self, observer) -> None:
        """Remove the observer."""

        if observer in self.observers:
            self.__observers.remove(observer)

    def _notify(self, event: Event) -> None:
        """Notifies the observers."""

        [observer._update(self, event) for observer in self.observers]


class _IObserver(ABC):
    """The observer interface"""

    @abstractmethod
    def _update(self, observable: Observable, event: Event) -> None:
        """Receive an update/event from an observable object (observer pattern)."""

    def _raise_unhandled(self, event: Event) -> NoReturn:
        """Raise for an event this observer does not handle."""
        raise NotImplementedError(
            f"{type(self).__name__} does not handle the event {event}."
        )

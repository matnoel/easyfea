# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Observers, observed parameters, a cached method and the stand-ins of the terminal, the paths and the timer."""

import os
import platform
from types import SimpleNamespace

import numpy as np
import pytest

from easyfea import Tic, paths
from easyfea.utilities import Event, Observable, _IObserver, _params
from easyfea.utilities._cache import cache_computed_values


class Counter:
    """Counts the calls of its cached method."""

    def __init__(self) -> None:
        self.calls = 0

    @cache_computed_values
    def twice(self, x, scale=1):
        self.calls += 1
        return np.full(2, x * scale, dtype=float)


@pytest.fixture
def counter() -> Counter:
    return Counter()


class Recorder(_IObserver):
    """An observer that keeps what it is told."""

    def __init__(self):
        self.events: list[tuple[Observable, Event]] = []

    def _update(self, observable: Observable, event: Event) -> None:
        self.events.append((observable, event))


@pytest.fixture
def new_observer() -> type[Recorder]:
    """The observer class: call it for a fresh observer."""
    return Recorder


class Model(_params.Updatable):
    def request_update(self, value=True) -> None:
        super().request_update(value)


class Part(Observable):
    def __init__(self, value: float = 1.0):
        self.value = value


class OtherPart(Observable):
    pass


class Holder(Recorder, _params.Updatable):
    part = _params.ObservedParameter(Part)

    def __init__(self, part: Part):
        super().__init__()
        self.part = part

    def request_update(self, value=True) -> None:
        super().request_update(value)


class EitherHolder(_IObserver):
    part = _params.ObservedParameter((Part, OtherPart))

    def _update(self, observable: Observable, event: Event) -> None:
        pass


class Checked(_params.Updatable):
    positive = _params.PositiveParameter()
    negative = _params.NegativeParameter()
    open_interval = _params.IntervalooParameter(0, 1)
    closed_interval = _params.IntervalccParameter(0, 1)

    def request_update(self, value=True) -> None:
        super().request_update(value)


class NotAnObserver:
    part = _params.ObservedParameter(Part)


class NotObservable:
    pass


class PlainHolder(_IObserver):
    part = _params.ObservedParameter(NotObservable)

    def _update(self, observable: Observable, event: Event) -> None:
        pass


@pytest.fixture
def holders() -> SimpleNamespace:
    """The classes of the parameter tests (module level: a holder is pickled by name)."""
    return SimpleNamespace(
        Model=Model,
        Checked=Checked,
        Part=Part,
        OtherPart=OtherPart,
        Holder=Holder,
        EitherHolder=EitherHolder,
        NotAnObserver=NotAnObserver,
        NotObservable=NotObservable,
        PlainHolder=PlainHolder,
    )


@pytest.fixture
def empty_history():
    """The `Tic` history, empty before and after the test."""
    Tic.clear()
    yield
    Tic.clear()


def execute_code_block(script_vars: dict) -> str:
    """Stands for sphinx-gallery's frame, where `paths` reads the running script."""
    return paths.dirname()


@pytest.fixture
def gallery(monkeypatch):
    """The docs build is on; the result is sphinx-gallery's frame."""
    monkeypatch.setenv("EASYFEA_BUILDING_GALLERY", "1")
    return execute_code_block


@pytest.fixture
def commands(monkeypatch) -> list[str]:
    """The commands `terminal.clear` hands to the system, not run."""
    calls: list[str] = []
    monkeypatch.setattr(os, "system", calls.append)
    monkeypatch.delenv("EASYFEA_BUILDING_GALLERY", raising=False)
    return calls


@pytest.fixture
def operating_system(monkeypatch):
    """`operating_system("Windows")` makes `platform.system()` answer it."""
    return lambda name: monkeypatch.setattr(platform, "system", lambda: name)

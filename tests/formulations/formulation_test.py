# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

from easyfea import formulations
from easyfea.utilities import Event, Observable, _IObserver, _params


class Recorder(_IObserver):
    def __init__(self):
        self.events: list[tuple[Observable, Event]] = []

    def _update(self, observable: Observable, event: Event) -> None:
        self.events.append((observable, event))


class Thick(formulations._Formulation):
    value = _params.ScalarParameter()

    def __init__(self, value: float = 2.0):
        self.value = value


def test_request_update_notifies_formulation_modified():
    formulation, recorder = Thick(), Recorder()
    formulation._add_observer(recorder)
    formulation.request_update()
    assert recorder.events == [(formulation, Event.FORMULATION_MODIFIED)]


def test_request_update_false_notifies_nobody():
    formulation, recorder = Thick(), Recorder()
    formulation._add_observer(recorder)
    formulation.request_update(False)
    assert recorder.events == []
    assert not formulation.needs_update


def test_writing_a_parameter_notifies_every_observer():
    formulation, first, second = Thick(), Recorder(), Recorder()
    formulation._add_observer(first)
    formulation._add_observer(second)
    formulation.value = 3.0
    assert len(first.events) == len(second.events) == 1


def test_str_shows_the_class_name_and_parameters():
    assert str(Thick(2.5)) == "Thick:\nvalue = 2.5"


def test_the_package_exposes_its_classes():
    assert issubclass(formulations.Planar, formulations._Formulation)
    assert issubclass(formulations.mechanics.PlaneStrain, formulations.Planar)
    assert issubclass(formulations.mechanics.PlaneStress, formulations.Planar)

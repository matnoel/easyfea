# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import pytest

from easyfea.utilities import Event, Observable, _IObserver


def test_Event():
    assert str(Event.MODEL_MODIFIED) == "MODEL_MODIFIED"


def test_Observable():
    assert Observable().observers == []


def test_Observable_observers(new_observer, subtests):
    observable = Observable()

    with subtests.test("is a copy"):
        observable.observers.append(new_observer())
        assert observable.observers == []

    with subtests.test("lists the observers added"):
        observer = new_observer()
        observable._add_observer(observer)
        assert observable.observers == [observer]


def test_Observable__get_state_without_observers(new_observer, subtests):
    observable, observer = Observable(), new_observer()
    observable.value = 1.0
    observable._add_observer(observer)

    with subtests.test("keeps the state but the observers"):
        assert observable._get_state_without_observers() == {"value": 1.0}

    with subtests.test("leaves the instance as it is"):
        observable._get_state_without_observers()["value"] = 2.0
        assert observable.value == 1.0
        assert observable.observers == [observer]

    with subtests.test("of an instance never observed is its state"):
        bare = Observable()
        bare.value = 1.0
        assert bare._get_state_without_observers() == {"value": 1.0}


def test_Observable__add_observer(new_observer, capsys, subtests):
    with subtests.test("adds an observer once"):
        observable, observer = Observable(), new_observer()
        observable._add_observer(observer)
        observable._add_observer(observer)
        assert observable.observers == [observer]

    with subtests.test("rejects a non-observer"):
        observable = Observable()
        observable._add_observer(object())
        assert observable.observers == []
        assert "observer must be an _IObserver" in capsys.readouterr().out


def test_Observable__remove_observer(new_observer, subtests):
    with subtests.test("removes it"):
        observable, observer = Observable(), new_observer()
        observable._add_observer(observer)
        observable._remove_observer(observer)
        assert observable.observers == []

    with subtests.test("ignores an unknown observer"):
        observable, observer = Observable(), new_observer()
        observable._add_observer(observer)
        observable._remove_observer(new_observer())
        assert observable.observers == [observer]


def test_Observable__notify(new_observer):
    observable, first, second = Observable(), new_observer(), new_observer()
    observable._add_observer(first)
    observable._add_observer(second)
    observable._notify(Event.MESH_MODIFIED)
    assert first.events == second.events == [(observable, Event.MESH_MODIFIED)]


def test__IObserver(subtests):
    with subtests.test("cannot be instantiated without _update"):
        with pytest.raises(TypeError):
            _IObserver()  # type: ignore[abstract]


def test__IObserver__update(new_observer):
    observable, observer = Observable(), new_observer()
    observable._add_observer(observer)
    observable._notify(Event.MESH_MODIFIED)
    observable._notify(Event.MODEL_MODIFIED)
    assert observer.events == [
        (observable, Event.MESH_MODIFIED),
        (observable, Event.MODEL_MODIFIED),
    ]


def test__IObserver__raise_unhandled(new_observer):
    with pytest.raises(NotImplementedError, match="Recorder.*MODEL_MODIFIED"):
        new_observer()._raise_unhandled(Event.MODEL_MODIFIED)

# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import pickle
import re

import numpy as np
import pytest

from easyfea.utilities import Event, _params


def test_Updatable_request_update(holders, subtests):
    Part, OtherPart, Holder = holders.Part, holders.OtherPart, holders.Holder

    with subtests.test("cannot be instantiated without request_update"):
        with pytest.raises(TypeError):
            _params.Updatable()  # type: ignore[abstract]

    with subtests.test("sets needs_update"):
        model = holders.Model()
        model.request_update(False)
        assert model.needs_update is False
        model.request_update()
        assert model.needs_update is True

    with subtests.test("registers the owner and requests an update"):
        part = Part()
        holder = Holder(Part())
        holder.request_update(False)
        holder.part = part
        assert part.observers == [holder]
        assert holder.needs_update is True

    with subtests.test("moves the registration on reassignment"):
        old, new = Part(), Part()
        holder = Holder(old)
        holder.part = new
        assert old.observers == []
        assert new.observers == [holder]

    with subtests.test("registers once when the held object is reassigned"):
        part = Part()
        holder = Holder(part)
        holder.part = part
        assert part.observers == [holder]

    with subtests.test("returns the held object itself"):
        part = Part()
        holder = Holder(part)
        assert holder.part is part
        holder.part.value = 2.0
        assert part.value == 2.0

    with subtests.test("returns the descriptor on the class"):
        assert isinstance(Holder.part, _params.ObservedParameter)

    for value in [OtherPart(), None]:
        with subtests.test("rejects a wrong kind and None", value=value):
            with pytest.raises(TypeError, match="part"):
                Holder(Part()).part = value  # type: ignore[assignment]

    with subtests.test("names the expected and the given types"):
        with pytest.raises(TypeError, match=r"part.*Part.*OtherPart"):
            Holder(Part()).part = OtherPart()  # type: ignore[assignment]

    for value in [Part(), OtherPart()]:
        with subtests.test("accepts each class of a tuple kind", value=value):
            holder = holders.EitherHolder()
            holder.part = value
            assert holder.part is value

    with subtests.test("raises AttributeError when read unset"):
        holder = holders.EitherHolder()
        with pytest.raises(AttributeError, match="EitherHolder.*part"):
            holder.part
        assert not hasattr(holder, "part")
        assert getattr(holder, "part", None) is None

    with subtests.test("rejects an owner that is not an observer"):
        with pytest.raises(TypeError, match="_IObserver"):
            holders.NotAnObserver().part = Part()

    with subtests.test("rejects a value that is not observable"):
        with pytest.raises(TypeError, match="Observable"):
            holders.PlainHolder().part = holders.NotObservable()

    with subtests.test("notifies both owners of one object"):
        part = Part()
        first, second = Holder(part), Holder(part)
        part._notify(Event.MODEL_MODIFIED)
        assert first.events == second.events == [(part, Event.MODEL_MODIFIED)]

    with subtests.test("keeps the other owner registered when one replaces it"):
        part = Part()
        first, second = Holder(part), Holder(part)
        first.part = Part()
        assert part.observers == [second]

    with subtests.test("survives a pickle round trip"):
        holder = pickle.loads(pickle.dumps(Holder(Part(3.0))))
        assert holder.part.value == 3.0
        assert holder.part.observers == [holder]
        holder.part._notify(Event.MODEL_MODIFIED)
        assert holder.events == [(holder.part, Event.MODEL_MODIFIED)]


def test_Updatable_needs_update(holders, subtests):
    assert holders.Model().needs_update is True

    cases = [
        (
            "positive",
            "accepts a non-negative value",
            [0, 2.0, [0.0, 1.0], np.array([3.0])],
            "rejects a negative value",
            [-1.0, [1.0, -1.0]],
            "Must be >= 0!",
        ),
        (
            "negative",
            "accepts a non-positive value",
            [0, -2.0, [0.0, -1.0], np.array([-3.0])],
            "rejects a positive value",
            [1.0, [-1.0, 1.0]],
            "Must be <= 0!",
        ),
        (
            "open_interval",
            "accepts inner values",
            [0.5, [0.1, 0.9]],
            "rejects its bounds",
            [0.0, 1.0, [0.5, 1.0]],
            "Must be in ]0, 1[",
        ),
        (
            "closed_interval",
            "accepts its bounds",
            [0.0, 1.0, [0.0, 0.5, 1.0]],
            "rejects outer values",
            [-0.1, [0.5, 1.1]],
            "Must be in [0, 1]",
        ),
    ]
    for name, accepts_label, accepted, rejects_label, rejected, message in cases:
        for value in accepted:
            with subtests.test(accepts_label, parameter=name, value=value):
                checked = holders.Checked()
                checked.request_update(False)
                setattr(checked, name, value)
                assert checked.needs_update is True
                stored = getattr(checked, name)
                assert np.allclose(
                    np.asarray(stored, dtype=float), np.asarray(value, dtype=float)
                )

        for value in rejected:
            with subtests.test(rejects_label, parameter=name, value=value):
                checked = holders.Checked()
                checked.request_update(False)
                with pytest.raises(AssertionError, match=re.escape(message)):
                    setattr(checked, name, value)
                assert checked.needs_update is False

        with subtests.test("rejects a non-numeric type", parameter=name):
            checked = holders.Checked()
            checked.request_update(False)
            with pytest.raises(TypeError, match="Unknown type"):
                setattr(checked, name, None)  # type: ignore[arg-type]
            assert checked.needs_update is False

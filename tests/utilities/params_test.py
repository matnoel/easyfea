# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import pickle

import numpy as np
import pytest

from easyfea.utilities import Event, Observable, _IObserver, _params


def test_check_is_positive_accepts_non_negative_values(subtests):
    for value in [0, 2.0, [0.0, 1.0], np.array([3.0])]:
        with subtests.test(value=value):
            _params._check_is_positive(value)


def test_check_is_positive_rejects_a_negative_value(subtests):
    for value in [-1.0, [1.0, -1.0]]:
        with subtests.test(value=value):
            with pytest.raises(AssertionError):
                _params._check_is_positive(value)


def test_check_is_positive_rejects_a_non_numeric_type():
    with pytest.raises(TypeError):
        _params._check_is_positive(None)  # type: ignore[arg-type]


def test_check_is_negative_accepts_non_positive_values(subtests):
    for value in [0, -2.0, [0.0, -1.0], np.array([-3.0])]:
        with subtests.test(value=value):
            _params._check_is_negative(value)


def test_check_is_negative_rejects_a_positive_value(subtests):
    for value in [1.0, [-1.0, 1.0]]:
        with subtests.test(value=value):
            with pytest.raises(AssertionError):
                _params._check_is_negative(value)


def test_check_is_negative_rejects_a_non_numeric_type():
    with pytest.raises(TypeError):
        _params._check_is_negative(None)  # type: ignore[arg-type]


def test_check_is_in_intervaloo_accepts_inner_values(subtests):
    for value in [0.5, [0.1, 0.9]]:
        with subtests.test(value=value):
            _params._check_is_in_intervaloo(value, 0, 1)


def test_check_is_in_intervaloo_rejects_its_bounds(subtests):
    for value in [0.0, 1.0, [0.5, 1.0]]:
        with subtests.test(value=value):
            with pytest.raises(AssertionError):
                _params._check_is_in_intervaloo(value, 0, 1)


def test_check_is_in_intervaloo_rejects_a_non_numeric_type():
    with pytest.raises(TypeError):
        _params._check_is_in_intervaloo(None, 0, 1)  # type: ignore[arg-type]


def test_check_is_in_intervalcc_accepts_its_bounds(subtests):
    for value in [0.0, 1.0, [0.0, 0.5, 1.0]]:
        with subtests.test(value=value):
            _params._check_is_in_intervalcc(value, 0, 1)


def test_check_is_in_intervalcc_rejects_outer_values(subtests):
    for value in [-0.1, [0.5, 1.1]]:
        with subtests.test(value=value):
            with pytest.raises(AssertionError):
                _params._check_is_in_intervalcc(value, 0, 1)


def test_check_is_in_intervalcc_rejects_a_non_numeric_type():
    with pytest.raises(TypeError):
        _params._check_is_in_intervalcc(None, 0, 1)  # type: ignore[arg-type]


class Model(_params.Updatable):
    def request_update(self, value=True) -> None:
        super().request_update(value)


def test_updatable_cannot_be_instantiated_without_need_update():
    with pytest.raises(TypeError):
        _params.Updatable()  # type: ignore[abstract]


def test_updatable_need_update_sets_need_update():
    model = Model()
    model.request_update(False)
    assert model.needs_update is False
    model.request_update()
    assert model.needs_update is True


def test_updatable_need_update_is_true_on_a_new_object():
    assert Model().needs_update is True


class Part(Observable):
    def __init__(self, value: float = 1.0):
        self.value = value


class OtherPart(Observable):
    pass


class Holder(_IObserver, _params.Updatable):
    part = _params.ObservedParameter(Part)

    def __init__(self, part: Part):
        self.events: list[tuple[Observable, Event]] = []
        self.part = part

    def request_update(self, value=True) -> None:
        super().request_update(value)

    def _update(self, observable: Observable, event: Event) -> None:
        self.events.append((observable, event))


class EitherHolder(_IObserver):
    part = _params.ObservedParameter((Part, OtherPart))

    def _update(self, observable: Observable, event: Event) -> None:
        pass


class NotAnObserver:
    part = _params.ObservedParameter(Part)


class NotObservable:
    pass


class PlainHolder(_IObserver):
    part = _params.ObservedParameter(NotObservable)

    def _update(self, observable: Observable, event: Event) -> None:
        pass


def test_observed_parameter_registers_the_owner_and_requests_an_update():
    part = Part()
    holder = Holder(Part())
    holder.request_update(False)
    holder.part = part
    assert part.observers == [holder]
    assert holder.needs_update is True


def test_observed_parameter_moves_the_registration_on_reassignment():
    old, new = Part(), Part()
    holder = Holder(old)
    holder.part = new
    assert old.observers == []
    assert new.observers == [holder]


def test_observed_parameter_reassigning_the_held_object_registers_once():
    part = Part()
    holder = Holder(part)
    holder.part = part
    assert part.observers == [holder]


def test_observed_parameter_returns_the_held_object_itself():
    part = Part()
    holder = Holder(part)
    assert holder.part is part
    holder.part.value = 2.0
    assert part.value == 2.0


def test_observed_parameter_returns_the_descriptor_on_the_class():
    assert isinstance(Holder.part, _params.ObservedParameter)


def test_observed_parameter_rejects_a_wrong_kind_and_none(subtests):
    holder = Holder(Part())
    for value in [OtherPart(), None]:
        with subtests.test(value=value):
            with pytest.raises(TypeError, match="part"):
                holder.part = value  # type: ignore[assignment]


def test_observed_parameter_wrong_kind_names_the_expected_and_given_types():
    holder = Holder(Part())
    with pytest.raises(TypeError, match=r"part.*Part.*OtherPart"):
        holder.part = OtherPart()  # type: ignore[assignment]


def test_observed_parameter_accepts_each_class_of_a_tuple_kind(subtests):
    holder = EitherHolder()
    for value in [Part(), OtherPart()]:
        with subtests.test(value=value):
            holder.part = value
            assert holder.part is value


def test_observed_parameter_unset_read_raises_attribute_error():
    holder = EitherHolder()
    with pytest.raises(AttributeError, match="EitherHolder.*part"):
        holder.part
    assert not hasattr(holder, "part")
    assert getattr(holder, "part", None) is None


def test_observed_parameter_rejects_an_owner_that_is_not_an_observer():
    with pytest.raises(TypeError, match="_IObserver"):
        NotAnObserver().part = Part()


def test_observed_parameter_rejects_a_value_that_is_not_observable():
    with pytest.raises(TypeError, match="Observable"):
        PlainHolder().part = NotObservable()


def test_observed_parameter_two_owners_of_one_object_are_both_notified():
    part = Part()
    first, second = Holder(part), Holder(part)
    part._notify(Event.MODEL_MODIFIED)
    assert first.events == second.events == [(part, Event.MODEL_MODIFIED)]


def test_observed_parameter_replacing_on_one_owner_keeps_the_other_registered():
    part = Part()
    first, second = Holder(part), Holder(part)
    first.part = Part()
    assert part.observers == [second]


def test_observed_parameter_survives_a_pickle_round_trip():
    holder = pickle.loads(pickle.dumps(Holder(Part(3.0))))
    assert holder.part.value == 3.0
    assert holder.part.observers == [holder]
    holder.part._notify(Event.MODEL_MODIFIED)
    assert holder.events == [(holder.part, Event.MODEL_MODIFIED)]

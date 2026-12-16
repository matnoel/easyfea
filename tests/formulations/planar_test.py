# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import pytest

from easyfea.formulations import Planar
from easyfea.utilities import Event

from tests.formulations.formulation_test import Recorder


def test_the_default_thickness_is_one():
    assert Planar().thickness == 1.0


def test_the_thickness_is_the_one_given():
    assert Planar(thickness=10).thickness == 10


@pytest.mark.parametrize("thickness", [0, 0.0, -1.0])
def test_a_thickness_of_zero_or_less_raises(thickness):
    with pytest.raises(Exception):
        Planar(thickness=thickness)


def test_a_rejected_write_keeps_the_thickness_and_notifies_nobody():
    planar, recorder = Planar(2.0), Recorder()
    planar._add_observer(recorder)
    with pytest.raises(Exception):
        planar.thickness = 0
    assert planar.thickness == 2.0
    assert recorder.events == []


def test_writing_the_thickness_notifies_formulation_modified():
    planar, recorder = Planar(), Recorder()
    planar._add_observer(recorder)
    planar.thickness = 5
    assert recorder.events == [(planar, Event.FORMULATION_MODIFIED)]


def test_str_shows_the_thickness():
    assert str(Planar(thickness=10)) == "Planar:\nthickness = 10"

# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import time

import pytest

from easyfea import Tic


def test_Tic(empty_history):
    tic = Tic()
    # not time.sleep: on Windows it may return before perf_counter has advanced by as much
    start = time.perf_counter()
    while time.perf_counter() - start < 0.01:
        pass
    assert tic.tac() >= 0.01


def test_Tic_get_time_unity(subtests):
    for seconds, (value_ref, unity_ref) in [
        (5e-4, (500.0, "µs")),
        (1e-3, (1.0, "ms")),
        (1.0, (1.0, "s")),
        (60.0, (1.0, "m")),
        (3600.0, (1.0, "h")),
        (86400.0, (1.0, "j")),
    ]:
        with subtests.test("at unit boundaries", seconds=seconds):
            value, unity = Tic.get_time_unity(seconds)
            assert unity == unity_ref
            assert value == pytest.approx(value_ref)


def test_Tic_get_remaining_time(subtests):
    with subtests.test("is empty at the first step"):
        assert Tic.get_remaining_time(0, 10, 1.0) == ""

    with subtests.test("extrapolates the step time"):
        assert Tic.get_remaining_time(5, 10, 2.0) == "(50.00 %) 10.00 s"


def test_Tic_tac(empty_history, capsys, subtests):
    with subtests.test("accumulates the history per category and text"):
        tic = Tic()
        first = tic.tac("Solve", "K")
        second = tic.tac("Solve", "K")
        tic.tac("Mesh", "gmsh")
        history = Tic.get_history()
        assert history["Solve"]["K"] == [pytest.approx(first + second), 2]
        assert history["Mesh"]["gmsh"][1] == 1

    with subtests.test("restarts the timer"):
        tic = Tic()
        time.sleep(0.02)
        first = tic.tac()
        assert tic.tac() < first

    with subtests.test("prints the text with the time when verbose"):
        capsys.readouterr()
        Tic().tac("Solve", "K", verbosity=True)
        assert capsys.readouterr().out.startswith("K (")


def test_Tic_clear(empty_history):
    Tic().tac("Solve", "K")
    Tic.clear()
    assert Tic.get_history() == {}


def test_Tic_get_n_tic(empty_history):
    tic = Tic()
    tic.tac("Solve", "K")
    tic.tac("Solve", "F")
    tic.tac("Mesh", "gmsh")
    assert Tic.get_n_tic() == 2


def test_Tic_get_summary(empty_history, capsys, subtests):
    with subtests.test("is empty without history"):
        assert Tic.get_summary() == ""

    with subtests.test("lists one line per category"):
        tic = Tic()
        tic.tac("Solve", "K")
        tic.tac("Mesh", "gmsh")
        capsys.readouterr()
        summary = Tic.get_summary(verbosity=True)
        lines = summary.split("\n")[1:]
        assert [line.split(":")[0] for line in lines] == ["Solve", "Mesh"]
        assert capsys.readouterr().out.split("\n")[:-1] == lines


def test_Tic_get_history(empty_history):
    elapsed = Tic().tac("Solve", "K")
    assert Tic.get_history() == {"Solve": {"K": [pytest.approx(elapsed), 1]}}

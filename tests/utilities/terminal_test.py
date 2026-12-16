# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

from typing import Any

import pytest

from easyfea import terminal
from easyfea.utilities import mpi

RED, CYAN, RESET = "\033[31m", "\033[36m", "\033[0m"
BOLD, ITALIC, UNDERLINE = "\033[1m", "\033[3m", "\033[4m"


@pytest.mark.mpi(serial=True)
def test_print_color(capsys, subtests):
    with subtests.test("prints and returns the colored text"):
        text = terminal.print_color("hello", "red")
        if mpi.RANK == 0:
            assert text == RED + "hello" + RESET
            assert capsys.readouterr().out == text

    with subtests.test("defaults to cyan"):
        text = terminal.print_color("hello")
        if mpi.RANK == 0:
            assert text == CYAN + "hello" + RESET

    for style, code in [("bold", BOLD), ("italic", ITALIC), ("under_line", UNDERLINE)]:
        with subtests.test("prefixes the style", style=style):
            kwargs: dict[str, Any] = {style: True}
            text = terminal.print_color("hello", **kwargs)
            if mpi.RANK == 0:
                assert text == code + CYAN + "hello" + RESET

    with subtests.test("reports an unknown color in red"):
        text = terminal.print_color("hello", "pink")
        if mpi.RANK == 0:
            assert text.startswith(RED + "Color must be in")

    with subtests.test("appends the end argument"):
        capsys.readouterr()
        terminal.print_color("hello", end="\n")
        if mpi.RANK == 0:
            assert capsys.readouterr().out.endswith(RESET + "\n")

    with subtests.test("prints on rank 0 only"):
        capsys.readouterr()
        text = terminal.print_color("hello")
        assert (text is not None) == (mpi.RANK == 0)
        assert (capsys.readouterr().out != "") == (mpi.RANK == 0)

    with subtests.test("ends a carriage return line under mpirun"):
        capsys.readouterr()
        terminal.print_color("50 %", end="\r")
        if mpi.SIZE > 1 and mpi.RANK == 0:
            assert capsys.readouterr().out.endswith(RESET + "\n\033[F")


def test_print_error():
    assert terminal.print_error("error") == RED + "error" + RESET


def test_print_section(capsys, subtests):
    with subtests.test("centers the text between edges"):
        section = terminal.print_section("Solve")
        assert section == f"\n\n{'=' * 20} Solve {'=' * 20}\n"
        assert section in capsys.readouterr().out

    with subtests.test("prints nothing without verbosity"):
        terminal.print_section("Solve", verbosity=False)
        assert capsys.readouterr().out == ""


def test_clear(commands, operating_system, monkeypatch, subtests):
    for system, command in [
        ("Linux", "clear"),
        ("Darwin", "clear"),
        ("Windows", "cls"),
    ]:
        with subtests.test("runs the system clear command", system=system):
            commands.clear()
            operating_system(system)
            terminal.clear()
            assert commands == [command]

    with subtests.test("does nothing while building the gallery"):
        commands.clear()
        monkeypatch.setenv("EASYFEA_BUILDING_GALLERY", "1")
        terminal.clear()
        assert commands == []

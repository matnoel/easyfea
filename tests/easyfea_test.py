# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""The root package `easyfea`: what it exports, and what importing it costs."""

import subprocess
import sys

import pytest

import easyfea
from easyfea import viz


def test_importing_easyfea_imports_neither_matplotlib_nor_pyvista(subtests):
    code = (
        "import sys, easyfea\n"
        "print(sorted(m for m in sys.modules if m.split('.')[0] in ('matplotlib', 'pyvista')))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )

    with subtests.test("imports neither matplotlib nor pyvista"):
        assert result.stdout.strip() == "[]"


def test_viz_does_not_import_its_backends_until_a_viewer_is_used(subtests):
    code = (
        "import sys\n"
        "from easyfea import viz\n"
        "before = [m for m in sys.modules if m.split('.')[0] in ('matplotlib', 'pyvista')]\n"
        "viz.matplotlib\n"
        "print(before, 'matplotlib' in sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )

    with subtests.test("no backend before a viewer is used, matplotlib after"):
        assert result.stdout.strip() == "[] True"


def test_viewers_resolve_through_viz(subtests):
    with subtests.test("matplotlib and pyvista are the viz submodules"):
        assert viz.matplotlib.__name__ == "easyfea.viz.matplotlib"
        assert viz.pyvista.__name__ == "easyfea.viz.pyvista"
        assert easyfea.viz is viz

    with subtests.test("are listed by dir"):
        assert {"matplotlib", "pyvista"} <= set(dir(viz))


def test_unknown_viewer_raises_attribute_error():
    with pytest.raises(AttributeError, match="easyfea.viz"):
        viz.vtk


def test_the_root_exports_subpackages_and_core_types(subtests):
    names = (
        "geoms io models simulations solvers viz "
        "terminal paths mpi Tic Mesh Mesher ElemType MatrixType SolverType"
    ).split()
    for name in names:
        with subtests.test(name=name):
            assert hasattr(easyfea, name)


def test_the_root_no_longer_exports_the_viewer_aliases(subtests):
    for name in ("Matplotlib", "PyVista"):
        with subtests.test(name=name):
            assert not hasattr(easyfea, name)


def test_time_schemes_lives_in_simulations_only():
    from easyfea.simulations import time_schemes

    assert time_schemes.Elliptic is not None
    with pytest.raises(AttributeError):
        easyfea.time_schemes  # noqa: B018

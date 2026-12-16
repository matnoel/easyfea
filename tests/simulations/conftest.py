# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

from typing import Callable

import numpy as np
import pytest

from easyfea import ElemType, Mesh, Mesher
from easyfea.fem import FeArray
from easyfea.geoms import Points
from easyfea.simulations import ProblemType, _Simu
from easyfea.simulations import _iterations
from easyfea.simulations._state import _SimuState

FlagsReassembly = Callable[[_Simu, Callable[[], None]], None]


def _assert_change_flags_reassembly(simu: _Simu, change: Callable[[], None]) -> None:
    for problem_type in simu.problem_types:
        simu.assemble(problem_type)
    assert not simu.needs_update

    change()

    assert simu.needs_update


@pytest.fixture(scope="session")
def assert_change_flags_reassembly() -> FlagsReassembly:
    """Factory: `(simu, change)` assembles every problem of `simu`, then checks `change()` flags it for reassembly."""
    return _assert_change_flags_reassembly


# ----------------------------------------------
# The saved states of `state_test.py` and `iterations_test.py`
# ----------------------------------------------

_ELASTIC = ProblemType("elastic")
_HEAT = ProblemType("heat")
_SLICES = {_ELASTIC: slice(0, 6), _HEAT: slice(6, 9)}


@pytest.fixture
def initial_state() -> _SimuState:
    """Zero state of an elastic (6 DOFs) and a heat (3 DOFs) problem."""
    return _SimuState.create_initial(
        {_ELASTIC: 6, _HEAT: 3}, {"num_newton_iterations": 0}
    )


@pytest.fixture
def full_state(initial_state: _SimuState) -> _SimuState:
    """`initial_state` solved (u = 1, v = 2, a load), with a next external T and an internal H on TRI3, committed."""
    internal = {ElemType.TRI3: {"H": FeArray.asfearray(np.ones((2, 3)))}}
    state = initial_state.with_solved_dofs_values(
        _SLICES, np.ones(9), v=np.full(9, 2.0), load=np.ones(9)
    )
    state = state.with_next_externals(T=np.arange(4.0)).with_iter_record(
        num_newton_iterations=3
    )
    return state.with_committed_state(internal, ("T",))


@pytest.fixture
def rank_pieces() -> Callable[[int], list[Mesh]]:
    """`rank_pieces(n)`: a triangle meshed with QUAD4 and TRI3, split in `n` pieces, each one rank's mesh."""

    def pieces(num_processes: int) -> list[Mesh]:
        contour = Points([(0, 0), (2, 0), (0.3, 1)], 0.3)
        mesher = Mesher()
        surfaces, _, _ = mesher._create_surfaces(contour)
        mesher._organize_surfaces(surfaces, ElemType.QUAD4)
        mesher._generate_mesh(2, ElemType.QUAD4)
        return mesher._get_meshes(num_processes)

    return pieces


@pytest.fixture
def rank_state() -> Callable[[Mesh], _SimuState]:
    """`rank_state(mesh)`: u = (x, y), T = x and H = the global element id on the rows the rank owns, NaN on its ghost rows."""

    def state(mesh: Mesh) -> _SimuState:
        space = mesh._get_function_space()
        ghost = space._dof_owners != space.rank
        u = mesh.coord[:, :2].copy()
        u[ghost] = np.nan
        T = mesh.coord[:, 0].copy()
        T[ghost] = np.nan
        internals = {}
        for group_elem in mesh.get_list_group_elem():
            H = np.repeat(group_elem._global_elements[:, None], 3, 1).astype(float)
            H[group_elem._element_owners != group_elem.rank] = np.nan
            internals[group_elem.elem_type] = {"H": FeArray.asfearray(H)}
        return _SimuState(
            {"u": {_ELASTIC: u.ravel()}},
            dict_internals=internals,
            dict_solved_externals={"T": T},
            dict_next_externals={"T": 2 * T},
        )

    return state


@pytest.fixture
def iteration_state() -> Callable[..., _SimuState]:
    """`iteration_state(value=1.0, size=4)`: a state whose elastic u is `value` on `size` DOFs."""
    U = ProblemType("displacement")

    def state(value: float = 1.0, size: int = 4) -> _SimuState:
        saved = _SimuState.create_initial({U: size}, {})
        saved.dict_dofs_values["u"][U][:] = value
        return saved

    return state


@pytest.fixture
def append_iteration(iteration_state) -> Callable[..., None]:
    """`append_iteration(entries, folder="", value=1.0, **scalars)`: appends a state to `entries`."""

    def append(entries, folder="", value=1.0, **scalars) -> None:
        _iterations.append(entries, iteration_state(value), scalars, folder, None)

    return append

# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import numpy as np
import pytest

from easyfea import ElemType, Mesh
from easyfea.fem import FeArray
from easyfea.simulations import ProblemType
from easyfea.simulations._state import _SimuState

elastic = ProblemType("elastic")
heat = ProblemType("heat")
slices = {elastic: slice(0, 6), heat: slice(6, 9)}


def test__simu_state_create_initial(initial_state, subtests):
    with subtests.test("is zero and composes the problem types"):
        assert initial_state.get_dofs_values("u", (elastic, heat)).shape == (9,)
        assert not initial_state.get_dofs_values("a", elastic).any()
        assert initial_state.get_solved_load(elastic) is None
        assert initial_state.dict_iter_record == {"num_newton_iterations": 0}


def test__simu_state(initial_state, subtests):
    with subtests.test("is frozen"):
        with pytest.raises(Exception):
            initial_state.dict_iter_record = {}  # type: ignore[misc]


def test__simu_state_with_solved_dofs_values(initial_state, subtests):
    with subtests.test("splits by slices"):
        u = np.arange(9.0)
        state = initial_state.with_solved_dofs_values(slices, u)

        assert np.array_equal(state.get_dofs_values("u", heat), [6, 7, 8])
        assert np.array_equal(state.get_dofs_values("u", (elastic, heat)), u)

    with subtests.test("checks the size"):
        with pytest.raises(AssertionError, match="Must be size 6"):
            initial_state.with_solved_dofs_values({elastic: slice(0, 5)}, np.ones(9))

    with subtests.test("keeps a v and a left None and replaces the given ones"):
        state = initial_state.with_solved_dofs_values(
            slices, np.ones(9), v=np.full(9, 2.0)
        )
        state = state.with_solved_dofs_values(slices, np.full(9, 3.0))

        assert (state.get_dofs_values("u", elastic) == 3).all()
        assert (state.get_dofs_values("v", elastic) == 2).all()
        assert not state.get_dofs_values("a", elastic).any()

    with subtests.test("splits a given load and forgets a missing one"):
        state = initial_state.with_solved_dofs_values(
            slices, np.ones(9), load=np.arange(9.0)
        )
        assert np.array_equal(state.get_solved_load((elastic, heat)), np.arange(9.0))

        state = state.with_solved_dofs_values({heat: slices[heat]}, np.ones(9))
        assert state.get_solved_load(elastic) is not None
        assert state.get_solved_load(heat) is None
        assert state.get_solved_load((elastic, heat)) is None


def test__simu_state_get_dofs_values(initial_state, subtests):
    with subtests.test("returns copies, and the caller vector is not aliased"):
        u = np.ones(9)
        state = initial_state.with_solved_dofs_values(slices, u)
        u[:] = 5
        got = state.get_dofs_values("u", elastic)
        got[:] = 7

        assert (state.get_dofs_values("u", elastic) == 1).all()


def test__simu_state_with_committed_state(initial_state, full_state, subtests):
    with subtests.test("commits the next externals"):
        solved = full_state.get_solved_externals(("T",))["T"]
        assert np.array_equal(solved, np.arange(4.0))

    with subtests.test("raises on a missing external"):
        with pytest.raises(AssertionError, match="set_external"):
            initial_state.with_committed_state({}, ("T",))


def test__simu_state_get_solved_externals(initial_state, subtests):
    with subtests.test("raises on a missing external"):
        with pytest.raises(AssertionError, match="set_external"):
            initial_state.get_solved_externals(("T",))

    with subtests.test("falls back on the next externals"):
        state = initial_state.with_next_externals(T=np.ones(2))

        assert "T" in state.get_solved_externals(("T",))


def test__simu_state_with_saved(full_state, subtests):
    with subtests.test("keeps the scheme roles and drops loads, next and record"):
        dof_fields = {elastic: ("ux", "vx"), heat: ("t",)}
        saved = full_state.with_saved(dof_fields, ("u", "v", "a"), ("T",))

        assert set(saved.dict_dofs_values) == {"u", "v"}
        assert set(saved.dict_dofs_values["v"]) == {elastic}
        assert not saved.dict_solved_loads
        assert not saved.dict_next_externals
        assert not saved.dict_iter_record
        assert "T" in saved.dict_solved_externals
        assert ElemType.TRI3 in saved.dict_internals
        assert (
            saved.dict_internals[ElemType.TRI3]["H"]
            is not full_state.dict_internals[ElemType.TRI3]["H"]
        )


def test__simu_state_with_restored(full_state, subtests):
    with subtests.test("zeros a missing role, forgets loads and sets next"):
        dof_fields = {elastic: ("ux", "vx"), heat: ("t", "tp")}
        restored = full_state.with_saved(dof_fields, ("u",), ("T",)).with_restored(
            {"num_newton_iterations": 1}
        )

        assert not restored.get_dofs_values("v", (elastic, heat)).any()
        assert restored.get_dofs_values("a", elastic).shape == (6,)
        assert (restored.get_dofs_values("u", elastic) == 1).all()
        assert restored.get_solved_load(elastic) is None
        assert np.array_equal(restored.dict_next_externals["T"], np.arange(4.0))
        assert (
            restored.dict_next_externals["T"] is not restored.dict_solved_externals["T"]
        )
        assert restored.dict_iter_record == {"num_newton_iterations": 1}


def test__simu_state_get_results(full_state, subtests):
    with subtests.test("names the dof vectors, internals and externals"):
        dof_fields = {elastic: ("ux", "vx"), heat: ("t", "tp")}
        results = full_state.get_results(dof_fields, ("u", "v"))

        assert set(results) == {
            "ux",
            "vx",
            "t",
            "tp",
            f"internal/{ElemType.TRI3.value}/H",
            "external/T",
        }
        assert (results["vx"] == 2).all()


def test__simu_state_with_assembled(rank_pieces, rank_state, subtests):
    with subtests.test("places the owned rows of every rank at their global ids"):
        pieces = rank_pieces(3)
        whole = Mesh._get_assembled([piece._get_owned_part() for piece in pieces])
        assert len(whole.get_list_group_elem()) == 2

        state = _SimuState.with_assembled([(rank_state(p), p) for p in pieces], whole)

        np.testing.assert_array_equal(
            state.get_dofs_values("u", elastic), whole.coord[:, :2].ravel()
        )
        np.testing.assert_array_equal(
            state.dict_solved_externals["T"], whole.coord[:, 0]
        )
        np.testing.assert_array_equal(
            state.dict_next_externals["T"], 2 * whole.coord[:, 0]
        )
        for group_elem in whole.get_list_group_elem():
            H = state.dict_internals[group_elem.elem_type]["H"]
            assert isinstance(H, FeArray)
            np.testing.assert_array_equal(H[:, 0], np.arange(group_elem.num_elements))

    with subtests.test("of a whole mesh is its state"):
        (mesh,) = rank_pieces(1)
        state = rank_state(mesh)

        assembled = _SimuState.with_assembled([(state, mesh)], mesh)

        np.testing.assert_array_equal(
            assembled.get_dofs_values("u", elastic), state.get_dofs_values("u", elastic)
        )

    with subtests.test("refuses a state of another partition"):
        pieces = rank_pieces(2)
        whole = Mesh._get_assembled([piece._get_owned_part() for piece in pieces])
        states = [rank_state(p) for p in pieces]

        with pytest.raises(ValueError, match="rank 1 .* another partition"):
            _SimuState.with_assembled(
                [(states[0], pieces[0]), (states[0], pieces[1])], whole
            )

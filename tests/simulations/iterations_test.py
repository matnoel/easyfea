# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""The iteration store: saved states in memory or pickled in a folder, their scalars, sizes checked on read."""

import os

import numpy as np
import pytest

from easyfea import ElemType, simulations
from easyfea.simulations import _iterations
from easyfea.simulations._state import _SimuState
from easyfea.utilities import mpi

from tests import _ranks

U = simulations.mechanics.Elastic.problem_type
SIZES = _iterations.Sizes({U: 4}, {}, 2)


def test_iterations_append(iteration_state, append_iteration, tmp_path, subtests):
    with subtests.test("in memory keeps a state and its scalars"):
        entries = []

        append_iteration(entries, a=1)

        assert entries[0].folder == ""
        assert isinstance(entries[0].file, _SimuState)
        assert entries[0].ranks is None
        assert _iterations.get_scalars(entries, 0, None) == {"a": 1}

    with subtests.test("copies the scalars"):
        entries, scalars = [], {"a": [1]}
        _iterations.append(entries, iteration_state(), scalars, "", None)

        scalars["a"].append(2)

        assert _iterations.get_scalars(entries, 0, None) == {"a": [1]}

    with subtests.test("in a folder pickles each iteration"):
        entries = []

        append_iteration(entries, str(tmp_path), 1.0)
        append_iteration(entries, str(tmp_path), 2.0)

        assert [e.file for e in entries] == ["results0.pickle", "results1.pickle"]
        assert (tmp_path / "Results" / "results1.pickle").is_file()
        got = _iterations.get_local(entries, 1, "", None, SIZES)
        assert np.all(got.dict_dofs_values["u"][U] == 2.0)


@pytest.mark.mpi(serial=True)
def test_iterations_get_scalars(append_iteration, request, subtests):
    with subtests.test("returns a copy"):
        entries = []
        append_iteration(entries, a=[1])

        _iterations.get_scalars(entries, 0, None)["a"].append(2)

        assert _iterations.get_scalars(entries, 0, None) == {"a": [1]}

    with subtests.test("counts the index from the end and bounds it"):
        entries = []
        append_iteration(entries, a=0)
        append_iteration(entries, a=1)

        assert _iterations.get_scalars(entries, -1, None) == {"a": 1}
        with pytest.raises(AssertionError, match="must be in"):
            _iterations.get_scalars(entries, 2, None)

    if mpi.SIZE > 1:
        with subtests.test("gives rank 0's scalars on every rank"):
            folder = request.getfixturevalue("folder")
            simu = _ranks.RUNS["plastic"](folder)
            scalars = _iterations.get_scalars(
                simu._Simu__list_results, -1, simu.mesh.comm
            )

            gathered = mpi.allgather(scalars, simu.mesh.comm)
            assert all(s.keys() == scalars.keys() for s in gathered)


@pytest.mark.mpi(serial=True)
def test_iterations_get_local(
    iteration_state, append_iteration, tmp_path, request, subtests
):
    with subtests.test("returns a copy of a state in memory"):
        entries = []
        append_iteration(entries)

        got = _iterations.get_local(entries, 0, "", None, SIZES)
        got.dict_dofs_values["u"][U][:] = 9.0

        assert np.all(entries[0].file.dict_dofs_values["u"][U] == 1.0)

    with subtests.test("reads a moved run from the given folder"):
        entries = []
        append_iteration(entries, str(tmp_path / "before"))

        (tmp_path / "before").rename(tmp_path / "after")
        got = _iterations.get_local(entries, 0, str(tmp_path / "after"), None, SIZES)

        assert np.all(got.dict_dofs_values["u"][U] == 1.0)

    with subtests.test("rejects a state of another partition"):
        entries = []
        _iterations.append(entries, iteration_state(size=6), {}, "", None)

        with pytest.raises(ValueError, match="another partition"):
            _iterations.get_local(entries, 0, "", None, SIZES)

    with subtests.test("rejects a state saved over ranks when read serially"):
        entries = [_iterations.Entry("", iteration_state(), 3, None)]

        with pytest.raises(ValueError, match="3 rank"):
            _iterations.get_local(entries, 0, "", None, SIZES)

    with subtests.test("reads an older run's tuple entry"):
        entries = []
        append_iteration(entries, str(tmp_path / "old"), 3.0, a=1)
        old = [({"a": 1}, entries[0].folder, entries[0].file)]

        got = _iterations.get_local(old, 0, "", None, SIZES)

        assert np.all(got.dict_dofs_values["u"][U] == 3.0)
        assert _iterations.get_scalars(old, 0, None) == {"a": 1}

    if mpi.SIZE > 1:
        folder = request.getfixturevalue("folder")
        simu = _ranks.RUNS["plastic"](folder)
        entries, mesh = simu._Simu__list_results, simu.mesh

        with subtests.test("reads back the state saved on the rank mesh"):
            sizes = _iterations.Sizes(
                {U: simu.get_num_dofs_per_node(U) * mesh.num_nodes},
                {g.elem_type: g.num_elements for g in mesh.dict_group_elem.values()},
                mesh.num_nodes,
            )

            saved = _iterations.get_local(entries, -1, folder, mesh.comm, sizes)

            assert (
                saved.dict_dofs_values["u"][U].size == sizes.dict_dofs_values_sizes[U]
            )

        with subtests.test("refuses a serial read of a state saved over the ranks"):
            with pytest.raises(ValueError, match="saved over 3 rank"):
                _iterations.get_local(entries, -1, folder, None, SIZES)
            assert mesh.comm.Get_size() == 3


def test_iterations_write_memory(append_iteration, tmp_path, subtests):
    with subtests.test("moves the states to a folder"):
        entries = []
        append_iteration(entries, a=1)
        append_iteration(entries, a=2)

        _iterations.write_memory(entries, str(tmp_path), None)

        assert [e.file for e in entries] == ["results0.pickle", "results1.pickle"]
        assert all(e.folder == str(tmp_path) for e in entries)
        assert _iterations.get_scalars(entries, 1, None) == {"a": 2}
        got = _iterations.get_local(entries, 0, "", None, SIZES)
        assert np.all(got.dict_dofs_values["u"][U] == 1.0)


@pytest.mark.mpi(serial=True)
def test_iterations_get_ranks(append_iteration, request, subtests):
    with subtests.test("is None when saved whole"):
        entries = []
        append_iteration(entries)

        assert _iterations.get_ranks(entries, 0) is None

    if mpi.SIZE > 1:
        with subtests.test("keeps each rank's state in its folder, scalars on rank 0"):
            folder = request.getfixturevalue("folder")
            simu = _ranks.RUNS["plastic"](folder)
            entry = simu._Simu__list_results[-1]

            assert entry.ranks == mpi.SIZE
            assert _iterations.get_ranks(simu._Simu__list_results, -1) == mpi.SIZE
            assert (entry.scalars is not None) == (mpi.RANK == 0)
            assert os.path.exists(
                os.path.join(folder, f"Rank{mpi.RANK}", "Results", entry.file)
            )


@pytest.mark.mpi(serial=True)
def test_iterations_get_memory_indices(iteration_state, request, subtests):
    with subtests.test("lists only the states in memory over the ranks"):
        entries = [
            _iterations.Entry("", iteration_state(), None, {}),
            _iterations.Entry("", iteration_state(), 2, {}),
            _iterations.Entry("f", "results0.pickle", 2, {}),
        ]

        assert _iterations.get_memory_indices(entries) == [1]

    if mpi.SIZE > 1:
        with subtests.test("states in memory are not rank states"):
            request.getfixturevalue("petsc")
            simu = _ranks.RUNS["plastic"]("")
            entries = simu._Simu__list_results

            assert _iterations.get_memory_indices(entries) == list(range(len(entries)))
            with pytest.raises(ValueError, match="gather the simulation"):
                _iterations.get_rank_states(entries, -1, "")


def test_iterations_get_memory(iteration_state, subtests):
    with subtests.test("returns the kept state and refuses a file"):
        saved = iteration_state()
        entries = [
            _iterations.Entry("", saved, None, {}),
            _iterations.Entry("f", "results0.pickle", None, {}),
        ]

        assert _iterations.get_memory(entries, 0) is saved
        with pytest.raises(AssertionError, match="not in memory"):
            _iterations.get_memory(entries, 1)


def test_iterations_set_whole(iteration_state, subtests):
    with subtests.test("replaces the state and keeps the scalars"):
        entries = [_iterations.Entry("", iteration_state(), 2, {"a": 1})]
        whole = iteration_state(7.0)

        _iterations.set_whole(entries, 0, whole)

        assert entries[0] == _iterations.Entry("", whole, None, {"a": 1})


@pytest.mark.mpi(serial=True)
def test_iterations_get_rank_states(append_iteration, request, subtests):
    with subtests.test("refuses a state in memory"):
        entries = []
        append_iteration(entries)

        with pytest.raises(ValueError, match="gather"):
            _iterations.get_rank_states(entries, 0, "")

    if mpi.SIZE > 1:
        with subtests.test("are every rank's own"):
            folder = request.getfixturevalue("folder")
            simu = _ranks.RUNS["plastic"](folder)
            entries = simu._Simu__list_results

            states = _iterations.get_rank_states(entries, -1, folder)

            assert len(states) == mpi.SIZE
            for r, saved in enumerate(states):
                assert saved.dict_dofs_values["u"][simu.problem_type].size > 0, r
            own = states[mpi.RANK].dict_dofs_values["u"][simu.problem_type]
            assert own.size == simu.get_num_dofs_per_node() * simu.mesh.num_nodes


@pytest.mark.mpi
def test_iterations_get_rank_paths(request, subtests):
    folder = request.getfixturevalue("folder")
    simu = _ranks.RUNS["plastic"](folder)
    entries = simu._Simu__list_results
    file = entries[-1].file

    with subtests.test("are every rank's own"):
        found = _iterations.get_rank_paths(
            entries, -1, folder, os.path.join("Results", file)
        )

        assert found == [
            os.path.join(folder, f"Rank{r}", "Results", file) for r in range(mpi.SIZE)
        ]

    with subtests.test("fall back to the moved folder"):
        entries[-1] = entries[-1]._replace(folder=os.path.join(folder, "gone"))

        found = _iterations.get_rank_paths(
            entries, -1, folder, os.path.join("Results", file)
        )

        assert found[mpi.RANK] == os.path.join(
            folder, f"Rank{mpi.RANK}", "Results", file
        )


def test_iterations_sizes(subtests):
    with subtests.test("hold the rows of a state"):
        sizes = _iterations.Sizes({U: 4}, {ElemType.TRI3: 2}, 5)

        assert sizes.nodes == 5
        assert sizes.dict_elements_sizes[ElemType.TRI3] == 2


@pytest.mark.mpi
def test_iterations_run_on_all_ranks(subtests):
    def fail_on_rank_1():
        if mpi.RANK == 1:
            raise ValueError("boom")
        return mpi.RANK

    with subtests.test("raises on every rank when one failed"):
        with pytest.raises(ValueError, match="Rank 1: ValueError: boom"):
            _iterations._run_on_all_ranks(mpi.COMM, fail_on_rank_1)

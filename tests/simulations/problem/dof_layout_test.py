# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""`DofLayout` puts the dofs of the problem types end to end and tells which rank owns each."""

import numpy as np
import pytest

from easyfea import simulations
from easyfea.simulations.problem._dof_layout import DofLayout, _get_field_size
from easyfea.utilities import mpi

U = simulations.mechanics.fracture.PhaseField.U
D = simulations.mechanics.fracture.PhaseField.D


def test__get_field_size(phasefield):
    assert _get_field_size(phasefield, U) == 2 * phasefield.mesh.num_nodes
    assert _get_field_size(phasefield, D) == phasefield.mesh.num_nodes


def test_dof_layout(phasefield, elastic, subtests):
    Nn = phasefield.mesh.num_nodes

    with subtests.test("the slices follow each other end to end"):
        layout = DofLayout(phasefield, (U, D))

        assert layout.slices == {U: slice(0, 2 * Nn), D: slice(2 * Nn, 3 * Nn)}
        assert layout.num_dofs == 3 * Nn
        assert layout.blocks[D][2] == 2 * Nn

    with subtests.test("one field covers its dofs"):
        layout = DofLayout(elastic, (elastic.problem_type,))

        assert layout.num_dofs == 2 * elastic.mesh.num_nodes


def test_dof_layout_get_dofs(phasefield):
    layout = DofLayout(phasefield, (U, D))
    group = phasefield.mesh.group_elem

    dofs_d = layout.get_dofs(D, group)

    alone = DofLayout(phasefield, (D,)).get_dofs(D, group)
    assert np.array_equal(dofs_d, alone + 2 * phasefield.mesh.num_nodes)
    assert np.array_equal(
        layout.get_dofs(U, group), DofLayout(phasefield, (U,)).get_dofs(U, group)
    )


def test_dof_layout_concatenate(phasefield, subtests):
    Nn = phasefield.mesh.num_nodes

    with subtests.test("puts the fields end to end"):
        layout = DofLayout(phasefield, (U, D))

        x = layout.concatenate(
            lambda pt: np.full(_get_field_size(phasefield, pt), float(pt == D))
        )

        assert np.array_equal(x, np.r_[np.zeros(2 * Nn), np.ones(Nn)])

    with subtests.test("one field is what get returns"):
        values = np.arange(float(Nn))

        assert DofLayout(phasefield, (D,)).concatenate(lambda pt: values) is values


def test_dof_layout_concatenate_dofs(phasefield):
    layout = DofLayout(phasefield, (U, D))

    dofs = layout.concatenate_dofs(lambda pt: np.array([0, 1]))

    Nn = phasefield.mesh.num_nodes
    assert dofs.tolist() == [0, 1, 2 * Nn, 2 * Nn + 1]


@pytest.mark.mpi(serial=True)
def test_dof_layout_get_owners(phasefield, partitioned_phasefield, subtests):
    if mpi.SIZE == 1:
        with subtests.test("none when never partitioned"):
            owners, rank = DofLayout(phasefield, (U, D)).get_owners()

            assert owners is None
            assert rank == 0
    else:
        with subtests.test("under mpi repeats each node's owner per dof"):
            simu = partitioned_phasefield
            layout = DofLayout(simu, (U, D))
            Nn = simu.mesh.num_nodes
            node_owners = simu.mesh._get_function_space()._dof_owners

            owners, rank = layout.get_owners()

            assert rank == mpi.RANK and owners is not None
            assert owners.shape == (3 * Nn,)
            assert np.array_equal(owners[: 2 * Nn], np.repeat(node_owners, 2))
            assert np.array_equal(owners[2 * Nn :], node_owners)
            assert np.array_equal(layout.get_owned_mask(), owners == rank)
            assert (owners != rank).any(), "no ghost dof on this rank"


def test_dof_layout_get_owned_mask(phasefield):
    layout = DofLayout(phasefield, (U, D))

    # every dof when never partitioned; the ranks check is in `get_owners`
    assert layout.get_owned_mask().all()


@pytest.mark.mpi(serial=True)
def test_dof_layout_get_global_ids(phasefield, partitioned_phasefield, subtests):
    if mpi.SIZE == 1:
        with subtests.test("are unique over the fields"):
            layout = DofLayout(phasefield, (U, D))

            ids = layout.get_global_ids()

            assert ids.size == layout.num_dofs
            assert np.unique(ids).size == layout.num_dofs
    else:
        with subtests.test("under mpi are unique and owned once"):
            simu = partitioned_phasefield
            layout = DofLayout(simu, (U, D))
            comm = simu.mesh.comm

            ids = layout.get_global_ids()
            owned = ids[layout.get_owned_mask()]

            assert np.unique(ids).size == ids.size
            everyone = np.sort(np.concatenate(mpi.allgather(owned, comm)))
            assert np.array_equal(everyone, np.unique(everyone))
            # the ids of the whole serial layout: (node * dpn + component) * fields + field
            nodes = mpi.reduce_max(int(simu.mesh.global_nodes.max()), comm) + 1
            assert everyone.size == 3 * nodes
            # a ghost row carries its owner's id
            gathered = comm.allgather((ids, layout.get_owners()[0]))
            owner_ids = {
                int(i): None
                for r, (other, owners) in enumerate(gathered)
                for i in other[owners == r]
            }
            assert all(int(i) in owner_ids for i in ids)

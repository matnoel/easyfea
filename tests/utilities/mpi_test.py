# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Serial tests run under plain `pytest`; `mpi` tests under `pixi run test-mpi`."""

import numpy as np
import pytest

from easyfea.utilities import mpi


def test_rank0_only(subtests):
    @mpi.rank0_only
    def answer() -> int:
        return 42

    with subtests.test("runs the function on rank 0 and returns None elsewhere"):
        assert answer() == (42 if mpi.RANK == 0 else None)


@pytest.mark.mpi(serial=True)
def test_reduce_sum(subtests):
    with subtests.test("without comm is the identity"):
        array = np.array([1.0, 2.0])
        assert mpi.reduce_sum(3.0, None) == 3.0
        assert mpi.reduce_sum(array, None) is array

    if mpi.SIZE > 1:
        with subtests.test("sums over the ranks of comm"):
            assert (
                mpi.reduce_sum(mpi.RANK + 1, mpi.COMM) == mpi.SIZE * (mpi.SIZE + 1) // 2
            )
            np.testing.assert_array_equal(
                mpi.reduce_sum(np.array([1.0, mpi.RANK]), mpi.COMM),
                [mpi.SIZE, mpi.SIZE * (mpi.SIZE - 1) / 2],
            )

        with subtests.test("without comm reduces nothing under mpirun"):
            assert mpi.reduce_sum(mpi.RANK + 1, None) == mpi.RANK + 1


@pytest.mark.mpi(serial=True)
def test_reduce_min(subtests):
    with subtests.test("without comm is the identity"):
        assert mpi.reduce_min(-2.0, None) == -2.0

    if mpi.SIZE > 1:
        with subtests.test("ignores a rank with nothing to contribute"):
            values = np.inf if mpi.RANK == 0 else float(mpi.RANK)
            assert mpi.reduce_min(values, mpi.COMM) == 1.0


@pytest.mark.mpi(serial=True)
def test_reduce_max(subtests):
    with subtests.test("without comm is the identity"):
        assert mpi.reduce_max(-2.0, None) == -2.0

    if mpi.SIZE > 1:
        with subtests.test("returns the largest over the ranks"):
            assert mpi.reduce_max(float(mpi.RANK), mpi.COMM) == mpi.SIZE - 1


@pytest.mark.mpi(serial=True)
def test_allgather(subtests):
    with subtests.test("without comm wraps the value"):
        assert mpi.allgather("a", None) == ["a"]

    if mpi.SIZE > 1:
        with subtests.test("returns every rank value in rank order"):
            assert mpi.allgather(mpi.RANK, mpi.COMM) == list(range(mpi.SIZE))


@pytest.mark.mpi(serial=True)
def test_exscan_sum(subtests):
    with subtests.test("without comm is zero"):
        assert mpi.exscan_sum(5, None) == 0

    if mpi.SIZE > 1:
        with subtests.test("sums the ranks before"):
            assert (
                mpi.exscan_sum(mpi.RANK + 1, mpi.COMM) == mpi.RANK * (mpi.RANK + 1) // 2
            )


@pytest.mark.mpi(serial=True)
def test_bcast(subtests):
    with subtests.test("without comm is the identity"):
        assert mpi.bcast("a", None) == "a"

    if mpi.SIZE > 1:
        with subtests.test("gives rank 0's value on every rank"):
            assert mpi.bcast(mpi.RANK + 10, mpi.COMM) == 10


@pytest.mark.mpi(serial=True)
def test_gather(subtests):
    with subtests.test("without comm wraps the value"):
        assert mpi.gather("a", None) == ["a"]

    if mpi.SIZE > 1:
        with subtests.test("collects the values on rank 0 only"):
            gathered = mpi.gather(mpi.RANK, mpi.COMM)
            assert gathered == (list(range(mpi.SIZE)) if mpi.RANK == 0 else None)


@pytest.mark.mpi(serial=True)
def test_scatter(subtests):
    with subtests.test("without comm gives the only value"):
        assert mpi.scatter([7], None) == 7
        assert mpi.scatter(7, None) == 7

    if mpi.SIZE > 1:
        with subtests.test("gives each rank its own value"):
            values = list(range(10, 10 + mpi.SIZE)) if mpi.RANK == 0 else None
            assert mpi.scatter(values, mpi.COMM) == 10 + mpi.RANK


@pytest.mark.mpi(serial=True)
def test_alltoall(subtests):
    with subtests.test("without comm is the identity"):
        assert mpi.alltoall(["a"], None) == ["a"]

    if mpi.SIZE > 1:
        with subtests.test("sends the i-th value to rank i"):
            sent = [(mpi.RANK, rank) for rank in range(mpi.SIZE)]
            received = mpi.alltoall(sent, mpi.COMM)
            assert received == [(rank, mpi.RANK) for rank in range(mpi.SIZE)]


@pytest.mark.mpi(serial=True)
def test_barrier(subtests):
    with subtests.test("without comm does nothing"):
        assert mpi.barrier(None) is None

    if mpi.SIZE > 1:
        with subtests.test("returns on every rank"):
            assert mpi.barrier(mpi.COMM) is None


def test_wtime():
    first = mpi.wtime()
    assert mpi.wtime() >= first


def test__get_owned(subtests):
    with subtests.test("is every row when nothing is partitioned"):
        assert mpi._get_owned(None, 0) == slice(None)

    with subtests.test("masks the rows of the rank"):
        owners = np.array([0, 1, 1, -1, 0])
        np.testing.assert_array_equal(
            mpi._get_owned(owners, 1), [False, True, True, False, False]
        )


@pytest.mark.mpi(serial=True)
def test_sum_owned(subtests):
    values = np.array([[1.0, 10.0], [2.0, 20.0], [4.0, 40.0]])

    with subtests.test("sums every row when nothing is partitioned"):
        np.testing.assert_array_equal(mpi.sum_owned(values, None, 0, None), [7, 70])

    with subtests.test("sums the rows the rank owns"):
        owners = np.array([0, 1, 0])
        np.testing.assert_array_equal(mpi.sum_owned(values, owners, 0, None), [5, 50])

    if mpi.SIZE > 1:
        with subtests.test("counts each row once over the ranks"):
            # every rank holds every row, each owned by one rank: the sum is the sum of the rows
            owners = np.arange(3) % mpi.SIZE
            total = mpi.sum_owned(values, owners, mpi.RANK, mpi.COMM)
            np.testing.assert_array_equal(total, [7, 70])


def test_Exchange(subtests):
    exchange = mpi.Exchange(
        3, np.array([0]), np.array([2]), np.array([1]), np.array([1]), None
    )
    with subtests.test("names what a rank sends and receives"):
        assert exchange.size == 3
        assert exchange.send.tolist() == [0] and exchange.recv.tolist() == [2]
        assert exchange.send_counts.tolist() == exchange.recv_counts.tolist() == [1]


@pytest.mark.mpi(serial=True)
def test__build_exchange(subtests):
    ids, owners = np.arange(3), np.arange(3)

    with subtests.test("is None without comm"):
        assert mpi._build_exchange(ids, owners, None) is None

    if mpi.SIZE > 1:
        with subtests.test(
            "sends the owned rows to the ranks that hold them as ghosts"
        ):
            # every rank holds the rows 0..SIZE-1, row i owned by rank i
            ids = owners = np.arange(mpi.SIZE)
            exchange = mpi._build_exchange(ids, owners, mpi.COMM)
            assert exchange.size == mpi.SIZE
            assert exchange.recv.tolist() == [
                i for i in range(mpi.SIZE) if i != mpi.RANK
            ]
            assert exchange.send.tolist() == [mpi.RANK] * (mpi.SIZE - 1)


@pytest.mark.mpi(serial=True)
def test__scatter_forward(subtests):
    with subtests.test("does nothing without an exchange"):
        values = np.array([1.0, 2.0])
        mpi._scatter_forward(values, None)
        np.testing.assert_array_equal(values, [1.0, 2.0])

    if mpi.SIZE > 1:
        with subtests.test("copies the owners' values onto the ghost rows"):
            ids = owners = np.arange(mpi.SIZE)
            exchange = mpi._build_exchange(ids, owners, mpi.COMM)
            values = 10.0 * mpi.RANK + np.arange(mpi.SIZE)
            mpi._scatter_forward(values, exchange)
            # row i comes from rank i, whose value of its own row is 11 i
            np.testing.assert_array_equal(values, 11.0 * np.arange(mpi.SIZE))

        with subtests.test("refuses values that do not match the exchange"):
            ids = owners = np.arange(mpi.SIZE)
            exchange = mpi._build_exchange(ids, owners, mpi.COMM)
            with pytest.raises(AssertionError, match="rows"):
                mpi._scatter_forward(np.zeros(mpi.SIZE + 1), exchange)


def test__place_rows():
    parts = [
        (np.array([2, 0]), np.array([[1.0, 2.0], [3.0, 4.0]])),
        (np.array([3]), np.array([[5.0, 6.0]])),
    ]
    placed = mpi._place_rows(parts, 4)
    np.testing.assert_array_equal(placed, [[3, 4], [0, 0], [1, 2], [5, 6]])


@pytest.mark.mpi
def test__concatenate_array(subtests):
    with subtests.test("is the rank-ordered concatenation of every rank's array"):
        mine = np.full(mpi.RANK + 1, mpi.RANK)
        expected = np.concatenate([np.full(r + 1, r) for r in range(mpi.SIZE)])
        np.testing.assert_array_equal(mpi._concatenate_array(mine), expected)

    with subtests.test("is empty when no rank has a value"):
        assert mpi._concatenate_array(np.empty(0, dtype=int)).size == 0

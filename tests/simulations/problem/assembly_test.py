# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""`Assembly` sums a problem's contributions into A, the load and the products, on its dof layout."""

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import sparse


def test_Assembly_num_dofs(elastic):
    problem = elastic._Simu__get_problem()

    assert problem.assembly.num_dofs == 2 * elastic.mesh.num_nodes


def test_Assembly_assemble_matrix(elastic, subtests):
    problem = elastic._Simu__get_problem()
    contributions = problem.get_contributions()
    assembly = problem.assembly

    with subtests.test("refuses a map beyond the int32 csr slots"):
        # patching the int32 bound to 1 makes any element entry overflow it
        real_iinfo = np.iinfo
        with pytest.MonkeyPatch.context() as monkeypatch:
            monkeypatch.setattr(
                np,
                "iinfo",
                lambda dtype: (
                    SimpleNamespace(max=1) if dtype is np.int32 else real_iinfo(dtype)
                ),
            )

            with pytest.raises(OverflowError, match="int32"):
                assembly.assemble_matrix(contributions, (1.0, 0.0, 0.0))

    A = assembly.assemble_matrix(contributions, (1.0, 0.0, 0.0))

    with subtests.test("is a symmetric read-only csr"):
        assert sparse.isspmatrix_csr(A)
        assert not A.data.flags.writeable
        assert abs(A - A.T).max() < 1e-9 * abs(A).max()

    with subtests.test("the stiffness does not resist a translation"):
        translation = np.tile([1.0, 0.0], elastic.mesh.num_nodes)

        assert np.abs(A @ translation).max() < 1e-9 * abs(A).max()

    with subtests.test("scales its slots by their coefs"):
        K = assembly.get_operator(contributions, "K")
        M = assembly.get_operator(contributions, "M")
        scaled = assembly.assemble_matrix(contributions, (2.0, 0.0, 3.0))

        assert abs(scaled - (2.0 * K + 3.0 * M)).max() < 1e-9 * abs(scaled).max()
        zero = assembly.assemble_matrix(contributions, (0.0, 0.0, 0.0))
        assert abs(zero).max() == 0.0

    with subtests.test("no contribution gives an empty matrix"):
        empty = assembly.assemble_matrix([], (1.0, 1.0, 1.0))

        assert empty.shape == (assembly.num_dofs,) * 2
        assert empty.nnz == 0

    with subtests.test("rejects a complex array"):
        complex_contribution = dataclasses.replace(
            contributions[0], array=contributions[0].array * 1j
        )

        with pytest.raises(TypeError):
            assembly.assemble_matrix([complex_contribution], (1.0, 0.0, 0.0))


def test_Assembly_get_load(elastic, subtests):
    problem = elastic._Simu__get_problem()
    contributions = problem.get_contributions()
    assembly = problem.assembly

    with subtests.test("is zero when no term declares one"):
        assert not assembly.get_load(contributions).any()

    with subtests.test("ignores the residual slot"):
        stiffness = contributions[0]
        r_slot = dataclasses.replace(
            stiffness,
            slot="R",
            array=np.ones(stiffness.array.shape[:2]),
            block=(stiffness.block[0], stiffness.block[0]),
        )

        assert not assembly.get_load([r_slot]).any()


def test_Assembly_get_product(elastic):
    problem = elastic._Simu__get_problem()
    contributions = problem.get_contributions()
    assembly = problem.assembly
    u = np.random.default_rng(0).standard_normal(assembly.num_dofs)

    product = assembly.get_product(contributions, (u, None, None))

    K = assembly.get_operator(contributions, "K")
    assert np.abs(product - K @ u).max() < 1e-9 * np.abs(K @ u).max()


def test_Assembly_assemble_vector(elastic, subtests):
    problem = elastic._Simu__get_problem()
    contributions = problem.get_contributions()
    assembly = problem.assembly
    rng = np.random.default_rng(1)
    u, load = rng.standard_normal((2, assembly.num_dofs))

    with subtests.test("adds the negative product to the load"):
        b = assembly.assemble_vector(contributions, load, (u, None, None))

        product = assembly.get_product(contributions, (u, None, None))
        assert np.abs(b - (load - product)).max() < 1e-9 * np.abs(product).max()

    with subtests.test("takes the residual of a term declaring one, not its product"):
        # a term returning an R feeds b with `-coef·R`, and its K stays out of `x_e·field`
        # but still counts in the product
        stiffness = contributions[0]
        residual = np.random.default_rng(2).standard_normal(stiffness.array.shape[:2])
        with_residual = dataclasses.replace(stiffness, has_residual=True)
        r_slot = dataclasses.replace(
            stiffness,
            slot="R",
            array=residual,
            coef=2.0,
            block=(stiffness.block[0], stiffness.block[0]),
            has_residual=True,
        )
        ones = np.ones(assembly.num_dofs)

        b = assembly.assemble_vector([with_residual, r_slot], ones, (u, None, None))

        expected = ones.copy()
        dofs = assembly.get_dofs(r_slot.block[0], r_slot.group)
        np.add.at(expected, dofs.ravel(), -2.0 * residual.ravel())
        assert np.allclose(b, expected)  # no -K·u: the term gave its residual
        product = assembly.get_product([with_residual, r_slot], (u, None, None))
        K = assembly.get_operator([with_residual], "K")
        assert np.allclose(product, K @ u)  # the product skips the R slot, keeps the K


def test_Assembly_get_dofs(elastic):
    problem = elastic._Simu__get_problem()
    group = problem.get_contributions()[0].group

    dofs = problem.assembly.get_dofs(elastic.problem_type, group)

    assert dofs is problem.assembly.get_dofs(elastic.problem_type, group)
    assert not dofs.flags.writeable

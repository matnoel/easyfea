# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import numpy as np
import pytest

from easyfea.fem import BoundaryCondition, LagrangeCondition


def test_BoundaryCondition(boundary_condition, subtests):
    with subtests.test("keeps its description"):
        assert boundary_condition().description == "clamped"
    with subtests.test("needs whole nodes of dofs"):
        with pytest.raises(AssertionError):
            BoundaryCondition("ELASTIC", [0, 1], [0, 1, 2], ["x"], [0, 0, 0], "")


def test_BoundaryCondition_field_name(boundary_condition):
    assert boundary_condition("HEAT").field_name == "HEAT"


def test_BoundaryCondition_nodes(boundary_condition):
    bc = boundary_condition()

    bc.nodes[:] = -1

    assert np.array_equal(bc.nodes, [0, 2]), "a copy"


def test_BoundaryCondition_dofs(boundary_condition):
    bc = boundary_condition()

    bc.dofs[:] = -1

    assert np.array_equal(bc.dofs, [0, 2, 6, 8]), "a copy"


def test_BoundaryCondition_dofs_values(boundary_condition):
    bc = boundary_condition(value=3)

    bc.dofs_values[:] = -1

    assert bc.dofs_values.dtype == float
    assert np.array_equal(bc.dofs_values, [3, 3, 3, 3]), "a float copy"


def test_BoundaryCondition_components(boundary_condition):
    bc = boundary_condition()

    bc.components.append("y")

    assert bc.components == ["x", "z"], "a copy"


def test_BoundaryCondition_get_num_bc(boundary_condition):
    conditions = [
        boundary_condition("ELASTIC"),
        boundary_condition("HEAT"),
        boundary_condition("ELASTIC"),
    ]

    assert BoundaryCondition.get_num_bc("ELASTIC", conditions) == 2
    assert BoundaryCondition.get_num_bc("DAMAGE", conditions) == 0


def test_BoundaryCondition_get_dofs(boundary_condition):
    conditions = [
        boundary_condition("ELASTIC"),
        boundary_condition("HEAT"),
        boundary_condition("ELASTIC"),
    ]

    dofs = BoundaryCondition.get_dofs("ELASTIC", conditions)

    assert np.array_equal(dofs, [0, 2, 6, 8] * 2)
    assert BoundaryCondition.get_dofs("DAMAGE", conditions).dtype == int


def test_BoundaryCondition_get_values(boundary_condition):
    conditions = [
        boundary_condition("ELASTIC", 1),
        boundary_condition("HEAT", 2),
        boundary_condition("ELASTIC", 3),
    ]

    values = BoundaryCondition.get_values("ELASTIC", conditions)

    assert np.array_equal(values, [1] * 4 + [3] * 4)


def test_BoundaryCondition_get_dofs_nodes(subtests):
    components = ["x", "y", "z"]
    with subtests.test("numbers node by node: node · len(components) + the unknown"):
        dofs = BoundaryCondition.get_dofs_nodes(components, [[1], [4]], ["z", "x"])
        assert np.array_equal(dofs, [5, 3, 14, 12])
    with subtests.test("rejects an unknown direction"):
        with pytest.raises(ValueError, match="rz"):
            BoundaryCondition.get_dofs_nodes(components, [0, 1], ["x", "rz"])


def test_BoundaryCondition__get_components(subtests):
    components = ["x", "y", "z"]
    with subtests.test("indexes the components"):
        assert BoundaryCondition._get_components(components, ["z", "x"]) == [2, 0]
    with subtests.test("rejects an unknown direction"):
        with pytest.raises(ValueError, match="direction"):
            BoundaryCondition._get_components(components, ["t"])


def test_LagrangeCondition(subtests):
    """u0 - u1 = 0: two dofs, one value."""
    bc = LagrangeCondition("ELASTIC", [0, 1], [0, 2], ["x"], [0.0], [1, -1])

    with subtests.test("is a boundary condition with coefficients"):
        assert isinstance(bc, BoundaryCondition)
        assert bc.description == ""
        assert bc.dofs.size == 2 and bc.dofs_values.size == 1


def test_LagrangeCondition_lagrange_coefs():
    bc = LagrangeCondition("ELASTIC", [0, 1], [0, 2], ["x"], [0.0], [1, -1])

    bc.lagrange_coefs[:] = 0

    assert np.array_equal(bc.lagrange_coefs, [1, -1]), "a copy"

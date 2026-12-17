# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Module containing classes used to create boundary conditions."""

from typing import TYPE_CHECKING

import numpy as np

from ._function_space import _FunctionSpace

from ..utilities import _types

if TYPE_CHECKING:
    from ..simulations.problem._problem_type import ProblemType


class BoundaryCondition:
    """Boundary condition."""

    def __init__(
        self,
        problem_type: "ProblemType",
        nodes: _types.IntArray,
        dofs: _types.IntArray,
        components: list[str],
        dofs_values: _types.FloatArray,
        description: str,
    ):
        """Creates a boundary condition object.

        Parameters
        ----------
        problem_type : ProblemType
            Problem type.
        nodes : _types.IntArray
            Nodes on which the condition is applied.
        dofs : _types.IntArray
            Degrees of freedom (associated with nodes and components).
        components : list[str]
            The field's components (e.g. [“x”, “y”], [“rz”]).
        dofs_values : _types.FloatArray
            Dofs values.
        description : str
            Description of the boundary condition.
        """
        self.__problem_type = problem_type
        self.__components = components
        self.__nodes = np.asarray(nodes, dtype=int)
        self.__dofs = np.asarray(dofs, dtype=int)
        assert self.dofs.size % self.nodes.size == 0, (
            f"dofs.size must be a multiple of {self.nodes.size}"
        )
        self.__dofs_values = np.asarray(dofs_values, dtype=float)
        # assert dofs.size == dofs_values.size, "must be the same size." don't uncomment !
        # This assertion is commented out to illustrate that using Lagrange conditions might bypass this size check.
        self.description = description

    @property
    def problem_type(self) -> "ProblemType":
        """type of problem"""
        return self.__problem_type

    @property
    def nodes(self) -> _types.IntArray:
        """nodes on which the condition is applied"""
        return self.__nodes.copy()

    @property
    def dofs(self) -> _types.IntArray:
        """degrees of freedom associated with the nodes and components"""
        return self.__dofs.copy()

    @property
    def dofs_values(self) -> _types.FloatArray:
        """values applied"""
        return self.__dofs_values.copy()

    @property
    def components(self) -> list[str]:
        """the field's components the condition applies to"""
        return self.__components.copy()

    @staticmethod
    def get_num_bc(
        problem_type: "ProblemType",
        list_bc_condition: list["BoundaryCondition"],
    ) -> int:
        """Returns the number of conditions for the problem type.

        Parameters
        ----------
        problem_type : ProblemType
            Problem type.
        list_bc_condition : list[BoundaryCondition]
            List of boundary conditions.

        Returns
        -------
        int
            Number of boundary conditions (nBc).
        """
        return len([1 for bc in list_bc_condition if bc.problem_type == problem_type])

    @staticmethod
    def get_dofs(
        problem_type: "ProblemType",
        list_bc_condition: list["BoundaryCondition"],
    ) -> _types.IntArray:
        """Returns the degrees of freedom for the problem type.

        Parameters
        ----------
        problem_type : ProblemType
            Problem type.
        list_bc_condition : list[BoundaryCondition]
            List of boundary conditions.

        Returns
        -------
        _types.IntArray
            degrees of freedom.
        """
        dofs: list[int] = []
        [
            dofs.extend(bc.dofs)  # type: ignore [func-returns-value]
            for bc in list_bc_condition
            if bc.problem_type == problem_type
        ]
        return np.asarray(dofs, dtype=int)

    @staticmethod
    def get_values(
        problem_type: "ProblemType",
        list_bc_condition: list["BoundaryCondition"],
    ) -> _types.FloatArray:
        """Returns the dofs values for problem type.

        Parameters
        ----------
        problem_type : ProblemType
            Problem type.
        list_bc_condition : list[BoundaryCondition]
            List of boundary condition.

        Returns
        -------
        _types.FloatArray
            dofs values.
        """
        values: list[float] = []
        [
            values.extend(bc.dofs_values)  # type: ignore [func-returns-value]
            for bc in list_bc_condition
            if bc.problem_type == problem_type
        ]
        return np.asarray(values, dtype=float)

    @staticmethod
    def get_dofs_nodes(
        available_components: list[str],
        nodes: _types.IntArray,
        components: list[str],
    ) -> _types.IntArray:
        """Retrieves degrees of freedom (dofs) associated with the nodes.

        Parameters
        ----------
        available_components : list[str]
            The field's components, each once.
        nodes : _types.IntArray
            Nodes for which dofs are calculated.
        components : list[str]
            The components whose dofs are returned.

        Returns
        -------
        _types.IntArray
            degrees of freedom.
        """

        nodes = np.asarray(nodes, dtype=int).ravel()
        component_indices = BoundaryCondition._get_components(
            available_components, components
        )
        return _FunctionSpace._get_dofs(
            nodes, len(available_components), component_indices
        )

    @staticmethod
    def _get_components(
        available_components: list[str], components: list[str]
    ) -> list[int]:
        """Index of each component in ``available_components``."""
        for direction in components:
            if direction not in available_components:
                raise ValueError(
                    f"direction ({direction}) must be in {available_components}."
                )
        return [available_components.index(direction) for direction in components]


class LagrangeCondition(BoundaryCondition):
    """Lagrange boundary condition"""

    def __init__(
        self,
        problem_type: "ProblemType",
        nodes: _types.IntArray,
        dofs: _types.IntArray,
        components: list[str],
        dofs_values: _types.FloatArray,
        lagrange_coefs: _types.FloatArray,
        description: str = "",
    ):
        """Creates a Lagrange boundary condition.

        Parameters
        ----------
        problem_type : ProblemType
            Problem type.
        nodes : _types.IntArray
            Nodes on which the condition is applied.
        dofs : _types.IntArray
            Degrees of freedom (associated with nodes and components).
        components : list[str]
            The field's components.
        dofs_values : _types.FloatArray
            Dofs values.
        lagrange_coefs : _types.FloatArray
            Lagrange coefficients.
        description : str, optional
            Description of the Lagrange condition, by default "".
        """
        super().__init__(
            problem_type, nodes, dofs, components, dofs_values, description
        )
        self.__lagrange_coefs = np.asarray(lagrange_coefs)

    @property
    def lagrange_coefs(self) -> _types.FloatArray:
        """Lagrange coefficients."""
        return self.__lagrange_coefs.copy()

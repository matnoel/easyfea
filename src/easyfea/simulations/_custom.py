# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""The generic simulation: fields and declared terms, solved as one monolithic problem."""

import numpy as np

from ..fem import Field, Mesh
from ..utilities import _types
from ._simu import _Simu, UnknownValues
from ._state import ROLES, Role
from .problem._problem_type import ProblemType
from .problem._terms import Term


class Custom(_Simu):
    r"""Generic simulation over declared fields and terms.

    Solves one monolithic problem over any number of fields, each on every
    group and in its own space: ``Custom(mesh, [u, p], list_term)`` writes
    Stokes or a u/p mixed problem as its blocks. Works in statics, transients
    and dynamics with any time scheme, and with Newton through
    :py:meth:`set_solver_nonlinear_strategy`.

    The fields define the problem types in order (the first is the default).
    A field with an ``order`` puts its space on a copy of the mesh, so the
    simulation then works on that copy.
    """

    def __init__(
        self,
        mesh: Mesh,
        list_field: list[Field],
        list_term: list[Term],
        *,
        thickness: float = 1.0,
        folder: str = "",
        verbosity: bool = False,
    ):
        """Creates a generic simulation.

        Parameters
        ----------
        mesh : Mesh
            The mesh used.
        list_field : list[Field]
            The components, at least one; their problem types are the simulation's,
            in order, the first being the default.
        list_term : list[Term]
            The terms of the local matrix system.
        thickness : float, optional
            out-of-plane thickness (strictly positive) of a 2D mesh, by default 1.0.
        folder : str, optional
            save folder, by default "".
        verbosity : bool, optional
            If True, the simulation can write in the terminal. Defaults to False.
        """
        list_field = list(list_field)
        if not list_field:
            raise ValueError("Custom needs at least one field.")
        problem_types = tuple(field.problem_type for field in list_field)
        duplicates = [
            problem_type
            for problem_type in dict.fromkeys(problem_types)
            if problem_types.count(problem_type) > 1
        ]
        if duplicates:
            raise ValueError(
                f"Custom takes one field per problem type: {duplicates} given twice."
            )

        for field in list_field:
            if field.order is not None:
                mesh = mesh._with_function_space(field.problem_type, field.order)

        self.__list_field = list_field
        self.__dict_field = {field.problem_type: field for field in list_field}
        self.__list_term = list_term
        # set on the instance: the fields are given at construction
        self.problem_types = problem_types
        self.problem_type = problem_types[0]
        self.dict_dofs_values_names = {
            problem_type: (
                str(problem_type),
                f"d{problem_type}_dt",
                f"d2{problem_type}_dt2",
            )
            for problem_type in problem_types
        }
        self.__check_results_names()

        super().__init__(mesh, folder, verbosity, thickness)

    # ----------------------------------------------
    # Fields
    # ----------------------------------------------

    def get_field(self, problem_type: ProblemType | None = None) -> Field:
        """The field given at construction for a problem type."""
        if problem_type is None:
            problem_type = self.problem_type
        return self.__dict_field[problem_type]

    def get_field_components(
        self, problem_type: ProblemType | None = None
    ) -> list[str]:
        """The problem type's name for one component, ``"x"``, ``"y"``, ``"z"`` for more."""
        if problem_type is None:
            problem_type = self.problem_type
        dpn = self.__dict_field[problem_type].num_dofs_per_node
        if dpn == 1:
            return [str(problem_type)]
        if 1 < dpn <= 3:
            return ["x", "y", "z"][:dpn]
        raise ValueError(f"Unknown dpn configuration ({dpn}).")

    def _get_monolithic_problems(self) -> list[tuple[ProblemType, ...]]:
        """Every field solved as one monolithic problem."""
        return [self.problem_types]

    def get_list_term(
        self, x: UnknownValues, problem_type: ProblemType | None = None
    ) -> list[Term]:
        """The given terms for the first problem type, ``[]`` for the others: a term already names its blocks."""
        if problem_type is None:
            problem_type = self.problem_type
        return self.__list_term if problem_type == self.problem_types[0] else []

    # ----------------------------------------------
    # Results
    # ----------------------------------------------

    def _get_component_name(
        self, problem_type: ProblemType, role: Role, component: str
    ) -> str:
        """``ux``, ``dux_dt``, ``d2ux_dt2``: the component after the field's name, before its time suffix."""
        name = self.dict_dofs_values_names[problem_type][ROLES.index(role)]
        return name.replace(str(problem_type), f"{problem_type}{component}")

    def __check_results_names(self) -> None:
        """Raises if two fields' results share a name, naming both."""
        seen: dict[str, ProblemType] = {}
        for problem_type in self.problem_types:
            components = self.get_field_components(problem_type)
            for role, name in zip(ROLES, self.dict_dofs_values_names[problem_type]):
                candidates = [name]
                if len(components) > 1:
                    candidates.append(f"{name}_norm")
                    candidates.extend(
                        self._get_component_name(problem_type, role, component)
                        for component in components
                    )
                for candidate in candidates:
                    other = seen.setdefault(candidate, problem_type)
                    if other != problem_type:
                        raise ValueError(
                            f"Result name {candidate!r} of {problem_type} collides with "
                            f"that of {other}."
                        )

    def get_results_node_fields_element_fields(
        self, details=False
    ) -> tuple[list[str], list[str]]:
        nodes_field = [
            name
            for names in self.dict_dofs_values_names.values()
            for role, name in zip(ROLES, names)
            if role in self.time_scheme.roles
        ]
        return nodes_field, []

    def get_results_displacement_matrix(self) -> _types.FloatArray:
        """The first vector field's values, zero when none."""
        displacement = np.zeros((self.mesh.num_nodes, 3))
        for problem_type in self.problem_types:
            dpn = self.__dict_field[problem_type].num_dofs_per_node
            if dpn == 1:
                continue
            coord = self._get_function_space(problem_type).get_mesh_values(
                self._get_u(problem_type), dpn
            )
            displacement[:, : coord.shape[1]] = coord
            break
        return displacement

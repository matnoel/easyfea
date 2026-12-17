# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""The operator a decorated form becomes: the dof-pair loop of its function on one group per problem type."""

import importlib
import inspect
import sys
from typing import Callable

import numpy as np

from .._field import Field, _FieldOnGroupElem
from .._function_space import _FunctionSpace
from .._group_elem import _GroupElem
from .._utils import MatrixType
from ...utilities import _types


def check_arity(function: Callable, num_positional: int) -> tuple[str, ...]:
    """The names of `function`'s positional parameters, after checking there are exactly `num_positional`, that every other parameter is keyword-only and that there is no ``*args`` / ``**kwargs``."""
    parameters = list(inspect.signature(function).parameters.values())
    for parameter in parameters:
        if parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
            raise TypeError(
                f"{function.__name__} takes {parameter.kind.description}: a form takes "
                f"exactly {num_positional} positional parameter(s) and keyword-only "
                "coefficients."
            )
    names = tuple(
        parameter.name
        for parameter in parameters
        if parameter.kind
        in (parameter.POSITIONAL_ONLY, parameter.POSITIONAL_OR_KEYWORD)
    )
    if len(names) != num_positional:
        roles = "trial, then test" if num_positional == 2 else "test"
        raise TypeError(
            f"{function.__name__} takes {len(names)} positional parameter(s): a form takes "
            f"exactly {num_positional} ({roles}), every other parameter keyword-only."
        )
    return names


def _get_named(module: str, name: str) -> "_FormOperator":
    """The form named `name` in `module`."""
    return getattr(importlib.import_module(module), name)


class _FormOperator:
    """A form function as an operator: ``function(*groups, **kwargs)`` runs its dof-pair loop, a plain call runs the function.

    The kwargs named after its positional parameters are its fields, private fields on a group elem on the
    groups handed; every other kwarg is a coefficient passed through. ``elements`` restricts the
    integral and the result stays full-group, zero outside.
    """

    def __init__(
        self,
        function: Callable,
        field_names: tuple[str, ...],
        matrix_type: MatrixType = MatrixType.MASS,
    ):
        self.__function = function
        self.__field_names = field_names
        self.__matrix_type = matrix_type

    @property
    def matrix_type(self) -> MatrixType:
        """The integration rule of the form's fields."""
        return self.__matrix_type

    @property
    def field_names(self) -> tuple[str, ...]:
        """The names of the form's positional parameters, in order: its fields."""
        return self.__field_names

    @property
    def __name__(self) -> str:
        """The form function's name, for error messages."""
        return getattr(self.__function, "__name__", repr(self.__function))

    def __repr__(self) -> str:
        return (
            f"_FormOperator({getattr(self.__function, '__name__', self.__function)!r})"
        )

    def __reduce_ex__(self, protocol):
        # a decorated form: its function's name holds the form, so pickle the form by that name
        module, name = self.__function.__module__, self.__function.__qualname__
        if getattr(sys.modules.get(module), name, None) is self:
            return _get_named, (module, name)
        return super().__reduce_ex__(protocol)

    def __call__(self, *args, **kwargs):
        if not args or not all(isinstance(arg, _GroupElem) for arg in args):
            return self.__function(*args, **kwargs)
        elements = kwargs.pop("elements", None)
        fields, coefs = self.__get_fields(args, kwargs)
        if len(self.__field_names) == 2:
            return self.__integrate_bilinear(fields, coefs, elements)
        return self.__integrate_linear(fields, coefs, elements)

    def __get_fields(
        self, groups: tuple[_GroupElem, ...], kwargs: dict
    ) -> tuple[dict[str, _FieldOnGroupElem], dict]:
        """The fields named by the form's positional parameters, each resolved to one of `groups`, and the coefficients."""
        fields: dict[str, _FieldOnGroupElem] = {}
        for name in self.__field_names:
            field = kwargs.get(name)
            if isinstance(field, _FieldOnGroupElem):
                if field.group_elem in groups:
                    group = field.group_elem
                elif len(groups) == 1:
                    group = groups[0]
                else:
                    raise ValueError(
                        f"{name!r} is on {field.group_elem.elem_type}, not one of the "
                        f"groups {[group.elem_type for group in groups]}."
                    )
                matrix_type = field.matrix_type
            elif isinstance(field, Field):
                # a declaration: only a direct call on one group can place it
                if len(groups) != 1:
                    raise ValueError(
                        f"{name!r} is a Field declaration: give one group to place it, "
                        f"not {len(groups)}."
                    )
                group = groups[0]
                matrix_type = MatrixType.MASS
            else:
                raise TypeError(
                    f"{getattr(self.__function, '__name__', self.__function)}: {name!r} must be a "
                    f"field, not {type(field).__name__}."
                )
            # fresh per-group functions: two fields never share their active dof state
            fields[name] = _FieldOnGroupElem(
                group, field.num_dofs_per_node, matrix_type
            )
        # one quadrature rule for every field: the test's, on its own group, as an
        # explicit order so a trial field on another space samples the same points
        test = fields[self.__field_names[-1]]
        rule = _FunctionSpace.get_rule(test.group_elem, self.matrix_type)
        fields = {
            name: _FieldOnGroupElem(
                field.group_elem,
                field.num_dofs_per_node,
                rule,
            )
            for name, field in fields.items()
        }
        coefs = {k: v for k, v in kwargs.items() if k not in self.__field_names}
        return fields, coefs

    @staticmethod
    def __get_elements(
        group_elem: _GroupElem, elements: _types.IntArray | None
    ) -> _types.IntArray:
        if elements is None:
            return np.arange(group_elem.num_elements)
        return np.asarray(elements)

    def __integrate_linear(
        self,
        fields: dict[str, _FieldOnGroupElem],
        coefs: dict,
        elements: _types.IntArray | None,
    ) -> np.ndarray:
        """``(ne, n_test)``: one column per dof of the test field."""
        test = fields[self.__field_names[0]]
        group_elem = test.group_elem
        dpn = test.num_dofs_per_node
        elements = self.__get_elements(group_elem, elements)
        dX_e_q = group_elem.get_weighted_jacobian(test.matrix_type)[elements]

        num_test = group_elem.num_nodes_per_element * dpn
        nodes = np.arange(group_elem.num_nodes_per_element).repeat(dpn)
        data = np.zeros((group_elem.num_elements, num_test), dtype=float)

        for i in range(num_test):
            test._set_current_active_node(nodes[i])
            test._set_current_active_dof(i % dpn)
            values_e_q = self.__function(test, **coefs)
            data[elements, i] = np.asarray(
                (values_e_q[elements] * dX_e_q).integrate()
            ).reshape(-1)

        return data

    def __integrate_bilinear(
        self,
        fields: dict[str, _FieldOnGroupElem],
        coefs: dict,
        elements: _types.IntArray | None,
    ) -> np.ndarray:
        """``(ne, n_test, n_trial)``: rows are the test field's dofs, columns the trial field's."""
        trial_name, test_name = self.__field_names
        trial = fields[trial_name]
        test = fields[test_name]

        group_elem = test.group_elem
        elements = self.__get_elements(group_elem, elements)
        dX_e_q = group_elem.get_weighted_jacobian(test.matrix_type)[elements]

        dpn_test = test.num_dofs_per_node
        dpn_trial = trial.num_dofs_per_node
        npe_test = group_elem.num_nodes_per_element
        npe_trial = trial.group_elem.num_nodes_per_element
        num_test = npe_test * dpn_test
        num_trial = npe_trial * dpn_trial
        nodes_test = np.arange(npe_test).repeat(dpn_test)
        nodes_trial = np.arange(npe_trial).repeat(dpn_trial)

        data = np.zeros((group_elem.num_elements, num_test, num_trial), dtype=float)

        for j in range(num_test):
            test._set_current_active_node(nodes_test[j])
            test._set_current_active_dof(j % dpn_test)
            for i in range(num_trial):
                trial._set_current_active_node(nodes_trial[i])
                trial._set_current_active_dof(i % dpn_trial)
                values_e_q = self.__function(trial, test, **coefs)
                data[elements, j, i] = np.asarray(
                    (values_e_q[elements] * dX_e_q).integrate()
                ).reshape(-1)

        return data

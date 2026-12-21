# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

from typing import TYPE_CHECKING

import numpy as np

# utilities
from ...utilities import Tic, _params, _types

# fem
if TYPE_CHECKING:
    from ...fem import Mesh
from ...fem import MatrixType, FeArray, Kinematics, operators, _GroupElem

# models
from ...models.mechanics.inelastic._behavior import _Behavior

# simu
from .._utils import get_result_field, get_tensor_results
from ...solvers import Newton
from .._simu import _Simu, TrialValues
from ..problem._terms import Term


class Inelastic(_Simu):
    r"""Quasi-static mechanics :math:`\diver{\Sig} + \fb = 0` by Newton-Raphson, the stress coming from a :class:`~easyfea.models.mechanics.inelastic._Behavior`.

    A converged :meth:`Solve` is a step: it commits the internal variables, which the next step integrates from and :meth:`Result` reads; :meth:`save_iter` only records them.
    """

    U = "U"
    """the displacement field"""

    fields = (U,)
    dict_dofs_values_names = {U: ("displacement",)}

    material: _Behavior = _params.ObservedParameter(_Behavior)
    """the inelastic behavior"""

    def __init__(
        self,
        mesh: "Mesh",
        model: _Behavior,
        folder: str = "",
        verbosity: bool = False,
        abs_tol: float = 1e-50,
        rel_tol: float = 1e-8,
        inc_tol: float = 1e-8,
        max_iter: int = 50,
        *,
        thickness: float = 1.0,
    ):
        self.material = model
        super().__init__(mesh, folder, verbosity, thickness)

        self.set_solver_nonlinear_strategy(
            Newton(
                abs_tol=abs_tol,
                rel_tol=rel_tol,
                inc_tol=inc_tol,
                max_iter=max_iter,
            )
        )

        self.__dt = 0.0

    @property
    def dt(self) -> float:
        """Time increment passed to the behavior."""
        return self.__dt

    @dt.setter
    def dt(self, value: float) -> None:
        assert value >= 0.0, "dt must be >= 0"
        self.__dt = value

    @property
    def _external_names(self) -> tuple[str, ...]:
        return self.material.external_names

    @property
    def displacement(self) -> _types.FloatArray:
        """Displacement vector field, [uxi, uyi, (uzi), ...]."""
        return self._get_u(self.field)

    def get_field_components(self, field=None) -> list[str]:
        return {2: ["x", "y"], 3: ["x", "y", "z"]}[self.mesh.dim]

    def get_results_at_nodes_and_elements(
        self, details=False
    ) -> tuple[list[str], list[str]]:
        elements_field = ["Svm", "stress", "strain"] if details else ["Svm", "stress"]
        available = self.get_results_available()
        elements_field = [f for f in elements_field if f in available]
        return ["displacement", *self.material.external_names], elements_field

    # --------------------------------------------------------------------------
    # Integration
    # --------------------------------------------------------------------------

    def __get_internals(self, group_elem: _GroupElem) -> dict[str, FeArray]:
        """The internal variables committed at the last converged solve, virgin before any."""
        internals = self._state.dict_internals
        if not internals:
            nq = group_elem.get_quadrature(MatrixType.RIGI).num_quadrature_points
            return self.material.create_virgin_internals_at_quadrature_points(
                group_elem.num_elements, nq, self.mesh.dim
            )
        internal = internals.get(group_elem.elem_type)
        # they could be projected onto the new mesh instead
        assert internal is not None, (
            "the internal variables cannot follow a mesh change"
        )
        return internal

    def __get_solved_externals(self) -> dict[str, _types.FloatArray]:
        return self._state.get_solved_externals(self._external_names)

    def __interpolate_externals(
        self, group_elem: _GroupElem, external: dict[str, _types.FloatArray]
    ) -> dict[str, FeArray.FeArrayALike]:
        """The nodal ``external``, interpolated at the quadrature points."""
        # they could be interpolated onto the new mesh instead
        assert all(v.size == group_elem.num_nodes for v in external.values()), (
            "the external variables cannot follow a mesh change - set them again"
        )
        return {
            name: group_elem.interpolate_at_quadrature_points(v, MatrixType.RIGI)
            for name, v in external.items()
        }

    def __integrate(
        self, u: _types.FloatArray, group_elem: _GroupElem
    ) -> tuple[FeArray, FeArray, dict[str, FeArray]]:
        return self.material.integrate(
            Kinematics(group_elem, u),
            self.__get_internals(group_elem),
            self.__dt,
            **self.__interpolate_externals(group_elem, self._state.dict_next_externals),
        )

    def _compute_epsilon(self) -> dict[_GroupElem, FeArray]:
        """Total strain (ne, nq, 6) per group, under the committed internal state."""
        u = self._get_node_values(values=self.displacement)
        return {
            group_elem: self.material.compute_epsilon_3d(
                Kinematics(group_elem, u), self.__get_internals(group_elem)
            )
            for group_elem in self._get_list_group_elem()
        }

    def _compute_sigma(
        self, matrix_type: MatrixType = MatrixType.RIGI
    ) -> dict[_GroupElem, FeArray]:
        """Stress (ne, nq, 6) per group, under the committed internal state."""
        assert matrix_type == MatrixType.RIGI, (
            "the internal state lives at the rigi points"
        )
        u = self._get_node_values(values=self.displacement)
        return {
            group_elem: self.material.compute_sigma_3d(
                Kinematics(group_elem, u, matrix_type),
                self.__get_internals(group_elem),
                **self.__interpolate_externals(
                    group_elem, self.__get_solved_externals()
                ),
            )
            for group_elem in self._get_list_group_elem()
        }

    def _compute_trial_internals(self) -> dict[_GroupElem, dict[str, FeArray]]:
        u = self._get_node_values(values=self.displacement)
        return {
            group_elem: self.__integrate(u, group_elem)[2]
            for group_elem in self._get_list_group_elem()
        }

    def get_list_term(self, x: TrialValues, field=None) -> list[Term]:
        """One term: the tangent ``∫BᵀC_alg B`` and the internal force ``∫Bᵀσ``."""
        u_t, _, _ = self._get_trial_fields_at_t(self.U, x)
        return [Term("KR", self.__assemble, u=u_t)]

    def __assemble(
        self,
        group_elem: _GroupElem,
        u: _types.FloatArray,
        matrix_type: MatrixType = MatrixType.RIGI,
    ) -> tuple[np.ndarray, np.ndarray]:
        sigma_e_q, C_e_q, _ = self.__integrate(u, group_elem)

        tic = Tic()
        K_e = operators.bilinear.linearized_elasticity(
            group_elem, C_e_q, matrix_type=matrix_type
        )
        R_e = operators.linear.linearized_elasticity(
            group_elem, sigma_e_q, matrix_type=matrix_type
        )
        tic.tac("Matrix", f"Construct K_e and R_e ({group_elem.elem_type})", False)
        return K_e, R_e

    # --------------------------------------------------------------------------
    # Results
    # --------------------------------------------------------------------------

    def __get_scalar_states(self) -> list[str]:
        virgin = self.material.create_virgin_internals_at_quadrature_points(
            1, 1, self.mesh.dim
        )
        return [name for name, v in virgin.items() if v.shape == (1, 1)]

    @property
    def _stress_results(self) -> list[str]:
        """``Sxx``…, ``Svm``, ``stress``."""
        return get_tensor_results(
            "stress", self.mesh.dim, "S", has_zz=self.material.has_sigma3d, vm=True
        )

    @property
    def _strain_results(self) -> list[str]:
        """``Exx``…, ``Evm``, ``strain``."""
        return get_tensor_results(
            "strain", self.mesh.dim, "E", has_zz=self.material.has_epsilon3d, vm=True
        )

    def get_results_available(self) -> list[str]:
        results = [
            *super().get_results_available(),
            *self._stress_results,
            *self._strain_results,
        ]
        # scalar internal variables are plottable
        results.extend(self.__get_scalar_states())
        results.extend(self.material.external_names)
        return results

    def _get_result(
        self, result: str, at_nodes: bool = True
    ) -> _types.FloatArray | float:
        if result in self.material.external_names:
            values = self.__get_solved_externals()[result]
            return self._get_results_from_nodes(values, at_nodes)

        elif result in self.__get_scalar_states():
            values_e = np.concatenate(
                [
                    np.mean(self.__get_internals(group_elem)[result], axis=1)
                    for group_elem in self._get_list_group_elem()
                ]
            )
            return self._get_results_from_elements(values_e, at_nodes)

        elif result in self._stress_results:
            values_e = get_result_field(self._compute_sigma(), result)
            return self._get_results_from_elements(values_e, at_nodes)

        elif result in self._strain_results:
            values_e = get_result_field(self._compute_epsilon(), result)
            return self._get_results_from_elements(values_e, at_nodes)

        else:
            return super()._get_result(result, at_nodes)

    def get_results_displacement_matrix(self) -> _types.FloatArray:
        nn = self.mesh.num_nodes
        matrix = np.zeros((nn, 3))
        space = self._get_function_space()
        matrix[:, : self.mesh.dim] = space.get_mesh_values(
            self.displacement, self.mesh.dim
        )
        return matrix

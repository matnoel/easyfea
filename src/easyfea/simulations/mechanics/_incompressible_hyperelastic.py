# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information


import numpy as np

# utilities
from ...utilities import _params, _types

# fem
from ...fem import (
    Field,
    ElemType,
    FeArray,
    Kinematics,
    Mesh,
    MatrixType,
    operators,
    _GroupElem,
)

# model
from ...models.mechanics.hyperelastic._laws import _Hyperelastic

# simu
from .._utils import get_result_field, get_tensor_results, _concatenate
from ...solvers import Newton
from .._simu import _Simu, TrialValues
from ..problem._terms import Term


class IncompressibleHyperelastic(_Simu):
    r"""Perfectly incompressible hyperelastic simulation: displacement and pressure solved by one Newton over ``[u | p]``, on the Taylor–Hood pair derived from u's space (TRI6/TRI3, QUAD9/QUAD4, TETRA10/TETRA4, HEXA27/HEXA8, PRISM18/PRISM6), static, with a direct solver.

    .. math::
        \Sb = \dpartial{W}{\eb} - p \, J \, \Cb^{-1}, \qquad \int_{\Omega_0} q \, (1 - J) \, \dO = 0 \quad \forall \, q

    :math:`p` is a Lagrange multiplier, positive in compression; it is the hydrostatic pressure only with a decoupled law. It is computed, never prescribed: when the whole boundary has prescribed normal displacement its constant mode is pinned and it has zero mean.

    A law with a non-zero bulk term is refused: set its ``K`` to 0. So is a viscosity or an active stress: this simulation is static and elastic. A law without a bulk term that is not decoupled (``SaintVenantKirchhoff``, ``HolzapfelOgden`` with ``K = 0``) is accepted, and :math:`p` is then not the hydrostatic pressure. ``AutoDiff`` is not checked: write its ``W`` without a bulk term.

    The simulation works on a copy of the given mesh that carries p's space, ``simu.mesh``: node ids are the same, moves of the given mesh do not reach it. For P2 u on a linear mesh, ``mesh._with_function_space(IncompressibleHyperelastic.U, order=2)`` first.
    """

    U = "U"
    """the displacement field"""

    P = "P"
    """the pressure field, on the vertices of every main-dimension element"""

    fields = (U, P)
    dict_dofs_values_names = {U: ("displacement",), P: ("pressure",)}

    material: _Hyperelastic = _params.ObservedParameter(_Hyperelastic)
    """the hyperelastic material"""

    def __init__(
        self,
        mesh: Mesh,
        model: _Hyperelastic,
        folder: str = "",
        abs_tol: float = 1e-50,
        rel_tol: float = 1e-8,
        inc_tol: float = 1e-8,
        max_iter: int = 50,
        verbosity: bool = False,
        *,
        thickness: float = 1.0,
    ):
        """Creates an incompressible simulation; ``matrix_type`` defaults to ``MatrixType.MASS``, ``RIGI`` integrating the coupling too low on curved tetrahedra to keep the constant p a mode."""
        if not isinstance(model, _Hyperelastic):
            raise TypeError("model must be a hyperelastic law.")
        for name in model._volumetric_parameters:
            if np.any(getattr(model, name) != 0):
                raise ValueError(
                    f"{type(model).__name__} has a bulk term, which locks against the pressure: set {name} to 0."
                )
        if model.eta != 0 or np.any(model.active_stress != 0):
            raise ValueError(
                "This simulation is static and elastic: set eta and active_stress to 0."
            )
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
        self.matrix_type = MatrixType.MASS

    @property
    def mesh(self) -> Mesh:
        """simulation's mesh, carrying p's space."""
        return _Simu.mesh.fget(self)  # type: ignore [attr-defined]

    @mesh.setter
    def mesh(self, mesh: Mesh) -> None:
        _Simu.mesh.fset(self, self.__with_pressure_space(mesh))  # type: ignore [attr-defined]

    def __with_pressure_space(self, mesh: Mesh) -> Mesh:
        """New mesh with p on the vertices of `mesh`'s main-dimension elements; raises when u has no stable pressure space or p already has another one."""
        dim = mesh.dim
        if dim == 1:
            raise ValueError("u/p needs a 2D or 3D mesh: J = 1 makes a 1D mesh rigid.")
        space_u = mesh._get_function_space(self.U)
        space_p = mesh._get_function_space(self.P)
        for group_elem, u_group, p_group in zip(
            mesh.get_list_group_elem(dim),
            space_u.get_list_group_elem(dim),
            space_p.get_list_group_elem(dim),
        ):
            elem_type = u_group.elem_type
            if elem_type not in (
                ElemType.TRI6,
                ElemType.QUAD9,
                ElemType.TETRA10,
                ElemType.HEXA27,
                ElemType.PRISM18,
            ):
                raise ValueError(
                    f"no stable pressure space for u on {elem_type}; use "
                    "mesh._with_function_space(simulations.mechanics.IncompressibleHyperelastic.U, order=2)."
                )
            if p_group is not group_elem and p_group.order != 1:
                raise ValueError(
                    f"The mesh carries another pressure space, {p_group.elem_type}: "
                    f"u on {elem_type} takes p on its vertices."
                )
        return mesh._with_function_space(self.P, 1)

    # --------------------------------------------------------------------------
    # General
    # --------------------------------------------------------------------------

    def _get_monolithic_problems(self) -> list[tuple[str, ...]]:
        return [(self.U, self.P)]

    def get_field_components(self, field: Field | str | None = None) -> list[str]:
        field_name = self._as_field_name(field)
        if field_name == self.P:
            return ["p"]
        return ["x", "y", "z"][: self.mesh.dim]

    @property
    def matrix_type(self) -> MatrixType:
        """Integration rule the tangent and internal force are built at."""
        return self.__matrix_type

    @matrix_type.setter
    def matrix_type(self, value: MatrixType) -> None:
        self.__matrix_type = value
        self.request_update()

    @property
    def displacement(self) -> _types.FloatArray:
        """Displacement DOFs, [uxi, uyi, uzi, ...]."""
        return self._get_u(self.U)

    @property
    def pressure(self) -> _types.FloatArray:
        """Pressure DOFs, one per vertex."""
        return self._get_u(self.P)

    def add_dirichlet(
        self,
        nodes: _types.IntArray,
        values: list,
        components: list[str],
        field: Field | str | None = None,
        description: str = "",
    ) -> None:
        field_name = self._as_field_name(field)
        if field_name == self.P or "p" in components:
            raise ValueError("p is computed: apply a load or a displacement.")
        super().add_dirichlet(
            nodes,
            values,
            components,
            field_name,
            description,
        )

    # --------------------------------------------------------------------------
    # Solve
    # --------------------------------------------------------------------------

    def get_list_term(
        self, x: TrialValues, field: Field | str | None = None
    ) -> list[Term]:
        field_name = self._as_field_name(field)
        u, p = self.U, self.P
        # the constraint's term carries p's equation too
        if field_name == p:
            return []
        u_t, _, _ = self._get_trial_fields_at_t(u, x)
        p_t, _, _ = self._get_trial_fields_at_t(p, x)
        return [
            Term("KR", self.__stress, u=u_t),
            Term(
                "KRKKR",
                self.__compute_mixed_incompressibility,
                u=u_t,
                p=p_t,
                fields=(
                    (u, u),
                    u,
                    (u, p),
                    (p, u),
                    p,
                ),
            ),
        ]

    def __compute_kinematics(
        self, group_elem: _GroupElem, u: _types.FloatArray, matrix_type: MatrixType
    ) -> Kinematics:
        """Kinematics of u's group `group_elem` at node values `u`, at the explicit rule p is sampled at too."""
        rule = self._get_function_space(self.U).get_rule(group_elem, matrix_type)
        return Kinematics(group_elem, u, rule)  # type: ignore [arg-type]

    def __stress(
        self, group_elem: _GroupElem, u: _types.FloatArray
    ) -> tuple[np.ndarray, np.ndarray]:
        """``∂W/∂e``: tangent and internal force on u's group, guarded against an inverted element."""
        kinematics = Kinematics(group_elem, u, self.matrix_type)
        assert kinematics.compute_jacobian().min() > 0, "det(F) < 0 - reduce load steps"
        return operators.nonlinear.second_piola_kirchhoff_stress_tensor(
            self.material, kinematics
        )

    def __compute_mixed_incompressibility(
        self,
        group_elem: _GroupElem,
        p_group: _GroupElem,
        u: _types.FloatArray,
        p: _types.FloatArray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """``∫ p (1 − J) dΩ`` at `u`, `p`: both equations' tangents and residuals."""
        return operators.nonlinear.mixed_incompressibility(
            self.__compute_kinematics(group_elem, u, self.matrix_type), p_group, p
        )

    # --------------------------------------------------------------------------
    # Results
    # --------------------------------------------------------------------------

    @property
    def _stress_results(self) -> list[str]:
        """``Sxx``…, ``Svm``, ``stress``."""
        return get_tensor_results(
            "stress",
            self.mesh.dim,
            "S",
            has_zz=self.material.has_sigma3d,
            vm=True,
        )

    @property
    def _strain_results(self) -> list[str]:
        """``Exx``…, ``Evm``, ``green_lagrange``."""
        return get_tensor_results(
            "green_lagrange",
            self.mesh.dim,
            "E",
            has_zz=self.material.has_epsilon3d,
            vm=True,
        )

    @property
    def _pk2_results(self) -> list[str]:
        """``pk2xx``…, ``pk2``."""
        return get_tensor_results("pk2", self.mesh.dim)

    @property
    def _pk1_results(self) -> list[str]:
        """``pk1xx``…, ``pk1``, row by row."""
        return get_tensor_results("pk1", self.mesh.dim, symmetric=False)

    def get_results_available(self) -> list[str]:
        return [
            *super().get_results_available(),
            *self._stress_results,
            *self._pk2_results,
            *self._pk1_results,
            *self._strain_results,
            "strain_energy",
            "strain_energy_e",
            "J",
        ]

    def _get_result(
        self, result: str, at_nodes: bool = True
    ) -> _types.FloatArray | float:
        if result in self._stress_results:
            field = self._compute_cauchy()
            values_e = get_result_field(field, result)
        elif result in self._pk2_results:
            field = self._compute_second_piola_kirchhoff()
            values_e = get_result_field(field, result)
        elif result in self._pk1_results:
            values_e = get_result_field(self._compute_first_piola_kirchhoff(), result)
        elif result in self._strain_results:
            field = self._compute_green_lagrange()
            values_e = get_result_field(field, result)
        elif result == "strain_energy":
            return float(
                self.mesh._sum_on_owned_elements_e(
                    list(self._compute_strain_energy().values())
                )
            )
        elif result == "strain_energy_e":
            values_e = _concatenate(self._compute_strain_energy())
        elif result == "J":
            values_e = _concatenate(self._compute_jacobian())
        else:
            return super()._get_result(result, at_nodes)
        return self._get_results_from_elements(values_e, at_nodes)

    def _compute_strain_energy(self) -> dict[_GroupElem, _types.FloatArray]:
        """Strain energy of each element, per group: ``∫ W dΩ``."""
        matrix_type = MatrixType.RIGI
        u = self._get_node_values(self.U)
        return {
            group_elem: self.thickness
            * (
                group_elem.get_weighted_jacobian(matrix_type)
                * self.material.compute_strain_energy(
                    self.__compute_kinematics(group_elem, u, matrix_type)
                )
            ).integrate()  # type: ignore [attr-defined]
            for group_elem in self._get_list_group_elem(self.U)
        }

    def _compute_jacobian(
        self, matrix_type: MatrixType | None = None
    ) -> dict[_GroupElem, _types.FloatArray]:
        """Mean of det(F) on each element, per group."""
        matrix_type = matrix_type or self.matrix_type
        u = self._get_node_values(self.U)
        return {
            group_elem: self.__compute_kinematics(group_elem, u, matrix_type)
            .compute_jacobian()
            .mean(1)
            for group_elem in self._get_list_group_elem(self.U)
        }

    def _compute_green_lagrange(
        self, matrix_type: MatrixType | None = None
    ) -> dict[_GroupElem, FeArray]:
        """Green-Lagrange strain (ne, nq, 6) per group."""
        matrix_type = matrix_type or self.matrix_type
        u = self._get_node_values(self.U)
        return {
            group_elem: self.material.compute_epsilon(
                self.__compute_kinematics(group_elem, u, matrix_type)
            )
            for group_elem in self._get_list_group_elem(self.U)
        }

    def _compute_first_piola_kirchhoff(
        self, matrix_type: MatrixType | None = None
    ) -> dict[_GroupElem, FeArray]:
        """First Piola-Kirchhoff stress ``F S`` (ne, nq, 9) per group, row by row."""
        matrix_type = matrix_type or self.matrix_type
        u = self._get_node_values(self.U)
        p = self._get_node_values(self.P)
        return {
            group_elem: self.material.compute_pk1(
                kinematics := self.__compute_kinematics(group_elem, u, matrix_type),
                p_group.interpolate_at_quadrature_points(p, kinematics.matrix_type),
            )
            for group_elem, p_group in zip(
                self._get_list_group_elem(self.U), self._get_list_group_elem(self.P)
            )
        }

    def _compute_cauchy(
        self, matrix_type: MatrixType | None = None
    ) -> dict[_GroupElem, FeArray]:
        """Cauchy stress ``J⁻¹ F S Fᵀ`` (ne, nq, 6) per group."""
        matrix_type = matrix_type or self.matrix_type
        u = self._get_node_values(self.U)
        p = self._get_node_values(self.P)
        return {
            group_elem: self.material.compute_cauchy(
                kinematics := self.__compute_kinematics(group_elem, u, matrix_type),
                p_group.interpolate_at_quadrature_points(p, kinematics.matrix_type),
            )
            for group_elem, p_group in zip(
                self._get_list_group_elem(self.U), self._get_list_group_elem(self.P)
            )
        }

    def _compute_second_piola_kirchhoff(
        self, matrix_type: MatrixType | None = None
    ) -> dict[_GroupElem, FeArray]:
        """Second Piola-Kirchhoff stress ``∂W/∂e − p J C⁻¹`` (ne, nq, 6) per group."""
        matrix_type = matrix_type or self.matrix_type
        u = self._get_node_values(self.U)
        p = self._get_node_values(self.P)
        return {
            group_elem: self.material.compute_pk2(
                kinematics := self.__compute_kinematics(group_elem, u, matrix_type),
                p_group.interpolate_at_quadrature_points(p, kinematics.matrix_type),
            )
            for group_elem, p_group in zip(
                self._get_list_group_elem(self.U), self._get_list_group_elem(self.P)
            )
        }

    def get_results_displacement_matrix(self) -> _types.FloatArray:
        space_u = self._get_function_space(self.U)
        values = space_u.get_mesh_values(self.displacement, self.mesh.dim)
        matrix = np.zeros((self.mesh.num_nodes, 3))
        matrix[:, : self.mesh.dim] = values
        return matrix

    def get_results_at_nodes_and_elements(
        self, details: bool = False
    ) -> tuple[list[str], list[str]]:
        elements_field = ["green_lagrange"] if details else []
        return ["displacement", "pressure"], [
            *elements_field,
            "stress",
            "pk2",
        ]

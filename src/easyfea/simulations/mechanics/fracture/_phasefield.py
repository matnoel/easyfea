# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

from enum import Enum
from typing import Any
import numpy as np

# utilities
from ....utilities import Tic, _params, _types
from ....utilities import mpi

# fem
from ....fem import Field, Mesh, MatrixType, FeArray, Kinematics, operators, _GroupElem

# models
from ....models.mechanics.elastic._laws import _Elastic
from ....models.mechanics.fracture import phasefield

# simu
from ..._utils import get_result_field, get_tensor_results
from ..._simu import _Simu, SolverType, TrialValues
from ...problem._terms import Term


class Irreversibility(str, Enum):
    """How the simulation enforces crack irreversibility."""

    HISTORY = "HISTORY"
    HISTORY_DAMAGE = "HISTORY_DAMAGE"
    BOUND_CONSTRAIN = "BOUND_CONSTRAIN"

    def __str__(self) -> str:
        return self.value


class PhaseField(_Simu):
    r"""Phase-field damage simulation for quasi-static brittle fracture.

    Couples a damaged linear-elastic problem with a gradient-damage (phase-field) problem and advances the load incrementally, solving the two problems with a staggered (alternate-minimization) scheme at each step. Supports 2D/3D isotropic, transversely isotropic and anisotropic materials.

    Strong form:
    ^^^^^^^^^^^^
    
    Damaged linear elastic problem

    .. math::
        -\diver{\Sig(\ub, \phi)}  &= \fb && \quad \text{in } \Omega, \\
        % 
        \Sig(\ub, \phi) \cdot \nb &= \tb && \quad \text{on } \partial\Omega_t, \\
        %
        \Sig(\ub, \phi) &= \Cbb(\phi) : \Eps(\ub) && \quad \text{in } \Omega, \\
        % 
        \ub &= \ub && \quad \text{on } \partial\Omega_u,        
    
    Damage problem

    .. math::
        - \nabla \cdot \left( \dfrac{2 \, G_c \, \ell}{c_w} \, \nabla\phi \right) + \dfrac{G_c}{c_w \, \ell} \, w'(\phi)
        &= Y(\Eps, \phi) && \quad \text{in } \Omega, \\
        % 
        \nabla \phi \cdot \nb &= 0 && \quad \text{on } \partial\Omega,

    Weak form:
    ^^^^^^^^^^
    
    Damaged linear elastic problem

    .. math::
        \int_\Omega \Sig(\ub, \phi) : \Eps(\vb) \, \dO =
        \int _{\partial\Omega_t} \tb\cdot\vb \, \dS + \int _{\Omega} \fb\cdot\vb \, \dO \quad \forall \, \vb \in V
    
    Damage problem

    .. math::
        \int_\Omega k_w \, \nabla \phi \cdot \nabla \delta \phi + r_w \, \phi \, \delta \phi \, \dO = 
        \int_\Omega f_w \, \delta \phi \, \dO \quad \forall \, \delta \phi \in V,

    Further Reading
    ^^^^^^^^^^^^^^^

    See section 3.1. of https://univ-eiffel.hal.science/hal-05115523 for additional mathematical details.
    """

    U = "U"
    """the displacement field"""

    D = "D"
    """the damage field"""

    fields = (U, D)
    dict_dofs_values_names = {U: ("displacement",), D: ("damage",)}

    material: _Elastic = _params.ObservedParameter(_Elastic)
    """the elastic material"""

    phase_field_model: phasefield.PhaseField = _params.ObservedParameter(
        phasefield.PhaseField
    )
    """the phase-field model"""

    __history_matrix_type = MatrixType.MASS
    """quadrature of psi+ and of the history field H, shared by the damage reaction and source that read them; mass, otherwise they are under-integrated"""

    def __init__(
        self,
        mesh: Mesh,
        material: _Elastic,
        phase_field_model: phasefield.PhaseField,
        *,
        irreversibility: Irreversibility = Irreversibility.HISTORY,
        folder: str = "",
        verbosity=False,
        thickness: float = 1.0,
    ):
        """Creates a damage simulation.

        Parameters
        ----------
        mesh : Mesh
            The mesh used.
        material : _Elastic
            The elastic material.
        phase_field_model : phasefield.PhaseField
            The damage model used.
        irreversibility : Irreversibility, optional
            how the simulation enforces crack irreversibility, by default HISTORY.
        folder : str, optional
            save folder, by default "".
        verbosity : bool, optional
            If True, the simulation can write in the terminal. Defaults to False.
        thickness : float, optional
            out-of-plane thickness (strictly positive) of a 2D mesh, by default 1.0.
        """

        self.material = material
        self.phase_field_model = phase_field_model
        self.__check_irreversibility(irreversibility)
        self.__irreversibility = irreversibility
        super().__init__(mesh, folder, verbosity, thickness)
        self.phase_field_model.split.check(self.material)

        self.__resume_loading = ""
        self.__resume_iter = ""
        self._iter_record(
            num_staggered_iterations=0, time_iter=0.0, conv_iter=0.0, damage_max=0.0
        )

        self._set_solver_petsc4py_options(
            "cg",
            "gamg",
            "petsc",
            self.U,
        )

    @staticmethod
    def __check_irreversibility(value) -> None:
        if not isinstance(value, Irreversibility):
            raise TypeError(
                f"irreversibility must be an Irreversibility, got {value!r}"
            )

    @property
    def irreversibility(self) -> Irreversibility:
        """how the simulation enforces crack irreversibility"""
        return self.__irreversibility

    @irreversibility.setter
    def irreversibility(self, value: Irreversibility) -> None:
        self.__check_irreversibility(value)
        self.__irreversibility = value
        self.request_update()

    def get_results_at_nodes_and_elements(
        self, details=False
    ) -> tuple[list[str], list[str]]:
        nodes_field = ["displacement", "damage"]
        if details:
            elements_field = ["Svm", "stress", "strain", "psip"]
        else:
            elements_field = ["Svm", "stress"]
        available = self.get_results_available()
        elements_field = [f for f in elements_field if f in available]
        return nodes_field, elements_field

    def get_field_components(self, field=None) -> list[str]:
        field_name = self._as_field_name(field)
        if field_name == self.D:
            return ["d"]
        elif field_name in [self.U, None]:
            _dict_unknowns = {2: ["x", "y"], 3: ["x", "y", "z"]}
            return _dict_unknowns[self.mesh.dim]
        else:
            raise ValueError("problem error")

    def get_lb_ub(
        self, field: Field | str
    ) -> tuple[_types.FloatArray, _types.FloatArray]:
        field_name = self._as_field_name(field)
        if field_name == self.D:
            if self.irreversibility == Irreversibility.BOUND_CONSTRAIN:
                lb = self.damage
                lb[np.where(lb >= 1)] = 1 - np.finfo(float).eps
                ub = np.ones(lb.shape)
            else:
                lb, ub = np.array([]), np.array([])
        else:
            lb, ub = np.array([]), np.array([])

        return lb, ub

    @property
    def displacement(self) -> _types.FloatArray:
        """Displacement vector field.\n
        2D [uxi, uyi, ...]\n
        3D [uxi, uyi, uzi, ...]"""
        return self._get_u(self.U)

    @property
    def damage(self) -> _types.FloatArray:
        """Damage scalar field.\n
        [di, ...]"""
        return self._get_u(self.D)

    def solve(
        self, tol_conv=1.0, max_iter=500, conv_option=2
    ) -> tuple[_types.FloatArray, _types.FloatArray, bool]:
        """Solves the iterative damage problem using the staggered scheme.

        Parameters
        ----------
        tol_conv : float, optional
            threshold used to check convergence (𝜖), by default 1.0
        max_iter : int, optional
            Maximum iterations for convergence, by default 500
        conv_option : int, optional
            - 0 -> convergence on damage np.max(np.abs(d_new-d_old)) equivalent normInf(d_new-d_old)  \n
            - 1 -> convergence on crack energy np.abs(psi_crack_old - psi_crack_new)/psi_crack_new    \n
            - 2 -> convergence on total energy np.abs(psi_tot_old - psi_tot_new)/psi_tot_new  \n
            eq (39) Ambati 2015 10.1007/s00466-014-1109-y   \n
            - 3 -> (conv_d <= tol_conv) and (conv_u <= tol_conv*0.999)  \n
            eq (25) Pech 2022 10.1016/j.engfracmech.2022.108591

        Returns
        -------
        _types.FloatArray, _types.FloatArray, bool
            u_new, d_new, converged

            such that:\n
            - u_new: displacement vector field\n
            - d_new: damage scalar field\n
            - converged: the solution has converged, and only then is the history field committed\n
        """

        self.phase_field_model.split.check(self.material)

        assert tol_conv > 0 and tol_conv <= 1, "tol_conv must be between 0 and 1."
        assert max_iter > 1, "Must be > 1."
        space_u = self._get_function_space(self.U)
        if space_u.order != self._get_function_space(self.D).order:
            raise ValueError(
                "The displacement and the damage need one order: give PhaseField.U and PhaseField.D the same."
            )

        num_staggered_iterations = 0
        converged = False
        d_tn = self.damage

        irreversibility = self.irreversibility
        if irreversibility == Irreversibility.BOUND_CONSTRAIN:
            if mpi.SIZE > 1:
                raise NotImplementedError(
                    "BOUND_CONSTRAIN bounds the damage with lsq_linear, which is serial: use HISTORY or HISTORY_DAMAGE under MPI."
                )
            self._set_solver(SolverType.LSQ_LINEAR, self.D)
        else:
            self._set_solver(None, self.D)

        if conv_option == 2:
            fu = self._get_solver_load(self.U)
            # A vector of zeros when no external body and surface forces are applied.

        tic = Tic()
        E_new = 0.0

        while not converged and num_staggered_iterations < max_iter:
            num_staggered_iterations += 1

            d_old = self.damage
            u_old = self.displacement

            if conv_option in [1, 2] and num_staggered_iterations > 1:
                # u and d unchanged since the last E_new
                E_old = E_new

            elif conv_option == 1:
                E_old = self._compute_psi_crack()

            elif conv_option == 2:
                # eq (39) Ambati 2015 10.1007/s00466-014-1109-y
                # The work of external body and surface forces are added to remain as general as possible.
                E_old = (
                    self._compute_psi_crack()
                    + self._compute_psi_elas()
                    - self._compute_psi_ext(fu)
                )

            # Compute damage field
            d_new = self.__solve_damage()

            # Compute displacement field
            u_new = self.__solve_elastic()

            # over the owned rows, so that every rank takes the same branch
            comm = self.mesh.comm
            owned_u = self.get_dofs(self.U)
            owned_d = self.get_dofs(self.D)

            if conv_option == 0:
                conv_iter = mpi.reduce_max(
                    np.abs(d_new - d_old)[owned_d].max(initial=0.0), comm
                )

            elif conv_option in [1, 2]:
                E_new = self._compute_psi_crack()
                if conv_option == 2:
                    E_new += self._compute_psi_elas() - self._compute_psi_ext(fu)

                if E_new == 0:
                    conv_iter = np.abs(E_old - E_new)
                else:
                    conv_iter = np.abs((E_old - E_new) / E_new)

            elif conv_option == 3:
                # eq (25) Pech 2022 10.1016/j.engfracmech.2022.108591
                diff_u = np.abs(u_new - u_old)
                diff_u[u_new != 0] *= 1 / np.abs(u_new[u_new != 0])
                diff_d = np.abs(d_new - d_old)
                diff_d[d_new != 0] *= 1 / np.abs(d_new[d_new != 0])
                conv_u = mpi.reduce_sum(np.sum(diff_u[owned_u]), comm)
                conv_d = mpi.reduce_sum(np.sum(diff_d[owned_d]), comm)
                conv_iter = np.max([conv_d, conv_u])

            # check convergence
            if (
                tol_conv == 1
                or mpi.reduce_max(float(d_new[owned_d].max(initial=-np.inf)), comm) == 0
            ):
                converged = True
            elif conv_option == 3:
                converged = (conv_d <= tol_conv) and (conv_u <= tol_conv * 0.999)
            else:
                converged = conv_iter <= tol_conv

        if irreversibility == Irreversibility.HISTORY_DAMAGE:
            d_tn_and_d_new = np.zeros((d_new.shape[0], 2))
            d_tn_and_d_new[:, 0] = d_tn
            d_tn_and_d_new[:, 1] = d_new
            d_new = np.max(d_tn_and_d_new, 1)

        elif irreversibility not in [
            Irreversibility.HISTORY,
            Irreversibility.BOUND_CONSTRAIN,
        ]:
            raise Exception("Unknown phase field solver.")

        time_iter = tic.tac("Resolution phase field", "Phase Field iteration", False)

        if converged:
            self._commit_internal_and_external_states()

        # save solve config
        self.__tol_conv = tol_conv
        self.__conv_option = conv_option
        self.__max_iter = max_iter
        self._iter_record(
            num_staggered_iterations=num_staggered_iterations,
            time_iter=time_iter,
            conv_iter=conv_iter,
            damage_max=mpi.reduce_max(
                float(self.damage[owned_d].max(initial=0.0)), comm
            ),
        )

        return u_new, d_new, converged

    # ------------------------------------------- Elastic problem -------------------------------------------

    def get_list_term(self, x: TrialValues, field=None) -> list[Term]:
        """One term per problem: the damaged stiffness for the elastic problem, the damage operator for the other. The two are solved in turn, never together."""
        field_name = self._as_field_name(field)
        if field_name == self.U:
            return [Term("K", self.__compute_damaged_stiffness)]
        elif field_name == self.D:
            return [Term("KF", self.__compute_damage)]
        else:
            raise NotImplementedError

    def __compute_damaged_stiffness(self, group_elem: _GroupElem) -> np.ndarray:
        """Degraded elastic stiffness ``∫Bᵀ c(d) B`` with ``c = g(d)·cP + cM``."""

        matrix_type = MatrixType.RIGI
        phase_field_model = self.phase_field_model

        kinematics = Kinematics(
            group_elem,
            self._get_node_values(self.U),
            matrix_type,
        )
        c_e_q = phase_field_model.compute_damaged_stiffness(
            self.material, kinematics, self._get_node_values(self.D)
        )

        tic = Tic()

        K_e = operators.bilinear.linearized_elasticity(
            group_elem, c_e_q, matrix_type=matrix_type
        )

        tic.tac("Matrix", "Construction Ku_e", self._verbosity)

        return K_e

    def __solve_elastic(self) -> _types.FloatArray:
        """Computes the displacement field."""

        self._solve_field_names(self.U)

        return self.displacement

    # ------------------------------------------- Damage problem -------------------------------------------

    def __compute_psi_plus(self, group_elem: _GroupElem) -> FeArray:
        """Positive energy density psi^+ (e, p) of the current displacement on `group_elem`, a group of the displacement's space."""

        phase_field_model = self.phase_field_model

        u = self.displacement
        d = self.damage

        num_u_dofs = self._get_function_space(self.U).num_nodes * self.mesh.dim
        num_d_dofs = self._get_function_space(self.D).num_nodes
        testu = isinstance(u, np.ndarray) and (u.shape[0] == num_u_dofs)
        testd = isinstance(d, np.ndarray) and (d.shape[0] == num_d_dofs)

        assert testu or testd, "Dimension problem."

        kinematics = Kinematics(
            group_elem, self._get_node_values(self.U, u), self.__history_matrix_type
        )

        # Compute the elastic energy densities.
        psip_e_q, _ = phase_field_model.compute_psi(self.material, kinematics)

        return psip_e_q

    def __compute_driving_energy(self, group_elem: _GroupElem) -> FeArray:
        """Damage driving energy on `group_elem` of the displacement's space: psi^+, with the History solver its running max with the committed history field H."""
        psip_e_q = self.__compute_psi_plus(group_elem)
        if self.irreversibility != Irreversibility.HISTORY:
            return psip_e_q
        # none before the first solve, nor on a new mesh's groups
        H_e_q = self._state.dict_internals.get(group_elem.elem_type, {}).get("H")
        if H_e_q is None:
            return psip_e_q
        return FeArray.asfearray(np.maximum(psip_e_q, H_e_q))

    def __get_displacement_group_facing(self, group_elem: _GroupElem) -> _GroupElem:
        """The displacement's group facing `group_elem` of the damage's space: u and d share one order, their groups pair up in order."""
        list_group_elem_d = self._get_list_group_elem(self.D)
        for group_d, group_u in zip(
            list_group_elem_d, self._get_list_group_elem(self.U)
        ):
            if group_d is group_elem:
                return group_u
        raise ValueError(
            f"no displacement group faces the {group_elem.elem_type} group"
        )

    def _compute_trial_internals(self) -> dict[_GroupElem, dict[str, FeArray]]:
        """The history field H per group of the displacement's space, with the History solver."""
        if self.irreversibility != Irreversibility.HISTORY:
            return {}
        return {
            group_elem: {"H": self.__compute_driving_energy(group_elem)}
            for group_elem in self._get_list_group_elem(self.U)
        }

    def __compute_damage(self, group_elem: _GroupElem) -> tuple[np.ndarray, np.ndarray]:
        """Damage operator ``(K_e, F_e)``: reaction + diffusion against the positive energy source.

        Both halves are built here rather than as two terms, so ``psi+`` is evaluated once per group — it is the expensive part, and it feeds the reaction *and* the source.
        """

        pfm = self.phase_field_model

        psip_e_q = self.__compute_driving_energy(
            self.__get_displacement_group_facing(group_elem)
        )

        tic = Tic()

        matrix_type = self.__history_matrix_type
        reaction_e = operators.bilinear.uv(
            group_elem, pfm.get_reaction(psip_e_q), matrix_type=matrix_type
        )
        diffusion_e = operators.bilinear.grad_u_a_grad_v(
            group_elem, self.__get_diffusion_tensor(), pfm.k
        )
        source_e = operators.linear.v(
            group_elem, pfm.get_source(psip_e_q), matrix_type=matrix_type
        )

        tic.tac("Matrix", "Construct Kd_e and Fd_e", self._verbosity)

        return reaction_e + diffusion_e, source_e

    def __get_diffusion_tensor(self) -> _types.FloatArray:
        """The model's diffusion tensor A, the identity by default, checked against the mesh dimension."""
        dim = self.mesh.dim
        A = self.phase_field_model.A
        A = np.eye(dim) if A is None else A
        if np.shape(A) != (dim, dim):
            raise ValueError(
                f"A must be a ({dim}, {dim}) array on a {dim}D mesh, got {np.shape(A)}."
            )
        return A

    def __solve_damage(self) -> _types.FloatArray:
        """Computes the damage field."""

        self._solve_field_names(self.D)

        return self.damage

    def detect_damage(self, nodes: _types.IntArray, threshold: float = 1.0) -> bool:
        """Returns `True` if damage >= threshold on any node in `nodes`, across all MPI ranks.

        Parameters
        ----------
        nodes : IntArray
            Global node indices to check. May be empty.
        threshold : float, optional
            Damage threshold, by default 1.0.

        Returns
        -------
        bool
            True if any node has damage >= threshold (reduced across all MPI ranks).

        Examples
        --------
        Stop the load loop when the crack reaches the boundary 10 consecutive times:

        >>> nDetect = 0
        >>> if simu.detect_damage(nodes):
        ...     nDetect += 1
        ...     if nDetect == 10:
        ...         break
        """
        d_nodes = self._get_node_values(self.D)[nodes]
        detected = int(d_nodes.size > 0 and np.any(d_nodes >= threshold))
        return bool(mpi.reduce_sum(detected, self.mesh.comm))

    @property
    def _stress_results(self) -> list[str]:
        """``Sxx``…, ``Svm``, ``stress``."""
        return get_tensor_results(
            "stress", self.mesh.dim, "S", has_zz=self.has_sigma3d, vm=True
        )

    @property
    def _strain_results(self) -> list[str]:
        """``Exx``…, ``Evm``, ``strain``."""
        return get_tensor_results(
            "strain", self.mesh.dim, "E", has_zz=self.has_epsilon3d, vm=True
        )

    def get_results_available(self) -> list[str]:
        return [
            *super().get_results_available(),
            *self._stress_results,
            *self._strain_results,
            "psip",
            "psi_crack",
            "strain_energy",
        ]

    def _get_result(
        self, result: str, at_nodes: bool = True
    ) -> _types.FloatArray | float | None:
        if result in ["strain_energy"]:
            return self._compute_psi_elas()

        elif result == "psi_crack":
            return self._compute_psi_crack()

        elif result == "psip":
            # group by group, in _get_list_group_elem order, so the (ne,) result lines up with
            # _get_node_values on meshes carrying several element groups
            values_e = np.concatenate(
                [
                    np.asarray(self.__compute_driving_energy(group_elem)).mean(1)
                    for group_elem in self._get_list_group_elem(self.U)
                ]
            )
            return self._get_results_from_elements(values_e, at_nodes)

        elif result in self._stress_results:
            # damaged stress, group by group
            values_e = get_result_field(self._compute_sigma(), result)
            return self._get_results_from_elements(values_e, at_nodes)

        elif result in self._strain_results:
            values_e = get_result_field(self._compute_epsilon(), result)
            return self._get_results_from_elements(values_e, at_nodes)

        else:
            return super()._get_result(result, at_nodes)

    def _compute_psi_elas(self) -> float:
        """Computes of the kinematically admissible damaged deformation energy.\n
        psi_elas = 1/2 int_Ω Sig : Eps dΩ"""

        tic = Tic()

        u = self.displacement
        dofs = self.get_dofs(field=self.U)
        # reduced so every rank takes the same branch: compute_energy is collective
        norm2 = mpi.reduce_sum(u[dofs] @ u[dofs], self.mesh.comm)
        if norm2 == 0:
            psi_elas = 0
        else:
            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                # the degraded stiffness can overflow where the damage saturates
                psi_elas = self.compute_energy("K", u, self.U, dofs)

        tic.tac("PostProcessing", "Calc Psi Elas", False)

        return psi_elas

    def _compute_psi_crack(self) -> float:
        """Crack energy ``∫ Gc/cw (w(d)/l0 + l0 ∇d·A·∇d) dΩ``, collective on `mesh.comm`; not ``1/2 dᵀ K d``, whose reaction holds ``2 psi+``."""

        tic = Tic()

        pfm = self.phase_field_model
        A = self.__get_diffusion_tensor()
        matrix_type = self.__history_matrix_type
        d_n = self._get_node_values(self.D)

        psi_crack = 0.0
        for group_elem in self._get_list_group_elem(self.D):
            # l0 ∇d·A·∇d Gc/cw = 1/2 k ∇d·A·∇d
            diffusion_e = operators.bilinear.grad_u_a_grad_v(group_elem, A, pfm.k)
            d_e = d_n.reshape(-1)[group_elem.connect]
            gradient_e = 0.5 * np.sum((diffusion_e @ d_e[..., None])[..., 0] * d_e, 1)
            # w(d) Gc/(cw l0), integrated through the partition of unity of the shape functions
            d_e_q = group_elem.interpolate_at_quadrature_points(d_n, matrix_type)
            Gc_e_q = FeArray.broadcast_coef(pfm.Gc, *d_e_q.shape[:2])
            w_e_q = pfm.regularization.compute_crack_density(d_e_q)
            density_e_q = Gc_e_q / (pfm.cw * pfm.l0) * w_e_q
            density_e = operators.linear.v(
                group_elem, density_e_q, matrix_type=matrix_type
            ).sum(1)
            psi_crack += mpi.sum_owned(
                gradient_e + density_e,
                group_elem._element_owners,
                group_elem.rank,
                None,
            )

        psi_crack = mpi.reduce_sum(psi_crack, self.mesh.comm) * self.thickness

        tic.tac("PostProcessing", "Calc Psi Crack", False)

        return float(psi_crack)

    def _compute_psi_ext(self, f: _types.FloatArray) -> float:
        """Computes external's energy."""

        tic = Tic()

        u = self.displacement
        assert u.shape == f.shape, f"f_n must be a {u.shape} array."
        dofs = self.get_dofs(field=self.U)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            # no operator and no 1/2, so this one is a plain reduction rather than compute_energy
            psi_ext = mpi.reduce_sum(float(u[dofs] @ f[dofs]), self.mesh.comm)

        tic.tac("PostProcessing", "Calc Psi Ext", False)

        return psi_ext

    @property
    def has_sigma3d(self) -> bool:
        """σzz is defined: always in 3D and under plane stress; under plane strain where the law and the phase-field model define it."""
        if self.mesh.dim == 3 or not self.material.is_plane_strain:
            return True
        material = self.material
        return material.has_sigma3d and self.phase_field_model._has_sigma3d(material)

    @property
    def has_epsilon3d(self) -> bool:
        """εzz is defined: always in 3D and under plane strain; under plane stress where the law and the phase-field model define it, as the undamaged Poisson contraction (the 8.1.0 value)."""
        if self.mesh.dim == 3 or self.material.is_plane_strain:
            return True
        material = self.material
        return material.has_epsilon3d and self.phase_field_model._has_epsilon3d(
            material
        )

    def _compute_epsilon(self) -> dict[_GroupElem, FeArray]:
        """Strain (ne, nq, 6) per group, εzz 0 where undefined."""
        material = self.material
        u = self._get_node_values(self.U)
        plane_stress = self.mesh.dim == 2 and not material.is_plane_strain
        return {
            group_elem: (
                material.compute_epsilon_3d(Kinematics(group_elem, u))
                if plane_stress and self.has_epsilon3d
                else Kinematics(group_elem, u).compute_epsilon_3d()
            )
            for group_elem in self._get_list_group_elem(self.U)
        }

    def _compute_sigma(self) -> dict[_GroupElem, FeArray]:
        """Damaged stress ``g(d)·σ⁺ + σ⁻`` (ne, nq, 6) per group, σzz 0 where undefined."""
        u = self._get_node_values(self.U)
        d = self._get_node_values(self.D)
        return {
            group_elem: self.phase_field_model.compute_sigma_3d(
                self.material, Kinematics(group_elem, u), d
            )
            for group_elem in self._get_list_group_elem(self.U)
        }

    def set_results_bc_summary(self, config: str):
        assert isinstance(config, str)
        self.__resume_loading = config
        return self.__resume_loading

    def get_results_bc_summary(self) -> str:
        return self.__resume_loading

    def set_results_iteration_summary(
        self, iter: int, load: float, unit_load: str, percentage=0.0, remove=False
    ) -> None:
        """Creates the iteration summary for the damage problem.

        Parameters
        ----------
        iter : int
            iteration
        load : float
            loading
        unit_load : str
            loading unit
        percentage : float, optional
            percentage of simualtion performed, by default 0.0
        remove : bool, optional
            removes line from terminal after display, by default False
        """

        d = self.damage

        convergence = self._state.dict_iter_record
        num_staggered_iterations = convergence["num_staggered_iterations"]
        dinc_max = convergence["conv_iter"]
        time_iter = convergence["time_iter"]

        min_d = d.min()
        max_d = d.max()
        summary_iter = f"{iter + 1:4d}: {load:4.3f}{unit_load}, [{min_d:.2e};{max_d:.2e}], {num_staggered_iterations}:{time_iter:4.3f}s, tol={dinc_max:.2e}  "

        if percentage > 0:
            time_left = (1 / percentage - 1) * time_iter * iter
            time_coef, unite = Tic.get_time_unity(time_left)
            # Adds percentage and estimated time remaining
            summary_iter = (
                summary_iter + f"{percentage * 100:3.2f}% -> {time_coef:3.2f}{unite}  "
            )

        self.__resume_iter = summary_iter

        super().set_results_iteration_summary(text=summary_iter, remove=remove)

    def get_results_iteration_summary(self) -> str:
        try:
            resume_iter = f"""
            tol_conv = {self.__tol_conv:.1e}
            max_iter = {self.__max_iter}
            conv_option = {self.__conv_option}\n\n
            """
        except AttributeError:
            resume_iter = ""

        resume_iter += self.__resume_iter

        return resume_iter

    def get_results_dict_energy(self) -> dict[str, float]:
        psi_elas = self._compute_psi_elas()
        psi_crack = self._compute_psi_crack()
        dict_energy = {
            r"$\Psi_{elas}$": psi_elas,
            r"$\Psi_{crack}$": psi_crack,
            r"$\Psi_{tot}$": psi_crack + psi_elas,
        }
        return dict_energy

    def get_results_iter_summary(
        self,
    ) -> tuple[list[int], list[tuple[str, _types.FloatArray]]]:
        list_label_values = []

        iterations = list(range(self.num_iterations))
        scalars = [self._get_results_scalars(i) for i in iterations]

        damage_max_iter, conv_iter, num_staggered_iterations, time_iter = zip(
            *(
                (
                    scalar["damage_max"],
                    scalar["conv_iter"],
                    scalar["num_staggered_iterations"],
                    scalar["time_iter"],
                )
                for scalar in scalars
            )
        )

        list_label_values = [
            (r"$\phi$", np.array(damage_max_iter)),
            ("conv_iter", np.array(conv_iter)),
            ("num_staggered_iterations", np.array(num_staggered_iterations)),
            ("time", np.array(time_iter)),
        ]

        return iterations, list_label_values

    def get_results_displacement_matrix(self) -> _types.FloatArray:
        nn = self.mesh.num_nodes
        space = self._get_function_space(self.U)
        coord = space.get_mesh_values(self.displacement, self.mesh.dim)
        dim = coord.shape[1]

        if dim == 1:
            # Here we add two columns
            coord = np.append(coord, np.zeros((nn, 1)), axis=1)
            coord = np.append(coord, np.zeros((nn, 1)), axis=1)
        elif dim == 2:
            # Here we add 1 column
            coord = np.append(coord, np.zeros((nn, 1)), axis=1)

        return coord

    def get_results_name(self, dict_options: dict[str, Any] | None = None) -> str:
        """Names a run from what ran: the law, split, regularization, formulation and irreversibility, plus options.

        The model part is the law's class name, ``str(split)``, ``str(regularization)``, the
        formulation's class name (``3D`` on a 3D mesh) and the irreversibility unless it is HISTORY, joined with
        ``_``. A non-empty ``dict_options`` is appended after ``/``, its items joined with
        ``_`` in order: a True flag as its bare key, a False one left out, a float in its
        shortest form, anything else as ``key=value``:
        ``{"open_crack": False, "is_coarse": True, "tol_conv": 1e-5}`` gives
        ``Isotropic_Miehe_AT1_PlaneStrain/is_coarse_tol_conv=1e-5``. Options that all drop
        out give ``default``, so that a run's files never sit beside option subfolders.

        This creates no folder: assign it, ``simu.folder = paths.join(root, simu.get_results_name(...))``.
        """
        material = self.material
        if self.mesh.dim == 3:
            formulation = "3D"
        else:
            formulation = "PlaneStrain" if material.is_plane_strain else "PlaneStress"
        model = self.phase_field_model
        parts = [
            type(material).__name__,
            str(model.split),
            str(model.regularization),
            formulation,
        ]
        if self.irreversibility is not Irreversibility.HISTORY:
            parts.append(str(self.irreversibility))
        name = "_".join(parts)
        if dict_options:
            options = [
                item
                for key, value in dict_options.items()
                if (item := self.__format_option(key, value))
            ]
            name = f"{name}/{'_'.join(options) or 'default'}"
        return name

    @staticmethod
    def __format_option(key: str, value: Any) -> str:
        """``key`` for True, ``""`` for False, ``key=1e-5`` for a float, else ``key=value``."""
        if isinstance(value, (bool, np.bool_)):
            return key if value else ""
        if isinstance(value, (float, np.floating)):
            # shortest form, exponent unpadded: 0.01, 1, 1e-5
            mantissa, _, exponent = f"{value:g}".partition("e")
            return f"{key}={mantissa}" + (f"e{int(exponent)}" if exponent else "")
        return f"{key}={value}"

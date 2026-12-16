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
from ....fem import Mesh, MatrixType, FeArray, Kinematics, operators, _GroupElem
from ....fem._kelvin_mandel import IDX, INDEX, expand_vector

# models
from ....models.mechanics.elastic._laws import Isotropic, _Elastic
from ....models.mechanics.fracture import phasefield
from ....models.mechanics.fracture.phasefield import split as splits
from ..._utils import (
    get_result_strain_or_stress_field,
    get_stress_names,
    get_strain_names,
)

# simu
from ..._simu import _Simu, SolverType, UnknownValues
from ...problem._terms import Term
from ...problem._problem_type import ProblemType


class Irreversibility(str, Enum):
    """How the simulation enforces crack irreversibility."""

    HISTORY = "HISTORY"
    HISTORY_DAMAGE = "HISTORY_DAMAGE"
    BOUND_CONSTRAIN = "BOUND_CONSTRAIN"

    def __str__(self) -> str:
        return self.value


class SplitState(str, Enum):
    """The iterate the split is evaluated on in the staggered scheme."""

    PREVIOUS = "PREVIOUS"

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

    U = ProblemType("displacement")
    """the displacement problem"""

    D = ProblemType("damage")
    """the damage problem"""

    problem_types = (U, D)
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
        split_state: SplitState = SplitState.PREVIOUS,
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
        split_state : SplitState, optional
            the iterate the split is evaluated on, by default PREVIOUS.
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
        self.__check_split_state(split_state)
        self.__split_state = split_state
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

    @staticmethod
    def __check_split_state(value) -> None:
        if not isinstance(value, SplitState):
            raise TypeError(f"split_state must be a SplitState, got {value!r}")

    @property
    def split_state(self) -> SplitState:
        """the iterate the split is evaluated on"""
        return self.__split_state

    @split_state.setter
    def split_state(self, value: SplitState) -> None:
        self.__check_split_state(value)
        self.__split_state = value
        self.request_update()

    def get_results_node_fields_element_fields(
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

    def get_unknowns(self, problem_type=None) -> list[str]:
        if problem_type == self.D:
            return ["d"]
        elif problem_type in [self.U, None]:
            _dict_unknowns = {2: ["x", "y"], 3: ["x", "y", "z"]}
            return _dict_unknowns[self.mesh.dim]
        else:
            raise ValueError("problem error")

    def get_lb_ub(
        self, problem_type: ProblemType
    ) -> tuple[_types.FloatArray, _types.FloatArray]:
        if problem_type == self.D:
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

    def get_list_term(self, x: UnknownValues, problem_type=None) -> list[Term]:
        """One term per problem: the damaged stiffness for the elastic problem, the damage operator for the other. The two are solved in turn, never together."""
        if problem_type == self.U:
            return [Term("K", self.__compute_damaged_stiffness)]
        elif problem_type == self.D:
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

        self._solve_problem_type(self.U)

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

        dim = self.mesh.dim
        A = np.eye(dim) if pfm.A is None else pfm.A
        if np.shape(A) != (dim, dim):
            raise ValueError(
                f"A must be a ({dim}, {dim}) array on a {dim}D mesh, got {np.shape(A)}."
            )

        matrix_type = self.__history_matrix_type
        reaction_e = operators.bilinear.uv(
            group_elem, pfm.get_reaction(psip_e_q), matrix_type=matrix_type
        )
        diffusion_e = operators.bilinear.grad_u_a_grad_v(group_elem, A, pfm.k)
        source_e = operators.linear.v(
            group_elem, pfm.get_source(psip_e_q), matrix_type=matrix_type
        )

        tic.tac("Matrix", "Construct Kd_e and Fd_e", self._verbosity)

        return reaction_e + diffusion_e, source_e

    def __solve_damage(self) -> _types.FloatArray:
        """Computes the damage field."""

        self._solve_problem_type(self.D)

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

    def get_results_available(self) -> list[str]:
        return [
            *super().get_results_available(),
            *get_stress_names(self, self.mesh.dim),
            *get_strain_names(self, self.mesh.dim),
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

        elif result in get_stress_names(self, self.mesh.dim):
            # damaged stress, group by group
            values_e = get_result_strain_or_stress_field(self._compute_sigma(), result)
            return self._get_results_from_elements(values_e, at_nodes)

        elif result in get_strain_names(self, self.mesh.dim):
            values_e = get_result_strain_or_stress_field(
                self._compute_epsilon(), result
            )
            return self._get_results_from_elements(values_e, at_nodes)

        else:
            return super()._get_result(result, at_nodes)

    def _compute_psi_elas(self) -> float:
        """Computes of the kinematically admissible damaged deformation energy.\n
        psi_elas = 1/2 int_Ω Sig : Eps dΩ"""

        tic = Tic()

        u = self.displacement
        dofs = self.get_dofs(problem_type=self.U)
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
        """Computes crack's energy."""

        tic = Tic()

        d = self.damage
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            psi_crack = self.compute_energy("K", d, self.D, self.get_dofs(self.D))

        tic.tac("PostProcessing", "Calc Psi Crack", False)

        return psi_crack

    def _compute_psi_ext(self, f: _types.FloatArray) -> float:
        """Computes external's energy."""

        tic = Tic()

        u = self.displacement
        assert u.shape == f.shape, f"f_n must be a {u.shape} array."
        dofs = self.get_dofs(problem_type=self.U)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            # no operator and no 1/2, so this one is a plain reduction rather than compute_energy
            psi_ext = mpi.reduce_sum(float(u[dofs] @ f[dofs]), self.mesh.comm)

        tic.tac("PostProcessing", "Calc Psi Ext", False)

        return psi_ext

    @property
    def __z_is_symmetry_axis(self) -> bool:
        """z is normal to a symmetry plane of C3: in-plane ε and εzz never shear the thickness."""
        C3 = self.material.get_stiffness(3)
        shears = [INDEX["yz"], INDEX["xz"]]
        coupling = C3[..., shears, :][..., [*IDX[2], INDEX["zz"]]]
        return bool(np.all(np.abs(coupling) <= 1e-12 * np.abs(C3).max()))

    @property
    def has_sigma3d(self) -> bool:
        """σzz is defined: always in 3D; in 2D plane strain only for Bourdin, Miehe, Zhang (z a symmetry axis) and MieheStress (ν ≥ 0)."""
        if self.mesh.dim == 3:
            return True
        material = self.material
        if not material.is_plane_strain:
            return True
        if not material.has_sigma3d:
            return False
        split = self.phase_field_model.split
        if isinstance(split, splits.Zhang):
            return self.__z_is_symmetry_axis
        if isinstance(split, splits.MieheStress) and isinstance(material, Isotropic):
            return bool(np.all(np.asarray(material.v) >= 0))
        return isinstance(split, (splits.Bourdin, splits.Miehe))

    @property
    def has_epsilon3d(self) -> bool:
        """εzz is defined: always in 3D; in 2D plane stress only for Bourdin and Zhang (z a symmetry axis)."""
        if self.mesh.dim == 3:
            return True
        if self.material.is_plane_strain:
            return True
        split = self.phase_field_model.split
        if isinstance(split, splits.Zhang):
            return self.__z_is_symmetry_axis
        return isinstance(split, splits.Bourdin)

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
        material = self.material
        split = self.phase_field_model.split
        u = self._get_node_values(self.U)
        d = self._get_node_values(self.D)
        result = {}
        for group_elem in self._get_list_group_elem(self.U):
            kinematics = Kinematics(group_elem, u)
            sigma_e_q = self.phase_field_model.compute_sigma(material, kinematics, d)
            sigma6_e_q = expand_vector(sigma_e_q, self.mesh.dim)
            if self.mesh.dim == 2 and material.is_plane_strain and self.has_sigma3d:
                sigma6_e_q[..., INDEX["zz"]] = self.__compute_sigma_zz(
                    group_elem, kinematics, sigma_e_q, split
                )
            result[group_elem] = sigma6_e_q
        return result

    def __compute_sigma_zz(
        self,
        group_elem: _GroupElem,
        kinematics: Kinematics,
        sigma_e_q: FeArray,
        split: splits._Split,
    ) -> FeArray:
        """The zz of the damaged stress under plane strain, today's rule per split."""
        material = self.material
        d = self._get_node_values(self.D)
        g_e_q = self.phase_field_model.get_degradation(kinematics, d)

        if isinstance(split, splits.Bourdin):
            return g_e_q * material.compute_sigma_3d(kinematics)[..., INDEX["zz"]]

        def degrade(x):
            return g_e_q * np.maximum(x, 0) + np.minimum(x, 0)

        if isinstance(split, splits.Zhang):
            return degrade(material.compute_sigma_3d(kinematics)[..., INDEX["zz"]])

        assert isinstance(material, Isotropic)
        num_strains = sigma_e_q.shape[-1]
        lamb = kinematics.broadcast_coef(material.get_lambda())
        if isinstance(split, splits.Miehe):
            epsilon_e_q = kinematics.compute_epsilon()
            return lamb * degrade(epsilon_e_q[..., 0] + epsilon_e_q[..., 1])

        # MieheStress: g·ε⁺ + ε⁻, whose zz is 0 for ν ≥ 0
        S_e_q = kinematics.broadcast(
            material.get_compliance(2), tensor_shape=(num_strains, num_strains)
        )
        epsilon_e_q = S_e_q @ sigma_e_q
        return lamb * (epsilon_e_q[..., 0] + epsilon_e_q[..., 1])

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
        formulation's class name and the irreversibility unless it is HISTORY, joined with
        ``_``. A non-empty ``dict_options`` is appended after ``/`` as ``key=value`` items
        joined with ``_``, in order: ``Isotropic_Miehe_AT1_PlaneStrain/tol_conv=0.01``.
        A script that mixes runs with and without options should always pass some, so
        that a run's files never sit beside option subfolders.

        This creates no folder: assign it, ``simu.folder = paths.join(root, simu.get_results_name(...))``.
        """
        material = self.material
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
            options = "_".join(f"{key}={value}" for key, value in dict_options.items())
            name = f"{name}/{options}"
        return name

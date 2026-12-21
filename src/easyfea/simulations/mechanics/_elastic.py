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
from ...fem._kelvin_mandel import expand_vector

# model
from ...models.mechanics.elastic._laws import _Elastic

# simu
from .._utils import get_result_field, get_tensor_results, _concatenate
from .._simu import _Simu, TrialValues
from ..problem._terms import Term
from ..time_schemes import hyperbolic


class Elastic(_Simu):
    r"""Linear (small-strain) elasticity simulation.

    Solves the static, quasi-static or dynamic equilibrium of a linear-elastic body under body forces, surface tractions and Dirichlet conditions, in 1D/2D/3D. Transient and dynamic analyses use the available time schemes (Newmark, HHT, midpoint, …) and support Rayleigh damping. Material behavior is supplied by an elastic model (isotropic, anisotropic, …).

    Strong form:

    .. math::
        \diver{\Sig(\ub)} + \fb &= \rho \, \ddot{\ub} && \quad \text{in } \Omega, \\
        % 
        \Sig(\ub) \cdot \nb &= \tb && \quad \text{on } \partial\Omega_t, \\
        %
        \Sig(\ub) &= \Cbb : \Eps(\ub) && \quad \text{in } \Omega, \\
        % 
        \ub &= \ub_D && \quad \text{on } \partial\Omega_u,

    Weak form:

    .. math::
        \int_\Omega \Sig(\ub) : \Eps(\vb) \, \dO + \int_\Omega \rho \, \ddot{\ub} \cdot \vb \, \dO =
        \int _{\partial\Omega_t} \tb\cdot\vb \, \dS + \int _{\Omega} \fb\cdot\vb \, \dO \quad \forall \, \vb \in V
    
    The implemented elastic laws are available :py:mod:`here <easyfea.models.mechanics.elastic>`.
    """

    U = "U"
    """the displacement field"""

    fields = (U,)
    dict_dofs_values_names = {U: ("displacement", "velocity", "accel")}

    material: _Elastic = _params.ObservedParameter(_Elastic)
    """the elastic material"""

    def __init__(
        self,
        mesh: "Mesh",
        model: _Elastic,
        folder: str = "",
        verbosity=False,
        *,
        thickness: float = 1.0,
    ):
        """Creates a elastic simulation.

        Parameters
        ----------
        mesh : Mesh
            The mesh used.
        model : _Elas
            The elastic model (or material) used.
        folder : str, optional
            save folder, by default "".
        verbosity : bool, optional
            If True, the simulation can write in the terminal. Defaults to False.
        thickness : float, optional
            out-of-plane thickness (strictly positive) of a 2D mesh, by default 1.0.
        """

        self.material = model
        super().__init__(mesh, folder, verbosity, thickness)

        # init
        self.set_rayleigh_damping_coefs()

    def get_results_at_nodes_and_elements(
        self, details=False
    ) -> tuple[list[str], list[str]]:
        nodes_field = ["displacement"]
        elements_field = ["Svm", "stress", "strain"] if details else ["Svm", "stress"]
        available = self.get_results_available()
        elements_field = [f for f in elements_field if f in available]
        if isinstance(self.time_scheme, hyperbolic._Hyperbolic):
            nodes_field.extend(["velocity", "accel"])
        return nodes_field, elements_field

    def get_field_components(self, field=None) -> list[str]:
        dict_unknowns = {2: ["x", "y"], 3: ["x", "y", "z"]}
        return dict_unknowns[self.mesh.dim]

    @property
    def displacement(self) -> _types.FloatArray:
        """Displacement vector field.\n
        2D [uxi, uyi, ...]\n
        3D [uxi, uyi, uzi, ...]"""
        return self._get_u(self.field)

    @property
    def velocity(self) -> _types.FloatArray:
        """Velocity vector field.\n
        2D [vxi, vyi, ...]\n
        3D [vxi, vyi, vzi, ...]"""
        return self._get_v(self.field)

    @property
    def accel(self) -> _types.FloatArray:
        """Acceleration vector field.\n
        2D [axi, ayi, ...]\n
        3D [axi, ayi, azi, ...]"""
        return self._get_a(self.field)

    def get_list_term(self, x: TrialValues, field=None) -> list[Term]:

        stiffness = Term(
            "K",
            operators.bilinear.linearized_elasticity,
            C=self.material.get_stiffness(self.mesh.dim),
            is_constant=True,
        )
        mass = Term(
            "M",
            operators.bilinear.uv,
            coef=self.rho,
            num_dofs_per_node=self.mesh.dim,
            is_constant=True,
        )
        terms = [stiffness, mass]

        # Rayleigh damping C = coef_k·K + coef_m·M: the same integrations, scaled into C — so an undamped simulation (the default) never builds it at all.
        if self.__coef_k != 0.0:
            terms.append(stiffness.with_scale(self.__coef_k, "C"))
        if self.__coef_m != 0.0:
            terms.append(mass.with_scale(self.__coef_m, "C"))

        return terms

    def set_rayleigh_damping_coefs(self, coef_m=0.0, coef_k=0.0):
        r"""Sets damping coefficients \( C = coef_k * K + coef_m * M \)."""
        self.__coef_m = coef_m
        self.__coef_k = coef_k
        self.request_update()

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
        return [
            *super().get_results_available(),
            *self._stress_results,
            *self._strain_results,
            "strain_energy",
            "strain_energy_e",
        ]

    def _get_result(
        self, result: str, at_nodes: bool = True
    ) -> _types.FloatArray | float:
        if result in self._stress_results:
            values_e = get_result_field(self._compute_sigma(), result)
        elif result in self._strain_results:
            values_e = get_result_field(self._compute_epsilon(), result)
        elif result == "strain_energy":
            return float(
                self.mesh._sum_on_owned_elements_e(
                    list(self._compute_strain_energy().values())
                )
            )
        elif result == "strain_energy_e":
            values_e = _concatenate(self._compute_strain_energy())
        else:
            return super()._get_result(result, at_nodes)
        return self._get_results_from_elements(values_e, at_nodes)

    def _compute_strain_energy(self) -> dict[_GroupElem, _types.FloatArray]:
        """Strain energy of each element, per group: ``∫ ½ σ:ε dΩ``."""
        tic = Tic()
        thickness = self.thickness
        matrix_type = MatrixType.RIGI
        u = self._get_node_values()
        strain_energy = {
            group_elem: (
                thickness
                * group_elem.get_weighted_jacobian(matrix_type)
                * self.material.compute_psi(Kinematics(group_elem, u, matrix_type))
            ).sum(1)
            for group_elem in self._get_list_group_elem()
        }
        tic.tac("PostProcessing", "Calc Psi Elas", False)
        return strain_energy

    def _compute_epsilon(self) -> dict[_GroupElem, FeArray]:
        """Strain (ne, nq, 6) per group."""
        u = self._get_node_values()
        return {
            group_elem: self.material.compute_epsilon_3d(Kinematics(group_elem, u))
            for group_elem in self._get_list_group_elem()
        }

    def _compute_sigma(self) -> dict[_GroupElem, FeArray]:
        """Stress (ne, nq, 6) per group, σzz 0 where undefined."""
        material = self.material
        u = self._get_node_values()
        return {
            group_elem: material.compute_sigma_3d(Kinematics(group_elem, u))
            if material.has_sigma3d
            else expand_vector(
                material.compute_sigma(Kinematics(group_elem, u)), self.mesh.dim
            )
            for group_elem in self._get_list_group_elem()
        }

    def get_results_dict_energy(self) -> dict[str, float]:
        dict_energy = {r"$\Psi_{elas}$": float(self._get_result("strain_energy"))}
        return dict_energy

    def get_results_iteration_summary(self) -> str:
        summary = ""

        if not self._check_results_available("strain_energy"):
            return None  # type: ignore [return-value]

        # this rank's elements alone: the summary is printed by rank 0 only
        wdef = self.get_result("strain_energy_e", at_nodes=False).sum()  # type: ignore [union-attr]
        summary += f"\nW def = {wdef:.2f}"

        if self.material.has_sigma3d:
            svm = self.get_result("Svm", at_nodes=False)
            summary += f"\n\nSvm max = {svm.max():.2f}"  # type: ignore [union-attr]

        evm = self.get_result("Evm", at_nodes=False)
        summary += f"\n\nEvm max = {evm.max() * 100:3.2f} %"  # type: ignore [union-attr]

        dx = self.get_result("ux", at_nodes=True)
        summary += f"\n\nUx max = {dx.max():.2e}"  # type: ignore [union-attr]
        summary += f"\nUx min = {dx.min():.2e}"  # type: ignore [union-attr]

        dy = self.get_result("uy", at_nodes=True)
        summary += f"\n\nUy max = {dy.max():.2e}"  # type: ignore [union-attr]
        summary += f"\nUy min = {dy.min():.2e}"  # type: ignore [union-attr]

        if self.mesh.dim == 3:
            dz = self.get_result("uz", at_nodes=True)
            summary += f"\n\nUz max = {dz.max():.2e}"  # type: ignore [union-attr]
            summary += f"\nUz min = {dz.min():.2e}"  # type: ignore [union-attr]

        return summary

    def get_results_displacement_matrix(self) -> _types.FloatArray:
        nn = self.mesh.num_nodes
        space = self._get_function_space()
        coord = space.get_mesh_values(self.displacement, self.mesh.dim)
        dim = coord.shape[1]

        displacement_matrix = np.zeros((nn, 3))
        displacement_matrix[:, :dim] = coord

        return displacement_matrix

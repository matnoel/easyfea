# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

from abc import abstractmethod
from typing import TYPE_CHECKING

# utilities
import numpy as np

# geom
from .....geoms import Line, as_coords, normalize

# fem
from .....fem import FeArray
from .....fem._structural import get_frame
from . import _section
from ._beam_formulation import _BeamFormulation
from .euler_bernoulli import EulerBernoulli

if TYPE_CHECKING:
    from .....fem import Mesh, _GroupElem, Kinematics

# materials
from ...._utils import _IModel, _format_parameter
from .....utilities import _params, _types, Tic
from .....utilities._observers import Event, Observable, _IObserver

# ----------------------------------------------
# Beam
# ----------------------------------------------


class _Beam(_IModel, _IObserver):
    """Beam class model."""

    # number of created beams
    __num_beams = -1

    ky = _params.PositiveScalarParameter()
    """Shear correction factor along y (pairs with Iz), reset by each ``section``.
    Cowper at ν = 0 unless set."""

    kz = _params.PositiveScalarParameter()
    """Shear correction factor along z (pairs with Iy), reset by each ``section``.
    Cowper at ν = 0 unless set."""

    formulation: _BeamFormulation = _params.ObservedParameter(_BeamFormulation)
    """the beam element; editable, the next solve uses it"""

    @property
    def space_dim(self) -> int:
        """dimension of the space the structure lives in: 1 for a bar, 2 for a plane frame, 3 for a space frame."""
        return self.__space_dim

    @property
    def area(self) -> float:
        """cross-section area."""
        return self.__area

    @property
    def Iy(self) -> float:
        """squared moment of the cross-section around y-axis.\n
        int_S z^2 dS"""
        return self.__Iy

    @property
    def Iz(self) -> float:
        """squared moment of the cross-section around z-axis.\n
        int_S y^2 dS"""
        return self.__Iz

    @property
    def J(self) -> float:
        """polar area moment of inertia (Iy + Iz)."""
        return self.__J

    @property
    def volume(self) -> float:
        """area times the line's length."""
        return self.area * self.line.length

    def __init__(
        self,
        line: Line,
        section: "Mesh",
        y_axis: _types.Coords = (0, 1, 0),
        *,
        space_dim: int,
        formulation: _BeamFormulation | None = None,
    ):
        """Creates a beam.

        Parameters
        ----------
        line : Line
            line characterizing the neutral fiber.
        section : Mesh
            beam cross-section.\n
            Must be a 2D mesh belonging to the 2D space.\n
            The cross-section will automatically be centered on its center of gravity.
        y_axis: _types.Coords, optional
            vertical cross-beam axis, by default (0,1,0)
        space_dim : int
            dimension of the space the structure lives in (1, 2 or 3)
        formulation : _BeamFormulation, optional
            beam element, by default a new EulerBernoulli
        """

        if space_dim not in (1, 2, 3):
            raise ValueError(f"space_dim must be 1, 2 or 3, not {space_dim}.")

        _Beam.__num_beams += 1
        self.__name = f"beam{_Beam.__num_beams}"

        self.__space_dim: int = space_dim
        self.__line: Line = line

        self.section = section

        self.y_axis = y_axis  # type: ignore [assignment]

        self.formulation = EulerBernoulli() if formulation is None else formulation

    def _update(self, observable: Observable, event: Event) -> None:
        if event is Event.MODEL_MODIFIED:
            self.request_update()
        else:
            self._raise_unhandled(event)

    @property
    def line(self) -> Line:
        """average fiber line of the beam."""
        return self.__line

    @property
    def section(self) -> "Mesh":
        """beam cross-section in (x,y) plane"""
        return self.__section

    @section.setter
    def section(self, section: "Mesh") -> None:
        assert section.in_dim == 2, (
            "The cross-beam section must be contained in the (x,y) plane."
        )
        if section.is_partitioned:
            raise NotImplementedError(
                "Beams are serial-only: this section is partitioned over the ranks, run with EASYFEA_MPI=off."
            )
        # make sure that the section is centered in (0,0)
        section.translate(*-section.center)
        Iyz = _section.get_product_moment_yz(section)
        assert np.abs(Iyz) <= 1e-9, "The section must have at least 1 symetry axis."
        self.request_update()
        self.__section: Mesh = section
        self.__area = _section.get_area(section)
        self.__Iy = _section.get_second_moment_y(section)
        self.__Iz = _section.get_second_moment_z(section)
        self.__J = _section.get_torsion_constant(section)
        self.ky, self.kz = _section.get_shear_correction_factors(section)

    @property
    def x_axis(self) -> _types.FloatArray:
        """perpendicular cross-beam axis (fiber)"""
        return self.__line.unit_vector

    @property
    def y_axis(self) -> _types.FloatArray:
        """vertical cross-beam axis"""
        return self.__y_axis.copy()

    @y_axis.setter
    def y_axis(self, value: _types.Coords):
        # set y axis
        x_axis = self.x_axis
        y_axis = normalize(as_coords(value))

        # check that the yaxis is not colinear to the fiber axis
        cross_prod = np.cross(x_axis, y_axis)
        if np.linalg.norm(cross_prod) <= 1e-12:
            # create a new y-axis
            y_axis = normalize(np.cross([0, 0, 1], x_axis))
            print(
                f"The beam's vertical axis has been selected incorrectly (collinear with the beam x-axis).\nAxis {np.array_str(y_axis, precision=3)} has been assigned for {self.name}."
            )
        else:
            # get the horizontal direction of the beam
            z_axis = normalize(np.cross(x_axis, y_axis))
            # make sure that x,y,z are orthogonal
            y_axis = normalize(np.cross(z_axis, x_axis))

        self.request_update()

        self.__y_axis = y_axis

    @property
    def name(self) -> str:
        """beam name/tag"""
        return self.__name

    @property
    def num_dofs_per_node(self) -> int:
        """Degrees of freedom per node
        1D -> [u1, . . . , un]\n
        2D -> [u1, v1, rz1, . . ., un, vn, rzn]\n
        3D -> [u1, v1, w1, rx1, ry1, rz1, . . ., u2, v2, w2, rx2, ry2, rz2]"""
        if self.__space_dim == 1:
            return 1  # u
        elif self.__space_dim == 2:
            return 3  # u v rz
        elif self.__space_dim == 3:
            return 6  # u v w rx ry rz
        return self.__space_dim

    @abstractmethod
    def get_stiffness_matrix(self) -> _types.FloatArray:
        """Stiffness (dpn, dpn) on every generalized strain: 1D [ux'], 2D [ux', rz', gy], 3D [ux', rx', ry', rz', gy, gz]."""
        return None  # type: ignore [return-value]

    @abstractmethod
    def get_mass_matrix(self) -> _types.FloatArray:
        """Returns a matrix characterizing the beam's mass behavior."""
        return None  # type: ignore [return-value]

    def __str__(self) -> str:
        text = f"{self.name} {super().__str__()}"
        for name in ("area", "Iz", "Iy", "J"):
            text += f"\n{name} = {_format_parameter(getattr(self, name))}"
        return text


class Isotropic(_Beam):
    """Isotropic elastic beam."""

    def __init__(
        self,
        line: Line,
        section: "Mesh",
        E: float,
        v: float,
        y_axis: _types.Coords = (0, 1, 0),
        *,
        space_dim: int,
        formulation: _BeamFormulation | None = None,
    ):
        """Creates an isotropic elastic beam.

        Parameters
        ----------
        line : Line
            Line characterizing the neutral fiber.
        section : Mesh
            Beam cross-section
        E : float
            Young's module
        v : float
            Poisson's ratio
        y_axis: _types.Coords, optional
            vertical cross-beam axis, by default (0,1,0)
        space_dim : int
            dimension of the space the structure lives in (1, 2 or 3)
        formulation : _BeamFormulation, optional
            beam element, by default a new EulerBernoulli
        """

        _Beam.__init__(
            self,
            line,
            section,
            y_axis,
            space_dim=space_dim,
            formulation=formulation,
        )

        self.E = E
        self.v = v

    E: float = _params.PositiveScalarParameter()
    """Young's modulus"""

    v: float = _params.IntervalooScalarParameter(inf=-1, sup=0.5)
    """Poisson's ratio"""

    @property
    def mu(self) -> float:
        """shear modulus (G)"""
        return self.E / (2 * (1 + self.v))

    def get_stiffness_matrix(self) -> _types.FloatArray:
        space_dim = self.space_dim
        A = self.area
        E = self.E
        mu = self.mu
        if space_dim == 1:
            return np.diag([E * A])
        elif space_dim == 2:
            return np.diag(
                [
                    E * A,
                    E * self.Iz,
                    self.ky * mu * A,
                ]
            )
        return np.diag(
            [
                E * A,
                mu * self.J,
                E * self.Iy,
                E * self.Iz,
                self.ky * mu * A,
                self.kz * mu * A,
            ]
        )

    def get_mass_matrix(self) -> _types.FloatArray:
        space_dim = self.space_dim
        A = self.area

        if space_dim == 1:
            # u = [u1, . . . , un]
            M = np.diag([A])
        elif space_dim == 2:
            # u = [u1, v1, rz1, . . . , un, vn, rzn]
            M = np.diag([A, A, 0])
        elif space_dim == 3:
            # u = [u1, v1, w1, rx1, ry1 rz1, . . . , un, vn, wn, rxn, ryn rzn]
            M = np.diag([A, A, A, 0, 0, 0])

        return M


class _BeamStructure(_IModel):
    """The beams of a `simulations.mechanics.structural.Beam`, which builds it: the one model a simulation takes."""

    @property
    def space_dim(self) -> int:
        """dimension of the space the structure lives in  \n
        1 -> tension compression \n
        2 -> tension compression + bending + flexion \n
        3 -> all
        """
        return self.__space_dim

    def __str__(self) -> str:
        return "\n\n".join(str(beam) for beam in self.__list_beam)

    @property
    def areas(self) -> list[float]:
        """beams areas"""
        return [beam.area for beam in self.__list_beam]

    def __init__(self, list_beam: list[_Beam]) -> None:
        """Creates a beam structure.

        Parameters
        ----------
        list_beam : list[_Beam]
            Beam list
        """

        space_dims = [beam.space_dim for beam in list_beam]
        assert len(set(space_dims)) == 1, (
            "The structure must use identical beams space_dim."
        )

        self.__space_dim: int = space_dims[0]

        self.__list_beam: list[_Beam] = list_beam

        self.__dof_n = list_beam[0].num_dofs_per_node

    @property
    def list_beam(self) -> list[_Beam]:
        return self.__list_beam

    @property
    def num_beams(self) -> int:
        """Number of beams in the structure"""
        return len(self.__list_beam)

    @property
    def num_dofs_per_node(self) -> int:
        """Degrees of freedom per node.\n
        1D -> [u1, . . . , un]\n
        2D -> [u1, v1, rz1, . . ., un, vn, rzn]\n
        3D -> [u1, v1, w1, rx1, ry1, rz1, . . ., u2, v2, w2, rx2, ry2, rz2]
        """
        return self.__dof_n

    def get_unknowns(self) -> list[str]:
        """Unknowns per node."""
        return _BeamFormulation.UNKNOWNS[self.__space_dim]

    def get_formulations(
        self, group_elem: "_GroupElem"
    ) -> dict[_BeamFormulation, _types.IntArray]:
        """Elements of each formulation class in the structure.

        Grouped by ``type(beam.formulation)``, one representative instance per class: a formulation that gains a parameter must group by class and parameters.
        """
        elements: dict[type, list] = {}
        representatives: dict[type, _BeamFormulation] = {}
        for beam in self.__list_beam:
            formulation_type = type(beam.formulation)
            representatives.setdefault(formulation_type, beam.formulation)
            elements.setdefault(formulation_type, []).append(
                group_elem.get_elements_tag(beam.name)
            )
        return {
            representatives[formulation_type]: np.concatenate(elems)
            for formulation_type, elems in elements.items()
        }

    def get_element_stiffness_matrices(
        self, group_elem: "_GroupElem"
    ) -> _types.FloatArray:
        """Each element's beam ``get_stiffness_matrix()``: (ne, dpn, dpn)."""
        D_e = np.zeros((group_elem.num_elements, self.__dof_n, self.__dof_n))
        for beam in self.__list_beam:
            D_e[group_elem.get_elements_tag(beam.name)] = beam.get_stiffness_matrix()
        return D_e

    def get_element_mass_matrices(self, group_elem: "_GroupElem") -> _types.FloatArray:
        """Each element's beam ``get_mass_matrix()``: (ne, dpn, dpn)."""
        M_e = np.zeros((group_elem.num_elements, self.__dof_n, self.__dof_n))
        for beam in self.__list_beam:
            M_e[group_elem.get_elements_tag(beam.name)] = beam.get_mass_matrix()
        return M_e

    def get_frame(self, group_elem: "_GroupElem") -> _types.FloatArray:
        """Each element's frame from its beam's ``y_axis``: (ne, 3, 3), 0 off the beams."""
        y_axis_e = self.get_axis(group_elem)[1]
        elements = np.flatnonzero(y_axis_e.any(axis=1))
        frame_e = np.zeros((group_elem.num_elements, 3, 3))
        frame_e[elements] = get_frame(group_elem, y_axis_e[elements], elements)
        return frame_e

    def compute_epsilon(self, kinematics: "Kinematics") -> FeArray:
        """Generalized strains ``B · u_e`` at the kinematics' points, the rows of ``D``: 1D [ux'], 2D [ux', rz', gy], 3D [ux', rx', ry', rz', gy, gz]; 0 on a strain an element's formulation lacks."""
        group_elem = kinematics.group_elem
        frame_e = self.get_frame(group_elem)
        u_e_q = kinematics.displacement_e_q
        epsilon_e_q = FeArray.zeros(*u_e_q.shape[:2], self.__dof_n)
        for formulation, elems in self.get_formulations(group_elem).items():
            B_e_q = formulation.get_strain_matrix(
                group_elem, frame_e, self.space_dim, kinematics.matrix_type
            )
            epsilon_e_q[elems] = (B_e_q @ u_e_q)[elems]
        return epsilon_e_q

    def compute_internal_forces(self, kinematics: "Kinematics") -> FeArray:
        """Internal forces from each element's formulation: 1D [N], 2D [N, Mz, Ty], 3D [N, Mx, My, Mz, Ty, Tz]."""
        group_elem = kinematics.group_elem
        D_e = self.get_element_stiffness_matrices(group_elem)
        frame_e = self.get_frame(group_elem)
        u_e_q = kinematics.displacement_e_q
        forces_e_q = FeArray.zeros(*u_e_q.shape[:2], self.__dof_n)
        for formulation, elems in self.get_formulations(group_elem).items():
            forces_e_q[elems] = formulation.compute_internal_forces(
                group_elem, D_e, frame_e, u_e_q, kinematics.matrix_type
            )[elems]
        return forces_e_q

    def compute_sigma(self, kinematics: "Kinematics") -> FeArray:
        """Stresses from the internal forces: 1D [Sxx], 2D [Sxx, Syy, Sxy], 3D [Sxx, Syy, Szz, Syz, Sxz, Sxy]."""
        # Example in matlab with FEMObject: https://github.com/fpled/FEMObject/blob/master
        # /BASIC/MODEL/MATERIALS/@ELAS_BEAM/sigma.m

        group_elem = kinematics.group_elem
        ne = group_elem.num_elements
        nq = group_elem.get_quadrature(kinematics.matrix_type).num_quadrature_points

        space_dim = self.space_dim

        internal_forces_e_q = self.compute_internal_forces(kinematics)

        tic = Tic()

        S_e_q = FeArray.zeros(ne, nq)
        Iy_e_q = np.zeros_like(S_e_q)
        Iz_e_q = np.zeros_like(S_e_q)
        J_e_q = np.zeros_like(S_e_q)
        for beam in self.list_beam:
            elems = group_elem.get_elements_tag(beam.name)
            S_e_q[elems] = beam.area
            Iy_e_q[elems] = beam.Iy
            Iz_e_q[elems] = beam.Iz
            J_e_q[elems] = beam.J

        y_e_q = np.sqrt(S_e_q)
        z_e_q = np.sqrt(S_e_q)

        N_e_q = internal_forces_e_q[:, :, 0]

        if space_dim == 1:
            # [Sxx]
            sigma_e_q = FeArray.zeros(ne, nq, 1)
            sigma_e_q[:, :, 0] = N_e_q / S_e_q  # Sxx = N/S
        elif space_dim == 2:
            # [Sxx, Syy, Sxy]
            # [Sxx, 0, 0] for euler bernouilli
            sigma_e_q = FeArray.zeros(ne, nq, 3)

            Mz_e_q = internal_forces_e_q[:, :, 1]
            sigma_e_q[:, :, 0] = N_e_q / S_e_q - (
                Mz_e_q * y_e_q / Iz_e_q
            )  # Sxx = N/S - Mz*y/Iz
            sigma_e_q[:, :, 1] = 0

            sigma_e_q[:, :, 2] = 0
        elif space_dim == 3:
            # [Sxx, Syy, Szz, Syz, Sxz, Sxy]
            sigma_e_q = FeArray.zeros(ne, nq, 6)

            Mx_e_q = internal_forces_e_q[:, :, 1]
            My_e_q = internal_forces_e_q[:, :, 2]
            Mz_e_q = internal_forces_e_q[:, :, 3]

            sigma_e_q[:, :, 0] = (
                N_e_q / S_e_q + My_e_q / Iy_e_q * z_e_q - Mz_e_q / Iz_e_q * y_e_q
            )  # Sxx = N/S + My/Iy*z - Mz/Iz*y
            sigma_e_q[:, :, 1] = 0
            sigma_e_q[:, :, 2] = 0
            sigma_e_q[:, :, 3] = 0
            # Ty = Tz = 0 with euler bernoulli beam
            sigma_e_q[:, :, 4] = Mx_e_q / J_e_q * y_e_q  # Sxz = Tz/S + Mx/Ix*y
            sigma_e_q[:, :, 5] = -Mx_e_q / J_e_q * z_e_q  # Sxy = Ty/S - Mx/Ix*z

        tic.tac("Matrix", "Sigma_e_q", False)

        return FeArray.asfearray(sigma_e_q)

    def get_axis(
        self, group_elem: "_GroupElem"
    ) -> tuple[_types.FloatArray, _types.FloatArray]:
        """Returns the fiber and cross bar vertical axis on every elements.\n
        return x_axis_e, y_axis_e"""

        if group_elem.dim != 1:
            return None  # type: ignore [return-value]

        ne = group_elem.num_elements

        x_axis_e = np.zeros((ne, 3), dtype=float)
        y_axis_e = np.zeros((ne, 3), dtype=float)

        for beam in self.__list_beam:
            elems = group_elem.get_elements_tag(beam.name)
            x_axis_e[elems] = beam.x_axis
            y_axis_e[elems] = beam.y_axis

        return x_axis_e, y_axis_e

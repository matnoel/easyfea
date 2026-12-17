# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import functools
from typing import Callable

import numpy as np
import pytest

from easyfea import ElemType, Mesh, Mesher, models, simulations
from easyfea.fem import FeArray, MatrixType
from easyfea.fem._structural import get_frame
from easyfea.geoms import Circle, Rectangle, Line
from easyfea.models.mechanics.structural.beam import (
    EulerBernoulli,
    Timoshenko,
    _BeamFormulation,
)

from tests._checks import quadratic_form

B, H, L = 0.1, 0.2, 2.0
"""A section of B × H, a beam of length L."""
E, v = 210.0, 0.3
BEAMS = {
    "1D": (1, EulerBernoulli),
    "2D Euler-Bernoulli": (2, EulerBernoulli),
    "2D Timoshenko": (2, Timoshenko),
    "3D Euler-Bernoulli": (3, EulerBernoulli),
    "3D Timoshenko": (3, Timoshenko),
}
"""(space_dim, formulation class) of every beam kinematics."""


@functools.cache
def _rectangle(
    width: float, height: float, x0: float, elem_type: ElemType, size: float
):
    domain = Rectangle((x0, 0), (x0 + width, height), size)
    return domain.create_mesh_2d([], elem_type, is_organised=True)


@pytest.fixture
def rectangle() -> Callable[..., Mesh]:
    """`rectangle(x0=0, width=B, height=H, elem_type=QUAD4, size=B/4)`: a width × height section starting at `x0` on x, to check the centering."""

    def construct(
        x0: float = 0.0,
        width: float = B,
        height: float = H,
        elem_type: ElemType = ElemType.QUAD4,
        size: float | None = None,
    ) -> Mesh:
        return _rectangle(width, height, x0, elem_type, size or B / 4).copy()

    return construct


@functools.cache
def _circle() -> Mesh:
    return Circle((0, 0), 0.2, 0.02, is_filled=True).create_mesh_2d([], ElemType.TRI6)


@pytest.fixture
def circle() -> Mesh:
    """A circular section of radius 0.2 meshed with TRI6."""
    return _circle().copy()


@pytest.fixture
def partitioned_section() -> Mesh:
    """One rank's piece of a rectangle, shared by the ranks."""
    mesher = Mesher()
    mesher._create_surfaces(Rectangle((0, 0), (B, H), B / 4))
    mesher._generate_mesh(2, ElemType.TRI3)
    piece = mesher._get_meshes(2)[0]
    piece.is_partitioned = True
    return piece


@pytest.fixture
def beam_of(rectangle) -> Callable[..., models.mechanics.structural.beam.Isotropic]:
    """`beam_of(space_dim=3, line=None, section=None, **kwargs)`: an isotropic beam of E = 210 and v = 0.3 along x, of length L."""

    def construct(space_dim: int = 3, line: Line | None = None, section=None, **kwargs):
        if line is None:
            line = Line((0, 0), (L, 0), L / 4)
        if section is None:
            section = rectangle()
        return models.mechanics.structural.beam.Isotropic(
            line, section, E, v, space_dim=space_dim, **kwargs
        )

    return construct


@pytest.fixture
def beam_simu(beam_of):
    """`beam_simu(space_dim=2)`: a beam, its SEG3 mesh and the assembled `Beam` simulation."""

    def construct(space_dim: int = 2):
        beam = beam_of(space_dim)
        mesh = Mesher().create_mesh_beams([beam], elem_type=ElemType.SEG3)
        simu = simulations.mechanics.structural.Beam(mesh, [beam])
        simu.assemble()
        return beam, simu

    return construct


class BeamCase:
    """A straight beam of length L at `angle` degrees from x, in the xy plane, on a plain `elem_type` group, with its element matrices, fields and energies."""

    def __init__(
        self,
        space_dim: int,
        formulation: _BeamFormulation,
        elem_type: ElemType = ElemType.SEG3,
        angle: float = 0.0,
    ):
        section = _rectangle(B, H, -B / 2, ElemType.QUAD4, 0.0).copy()
        axis = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
        line = Line((0, 0), tuple(L * axis), L / 4)
        self.beam = models.mechanics.structural.beam.Isotropic(
            line, section, E, v, space_dim=space_dim, formulation=formulation
        )
        self.beam.ky = self.beam.kz = 5 / 6
        mesh = Mesher().create_mesh_beams([self.beam], elem_type=elem_type)
        self.space_dim = space_dim
        self.group_elem = mesh.group_elem
        self.x = mesh.coord[:, :2] @ axis
        self.frame_e = get_frame(self.group_elem, self.beam.y_axis)

    def k_e(self) -> np.ndarray:
        D = self.beam.get_stiffness_matrix()
        return self.beam.formulation.compute_element_stiffness(
            self.group_elem, D, self.frame_e
        )

    def m_e(self, rho: float) -> np.ndarray:
        M = self.beam.get_mass_matrix()
        return self.beam.formulation.compute_element_mass(
            self.group_elem, M, self.frame_e, rho
        )

    def field(self, **components) -> np.ndarray:
        """Nodal dofs, each named component in the beam's frame a function of the abscissa x."""
        names = {
            1: ["u"],
            2: ["u", "v", "rz"],
            3: ["u", "v", "w", "rx", "ry", "rz"],
        }[self.space_dim]
        values = np.zeros((self.x.size, len(names)))
        for name, func in components.items():
            values[:, names.index(name)] = func(self.x)
        if self.space_dim > 1:
            frame = self.frame_e[0]
            values = (values.reshape(self.x.size, -1, 3) @ frame.T).reshape(
                values.shape
            )
        return values.ravel()

    def energy(self, k_e: np.ndarray, u: np.ndarray) -> float:
        return quadratic_form(self.group_elem, k_e, u)

    def forces(
        self, u: np.ndarray, matrix_type: MatrixType = MatrixType.BEAM
    ) -> np.ndarray:
        """The formulation's internal forces (ne, nq, dpn) of the nodal field `u`, at `matrix_type`'s rule."""
        group_elem = self.group_elem
        nq = group_elem.get_quadrature(matrix_type).num_quadrature_points
        dpn = len(_BeamFormulation.COMPONENTS[self.space_dim])
        u_e_q = FeArray.from_element_values(group_elem.locate_sol(u, dpn), nq)
        forces = self.beam.formulation.compute_internal_forces(
            group_elem,
            self.beam.get_stiffness_matrix(),
            self.frame_e,
            u_e_q,
            matrix_type,
        )
        return np.asarray(forces)

    def bending(self, a: float = 0.01, kappa: float = 0.02) -> tuple[np.ndarray, float]:
        """Stretch u = a x and uniform curvature v = κx²/2, rz = κx, shear free: its field and its energy EA a² L + EI κ² L."""
        model = self.beam
        if self.space_dim == 1:
            return self.field(u=lambda x: a * x), E * model.area * a**2 * L
        u = self.field(
            u=lambda x: a * x, v=lambda x: kappa * x**2 / 2, rz=lambda x: kappa * x
        )
        return u, (E * model.area * a**2 + E * model.Iz * kappa**2) * L


@pytest.fixture(scope="module")
def beam_case() -> Callable[..., BeamCase]:
    """`beam_case(space_dim, formulation, elem_type=SEG3, angle=0)`, or `beam_case("2D Timoshenko")` by name: a `BeamCase`, built once per module for each arguments; don't mutate it."""
    cache: dict = {}

    def construct(space_dim, formulation=None, elem_type=ElemType.SEG3, angle=0.0):
        if isinstance(space_dim, str):
            space_dim, formulation = BEAMS[space_dim]
        if isinstance(formulation, type):
            formulation = formulation()
        key = (space_dim, type(formulation), elem_type, angle)
        if key not in cache:
            cache[key] = BeamCase(space_dim, formulation, elem_type, angle)
        return cache[key]

    return construct


@functools.cache
def _two_elements(elem_type: ElemType):
    section = _rectangle(B, H, -B / 2, ElemType.QUAD4, 0.0).copy()
    lines = [Line((0, 0), (1, 0), 1.0), Line((1, 0), (3.5, 0), 2.5)]
    list_beam = [
        models.mechanics.structural.beam.Isotropic(
            line, section, E, v, space_dim=1, formulation=EulerBernoulli()
        )
        for line in lines
    ]
    mesh = Mesher().create_mesh_beams(list_beam, elem_type=elem_type)
    assert mesh.num_elements == 2
    return mesh.group_elem, mesh.coord[:, 0]


@pytest.fixture
def two_elements() -> Callable[[ElemType], tuple]:
    """`two_elements(elem_type)`: (group_elem, x), two elements along x of lengths 1 and 2.5, so that a hard-coded length shows."""
    return _two_elements


class Delegating(_BeamFormulation):
    """A user element: the two local methods, delegated to a built-in one."""

    def get_local_shape_functions(self, group_elem, space_dim, matrix_type):
        return EulerBernoulli().get_local_shape_functions(
            group_elem, space_dim, matrix_type
        )

    def get_local_strain_matrix(self, group_elem, space_dim, matrix_type):
        return EulerBernoulli().get_local_strain_matrix(
            group_elem, space_dim, matrix_type
        )


@pytest.fixture
def user_formulation() -> _BeamFormulation:
    """A user formulation that delegates its two local methods to Euler-Bernoulli."""
    return Delegating()


@pytest.fixture
def two_type_section(construct_mesh) -> Mesh:
    """A B × H section of a TRI6 half beside a QUAD8 half."""
    mesh = construct_mesh(ElemType.TRI6, ElemType.QUAD8, num_cells=(2, 4))
    mesh.coord[:, 0] *= B / 4
    mesh.coord[:, 1] *= H / 4
    return mesh


@pytest.fixture
def extruded_section(construct_mesh) -> Mesh:
    """A 3D section: a section must lie in the xy plane, so this one is refused."""
    return construct_mesh(ElemType.HEXA8)


@pytest.fixture
def centered_rectangle(rectangle) -> Mesh:
    """The B × H section centered on its centroid, as the beam hands it over."""
    section = rectangle()
    section.translate(-B / 2, -H / 2, 0)
    return section


@pytest.fixture
def l_frame(beam_of) -> tuple[list, Mesh]:
    """Two 3D beams, one along x and one along y from its end, on a SEG2 mesh."""
    horizontal = Line((0, 0), (L, 0), L / 4)
    vertical = Line((L, 0), (L, L), L / 4)
    list_beam = [
        beam_of(3, line=horizontal),
        beam_of(3, line=vertical, y_axis=(-1, 0, 0)),
    ]
    return list_beam, Mesher().create_mesh_beams(list_beam, elem_type=ElemType.SEG2)

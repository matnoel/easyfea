# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""The beam simulations of these tests: straight beams, frames, their supports and the closed forms they are solved against."""

import functools
from typing import Callable, NamedTuple, Sequence

import pytest

from easyfea import ElemType, Mesh, Mesher, models, simulations
from easyfea.geoms import Rectangle, Line, Point
from easyfea.models.mechanics.structural.beam import EulerBernoulli

from tests.simulations.mechanics.structural._checks import (
    BeamFields,
    cantilever_distributed,
    cantilever_tip,
    fixed_fixed,
    rect_iz,
    simply_supported,
    simply_supported_distributed,
)

E, v = 210000.0, 0.3
B = H = 13.0
F, Q = -800.0, -10.0  # point and distributed loads in y, downward
KAPPA = 5 / 6
L_EB = 120.0
A_JOINT = L_EB / 2

Beam = simulations.mechanics.structural.Beam


@functools.cache
def _section(b: float, h: float, elem_type: ElemType) -> Mesh:
    return Rectangle((-b / 2, -h / 2), (b / 2, h / 2)).create_mesh_2d([], elem_type)


@pytest.fixture
def section_mesh() -> Callable[..., Mesh]:
    """`section_mesh(b=13, h=13, elem_type=TRI3)`: the cross-section of a beam, a b × h rectangle centred on the origin."""
    return lambda b=B, h=H, elem_type=ElemType.TRI3: _section(b, h, elem_type).copy()


@pytest.fixture
def beam_of(section_mesh) -> Callable[..., Beam]:
    """`beam_of(segments, beam_dim=2, elem_type=SEG3, formulation=None, additional_points=(), b=13, h=13, E=210000, kappa=None, section=None)`: a `Beam` of one beam per segment `((x0, y0), (x1, y1))`, each in elements of a tenth of its length; `formulation` is one formulation for all, or one per segment; `additional_points` are x positions that get a node on the first segment; `kappa` is set as ky and kz. Unsupported, unloaded and unsolved."""

    def make(
        segments: Sequence,
        beam_dim: int = 2,
        elem_type: ElemType = ElemType.SEG3,
        formulation=None,
        additional_points: Sequence[float] = (),
        b: float = B,
        h: float = H,
        E: float = E,
        kappa: float | None = None,
        section: Mesh | None = None,
        mesh_size: float | None = None,
    ) -> Beam:
        if section is None:
            section = section_mesh(b, h)
        if not isinstance(formulation, (list, tuple)):
            formulation = [formulation] * len(segments)
        list_beam = []
        for (start, end), f in zip(segments, formulation):
            length = ((end[0] - start[0]) ** 2 + (end[1] - start[1]) ** 2) ** 0.5
            line = Line(start, end, mesh_size or length / 10)
            beam = models.mechanics.structural.beam.Isotropic(
                line, section, E, v, space_dim=beam_dim, formulation=f
            )
            if kappa is not None:
                beam.ky = beam.kz = kappa
            list_beam.append(beam)
        points = [Point(x=x) for x in additional_points]
        mesh = Mesher().create_mesh_beams(
            list_beam, additional_points=points, elem_type=elem_type
        )
        return Beam(mesh, list_beam)

    return make


@pytest.fixture
def beam_mesh() -> Callable[..., Mesh]:
    """`beam_mesh(list_beam, elem_type=SEG3)`: the mesh of those beams."""
    return lambda list_beam, elem_type=ElemType.SEG3: Mesher().create_mesh_beams(
        list_beam, elem_type
    )


@pytest.fixture
def make_beam() -> Callable[..., Beam]:
    """`make_beam(mesh, beams)`: a `Beam` of `mesh` and one beam or a list of beams."""

    def make(mesh: Mesh, beams) -> Beam:
        return Beam(mesh, beams)

    return make


@pytest.fixture
def clamp() -> Callable[[Beam, float], None]:
    """`clamp(simu, x)`: every dof of the node at (x, 0) held at zero."""

    def apply(simu: Beam, x: float) -> None:
        nodes = simu.mesh.get_nodes_point((x, 0))
        simu.add_dirichlet(
            nodes, [0] * simu.get_num_dofs_per_node(), simu.get_field_components()
        )

    return apply


class Case(NamedTuple):
    """A loaded beam: its closed form, supports, and the point load position (None: distributed)."""

    fields: BeamFields
    supports: Callable[[Beam, float], None]
    load_point: float | None


@pytest.fixture
def beam_cases(clamp) -> Callable[[float], dict[str, Case]]:
    """`beam_cases(length)`: the loaded beams of closed form, by name."""

    def cantilever(simu: Beam, length: float) -> None:
        clamp(simu, 0.0)

    def fixed(simu: Beam, length: float) -> None:
        clamp(simu, 0.0)
        clamp(simu, length)

    def simply_supported_at(simu: Beam, length: float) -> None:
        """Pinned at x=0, roller at x=`length`; in 3D, torsion held at the pin."""
        nodes_pinned = simu.mesh.get_nodes_point((0, 0))
        nodes_roller = simu.mesh.get_nodes_point((length, 0))
        if "z" not in simu.get_field_components():
            simu.add_dirichlet(nodes_pinned, [0, 0], ["x", "y"])
            simu.add_dirichlet(nodes_roller, [0], ["y"])
        else:
            simu.add_dirichlet(nodes_pinned, [0, 0, 0, 0], ["x", "y", "z", "rx"])
            simu.add_dirichlet(nodes_roller, [0, 0], ["y", "z"])

    def cases(length: float) -> dict[str, Case]:
        EI = E * rect_iz(B, H)
        b = 0.8 * length
        return {
            "cantilever tip": Case(cantilever_tip(length, F, EI), cantilever, length),
            "cantilever distributed": Case(
                cantilever_distributed(length, Q, EI), cantilever, None
            ),
            "simply supported eccentric": Case(
                simply_supported(length, b, F, EI), simply_supported_at, b
            ),
            "simply supported distributed": Case(
                simply_supported_distributed(length, Q, EI),
                simply_supported_at,
                None,
            ),
            "fixed-fixed eccentric": Case(fixed_fixed(length, b, F, EI), fixed, b),
        }

    return cases


_SOLVED: dict[tuple, Beam] = {}
"""The beams `solve_beam` solved, by case, element type, dimension, length and formulation: solved once, read by every test."""


@pytest.fixture
def solve_beam(beam_of) -> Callable[..., Beam]:
    """`solve_beam(case, elem_type, beam_dim, length, formulation=None)`: the beam of `case` under its supports and its load F (or Q on every node), solved. Each beam is solved once and shared, so a test only reads it."""

    def solve(case: Case, elem_type, beam_dim, length, formulation=None) -> Beam:
        key = (
            case.supports.__name__,
            case.load_point,
            elem_type,
            beam_dim,
            length,
            type(formulation).__name__,
        )
        if key not in _SOLVED:
            _SOLVED[key] = _solve(case, elem_type, beam_dim, length, formulation)
        return _SOLVED[key]

    def _solve(case: Case, elem_type, beam_dim, length, formulation) -> Beam:
        simu = beam_of(
            [((0, 0), (length, 0))],
            beam_dim,
            elem_type,
            formulation,
            [] if case.load_point is None else [case.load_point],
            kappa=KAPPA,
        )
        case.supports(simu, length)
        if case.load_point is None:
            simu.add_line_load(simu.mesh.nodes, [Q], ["y"])
        else:
            nodes_loaded = simu.mesh.get_nodes_point((case.load_point, 0))
            simu.add_point_load(nodes_loaded, [F], ["y"])
        simu.solve()
        return simu

    return solve


@pytest.fixture
def two_beams(beam_of, clamp):
    """`two_beams(beam_dim, formulations=(EulerBernoulli, EulerBernoulli))`: two collinear beams meeting at x = a = `A_JOINT`, clamped at x = 0 and x = 2a, and the joint's nodes."""

    def make(beam_dim: int, formulations=None):
        a = A_JOINT
        if formulations is None:
            formulations = (EulerBernoulli(), EulerBernoulli())
        simu = beam_of(
            [((0, 0), (a, 0)), ((a, 0), (2 * a, 0))],
            beam_dim,
            ElemType.SEG3,
            list(formulations),
            kappa=KAPPA,
        )
        clamp(simu, 0.0)
        clamp(simu, 2 * a)
        return simu, simu.mesh.get_nodes_point((a, 0))

    return make


@pytest.fixture
def load_the_joint():
    """`load_the_joint(simu, nodes_joint)`: solves under F at the joint."""

    def load(simu, nodes_joint) -> None:
        assert nodes_joint.size == 2
        simu.add_point_load(nodes_joint, [F], ["y"])
        simu.solve()

    return load

# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.


"""The beam models: section properties, axes, formulation and the isotropic section stiffness."""

import numpy as np
import pytest

from easyfea import ElemType
from easyfea.geoms import Line
from easyfea.models.mechanics import elastic
from easyfea.models.mechanics.structural.beam import (
    EulerBernoulli,
    Isotropic,
    Timoshenko,
)
from easyfea.models.mechanics.structural.beam._beam import _Beam, _BeamStructure
from easyfea.utilities import Event

from tests._checks import rel_error

from .conftest import B, E, H, L, v

TOL = 1e-12
DOF_N = {1: 1, 2: 3, 3: 6}
"""Beam dofs per node, per dimension."""


def test__Beam(beam_of, rectangle, partitioned_section, extruded_section, subtests):
    with subtests.test("prints its name and section properties"):
        beam = beam_of(2, formulation=Timoshenko())
        text = str(beam)
        assert text.startswith(beam.name)
        assert all(f"\n{name} = " in text for name in ("area", "Iz", "Iy", "J"))
        assert "\nformulation = Timoshenko" in text
    with subtests.test("the section must lie in the xy plane"):
        with pytest.raises(AssertionError, match="plane"):
            beam_of(section=extruded_section)
    with subtests.test("refuses a partitioned section"):
        with pytest.raises(NotImplementedError, match="serial-only"):
            beam_of(section=partitioned_section)
    with subtests.test("the formulation must be a beam formulation"):
        beam = beam_of()
        for value in ("Timoshenko", type(Timoshenko()), None, elastic.Isotropic()):
            with pytest.raises(TypeError, match="BeamFormulation"):
                beam.formulation = value
    with subtests.test("each beam gets its own default formulation"):
        first, second = beam_of(), beam_of()
        assert isinstance(first.formulation, EulerBernoulli)
        assert first.formulation is not second.formulation
    with subtests.test("space_dim is required, keyword-only, and 1, 2 or 3"):
        line, section = Line((0, 0), (L, 0), L / 4), rectangle()
        with pytest.raises(TypeError):
            Isotropic(line, section, E, v)  # type: ignore [call-arg]
        with pytest.raises(TypeError):
            Isotropic(2, line, section, E, v)  # type: ignore [call-arg]
        with pytest.raises(TypeError):
            Isotropic(line, section, E, v, 2)  # type: ignore [call-arg]
        for space_dim in (0, 4, -1):
            with pytest.raises(ValueError, match="space_dim"):
                Isotropic(line, section, E, v, space_dim=space_dim)
    for name, section_kwargs in {
        "a rectangle": dict(elem_type=ElemType.QUAD8, size=B / 10),
    }.items():
        with subtests.test("ky and kz of a rectangle are 5/6", section=name):
            beam = beam_of(section=rectangle(**section_kwargs))
            assert abs(beam.ky - 5 / 6) < 1e-2 and abs(beam.kz - 5 / 6) < 1e-2


def test__Beam_space_dim(beam_of, subtests):
    for space_dim in (1, 2, 3):
        with subtests.test("is the given one", space_dim=space_dim):
            assert beam_of(space_dim).space_dim == space_dim


def test__Beam_area(beam_of, rectangle, subtests):
    with subtests.test("is B H"):
        assert np.isclose(beam_of().area, B * H)
    with subtests.test("a structure lists the area of each beam"):
        list_beam = [beam_of(2), beam_of(2, section=rectangle(width=2 * B))]
        structure = _BeamStructure(list_beam)
        assert structure.num_beams == 2
        assert np.allclose(structure.areas, [B * H, 2 * B * H])


def test__Beam_Iy(beam_of):
    assert np.isclose(beam_of().Iy, H * B**3 / 12)


def test__Beam_Iz(beam_of):
    assert np.isclose(beam_of().Iz, B * H**3 / 12)


def test__Beam_J(beam_of):
    beam = beam_of()
    assert np.isclose(beam.J, beam.Iy + beam.Iz)


def test__Beam_volume(beam_of):
    inclined = Line((0, 0), (0.6 * L, 0.8 * L), L / 4)
    assert np.isclose(beam_of(line=inclined).volume, B * H * L)


def test__Beam__update(beam_of, beam_simu, subtests):
    with subtests.test("a formulation update event flags the beam"):
        beam = beam_of()
        beam.request_update(False)
        beam._update(beam.formulation, Event.MODEL_MODIFIED)
        assert beam.needs_update
    with subtests.test(
        "a formulation swap makes the beam and its simulation need an update"
    ):
        beam, simu = beam_simu(2)
        beam.request_update(False)
        assert not beam.needs_update and not simu.needs_update
        beam.formulation = Timoshenko()
        assert beam.needs_update and simu.needs_update


def test__Beam_line(beam_of):
    line = Line((0, 0), (L, 0), L / 4)
    assert beam_of(line=line).line is line


def test__Beam_section(beam_of, rectangle, circle, two_type_section, subtests):
    with subtests.test("is centered on its centroid"):
        beam = beam_of(section=rectangle(x0=5.0))
        assert np.allclose(beam.section.center, 0.0)
        assert np.isclose(beam.Iy, H * B**3 / 12)
    with subtests.test("a circle gives ky and kz of 6/7"):
        beam = beam_of(section=circle)
        assert abs(beam.ky - 6 / 7) < 1e-2 and abs(beam.kz - 6 / 7) < 1e-2
    with subtests.test("a new section recomputes ky and kz"):
        beam = beam_of()
        beam.ky = beam.kz = 0.49
        beam.section = circle
        assert abs(beam.ky - 6 / 7) < 1e-2 and abs(beam.kz - 6 / 7) < 1e-2
    with subtests.test("a section of two element types gives ky and kz of 5/6"):
        beam = beam_of(section=two_type_section)
        assert abs(beam.ky - 5 / 6) < 1e-2 and abs(beam.kz - 5 / 6) < 1e-2


def test__Beam_x_axis(beam_of, rectangle, l_frame, subtests):
    with subtests.test("is the line direction"):
        diagonal = Line((0, 0), (1, 1), 0.5)
        x_axis = beam_of(line=diagonal).x_axis
        assert np.allclose(x_axis, np.array([1, 1, 0]) / np.sqrt(2))
    with subtests.test("a structure gives each element its beam's axes"):
        list_beam, mesh = l_frame
        x_axis_e, y_axis_e = _BeamStructure(list_beam).get_axis(mesh.group_elem)
        for beam in list_beam:
            elems = mesh.group_elem.get_elements_tag(beam.name)
            assert np.allclose(x_axis_e[elems], beam.x_axis)
            assert np.allclose(y_axis_e[elems], beam.y_axis)
    with subtests.test("a structure gives none off a line mesh"):
        assert _BeamStructure([beam_of(3)]).get_axis(rectangle().group_elem) is None


def test__Beam_y_axis(beam_of, subtests):
    with subtests.test("is made unit and orthogonal to the fiber"):
        assert np.allclose(beam_of(y_axis=(0, 1, 0)).y_axis, (0, 1, 0))
        assert np.allclose(beam_of(y_axis=(1, 1, 0)).y_axis, (0, 1, 0))
        assert np.allclose(beam_of(y_axis=(0, 0, 3)).y_axis, (0, 0, 1))
    with subtests.test("along the fiber falls back to z cross x"):
        assert np.allclose(beam_of(y_axis=(1, 0, 0)).y_axis, (0, 1, 0))


def test__Beam_name(beam_of):
    first, second = beam_of(), beam_of()
    assert first.name.startswith("beam") and first.name != second.name


def test__Beam_num_dofs_per_node(beam_of):
    assert {dim: beam_of(dim).num_dofs_per_node for dim in DOF_N} == DOF_N


def test__Beam_get_stiffness_matrix(subtests):
    with subtests.test("is abstract"):
        assert "get_stiffness_matrix" in _Beam.__abstractmethods__


def test__Beam_get_mass_matrix(subtests):
    with subtests.test("is abstract"):
        assert "get_mass_matrix" in _Beam.__abstractmethods__


def test_Isotropic(beam_of, rectangle, subtests):
    line, section = Line((0, 0), (L, 0), L / 4), rectangle()
    for E_, v_ in [(-1.0, 0.3), (1.0, 0.5), (1.0, -1.0)]:
        with subtests.test("rejects unphysical moduli", E=E_, v=v_):
            with pytest.raises(AssertionError):
                Isotropic(line, section, E_, v_, space_dim=3)
    for name, E_, v_ in [("E", np.full(3, E), v), ("v", E, np.full(3, v))]:
        with subtests.test("rejects heterogeneous moduli", field=name):
            with pytest.raises(AssertionError, match="scalar"):
                Isotropic(line, section, E_, v_, space_dim=2)


def test_Isotropic_mu(beam_of):
    assert np.isclose(beam_of().mu, E / (2 * (1 + v)))


def test_Isotropic_get_stiffness_matrix(beam_of, subtests):
    A, Iy, Iz = B * H, H * B**3 / 12, B * H**3 / 12
    mu = E / (2 * (1 + v))
    D = {
        1: [E * A],
        2: [E * A, E * Iz, mu * 5 / 6 * A],
        3: [E * A, mu * (Iy + Iz), E * Iy, E * Iz, 5 / 6 * mu * A, 5 / 6 * mu * A],
    }
    for dim in (1, 2, 3):
        with subtests.test("is the section stiffness", dim=dim):
            beam = beam_of(dim)
            beam.ky = beam.kz = 5 / 6
            assert rel_error(beam.get_stiffness_matrix(), np.diag(D[dim])) < TOL


def test_Isotropic_get_mass_matrix(beam_of, subtests):
    for dim, diagonal in [(1, [1]), (2, [1, 1, 0]), (3, [1, 1, 1, 0, 0, 0])]:
        with subtests.test("is the section area on translations", dim=dim):
            mass = beam_of(dim).get_mass_matrix()
            assert rel_error(mass, B * H * np.diag(diagonal)) < TOL

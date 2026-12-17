# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.


"""The beam formulation family: shared integration, element matrices and the extension seam."""

import numpy as np
import pytest

from easyfea.fem import ElemType, FeArray, MatrixType
from easyfea.models.mechanics.structural.beam import (
    EulerBernoulli,
    Timoshenko,
    _BeamFormulation,
)

from tests._checks import rel_error
from tests.models.mechanics.structural.beam._checks import (
    BEAM_COMPONENTS,
    selective_reduced_k_e,
)

from .conftest import BEAMS, E, L


def test__BeamFormulation(user_formulation, beam_case, subtests):
    with subtests.test("cannot be instantiated"):
        # object.__new__ is what _BeamFormulation() would call: the abstract check raises there
        with pytest.raises(TypeError, match="abstract"):
            object.__new__(_BeamFormulation)
    with subtests.test("prints its class name"):
        assert str(EulerBernoulli()) == "EulerBernoulli"
        assert str(Timoshenko()) == "Timoshenko"
    with subtests.test("a user subclass gives the same element stiffness"):
        user = beam_case(2, user_formulation)
        builtin = beam_case(2, EulerBernoulli())
        assert rel_error(user.k_e(), builtin.k_e()) < 1e-12


def test__BeamFormulation_get_local_shape_functions(
    user_formulation, two_elements, subtests
):
    group_elem, x = two_elements(ElemType.SEG3)
    for space_dim, components in BEAM_COMPONENTS.items():
        with subtests.test("a user formulation delegates it", space_dim=space_dim):
            N_e_q = user_formulation.get_local_shape_functions(
                group_elem, space_dim, MatrixType.BEAM
            )
            ref = EulerBernoulli().get_local_shape_functions(
                group_elem, space_dim, MatrixType.BEAM
            )
            dpn = len(components)
            assert N_e_q.shape[2:] == (dpn, dpn * group_elem.num_nodes_per_element)
            assert rel_error(N_e_q, ref) < 1e-14


def test__BeamFormulation_get_local_strain_matrix(
    user_formulation, two_elements, subtests
):
    group_elem, x = two_elements(ElemType.SEG3)
    for space_dim, components in BEAM_COMPONENTS.items():
        with subtests.test("a user formulation delegates it", space_dim=space_dim):
            B_e_q = user_formulation.get_local_strain_matrix(
                group_elem, space_dim, MatrixType.BEAM
            )
            ref = EulerBernoulli().get_local_strain_matrix(
                group_elem, space_dim, MatrixType.BEAM
            )
            assert rel_error(B_e_q, ref) < 1e-14


def test__BeamFormulation_get_shape_functions(beam_case, subtests):
    for name in BEAMS:
        with subtests.test(
            "a translation is interpolated in global components", beam=name
        ):
            beam = beam_case(name)
            space_dim = beam.space_dim
            N_e_q = beam.beam.formulation.get_shape_functions(
                beam.group_elem, beam.frame_e, space_dim
            )
            dpn = len(BEAM_COMPONENTS[space_dim])
            u = beam.field(u=lambda x: 0 * x + 1)
            u_e = beam.group_elem.locate_sol(u, dpn)
            u_e_q = FeArray.from_element_values(u_e, N_e_q.shape[1])
            values = np.asarray(N_e_q @ u_e_q)
            expected = np.zeros(dpn)
            expected[:space_dim] = beam.frame_e[0][:, 0][:space_dim]
            assert np.abs(values - expected).max() < 1e-12


def test__BeamFormulation_get_strain_matrix(beam_case, subtests):
    for name in BEAMS:
        with subtests.test("is zero on a global rigid translation", beam=name):
            beam = beam_case(name)
            B_e_q = beam.beam.formulation.get_strain_matrix(
                beam.group_elem, beam.frame_e, beam.space_dim
            )
            dpn = len(BEAM_COMPONENTS[beam.space_dim])
            u = beam.field(u=lambda x: 0 * x + 1)
            u_e_q = FeArray.from_element_values(
                beam.group_elem.locate_sol(u, dpn), B_e_q.shape[1]
            )
            assert np.abs(np.asarray(B_e_q @ u_e_q)).max() < 1e-12


def test__BeamFormulation_compute_element_stiffness(beam_case, subtests):
    for name in BEAMS:
        with subtests.test("energy of a stretch and a uniform curvature", beam=name):
            beam = beam_case(name)
            u, expected = beam.bending()
            assert rel_error(beam.energy(beam.k_e(), u), expected) < 1e-9
        with subtests.test("leaves rigid motions free", beam=name):
            beam = beam_case(name)
            translation = beam.field(u=lambda x: 0 * x + 1)
            if beam.space_dim > 1:
                translation += beam.field(v=lambda x: 0 * x + 1)
                rotation = beam.field(v=lambda x: 0.1 * x, rz=lambda x: 0 * x + 0.1)
            else:
                rotation = translation
            k_e = beam.k_e()
            scale = np.abs(k_e).max()
            assert abs(beam.energy(k_e, translation)) < 1e-10 * scale
            assert abs(beam.energy(k_e, rotation)) < 1e-10 * scale
    for name in BEAMS:
        if name == "1D":
            continue
        with subtests.test("of an inclined beam", beam=name):
            # at 30° from x: the energy of `bending`, in the beam's frame
            space_dim, formulation = BEAMS[name]
            beam = beam_case(space_dim, formulation, angle=30.0)
            u, expected = beam.bending()
            assert rel_error(beam.energy(beam.k_e(), u), expected) < 1e-9
    for elem_type in ElemType.get_list_elem_type(1):
        for space_dim in (1, 2, 3):
            with subtests.test(
                "Timoshenko is the selective reduced K",
                elem_type=elem_type.name,
                space_dim=space_dim,
            ):
                beam = beam_case(space_dim, Timoshenko, elem_type)
                D = beam.beam.get_stiffness_matrix()
                expected = selective_reduced_k_e(beam.group_elem, D, space_dim)
                assert rel_error(beam.k_e(), expected) < 1e-12


def test__BeamFormulation_compute_element_mass(beam_case, subtests):
    rho = 7.8
    for name in BEAMS:
        with subtests.test("of a translation is the beam mass", beam=name):
            beam = beam_case(name)
            mass = rho * beam.beam.area * L
            m_e = beam.m_e(rho)
            translation = beam.field(u=lambda x: 0 * x + 1)
            assert rel_error(beam.energy(m_e, translation), mass) < 1e-12
            if beam.space_dim > 1:
                lateral = beam.field(v=lambda x: 0 * x + 1)
                assert rel_error(beam.energy(m_e, lateral), mass) < 1e-12
    for name in BEAMS:
        if name == "1D":
            continue
        with subtests.test("of a lateral translation of an inclined beam", beam=name):
            space_dim, formulation = BEAMS[name]
            beam = beam_case(space_dim, formulation, angle=30.0)
            lateral = beam.field(v=np.ones_like)
            mass = rho * beam.beam.area * L
            assert rel_error(beam.energy(beam.m_e(rho), lateral), mass) < 1e-12


def test__BeamFormulation_compute_internal_forces(beam_case, subtests):
    a = 0.01
    for name in BEAMS:
        with subtests.test("of a stretch is E A eps", beam=name):
            beam = beam_case(name)
            forces = beam.forces(beam.field(u=lambda x: a * x))
            expected = np.zeros(forces.shape[-1])
            expected[0] = E * beam.beam.area * a
            assert np.abs(forces - expected).max() < 1e-9 * expected[0]
    c = 0.01
    for space_dim in (2, 3):
        for elem_type in (ElemType.SEG2, ElemType.SEG3):
            with subtests.test(
                "Euler-Bernoulli recovers the shear by equilibrium",
                space_dim=space_dim,
                elem_type=str(elem_type),
            ):
                # a tip-load deflection v = c x² (3L - x): Mz = EI v'', Ty = -dMz/dx = 6 c EI
                beam = beam_case(space_dim, EulerBernoulli, elem_type)
                model = beam.beam

                def deflection(x):
                    return c * x**2 * (3 * L - x)

                def slope(x):
                    return c * x * (6 * L - 3 * x)

                field = {"v": deflection, "rz": slope}
                if space_dim == 3:
                    field |= {"w": deflection, "ry": lambda x: -slope(x)}
                forces = beam.forces(beam.field(**field))
                scale = 6 * c * E * model.Iz * L
                Ty_row = 1 + 1 if space_dim == 2 else 4
                Ty = 6 * c * E * model.Iz
                assert np.abs(forces[:, :, Ty_row] - Ty).max() < 1e-9 * scale
                if space_dim == 3:
                    Tz = 6 * c * E * model.Iy
                    assert np.abs(forces[:, :, 5] - Tz).max() < 1e-9 * scale * 2
    for space_dim in (2, 3):
        with subtests.test(
            "Euler-Bernoulli refuses a one-point rule", space_dim=space_dim
        ):
            # the shear is -dM/dx through a fit of M at the rule's points: one point has no slope
            beam = beam_case(space_dim, EulerBernoulli, ElemType.SEG2)
            u = beam.field(v=lambda x: x**2)
            with pytest.raises(ValueError, match="at least 2"):
                beam.forces(u, MatrixType.RIGI)
    gamma = 0.01
    for name in ("2D Timoshenko", "3D Timoshenko"):
        with subtests.test("Timoshenko: a uniform shear is k G A gamma", beam=name):
            beam = beam_case(name)
            model = beam.beam
            forces = beam.forces(beam.field(v=lambda x: gamma * x))
            Ty = forces[:, :, Timoshenko.STRAINS[beam.space_dim].index("gy")]
            expected = model.ky * model.mu * model.area * gamma
            assert np.abs(Ty - expected).max() < 1e-9 * expected

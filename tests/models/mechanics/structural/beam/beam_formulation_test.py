# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""The beam formulation family: shared integration, element matrices and the extension seam."""

import numpy as np
import pytest

from easyfea.fem import ElemType, FeArray, MatrixType
from easyfea.models.mechanics.structural.beam import (
    _BeamFormulation,
    EulerBernoulli,
    Timoshenko,
)

from tests._numerics import rel_error
from ._beam_case import (
    BEAMS,
    E,
    UNKNOWNS,
    Beam,
    _beam,
    _bending,
    _fields,
    _forces,
    _two_elements,
)


def test_compute_element_stiffness_energy_of_stretch_and_uniform_curvature(subtests):
    for name in BEAMS:
        with subtests.test(beam=name):
            beam = _beam(name)
            u, expected = _bending(beam)

            assert rel_error(beam.energy(beam.k_e(), u), expected) < 1e-9


def test_compute_element_stiffness_leaves_rigid_motions_free(subtests):
    for name in BEAMS:
        with subtests.test(beam=name):
            beam = _beam(name)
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


def test_b_is_zero_on_rigid_motions_and_one_on_a_constant_strain(subtests):
    """Rigid body motions give ``B·u = 0``; a constant strain gives 1 on its row and 0 on the others, for every row not identically zero (patch test)."""
    for formulation in (EulerBernoulli(), Timoshenko()):
        for elem_type in ElemType.get_list_elem_type(1):
            group_elem, x = _two_elements(elem_type)
            for space_dim, unknowns in UNKNOWNS.items():
                for matrix_type in (MatrixType.BEAM, MatrixType.MASS):
                    B_e_q = formulation.get_local_strain_matrix(
                        group_elem, space_dim, matrix_type
                    )
                    for name, row, field in _fields(space_dim):
                        if row is not None and not np.any(B_e_q[:, :, row]):
                            continue
                        with subtests.test(
                            formulation=str(formulation),
                            elem_type=elem_type.name,
                            space_dim=space_dim,
                            rule=matrix_type,
                            field=name,
                        ):
                            u_n = np.zeros((x.size, len(unknowns)))
                            for unknown, func in field.items():
                                u_n[:, unknowns.index(unknown)] = func(x)
                            u_e = group_elem.locate_sol(u_n.ravel(), len(unknowns))
                            u_e_q = FeArray.from_element_values(u_e, B_e_q.shape[1])

                            strains = np.asarray(B_e_q @ u_e_q)

                            expected = np.zeros(len(unknowns))
                            if row is not None:
                                expected[row] = 1.0
                            assert np.abs(strains - expected).max() < 1e-8


def test_compute_element_stiffness_and_mass_of_an_inclined_beam(subtests):
    """At 30° from x: the energy of `_bending`, and the mass of a lateral translation, in the beam's frame."""
    rho = 7.8
    for name in BEAMS:
        if name == "1D":
            continue
        with subtests.test(beam=name):
            space_dim, formulation = BEAMS[name]
            beam = Beam(space_dim, formulation, angle=30.0)
            u, expected = _bending(beam)
            lateral = beam.field(v=np.ones_like)

            assert rel_error(beam.energy(beam.k_e(), u), expected) < 1e-9
            mass = rho * beam.beam.area * beam.beam.line.length
            assert rel_error(beam.energy(beam.m_e(rho), lateral), mass) < 1e-12


def test_compute_element_mass_of_a_translation_is_the_beam_mass(subtests):
    for name in BEAMS:
        with subtests.test(beam=name):
            beam = _beam(name)
            rho = 7.8
            mass = rho * beam.beam.area * beam.beam.line.length

            m_e = beam.m_e(rho)

            translation = beam.field(u=lambda x: 0 * x + 1)
            assert rel_error(beam.energy(m_e, translation), mass) < 1e-12
            if beam.space_dim > 1:
                lateral = beam.field(v=lambda x: 0 * x + 1)
                assert rel_error(beam.energy(m_e, lateral), mass) < 1e-12


def test_compute_internal_forces_of_a_stretch_is_e_a_eps(subtests):
    a = 0.01
    for name in BEAMS:
        with subtests.test(beam=name):
            beam = _beam(name)
            forces = _forces(beam, beam.field(u=lambda x: a * x))

            expected = np.zeros(forces.shape[-1])
            expected[0] = E * beam.beam.area * a
            assert np.abs(forces - expected).max() < 1e-9 * expected[0]


def test_beam_formulation_cannot_be_instantiated():
    # object.__new__ is what _BeamFormulation() would call: the abstract check raises there
    with pytest.raises(TypeError, match="abstract"):
        object.__new__(_BeamFormulation)


class _Delegating(_BeamFormulation):
    """A user element: the two local methods, delegated to a built-in one."""

    def get_local_shape_functions(self, group_elem, space_dim, matrix_type):
        return EulerBernoulli().get_local_shape_functions(
            group_elem, space_dim, matrix_type
        )

    def get_local_strain_matrix(self, group_elem, space_dim, matrix_type):
        return EulerBernoulli().get_local_strain_matrix(
            group_elem, space_dim, matrix_type
        )


def test_a_user_subclass_gives_the_same_element_stiffness():
    user = Beam(2, _Delegating())
    builtin = Beam(2, EulerBernoulli())

    assert rel_error(user.k_e(), builtin.k_e()) < 1e-12

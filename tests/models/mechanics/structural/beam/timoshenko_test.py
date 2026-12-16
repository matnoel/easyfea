# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""The Timoshenko element: Lagrange unknowns with an assumed shear strain."""

import numpy as np

from easyfea.fem import ElemType, MatrixType
from easyfea.models.mechanics.structural.beam import Timoshenko

from tests._numerics import rel_error
from ._beam_case import (
    L,
    _beam,
    _forces,
    _get_selective_reduced_k_e,
    _integrate_bt_db,
    _timoshenko,
)


def test_timoshenko_compute_element_stiffness_energy_of_a_uniform_shear(subtests):
    """v = γ x without rotation: uniform shear, its energy kGA γ² L."""
    gamma = 0.01
    for name in ("2D Timoshenko", "3D Timoshenko"):
        with subtests.test(beam=name):
            beam = _beam(name)
            model = beam.beam
            u = beam.field(v=lambda x: gamma * x)
            expected = model.ky * model.mu * model.area * gamma**2 * L

            assert rel_error(beam.energy(beam.k_e(), u), expected) < 1e-9


def test_timoshenko_compute_element_stiffness_is_the_selective_reduced_k(subtests):
    for elem_type in ElemType.get_list_elem_type(1):
        for space_dim in (1, 2, 3):
            with subtests.test(elem_type=elem_type.name, space_dim=space_dim):
                beam = _timoshenko(space_dim, elem_type)
                D = beam.beam.get_stiffness_matrix()

                expected = _get_selective_reduced_k_e(beam.group_elem, D, space_dim)

                assert rel_error(beam.k_e(), expected) < 1e-12


def test_timoshenko_b_gives_the_selective_reduced_k_at_any_exact_rule(subtests):
    """Its shear rows are an assumed strain: sampled at the ``BEAM_SHEAR`` points, interpolated to the rule's."""
    for elem_type in ElemType.get_list_elem_type(1):
        for space_dim in (1, 2, 3):
            beam = _timoshenko(space_dim, elem_type)
            group_elem = beam.group_elem
            D = beam.beam.get_stiffness_matrix()
            expected = _get_selective_reduced_k_e(group_elem, D, space_dim)
            rules = (MatrixType.BEAM_SHEAR, MatrixType.MASS, MatrixType.BEAM)
            for matrix_type in rules:
                with subtests.test(
                    elem_type=elem_type.name, space_dim=space_dim, rule=matrix_type
                ):
                    B_e_q = Timoshenko().get_local_strain_matrix(
                        group_elem, space_dim, matrix_type
                    )

                    k_e = _integrate_bt_db(group_elem, B_e_q, D, matrix_type)

                    assert rel_error(k_e, expected) < 1e-12


def test_timoshenko_compute_internal_forces_of_a_uniform_shear_is_k_g_a_gamma(
    subtests,
):
    gamma = 0.01
    for name in ("2D Timoshenko", "3D Timoshenko"):
        with subtests.test(beam=name):
            beam = _beam(name)
            model = beam.beam
            forces = _forces(beam, beam.field(v=lambda x: gamma * x))

            Ty = forces[:, :, Timoshenko.STRAINS[beam.space_dim].index("gy")]
            expected = model.ky * model.mu * model.area * gamma
            assert np.abs(Ty - expected).max() < 1e-9 * expected

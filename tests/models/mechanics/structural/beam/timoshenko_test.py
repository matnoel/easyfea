# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.


"""The Timoshenko element: Lagrange components with an assumed shear strain."""

import numpy as np

from easyfea.fem import ElemType, FeArray, MatrixType
from easyfea.models.mechanics.structural.beam import Timoshenko

from tests._checks import rel_error
from tests.models.mechanics.structural.beam._checks import (
    BEAM_COMPONENTS,
    beam_fields,
    integrate_bt_db,
    selective_reduced_k_e,
)


def test_Timoshenko(beam_case, subtests):
    for name in ("2D Timoshenko", "3D Timoshenko"):
        with subtests.test("energy of a uniform shear is k G A gamma² L", beam=name):
            # v = γ x without rotation: uniform shear
            gamma = 0.01
            beam = beam_case(name)
            model = beam.beam
            u = beam.field(v=lambda x: gamma * x)
            expected = model.ky * model.mu * model.area * gamma**2 * 2.0
            assert rel_error(beam.energy(beam.k_e(), u), expected) < 1e-9


def test_Timoshenko_get_local_shape_functions(two_elements, subtests):
    for elem_type in ElemType.get_list_elem_type(1):
        group_elem, x = two_elements(elem_type)
        for space_dim, components in BEAM_COMPONENTS.items():
            with subtests.test(
                "interpolates a constant field",
                elem_type=elem_type.name,
                space_dim=space_dim,
            ):
                N_e_q = Timoshenko().get_local_shape_functions(
                    group_elem, space_dim, MatrixType.BEAM
                )
                dpn = len(components)
                for name, row, field in beam_fields(space_dim):
                    if row is not None or any(
                        f is not np.ones_like for f in field.values()
                    ):
                        continue
                    u_n = np.zeros((x.size, dpn))
                    for unknown, func in field.items():
                        u_n[:, components.index(unknown)] = func(x)
                    u_e = group_elem.locate_sol(u_n.ravel(), dpn)
                    u_e_q = FeArray.from_element_values(u_e, N_e_q.shape[1])
                    values = np.asarray(N_e_q @ u_e_q)
                    expected = np.zeros(dpn)
                    for unknown in field:
                        expected[components.index(unknown)] = 1.0
                    assert np.abs(values - expected).max() < 1e-8


def test_Timoshenko_get_local_strain_matrix(beam_case, two_elements, subtests):
    for elem_type in ElemType.get_list_elem_type(1):
        group_elem, x = two_elements(elem_type)
        for space_dim, components in BEAM_COMPONENTS.items():
            for matrix_type in (MatrixType.BEAM, MatrixType.MASS):
                B_e_q = Timoshenko().get_local_strain_matrix(
                    group_elem, space_dim, matrix_type
                )
                for name, row, field in beam_fields(space_dim):
                    if row is not None and not np.any(B_e_q[:, :, row]):
                        continue
                    with subtests.test(
                        "rigid motions and constant strains (patch test)",
                        elem_type=elem_type.name,
                        space_dim=space_dim,
                        rule=matrix_type,
                        field=name,
                    ):
                        u_n = np.zeros((x.size, len(components)))
                        for unknown, func in field.items():
                            u_n[:, components.index(unknown)] = func(x)
                        u_e = group_elem.locate_sol(u_n.ravel(), len(components))
                        u_e_q = FeArray.from_element_values(u_e, B_e_q.shape[1])
                        strains = np.asarray(B_e_q @ u_e_q)
                        expected = np.zeros(len(components))
                        if row is not None:
                            expected[row] = 1.0
                        assert np.abs(strains - expected).max() < 1e-8
    for elem_type in ElemType.get_list_elem_type(1):
        for space_dim in (1, 2, 3):
            beam = beam_case(space_dim, Timoshenko, elem_type)
            group_elem = beam.group_elem
            D = beam.beam.get_stiffness_matrix()
            expected = selective_reduced_k_e(group_elem, D, space_dim)
            rules = (MatrixType.BEAM_SHEAR, MatrixType.MASS, MatrixType.BEAM)
            for matrix_type in rules:
                with subtests.test(
                    "gives the selective reduced K at any exact rule",
                    elem_type=elem_type.name,
                    space_dim=space_dim,
                    rule=matrix_type,
                ):
                    # its shear rows are an assumed strain: sampled at the BEAM_SHEAR points, interpolated to the rule's
                    B_e_q = Timoshenko().get_local_strain_matrix(
                        group_elem, space_dim, matrix_type
                    )
                    k_e = integrate_bt_db(group_elem, B_e_q, D, matrix_type)
                    assert rel_error(k_e, expected) < 1e-12

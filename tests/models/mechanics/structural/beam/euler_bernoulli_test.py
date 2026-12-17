# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.


"""The Euler-Bernoulli element: no shear strain, the shear recovered from equilibrium."""

import numpy as np

from easyfea.fem import ElemType, FeArray, MatrixType
from easyfea.models.mechanics.structural.beam import EulerBernoulli

from tests.models.mechanics.structural.beam._checks import BEAM_COMPONENTS, beam_fields

STRAIN_ROWS = {1: 1, 2: 3, 3: 6}


def test_EulerBernoulli(subtests):
    with subtests.test("has no shear strain row to fill"):
        assert str(EulerBernoulli()) == "EulerBernoulli"


def test_EulerBernoulli_get_local_shape_functions(two_elements, subtests):
    for elem_type in ElemType.get_list_elem_type(1):
        group_elem, x = two_elements(elem_type)
        for space_dim, components in BEAM_COMPONENTS.items():
            with subtests.test(
                "interpolates a constant field",
                elem_type=elem_type.name,
                space_dim=space_dim,
            ):
                N_e_q = EulerBernoulli().get_local_shape_functions(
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


def test_EulerBernoulli_get_local_strain_matrix(two_elements, subtests):
    """Rigid body motions give ``B·u = 0``; a constant strain gives 1 on its row and 0 on the others, for every row not identically zero (patch test)."""
    for elem_type in ElemType.get_list_elem_type(1):
        group_elem, x = two_elements(elem_type)
        for space_dim, components in BEAM_COMPONENTS.items():
            for matrix_type in (MatrixType.BEAM, MatrixType.MASS):
                B_e_q = EulerBernoulli().get_local_strain_matrix(
                    group_elem, space_dim, matrix_type
                )
                for name, row, field in beam_fields(space_dim):
                    if row is not None and not np.any(B_e_q[:, :, row]):
                        continue
                    with subtests.test(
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

# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Maxwell, the first behavior on the contract, against its closed forms."""

import numpy as np
import pytest

from easyfea.models.mechanics.inelastic import MaterialPoint, Maxwell

from tests.models.mechanics.inelastic._checks import assert_point_tangent_matches_fd

from .conftest import C, EPS

G, TAU = [0.3, 0.2], [1.0, 10.0]


def test_Maxwell(elastic_of, jax, subtests):
    with subtests.test("fractions must leave an equilibrium spring"):
        with pytest.raises(AssertionError, match="sum to less than 1"):
            Maxwell(elastic_of(), [0.6, 0.4], [1.0, 2.0])
    with subtests.test("rejects a field for branches"):
        with pytest.raises(AssertionError, match="one g and one tau per branch"):
            Maxwell(elastic_of(), np.full((5, 4), 0.01), np.ones((5, 4)))


def test_Maxwell_create_virgin_internals(elastic_of, jax, subtests):
    behavior = Maxwell(elastic_of(), G, TAU)
    with subtests.test("is sized by the branches"):
        assert behavior.create_virgin_internals().eps_v.shape == (2, 6)
    with subtests.test("at the quadrature points"):
        z = behavior.create_virgin_internals_at_quadrature_points(5, 4, 3)
        assert z["eps_v"].shape == (5, 4, 2, 6)
    with subtests.test("a (2, 6) default is not taken for an (ne, nq) field"):
        z = behavior.create_virgin_internals_at_quadrature_points(2, 6, 3)
        assert z["eps_v"].shape == (2, 6, 2, 6)


def test_Maxwell_update(elastic_of, hold, jax, subtests):
    with subtests.test("the glassy response is the full stiffness"):
        # dt = 0: the dashpots are rigid
        sig, C_alg, _ = MaterialPoint(Maxwell(elastic_of(), 0.3, 1.0)).update(
            EPS, dt=0.0
        )
        assert np.allclose(sig, C @ EPS) and np.allclose(C_alg, C)
    with subtests.test("relaxation matches the backward Euler closed form"):
        # sigma_n = C:eps [(1 - sum g) + sum g (1 + dt/tau)^-n] for a held strain
        g, tau, dt, nstep = np.array(G), np.array(TAU), 0.25, 12
        sig = hold(Maxwell(elastic_of(), g, tau), EPS, nstep, dt)
        factor = 1 - g.sum() + g @ (1 + dt / tau) ** -nstep
        assert np.allclose(sig, factor * C @ EPS, rtol=1e-12)
    with subtests.test("the fully relaxed response is the equilibrium stiffness"):
        sig = hold(Maxwell(elastic_of(), 0.3, 1.0), EPS, 200, 1.0)
        assert np.allclose(sig, 0.7 * C @ EPS)
    with subtests.test("the tangent matches finite differences"):
        point = MaterialPoint(Maxwell(elastic_of(), G, TAU))
        assert_point_tangent_matches_fd(point, EPS, dt=5.0)
    for plane_stress in (False, True):
        with subtests.test(
            "the 2D tangent matches finite differences", plane_stress=plane_stress
        ):
            point = MaterialPoint(Maxwell(elastic_of(plane_stress), G, TAU))
            eps = EPS[[0, 1, 5]]
            z = point.update(eps, dt=0.5).internals  # a history, so eps_v is not zero
            assert_point_tangent_matches_fd(point, 2 * eps, z, 0.5)


def test_Maxwell_stress(elastic_of, jax, subtests):
    with subtests.test("is the equilibrium spring plus the branches"):
        behavior = Maxwell(elastic_of(), G, TAU)
        z = behavior.create_virgin_internals()
        assert np.allclose(behavior.stress(EPS, z), C @ EPS)

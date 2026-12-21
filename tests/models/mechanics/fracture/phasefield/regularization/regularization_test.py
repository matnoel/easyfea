# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.


import pickle

import numpy as np
import pytest

from easyfea.fem import FeArray
from easyfea.models.mechanics.fracture import phasefield

from tests._checks import rel_error

regu = phasefield.regularization

TOL = 1e-12
GC, L0 = 2.0, 0.5


def test__Regularization(bare_regularization, subtests):
    for regularization in (regu.AT1(), regu.AT2()):
        with subtests.test("is a regularization", name=str(regularization)):
            assert isinstance(regularization, regu._Regularization)
        with subtests.test("pickles", name=str(regularization)):
            assert pickle.loads(pickle.dumps(regularization)) == regularization
    with subtests.test("prints its class name"):
        assert str(regu.AT1()) == "AT1"
        assert str(regu.AT2()) == "AT2"
        assert str(bare_regularization) == "Bare"
    with subtests.test("compares by class and options"):
        assert regu.AT1() == regu.AT1()
        assert regu.AT1() != regu.AT2()
        assert hash(regu.AT1()) == hash(regu.AT1())


def test__Regularization_cw(bare_regularization):
    assert bare_regularization.cw == 1.0


def test__Regularization_compute_crack_density(bare_regularization, damage):
    assert rel_error(bare_regularization.compute_crack_density(damage), damage) < TOL


def test__Regularization_get_reaction(bare_regularization, psi, subtests):
    with subtests.test("a user regularization must define it"):
        with pytest.raises(NotImplementedError):
            bare_regularization.get_reaction(psi, GC, L0)


def test__Regularization_get_source(bare_regularization, psi, subtests):
    with subtests.test("a user regularization must define it"):
        with pytest.raises(NotImplementedError):
            bare_regularization.get_source(psi, GC, L0)


def test_AT1(subtests):
    with subtests.test("diffusion is 2 Gc l0 / cw"):
        assert np.isclose(2 * GC * L0 / regu.AT1().cw, 3 / 4 * GC * L0)


def test_AT1_cw():
    assert regu.AT1().cw == 8 / 3


def test_AT1_compute_crack_density(damage):
    assert rel_error(regu.AT1().compute_crack_density(damage), damage) < TOL


def test_AT1_get_elastic_threshold(subtests):
    with subtests.test("is 3 Gc / (16 l0)"):
        assert np.isclose(regu.AT1.get_elastic_threshold(GC, L0), 3 * GC / (16 * L0))
    with subtests.test("is per point for a heterogeneous Gc"):
        Gc = np.array([1.0, 2.0])
        assert rel_error(regu.AT1().get_elastic_threshold(Gc, L0), 3 * Gc / 8) < TOL
    with subtests.test("is the uniform psi+ the damage starts at"):
        # d = (source / reaction) is 0 there and positive just above
        psi_c = regu.AT1.get_elastic_threshold(GC, L0)
        psi = FeArray.asfearray(np.array([[psi_c, 1.01 * psi_c]]))
        d = np.asarray(regu.AT1().get_source(psi, GC, L0)) / (2 * psi_c)
        assert d[0, 0] == 0 and d[0, 1] > 0


def test_AT1_get_reaction(psi, subtests):
    psi_c = regu.AT1.get_elastic_threshold(GC, L0)
    reaction = regu.AT1().get_reaction(psi, GC, L0)
    with subtests.test("is 2 psi_c below the elastic threshold psi_c"):
        below = np.asarray(psi) < psi_c
        assert below.sum() == 2
        assert rel_error(np.asarray(reaction)[below], 2 * psi_c) < TOL
    with subtests.test("is 2 psi above it"):
        above = np.asarray(psi) >= psi_c
        assert rel_error(np.asarray(reaction)[above], 2 * np.asarray(psi)[above]) < TOL


def test_AT1_get_source(psi, subtests):
    expected = np.maximum(2 * psi - 3 * GC / (8 * L0), 0.0)
    with subtests.test("is the positive part of 2 psi - 3 Gc / (8 l0)"):
        assert rel_error(regu.AT1().get_source(psi, GC, L0), expected) < TOL


def test_AT2(subtests):
    with subtests.test("diffusion is 2 Gc l0 / cw"):
        assert np.isclose(2 * GC * L0 / regu.AT2().cw, GC * L0)


def test_AT2_cw():
    assert regu.AT2().cw == 2


def test_AT2_compute_crack_density(damage):
    assert rel_error(regu.AT2().compute_crack_density(damage), damage**2) < TOL


def test_AT2_get_reaction(psi):
    expected = 2 * psi + GC / L0
    assert rel_error(regu.AT2().get_reaction(psi, GC, L0), expected) < TOL


def test_AT2_get_source(psi):
    assert rel_error(regu.AT2().get_source(psi, GC, L0), 2 * psi) < TOL

# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""AT1 and AT2 against their closed forms."""

import pickle

import numpy as np

from easyfea.fem import FeArray
from easyfea.models.mechanics.fracture import phasefield

from tests._numerics import rel_error

regu = phasefield.regularization

TOL = 1e-12
GC, L0 = 2.0, 0.5
PSI = FeArray.asfearray(np.array([[0.0, 0.5, 3.0]]))
D = FeArray.asfearray(np.array([[0.0, 0.25, 1.0]]))


def test_at1_is_the_linear_crack_density():
    at1 = regu.AT1()
    assert isinstance(at1, regu._Regularization)
    assert at1.cw == 8 / 3
    assert rel_error(at1.compute_crack_density(D), D) < TOL
    assert rel_error(at1.get_reaction(PSI, GC, L0), 2 * PSI) < TOL
    expected_source = np.maximum(2 * PSI - 3 * GC / (8 * L0), 0.0)
    assert rel_error(at1.get_source(PSI, GC, L0), expected_source) < TOL


def test_at2_is_the_quadratic_crack_density():
    at2 = regu.AT2()
    assert isinstance(at2, regu._Regularization)
    assert at2.cw == 2
    assert rel_error(at2.compute_crack_density(D), D**2) < TOL
    assert rel_error(at2.get_reaction(PSI, GC, L0), 2 * PSI + GC / L0) < TOL
    assert rel_error(at2.get_source(PSI, GC, L0), 2 * PSI) < TOL


def test_regularization_diffusion_is_two_gc_l0_over_c_w():
    assert np.isclose(2 * GC * L0 / regu.AT1().cw, 3 / 4 * GC * L0)
    assert np.isclose(2 * GC * L0 / regu.AT2().cw, GC * L0)


def test_regularizations_print_compare_and_pickle():
    assert str(regu.AT1()) == "AT1"
    assert str(regu.AT2()) == "AT2"
    assert regu.AT1() == regu.AT1()
    assert regu.AT1() != regu.AT2()
    for regularization in (regu.AT1(), regu.AT2()):
        assert pickle.loads(pickle.dumps(regularization)) == regularization

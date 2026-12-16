# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.


import numpy as np
import pytest

from easyfea.models.mechanics.elastic import Isotropic
from easyfea.models.mechanics.fracture import phasefield
from easyfea.models.mechanics.fracture.phasefield.split._isotropic import (
    _IsotropicSplit,
)

from tests._checks import rel_error

TOL = 1e-12
split = phasefield.split


def test__IsotropicSplit_check(transversely_isotropic, subtests):
    for class_ in (split.Amor, split.Miehe, split.MieheStress):
        with subtests.test("accepts an isotropic law", split=class_.__name__):
            class_().check(Isotropic())
        with subtests.test("refuses another law", split=class_.__name__):
            with pytest.raises(TypeError, match="only implemented"):
                class_().check(transversely_isotropic)


def test__IsotropicSplit__check_isotropic(transversely_isotropic, subtests):
    with subtests.test("returns the isotropic law"):
        law = Isotropic()
        assert split.Amor()._check_isotropic(law) is law
    with subtests.test("refuses another law"):
        with pytest.raises(TypeError, match="Amor is only implemented"):
            split.Amor()._check_isotropic(transversely_isotropic)


def test__IsotropicSplit__get_lambda_bulk(subtests):
    law = Isotropic(210e9, 0.3)
    amor = split.Amor()
    with subtests.test("3D coefficients in 3D"):
        lamb, bulk = amor._get_lambda_bulk(law, 3)
        assert np.isclose(lamb, law.get_lambda()) and np.isclose(bulk, law.get_bulk())
    for plane_strain in (True, False):
        with subtests.test("the reduced stiffness' in 2D", plane_strain=plane_strain):
            law = Isotropic(210e9, 0.3, is_plane_strain=plane_strain)
            lamb, bulk = amor._get_lambda_bulk(law, 2)
            assert np.isclose(lamb, law.get_stiffness(2)[0, 1])
            assert np.isclose(bulk, lamb + law.get_mu())


def test_Bourdin(subtests):
    with subtests.test("is a split"):
        assert isinstance(split.Bourdin(), split._Split)


def test_Bourdin_compute(affine_e6, subtests):
    law = Isotropic(210e9, 0.3)
    cp, cm = split.Bourdin().compute(law, affine_e6())
    with subtests.test("is all tensile"):
        assert np.all(np.asarray(cm) == 0)
        np.testing.assert_allclose(
            np.asarray(cp), np.broadcast_to(law.get_stiffness(3), cp.shape)
        )


def test_Bourdin__has_sigma_zz(transversely_isotropic, subtests):
    for law in (Isotropic(), transversely_isotropic):
        with subtests.test("always", law=type(law).__name__):
            assert split.Bourdin()._has_sigma_zz(law) is True


def test_Bourdin__has_epsilon_zz(transversely_isotropic, subtests):
    for law in (Isotropic(), transversely_isotropic):
        with subtests.test("always", law=type(law).__name__):
            assert split.Bourdin()._has_epsilon_zz(law) is True


def test_Bourdin__compute_sigma_zz(affine_kinematics, subtests):
    law = Isotropic(210e9, 0.3)
    epsilon = affine_kinematics(2).kinematics.compute_epsilon()
    bourdin = split.Bourdin()
    cp, cm = bourdin.compute(law, epsilon)
    with subtests.test("all of σzz is tensile"):
        sp, sm = bourdin._compute_sigma_zz(law, epsilon, cp, cm)
        assert not np.any(sm)
        expected = bourdin._compute_elastic_sigma_zz(law, epsilon)
        assert rel_error(sp, expected) < TOL


def test_Amor(subtests):
    with subtests.test("is an isotropic-only split"):
        assert isinstance(split.Amor(), _IsotropicSplit)


def test_Amor_compute(affine_e6, transversely_isotropic, subtests):
    with subtests.test("stiffnesses sum to C"):
        e = affine_e6()
        cp, cm = split.Amor().compute(Isotropic(210e9, 0.3), e)
        assert (
            rel_error(cp + cm, split.Amor()._get_stiffness(Isotropic(210e9, 0.3), e))
            < TOL
        )
    with subtests.test("rejects a non-isotropic law"):
        with pytest.raises(TypeError, match="only implemented"):
            split.Amor().compute(transversely_isotropic, affine_e6())


def test_Miehe(subtests):
    with subtests.test("is an isotropic-only split"):
        assert isinstance(split.Miehe(), _IsotropicSplit)


def test_Miehe_compute(affine_e6, transversely_isotropic, subtests):
    with subtests.test("rejects a non-isotropic law"):
        with pytest.raises(TypeError, match="only implemented"):
            split.Miehe().compute(transversely_isotropic, affine_e6())


def test_Miehe__has_sigma_zz(subtests):
    with subtests.test("follows the law's σ3d"):
        assert split.Miehe()._has_sigma_zz(Isotropic()) is True


def test_Miehe__compute_sigma_zz(affine_kinematics, subtests):
    law = Isotropic(210e9, 0.3)
    epsilon = affine_kinematics(2).kinematics.compute_epsilon()
    miehe = split.Miehe()
    cp, cm = miehe.compute(law, epsilon)
    with subtests.test("is λ <tr ε>±"):
        sp, sm = miehe._compute_sigma_zz(law, epsilon, cp, cm)
        trace = np.asarray(epsilon[..., 0] + epsilon[..., 1])
        scale = law.get_lambda() * np.abs(trace).max()
        assert rel_error(sp, law.get_lambda() * np.maximum(trace, 0), scale) < TOL
        assert rel_error(sm, law.get_lambda() * np.minimum(trace, 0), scale) < TOL


def test_MieheStress(subtests):
    with subtests.test("is an isotropic-only split"):
        assert isinstance(split.MieheStress(), _IsotropicSplit)


def test_MieheStress_compute(affine_e6, transversely_isotropic, subtests):
    with subtests.test("rejects a non-isotropic law"):
        with pytest.raises(TypeError, match="only implemented"):
            split.MieheStress().compute(transversely_isotropic, affine_e6())


def test_MieheStress__has_sigma_zz(subtests):
    with subtests.test("for ν ≥ 0"):
        assert split.MieheStress()._has_sigma_zz(Isotropic(210e9, 0.3)) is True
    with subtests.test("not for ν < 0"):
        assert split.MieheStress()._has_sigma_zz(Isotropic(210e9, -0.3)) is False


def test_MieheStress__compute_sigma_zz(affine_kinematics, subtests):
    law = Isotropic(210e9, 0.3)
    epsilon = affine_kinematics(2).kinematics.compute_epsilon()
    stress = split.MieheStress()
    cp, cm = stress.compute(law, epsilon)
    with subtests.test("is λ tr(ε±) of the strains of the in-plane stresses"):
        sp, sm = stress._compute_sigma_zz(law, epsilon, cp, cm)
        S = stress._get_compliance(law, epsilon)
        ep, em = S @ (cp @ epsilon), S @ (cm @ epsilon)
        assert rel_error(sp, law.get_lambda() * (ep[..., 0] + ep[..., 1])) < TOL
        assert rel_error(sm, law.get_lambda() * (em[..., 0] + em[..., 1])) < TOL

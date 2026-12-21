# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.


import numpy as np
import pytest

from easyfea.models.mechanics.elastic import (
    Anisotropic,
    Isotropic,
    TransverselyIsotropic,
)
from easyfea.models.mechanics.fracture import phasefield

from tests._checks import rel_error

regu = phasefield.regularization

TOL = 1e-12
GC, L0 = 2.0, 0.5
DAMAGES = (0.0, 0.5, 1.0)
SPLITS = (
    phasefield.split.Bourdin,
    phasefield.split.Amor,
    phasefield.split.Miehe,
    phasefield.split.MieheStress,
    phasefield.split.He,
    phasefield.split.Zhang,
    phasefield.split.SpectralStrain,
    phasefield.split.SpectralStress,
)


def test_PhaseField(phase_field, subtests):
    with subtests.test("rejects a string split"):
        with pytest.raises(TypeError, match="split"):
            phase_field(split="MIEHE")
    with subtests.test("rejects a string regularization"):
        with pytest.raises(TypeError, match="regularization"):
            phase_field(regularization="AT1")
    with subtests.test("A is None until given"):
        assert phase_field().A is None
        A = np.diag([1.0, 2.0])
        assert np.array_equal(phase_field(A=A).A, A)
        with pytest.raises(ValueError, match="\\(2, 2\\) or \\(3, 3\\)"):
            phase_field(A=np.eye(4))
    with subtests.test("str shows its damage choices"):
        text = str(
            phase_field(
                split=phasefield.split.SpectralStrain(False),
                regularization=regu.AT1(),
            )
        )
        assert "Gc" in text and "l0" in text
        assert "SpectralStrain(degrade_cross_terms=False)" in text
        assert "AT1" in text


def test_PhaseField_is_heterogeneous(phase_field, subtests):
    with subtests.test("a scalar Gc"):
        assert phase_field().is_heterogeneous is False
    with subtests.test("a field Gc"):
        assert phase_field(Gc=np.full(4, GC)).is_heterogeneous is True


def test_PhaseField_k(phase_field, subtests):
    with subtests.test("is the diffusion of its regularization"):
        assert np.isclose(phase_field(regularization=regu.AT1()).k, 3 / 4 * GC * L0)
        assert np.isclose(phase_field(regularization=regu.AT2()).k, GC * L0)


def test_PhaseField_cw(phase_field, subtests):
    with subtests.test("is the dissipation scale"):
        assert phase_field(regularization=regu.AT1()).cw == 8 / 3
        assert phase_field(regularization=regu.AT2()).cw == 2


def test_PhaseField_get_reaction(phase_field, psi, subtests):
    with subtests.test("AT1"):
        model = phase_field(regularization=regu.AT1())
        expected = 2 * np.maximum(psi, regu.AT1.get_elastic_threshold(GC, L0))
        assert rel_error(model.get_reaction(psi), expected) < TOL
    with subtests.test("AT2"):
        model = phase_field(regularization=regu.AT2())
        assert rel_error(model.get_reaction(psi), 2 * psi + GC / L0) < TOL


def test_PhaseField_get_source(phase_field, psi, subtests):
    with subtests.test("AT1"):
        model = phase_field(regularization=regu.AT1())
        expected = np.maximum(2 * psi - 3 * GC / (8 * L0), 0.0)
        assert rel_error(model.get_source(psi), expected) < TOL
    with subtests.test("AT2"):
        model = phase_field(regularization=regu.AT2())
        assert rel_error(model.get_source(psi), 2 * psi) < TOL


def test_PhaseField_get_degradation(phase_field, affine_kinematics, subtests):
    kinematics = affine_kinematics(2).kinematics
    for d in DAMAGES:
        with subtests.test("is (1 - d)^2 + k_res", d=d):
            d_n = np.full(kinematics.group_elem.num_nodes, d)
            g = phase_field().get_degradation(kinematics, d_n, k_res=1e-6)
            assert rel_error(g, np.full(g.shape, (1 - d) ** 2 + 1e-6)) < TOL


def test_PhaseField_compute_psi(phase_field, affine_kinematics, subtests):
    law = Isotropic(E=210e9, v=0.3)
    for dim in (2, 3):
        affine = affine_kinematics(dim)
        for split in SPLITS:
            with subtests.test("sums to the elastic energy", dim=dim, split=split):
                psip, psim = phase_field(split=split()).compute_psi(
                    law, affine.kinematics
                )
                psi = affine.epsilon @ law.get_stiffness(dim) @ affine.epsilon / 2
                assert rel_error(psip + psim, psi) < TOL
    kinematics = affine_kinematics(3).kinematics
    aniso = TransverselyIsotropic(El=11580, Et=500, Gl=450, vl=0.02, vt=0.44)
    for split in (phasefield.split.Amor(), phasefield.split.Miehe()):
        with subtests.test(
            "rejects an isotropic-only split with an anisotropic law", split=split
        ):
            with pytest.raises(TypeError, match="only implemented"):
                phase_field(split=split).compute_psi(aniso, kinematics)


def test_PhaseField_compute_sigma(phase_field, affine_kinematics, subtests):
    law = Isotropic(E=210e9, v=0.3)
    model = phase_field()
    for dim in (2, 3):
        kinematics = affine_kinematics(dim).kinematics
        epsilon = kinematics.compute_epsilon()
        cp, cm = model.split.compute(law, epsilon)
        for d in DAMAGES:
            with subtests.test("degrades only the tensile part", dim=dim, d=d):
                d_n = np.full(kinematics.group_elem.num_nodes, d)
                expected = ((1 - d) ** 2 + 1e-12) * (cp @ epsilon) + cm @ epsilon
                assert (
                    rel_error(model.compute_sigma(law, kinematics, d_n), expected) < TOL
                )
    with subtests.test("an anisotropic law with an anisotropic split"):
        aniso = Anisotropic(
            np.array([[60, 20, 5], [20, 120, 10], [5, 10, 30]]),
            use_voigt_notation=True,
        )
        kinematics = affine_kinematics(2).kinematics
        d_n = np.zeros(kinematics.group_elem.num_nodes)
        bourdin = phase_field(split=phasefield.split.Bourdin())
        assert bourdin.compute_sigma(aniso, kinematics, d_n).shape[-1] == 3


def test_PhaseField_compute_sigma_3d(phase_field, affine_kinematics, subtests):
    # Miehe: plane strain σzz = λ (g <tr ε>+ + <tr ε>-), plane stress σzz = 0
    kinematics = affine_kinematics(2).kinematics
    epsilon = kinematics.compute_epsilon()
    d = 0.3
    d_n = np.full(kinematics.group_elem.num_nodes, d)
    g = (1 - d) ** 2 + 1e-12
    for plane_strain in (True, False):
        with subtests.test("has the split zz on a 2d mesh", plane_strain=plane_strain):
            law = Isotropic(E=210e9, v=0.3, is_plane_strain=plane_strain)
            sigma = phase_field().compute_sigma_3d(law, kinematics, d_n)
            trace = np.asarray(epsilon[..., 0] + epsilon[..., 1])
            zz = law.get_lambda() * (g * np.maximum(trace, 0) + np.minimum(trace, 0))
            expected = zz if plane_strain else 0.0
            scale = float(np.abs(zz).max())
            assert sigma.shape == (*epsilon.shape[:2], 6)
            assert rel_error(sigma[..., 2], expected, scale=scale) < TOL


def test_PhaseField__has_sigma3d(phase_field, subtests):
    iso = Isotropic()
    aniso = Anisotropic(np.eye(6) * 100, use_voigt_notation=False)
    for split in SPLITS:
        with subtests.test("is the split's, isotropic law", split=split):
            model = phase_field(split=split())
            assert model._has_sigma3d(iso) is model.split._has_sigma_zz(iso)
    for split in (phasefield.split.Bourdin, phasefield.split.SpectralStrain):
        with subtests.test("is the split's, anisotropic law", split=split):
            model = phase_field(split=split())
            assert model._has_sigma3d(aniso) is model.split._has_sigma_zz(aniso)
    with subtests.test("Bourdin defines σzz of an isotropic law"):
        assert phase_field(split=phasefield.split.Bourdin())._has_sigma3d(iso)


def test_PhaseField__has_epsilon3d(phase_field, subtests):
    plane_stress = Isotropic(is_plane_strain=False)
    with subtests.test("Bourdin defines εzz"):
        assert phase_field(split=phasefield.split.Bourdin())._has_epsilon3d(
            plane_stress
        )
    with subtests.test("Miehe doesn't"):
        assert not phase_field(split=phasefield.split.Miehe())._has_epsilon3d(
            plane_stress
        )


def test_PhaseField_compute_damaged_stiffness(phase_field, affine_kinematics, subtests):
    law = Isotropic(E=210e9, v=0.3)
    model = phase_field()
    for dim in (2, 3):
        kinematics = affine_kinematics(dim).kinematics
        cp, cm = model.split.compute(law, kinematics.compute_epsilon())
        for d in DAMAGES:
            with subtests.test("degrades only the tensile part", dim=dim, d=d):
                d_n = np.full(kinematics.group_elem.num_nodes, d)
                expected = ((1 - d) ** 2 + 1e-12) * cp + cm
                damaged = model.compute_damaged_stiffness(law, kinematics, d_n)
                assert rel_error(damaged, expected) < TOL

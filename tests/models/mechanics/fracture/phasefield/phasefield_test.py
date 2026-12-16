# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""The phase-field damage model: its regularization formulas and its split dispatch."""

import numpy as np
import pytest

from easyfea.fem import FeArray
from easyfea.models.mechanics.elastic import (
    Anisotropic,
    Isotropic,
    TransverselyIsotropic,
)
from easyfea.models.mechanics.fracture import phasefield

from tests._numerics import rel_error
from ...._reference import affine_kinematics

regu = phasefield.regularization

TOL = 1e-12

GC, L0 = 2.0, 0.5
PSI = FeArray.asfearray(np.array([[0.0, 0.5, 3.0]]))


def _model(
    split: phasefield.split._Split = phasefield.split.Miehe(),
    regularization: regu._Regularization = regu.AT2(),
    Gc=GC,
    l0=L0,
    A=None,
) -> phasefield.PhaseField:
    return phasefield.PhaseField(
        Gc, l0, split=split, regularization=regularization, A=A
    )


def test_phase_field_k_is_the_diffusion_of_its_regularization():
    assert np.isclose(_model(regularization=regu.AT1()).k, 3 / 4 * GC * L0)
    assert np.isclose(_model(regularization=regu.AT2()).k, GC * L0)


def test_phase_field_cw_is_the_dissipation_scale():
    assert _model(regularization=regu.AT1()).cw == 8 / 3
    assert _model(regularization=regu.AT2()).cw == 2


def test_phase_field_get_reaction_is_the_reaction():
    assert rel_error(_model(regularization=regu.AT1()).get_reaction(PSI), 2 * PSI) < TOL
    assert (
        rel_error(
            _model(regularization=regu.AT2()).get_reaction(PSI), 2 * PSI + GC / L0
        )
        < TOL
    )


def test_phase_field_get_source_is_the_source():
    f_AT1 = np.maximum(2 * PSI - 3 * GC / (8 * L0), 0.0)
    assert rel_error(_model(regularization=regu.AT1()).get_source(PSI), f_AT1) < TOL
    assert rel_error(_model(regularization=regu.AT2()).get_source(PSI), 2 * PSI) < TOL


DAMAGES = (0.0, 0.5, 1.0)


def test_phase_field_get_degradation_is_the_quadratic_degradation(subtests):
    kinematics = affine_kinematics(2).kinematics
    for d in DAMAGES:
        with subtests.test(d=d):
            d_n = np.full(kinematics.group_elem.num_nodes, d)
            g = _model().get_degradation(kinematics, d_n, k_res=1e-6)
            assert rel_error(g, np.full(g.shape, (1 - d) ** 2 + 1e-6)) < TOL


@pytest.mark.parametrize("dim", [2, 3])
def test_phase_field_compute_sigma_degrades_only_the_tensile_part(dim: int, subtests):
    kinematics = affine_kinematics(dim).kinematics
    law = Isotropic(E=210e9, v=0.3)
    pfm = _model()
    epsilon = kinematics.compute_epsilon()
    cp, cm = pfm.split.compute(law, epsilon)
    for d in DAMAGES:
        with subtests.test(d=d):
            d_n = np.full(kinematics.group_elem.num_nodes, d)
            expected = ((1 - d) ** 2 + 1e-12) * (cp @ epsilon) + cm @ epsilon
            assert rel_error(pfm.compute_sigma(law, kinematics, d_n), expected) < TOL


@pytest.mark.parametrize("dim", [2, 3])
def test_phase_field_compute_c_degrades_only_the_tensile_part(dim: int, subtests):
    kinematics = affine_kinematics(dim).kinematics
    law = Isotropic(E=210e9, v=0.3)
    pfm = _model()
    cp, cm = pfm.split.compute(law, kinematics.compute_epsilon())
    for d in DAMAGES:
        with subtests.test(d=d):
            d_n = np.full(kinematics.group_elem.num_nodes, d)
            expected = ((1 - d) ** 2 + 1e-12) * cp + cm
            assert (
                rel_error(pfm.compute_damaged_stiffness(law, kinematics, d_n), expected)
                < TOL
            )


def test_phase_field_compute_sigma_3d_has_the_split_zz_on_a_2d_mesh(subtests):
    """Miehe: plane strain σzz = λ (g <tr ε>+ + <tr ε>-), plane stress σzz = 0."""
    kinematics = affine_kinematics(2).kinematics
    epsilon = kinematics.compute_epsilon()
    d = 0.3
    d_n = np.full(kinematics.group_elem.num_nodes, d)
    g = (1 - d) ** 2 + 1e-12
    for plane_strain in (True, False):
        with subtests.test(plane_strain=plane_strain):
            law = Isotropic(E=210e9, v=0.3, is_plane_strain=plane_strain)
            sigma = _model().compute_sigma_3d(law, kinematics, d_n)
            trace = np.asarray(epsilon[..., 0] + epsilon[..., 1])
            zz = law.get_lambda() * (g * np.maximum(trace, 0) + np.minimum(trace, 0))
            expected = zz if plane_strain else 0.0
            scale = float(np.abs(zz).max())
            assert sigma.shape == (*epsilon.shape[:2], 6)
            assert rel_error(sigma[..., 2], expected, scale=scale) < TOL


def test_phase_field_compute_psi_sums_to_the_elastic_energy(subtests):
    for dim in (2, 3):
        law = Isotropic(E=210e9, v=0.3)
        affine = affine_kinematics(dim)
        for split in (
            phasefield.split.Bourdin(),
            phasefield.split.Amor(),
            phasefield.split.Miehe(),
            phasefield.split.MieheStress(),
            phasefield.split.He(),
            phasefield.split.Zhang(),
            phasefield.split.SpectralStrain(),
            phasefield.split.SpectralStress(),
        ):
            with subtests.test(dim=dim, split=str(split)):
                pfm = _model(split=split)
                psip, psim = pfm.compute_psi(law, affine.kinematics)
                psi = affine.epsilon @ law.get_stiffness(dim) @ affine.epsilon / 2
                assert rel_error(psip + psim, psi) < TOL


def test_phase_field_rejects_a_string_split():
    with pytest.raises(TypeError, match="split"):
        _model(split="MIEHE")  # type: ignore[arg-type]


def test_phase_field_rejects_a_string_regularization():
    with pytest.raises(TypeError, match="regularization"):
        _model(regularization="AT1")  # type: ignore[arg-type]


def test_phase_field_rejects_an_isotropic_only_split_with_an_anisotropic_law():
    law = TransverselyIsotropic(El=11580, Et=500, Gl=450, vl=0.02, vt=0.44)
    kinematics = affine_kinematics(3).kinematics
    for split in (
        phasefield.split.Amor(),
        phasefield.split.Miehe(),
        phasefield.split.MieheStress(),
    ):
        with pytest.raises(TypeError, match="only implemented"):
            split.check(law)
        split.check(Isotropic())
        with pytest.raises(TypeError, match="only implemented"):
            _model(split=split).compute_psi(law, kinematics)


def test_phase_field_accepts_an_anisotropic_split_with_an_anisotropic_law():
    law = Anisotropic(
        np.array([[60, 20, 5], [20, 120, 10], [5, 10, 30]]), use_voigt_notation=True
    )
    kinematics = affine_kinematics(2).kinematics
    d_n = np.zeros(kinematics.group_elem.num_nodes)
    pfm = _model(split=phasefield.split.Bourdin())
    assert pfm.compute_sigma(law, kinematics, d_n).shape[-1] == 3


def test_phase_field_a_is_none_until_given():
    assert _model().A is None
    A = np.diag([1.0, 2.0])
    assert np.array_equal(_model(A=A).A, A)
    with pytest.raises(ValueError, match="\\(2, 2\\) or \\(3, 3\\)"):
        _model(A=np.eye(4))


def test_phase_field_str_shows_its_damage_choices():
    text = str(
        _model(
            split=phasefield.split.SpectralStrain(False),
            regularization=regu.AT1(),
        )
    )
    assert "Gc" in text and "l0" in text
    assert "SpectralStrain(degrade_cross_terms=False)" in text
    assert "AT1" in text

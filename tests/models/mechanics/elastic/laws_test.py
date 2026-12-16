# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

from functools import partial

import pytest
import numpy as np

from easyfea.formulations import Planar
from easyfea.formulations.mechanics import PlaneStrain, PlaneStress
from easyfea.models.mechanics.elastic import (
    _Elastic,
    Isotropic,
    TransverselyIsotropic,
    Orthotropic,
    Anisotropic,
)
from easyfea.models.mechanics import apply_pmat, get_pmat
from easyfea.fem._kelvin_mandel import IDX, reduce_vector

from tests._numerics import rel_error
from ..._reference import affine_kinematics


def _voigt_scale(dim: int) -> np.ndarray:
    """Kelvin = Voigt · outer(w, w): √2 on the shear rows."""
    n = 3 if dim == 2 else 6
    return np.array([1.0] * dim + [np.sqrt(2)] * (n - dim))


def _kelvin_of(c_voigt: np.ndarray) -> np.ndarray:
    w = _voigt_scale(2 if c_voigt.shape[-1] == 3 else 3)
    return c_voigt * np.outer(w, w)


NE = 4
TI = dict(El=11580, Et=500, Gl=450, vl=0.02, vt=0.44)

C_VOIGT_2D = np.array([[60, 20, 0], [20, 120, 0], [0, 0, 30]])
C_VOIGT_3D = np.array(
    [
        [60, 20, 10, 0, 0, 0],
        [20, 120, 80, 0, 0, 0],
        [10, 80, 300, 0, 0, 0],
        [0, 0, 0, 400, 0, 0],
        [0, 0, 0, 0, 500, 0],
        [0, 0, 0, 0, 0, 600],
    ]
)
ALIGNED = (np.array([1, 0, 0]), np.array([0, 1, 0]))
_a = np.deg2rad(30)
ROTATED = (
    np.array([np.cos(_a), np.sin(_a), 0]),
    np.array([-np.sin(_a), np.cos(_a), 0]),
)


def _formulation(plane_stress: bool = False) -> PlaneStrain | PlaneStress:
    return PlaneStress() if plane_stress else PlaneStrain()


ANISOTROPIC = {
    "2D": (2, lambda: Anisotropic(C_VOIGT_2D, True)),
    "2D-rotated": (
        2,
        lambda: Anisotropic(
            apply_pmat(get_pmat(*ROTATED), _kelvin_of(C_VOIGT_3D)), False
        ),
    ),
    "3D-aligned": (
        3,
        lambda: Anisotropic(
            apply_pmat(get_pmat(*ALIGNED), _kelvin_of(C_VOIGT_3D)), False
        ),
    ),
    "3D-rotated": (
        3,
        lambda: Anisotropic(
            apply_pmat(get_pmat(*ROTATED), _kelvin_of(C_VOIGT_3D)), False
        ),
    ),
}


def test_anisotropic_c_is_symmetric(subtests):
    for name, (dim, material) in ANISOTROPIC.items():
        with subtests.test(material=name):
            C = material().get_stiffness(dim)
            assert rel_error(C.T, C) <= 1e-12


def _ti_l_along_x(m: TransverselyIsotropic):
    return [
        [m.El + 4 * m.vl**2 * m.kt, 2 * m.kt * m.vl, 0],
        [2 * m.kt * m.vl, m.kt + m.Gt, 0],
        [0, 0, 2 * m.Gl],
    ]


def _ti_l_along_y(m: TransverselyIsotropic):
    return [
        [m.kt + m.Gt, 2 * m.kt * m.vl, 0],
        [2 * m.kt * m.vl, m.El + 4 * m.vl**2 * m.kt, 0],
        [0, 0, 2 * m.Gl],
    ]


def _ti_l_out_of_plane(m: TransverselyIsotropic):
    return [
        [m.kt + m.Gt, m.kt - m.Gt, 0],
        [m.kt - m.Gt, m.kt + m.Gt, 0],
        [0, 0, 2 * m.Gt],
    ]


def test_transversely_isotropic_plane_strain_c_is_the_closed_form(subtests):
    for axis_l, axis_t, closed_form in [
        ([1, 0, 0], [0, 1, 0], _ti_l_along_x),
        ([0, 1, 0], [1, 0, 0], _ti_l_along_y),
        ([0, 0, 1], [1, 0, 0], _ti_l_out_of_plane),
    ]:
        with subtests.test(closed_form=closed_form.__name__):
            material = TransverselyIsotropic(**TI, axis_l=axis_l, axis_t=axis_t)
            expected = np.array(closed_form(material))
            assert rel_error(material.get_stiffness(2), expected) <= 1e-12


def test_orthotropic_with_equal_moduli_is_isotropic():
    E, v = TI["El"], TI["vl"]
    isot = Isotropic(E=E, v=v)
    mu = isot.get_mu()
    ortho = Orthotropic(
        E1=E,
        E2=E,
        E3=E,
        G23=mu,
        G13=mu,
        G12=mu,
        v23=v,
        v13=v,
        v12=v,
        axis_1=[0, 0, 1],
        axis_2=[0, 1, 0],
    )
    assert rel_error(ortho.get_compliance(3), isot.get_compliance(3)) <= 1e-12


def test_orthotropic_with_ti_moduli_is_ti(subtests):
    El, Et, Gl, vl, vt = (TI[k] for k in ("El", "Et", "Gl", "vl", "vt"))
    for dim, axis_l, axis_t in [(3, [1, 0, 0], [0, 1, 0]), (2, [0, 1, 0], [1, 0, 0])]:
        with subtests.test(dim=dim):
            ti = TransverselyIsotropic(**TI, axis_l=axis_l, axis_t=axis_t)
            ortho = Orthotropic(
                E1=El,
                E2=Et,
                E3=Et,
                G23=ti.Gt,
                G13=Gl,
                G12=Gl,
                v23=vt,
                v13=vl,
                v12=vl,
                axis_1=axis_l,
                axis_2=axis_t,
            )
            assert rel_error(ortho.get_stiffness(dim), ti.get_stiffness(dim)) <= 1e-12
            assert rel_error(ortho.get_compliance(dim), ti.get_compliance(dim)) <= 1e-12


def test_anisotropic_from_voigt_is_the_kelvin_c(subtests):
    for dim in (2, 3):
        with subtests.test(dim=dim):
            C_kelvin = Isotropic(E=210e3, v=0.3).get_stiffness(dim)
            kelvin_scale = np.ones(C_kelvin.shape[0])
            kelvin_scale[dim:] = np.sqrt(2)
            c_voigt = C_kelvin / np.outer(kelvin_scale, kelvin_scale)

            aniso = Anisotropic(c_voigt, True)

            np.testing.assert_allclose(aniso.get_stiffness(dim), C_kelvin, atol=1e-6)


def test_anisotropic_has_no_walpole_decomposition():
    aniso = Anisotropic(Isotropic().get_stiffness(2), False)

    with pytest.raises(NotImplementedError):
        aniso.compute_walpole_decomposition()


SHAPES = [(), (11,), (11, 4)]


def test_elastic_get_sqrt_stiffness_compliance_square_back(subtests):
    """Whatever the leading axes of C, (11, 4) being properties per quadrature point."""
    for shape in SHAPES:
        with subtests.test(shape=shape):
            n = int(np.prod(shape))
            E = 210e9 if shape == () else np.linspace(200e9, 220e9, n).reshape(shape)
            material = Isotropic(E=E, v=0.3)

            sqrtC, sqrtS = material.get_sqrt_stiffness_compliance(3)
            C, S = material.get_stiffness(3), material.get_compliance(3)

            assert sqrtC.shape == shape + (6, 6)
            assert np.linalg.norm(sqrtC @ sqrtC - C) / np.linalg.norm(C) < 1e-12
            assert np.linalg.norm(sqrtS @ sqrtS - S) / np.linalg.norm(S) < 1e-12
            assert np.linalg.norm(sqrtC @ sqrtS - np.eye(6)) < 1e-12


def test_elastic_str_prints_a_field_as_its_shape_and_range(subtests):
    laws = {
        "Isotropic": lambda E: Isotropic(E=E, v=0.3),
        "TransverselyIsotropic": lambda E: TransverselyIsotropic(
            El=E, Et=800, Gl=500, vl=0.3, vt=0.4
        ),
        "Orthotropic": lambda E: Orthotropic(
            E,
            800,
            500,
            200,
            300,
            400,
            0.3,
            0.25,
            0.4,
        ),
    }
    for name, law in laws.items():
        for shape in SHAPES:
            with subtests.test(law=name, shape=shape):
                E = np.full(shape, 210e3)
                expected = (
                    "2.1e+05" if shape == () else f"{shape} in [2.1e+05, 2.1e+05]"
                )
                assert f"= {expected}\n" in str(law(E))


def test_orthotropic_str_prints_both_axes():
    material = Orthotropic(
        1,
        2,
        3,
        4,
        5,
        6,
        0.1,
        0.2,
        0.3,
        axis_1=(1, 0, 0),
        axis_2=(0, 1, 0),
    )
    assert "axis_2 = [0. 1. 0.]" in str(material)


def _rotation(theta, phi) -> np.ndarray:
    """Rz(theta) @ Rx(phi), with leading axes of theta."""
    theta, phi = np.broadcast_arrays(theta, phi)
    c, s = np.cos(theta), np.sin(theta)
    cp, sp = np.cos(phi), np.sin(phi)
    zero, one = np.zeros_like(theta), np.ones_like(theta)
    Rz = np.stack([c, -s, zero, s, c, zero, zero, zero, one], -1)
    Rx = np.stack([one, zero, zero, zero, cp, -sp, zero, sp, cp], -1)
    shape = theta.shape + (3, 3)
    return Rz.reshape(shape) @ Rx.reshape(shape)


def _axes(axes: str) -> tuple[np.ndarray, np.ndarray]:
    if axes == "none":
        R = np.eye(3)
    elif axes == "in-plane":
        R = _rotation(0.4, 0.0)
    elif axes == "out-of-plane":
        R = _rotation(0.4, 0.7)
    elif axes == "(Ne,3)":
        R = _rotation(np.linspace(0, np.pi, NE), np.linspace(0, 1, NE))
    else:
        raise ValueError(axes)
    return R[..., 0], R[..., 1]


def _law(
    law: type,
    axes: str = "none",
    plane_stress: bool = False,
    E: float | np.ndarray = 1.0,
) -> _Elastic:
    """`law` on the `_axes` named `axes`, its Young modulus scaled by `E`, in plane stress or plane strain."""
    formulation = _formulation(plane_stress)
    if law is Isotropic:
        return Isotropic(E=210e3 * E, v=0.3, formulation=formulation)
    axis1, axis2 = _axes(axes)
    if law is TransverselyIsotropic:
        return TransverselyIsotropic(
            **TI | {"El": TI["El"] * E},
            axis_l=axis1,
            axis_t=axis2,
            formulation=formulation,
        )
    return Orthotropic(
        11580 * E,
        800,
        500,
        200,
        450,
        400,
        0.3,
        0.02,
        0.03,
        axis_1=axis1,
        axis_2=axis2,
        formulation=formulation,
    )


def _cases(dims=(2, 3)):
    """(id, law, dim, plane_stress, axes) over every law, hypothesis and axes."""
    for law in (Isotropic, TransverselyIsotropic, Orthotropic):
        for dim in dims:
            for plane_stress in (False, True) if dim == 2 else (False,):
                axes_list = ("none",)
                if law is not Isotropic:
                    axes_list = ("none", "in-plane", "out-of-plane", "(Ne,3)")
                for axes in axes_list:
                    hypothesis = "stress" if plane_stress else "strain"
                    name = f"{law.__name__}-{dim}D-{hypothesis}-{axes}"
                    yield name, law, dim, plane_stress, axes


MODULI = {"uniform": 1.0, "(Ne,)": np.linspace(1, 2, NE)}


def test_elastic_get_stiffness_3d_rebuilds_the_law_as_anisotropic(subtests):
    w = _voigt_scale(3)
    for name, law, dim, plane_stress, axes in _cases():
        with subtests.test(case=name):
            for E in MODULI.values():
                material = _law(law, axes, plane_stress, E)
                aniso = Anisotropic(
                    material.get_stiffness(3) / np.outer(w, w),
                    True,
                    formulation=_formulation(plane_stress),
                )

                assert (
                    rel_error(aniso.get_stiffness(dim), material.get_stiffness(dim))
                    <= 1e-12
                )
                assert (
                    rel_error(aniso.get_compliance(dim), material.get_compliance(dim))
                    <= 1e-12
                )


def test_elastic_get_stiffness_in_2d_rebuilds_the_law_as_anisotropic(subtests):
    w = _voigt_scale(2)
    for name, law, dim, plane_stress, axes in _cases((2,)):
        with subtests.test(case=name):
            for E in MODULI.values():
                material = _law(law, axes, plane_stress, E)
                aniso = Anisotropic(material.get_stiffness(2) / np.outer(w, w), True)

                assert (
                    rel_error(aniso.get_stiffness(2), material.get_stiffness(2))
                    <= 1e-12
                )
                assert (
                    rel_error(aniso.get_compliance(2), material.get_compliance(2))
                    <= 1e-12
                )


def test_anisotropic_6x6_c_takes_plane_stress_in_2d():
    aniso = Anisotropic(Isotropic().get_stiffness(3), False)
    plane_strain = Isotropic().get_stiffness(2)
    plane_stress = Isotropic(formulation=PlaneStress()).get_stiffness(2)
    assert rel_error(aniso.get_stiffness(2), plane_strain) <= 1e-12
    aniso.formulation = PlaneStress()
    assert rel_error(aniso.get_stiffness(2), plane_stress) <= 1e-12


def test_anisotropic_3x3_c_is_2d_only():
    C = Isotropic().get_stiffness(2)
    aniso = Anisotropic(C, False)
    assert rel_error(aniso.get_stiffness(2), C) <= 1e-12
    with pytest.raises(ValueError, match="2D"):
        aniso.get_stiffness(3)
    with pytest.raises(ValueError, match="2D"):
        aniso.get_compliance(3)
    aniso.formulation = PlaneStress()
    with pytest.raises(ValueError, match="plane stress"):
        aniso.get_stiffness(2)
    aniso.formulation = PlaneStrain()
    assert rel_error(aniso.get_stiffness(2), C) <= 1e-12


def test_elastic__axes_of_different_shapes_raise():
    axis1, axis2 = _axes("(Ne,3)")
    with pytest.raises(ValueError, match="shape"):
        TransverselyIsotropic(**TI, axis_l=axis1[0], axis_t=axis2).get_stiffness(3)


HYPOTHESES = [(2, False), (2, True), (3, False)]
"""(dim, plane_stress) of every hypothesis."""


def test_transversely_isotropic_with_isotropic_moduli_is_isotropic_under_any_axes(
    subtests,
):
    E, v = 210e3, 0.3
    for dim, plane_stress in HYPOTHESES:
        iso = Isotropic(E=E, v=v, formulation=_formulation(plane_stress))
        for axes in ("none", "in-plane", "out-of-plane", "(Ne,3)"):
            with subtests.test(dim=dim, plane_stress=plane_stress, axes=axes):
                axis_l, axis_t = _axes(axes)
                ti = TransverselyIsotropic(
                    El=E,
                    Et=E,
                    Gl=E / (2 * (1 + v)),
                    vl=v,
                    vt=v,
                    axis_l=axis_l,
                    axis_t=axis_t,
                    formulation=_formulation(plane_stress),
                )
                ti_C = ti.get_stiffness(dim)
                C = np.broadcast_to(iso.get_stiffness(dim), ti_C.shape)
                assert rel_error(ti_C, C) <= 1e-12


def test_elastic_walpole_decomposition_sums_to_c_at_every_point(subtests):
    for law in (TransverselyIsotropic, Orthotropic):
        with subtests.test(law=law.__name__):
            material = _law(law, "(Ne,3)")
            ci, Ei = material.compute_walpole_decomposition()
            assert Ei.shape == (len(ci), NE, 6, 6)
            C = material.get_stiffness(3)
            assert rel_error(np.einsum("k,k...->...", ci, Ei), C) <= 1e-12


def test_elastic_walpole_decomposition_with_heterogeneous_moduli(subtests):
    for law in (TransverselyIsotropic, Orthotropic):
        with subtests.test(law=law.__name__):
            material = _law(law, E=np.linspace(1, 2, NE))
            ci, Ei = material.compute_walpole_decomposition()
            C = material.get_stiffness(3)
            assert rel_error(np.tensordot(ci, Ei, axes=(0, 0)), C) <= 1e-12


def test_elastic__axes_per_quadrature_point():
    axis1, axis2 = _axes("(Ne,3)")
    nq = 3
    axis1_p, axis2_p = [np.repeat(a[:, np.newaxis], nq, 1) for a in (axis1, axis2)]
    ti = TransverselyIsotropic(**TI, axis_l=axis1, axis_t=axis2)
    ti_p = TransverselyIsotropic(**TI, axis_l=axis1_p, axis_t=axis2_p)
    C = np.repeat(ti.get_stiffness(3)[:, np.newaxis], nq, 1)
    assert rel_error(ti_p.get_stiffness(3), C) <= 1e-12


def test_elastic__axes_not_perpendicular_raise():
    with pytest.raises(ValueError, match="perpendicular"):
        TransverselyIsotropic(**TI, axis_l=(1, 0, 0), axis_t=(1, 1, 0)).get_stiffness(3)


def test_transversely_isotropic_setting_an_axis_updates_c():
    ti = TransverselyIsotropic(**TI)
    ti_r = TransverselyIsotropic(**TI, axis_l=(0, 1, 0), axis_t=(1, 0, 0))
    ti.get_stiffness(3)
    ti.axis_l, ti.axis_t = np.array([0.0, 1, 0]), np.array([1.0, 0, 0])
    assert rel_error(ti.get_stiffness(3), ti_r.get_stiffness(3)) <= 1e-12


def test_orthotropic_bounds_raise():
    material = Orthotropic(1, 100, 1, 1, 1, 1, 0.3, 0.3, 0.3)
    with pytest.raises(ValueError, match="v12"):
        material.get_stiffness(3)


def test_elastic_available_laws_lists_every_law():
    assert _Elastic.list_available_laws() == [
        Isotropic,
        TransverselyIsotropic,
        Orthotropic,
        Anisotropic,
    ]


def test_isotropic_c_is_the_closed_form(subtests):
    E, v = 210000.0, 0.3
    l3, mu = E * v / ((1 + v) * (1 - 2 * v)), E / (2 * (1 + v))
    for dim, plane_stress in HYPOTHESES:
        with subtests.test(dim=dim, plane_stress=plane_stress):
            if dim == 3:
                ref = np.diag([0, 0, 0, 2 * mu, 2 * mu, 2 * mu])
                ref[:3, :3] = l3 + 2 * mu * np.eye(3)
            elif plane_stress:
                ref = E / (1 - v**2) * np.array([[1, v, 0], [v, 1, 0], [0, 0, 1 - v]])
            else:
                ref = np.array(
                    [[l3 + 2 * mu, l3, 0], [l3, l3 + 2 * mu, 0], [0, 0, 2 * mu]]
                )
            for field in (E, np.full(4, E)):
                C = Isotropic(field, v, formulation=_formulation(plane_stress))
                C = C.get_stiffness(dim)
                expected = np.broadcast_to(ref, (*np.shape(field), *ref.shape))
                assert rel_error(C, expected) <= 1e-12


def test_elastic__material_c_is_c_in_the_material_frame(subtests):
    for law in (TransverselyIsotropic, Orthotropic):
        with subtests.test(law=law.__name__):
            material = _law(law, "out-of-plane")
            aligned = _law(law)

            assert (
                rel_error(material._get_material_c(), aligned.get_stiffness(3)) <= 1e-12
            )


def test_elastic_s_is_the_inverse_of_c(subtests):
    for dim, plane_stress in HYPOTHESES:
        with subtests.test(dim=dim, plane_stress=plane_stress):
            material = _law(Orthotropic, "out-of-plane", plane_stress)
            C, S = material.get_stiffness(dim), material.get_compliance(dim)
            assert rel_error(C @ S, np.eye(C.shape[-1])) <= 1e-12


def test_elastic_compute_sigma_is_c_epsilon(subtests):
    for dim in (2, 3):
        with subtests.test(dim=dim):
            affine = affine_kinematics(dim)
            material = Isotropic()
            sigma = material.compute_sigma(affine.kinematics)
            expected = np.broadcast_to(
                material.get_stiffness(dim) @ affine.epsilon, sigma.shape
            )
            assert rel_error(sigma, expected) <= 1e-12


def test_elastic_compute_psi_is_half_sigma_epsilon(subtests):
    for dim in (2, 3):
        with subtests.test(dim=dim):
            affine = affine_kinematics(dim)
            material = Isotropic()
            psi = material.compute_psi(affine.kinematics)
            C = material.get_stiffness(dim)
            expected = 0.5 * affine.epsilon @ C @ affine.epsilon
            assert rel_error(psi, np.full(psi.shape, expected)) <= 1e-12


def test_elastic__unit_axes_are_an_orthonormal_right_handed_frame():
    axis1, axis2 = _axes("(Ne,3)")
    e1, e2, e3 = TransverselyIsotropic(
        **TI, axis_l=3 * axis1, axis_t=axis2
    )._get_unit_axes()

    assert e1.shape == (NE, 1, 3)
    assert rel_error(np.asarray(e1)[:, 0], axis1) <= 1e-12
    assert rel_error(np.einsum("...i,...i", e1, e2), 0.0, 1.0) <= 1e-12
    assert rel_error(e3, np.cross(e1, e2), 1.0) <= 1e-12


def test_elastic__walpole_rejects_moduli_that_do_not_sum_to_c():
    material = _law(TransverselyIsotropic)
    ci, Ei = material.compute_walpole_decomposition()

    assert (
        rel_error(
            np.tensordot(*material._compute_walpole(list(ci), list(Ei)), axes=1),
            material.get_stiffness(3),
        )
        <= 1e-12
    )
    with pytest.raises(AssertionError):
        material._compute_walpole(list(2 * ci), list(Ei))


E_V = 210000.0, 0.3


def test_isotropic_get_lambda_is_the_closed_form():
    E, v = E_V
    assert np.isclose(Isotropic(E, v).get_lambda(), E * v / ((1 + v) * (1 - 2 * v)))


def test_isotropic_get_mu_is_the_closed_form():
    E, v = E_V
    assert np.isclose(Isotropic(E, v).get_mu(), E / (2 * (1 + v)))


def test_isotropic_get_bulk_is_the_closed_form():
    E, v = E_V
    assert np.isclose(Isotropic(E, v).get_bulk(), E / (3 * (1 - 2 * v)))


def test_isotropic_get_lambda_and_bulk_are_3d_under_both_formulations(subtests):
    E, v = E_V
    lmbda = E * v / ((1 + v) * (1 - 2 * v))
    for formulation in (PlaneStrain(), PlaneStress()):
        with subtests.test(formulation=type(formulation).__name__):
            material = Isotropic(E, v, formulation=formulation)

            assert np.isclose(material.get_lambda(), lmbda)
            assert np.isclose(material.get_bulk(), E / (3 * (1 - 2 * v)))
            assert np.isclose(material.get_bulk(), lmbda + 2 * material.get_mu() / 3)


def test_transversely_isotropic_gt_and_kt_are_the_closed_forms():
    El, Et, vl, vt = (TI[k] for k in ("El", "Et", "vl", "vt"))
    ti = TransverselyIsotropic(**TI)

    assert np.isclose(ti.Gt, Et / (2 * (1 + vt)))
    assert np.isclose(ti.kt, El * Et / (2 * (1 - vt) * El - 4 * vl**2 * Et))


def test_transversely_isotropic_kt_is_the_plane_strain_bulk_of_the_transverse_plane():
    """Isotropic moduli: kt = lambda + mu."""
    iso = Isotropic()
    E, v = iso.E, iso.v
    ti = TransverselyIsotropic(El=E, Et=E, Gl=iso.get_mu(), vl=v, vt=v)

    assert np.isclose(ti.kt, iso.get_lambda() + iso.get_mu())


def test_anisotropic_set_c_replaces_the_stiffness():
    C = Isotropic().get_stiffness(3)
    aniso = Anisotropic(C, False)
    aniso.get_stiffness(3)
    aniso.set_c(2 * C, False)

    assert rel_error(aniso.get_stiffness(3), 2 * C) <= 1e-12


def test_anisotropic_set_c_rejects_a_bad_matrix():
    with pytest.raises(ValueError, match="C must be a"):
        Anisotropic(np.eye(4), False)
    with pytest.raises(ValueError, match="symmetric"):
        Anisotropic(np.triu(np.ones((6, 6))), False)


def _c3_epsilon(C3: np.ndarray, epsilon: np.ndarray) -> np.ndarray:
    """C3 (6, 6) or (ne, 6, 6) applied to ε (ne, nq, 6) at every point."""
    C3 = C3 if C3.ndim == 2 else C3[:, np.newaxis]
    return np.einsum("...ij,...j->...i", C3, epsilon)


def _cases_3d(dims=(2, 3)):
    """(id, dim, plane_stress, law of the modulus scale E): `_cases` and a (6, 6) Anisotropic."""
    for name, law, dim, plane_stress, axes in _cases(dims):
        yield name, dim, plane_stress, partial(_law, law, axes, plane_stress)
    for dim in dims:
        for plane_stress in (False, True) if dim == 2 else (False,):

            def anisotropic(E, dim=dim, plane_stress=plane_stress):
                C3 = _law(Orthotropic, "out-of-plane", E=E).get_stiffness(3)
                return Anisotropic(C3, False, formulation=_formulation(plane_stress))

            hypothesis = "stress" if plane_stress else "strain"
            yield f"Anisotropic-{dim}D-{hypothesis}", dim, plane_stress, anisotropic


def test_elastic_compute_sigma_3d_is_c3_compute_epsilon_3d(subtests):
    for name, dim, plane_stress, law in _cases_3d():
        for moduli, E in MODULI.items():
            with subtests.test(case=name, moduli=moduli):
                kinematics = affine_kinematics(dim, NE).kinematics
                material = law(E)

                sigma = np.asarray(material.compute_sigma_3d(kinematics))
                epsilon = np.asarray(material.compute_epsilon_3d(kinematics))

                assert material.has_sigma3d and material.has_epsilon3d
                assert sigma.shape == epsilon.shape == (NE, 4 if dim == 2 else 8, 6)
                expected = _c3_epsilon(material.get_stiffness(3), epsilon)
                assert rel_error(sigma, expected) <= 1e-12


def test_elastic_compute_3d_in_plane_parts_are_the_2d_fields(subtests):
    for name, dim, plane_stress, law in _cases_3d():
        for moduli, E in MODULI.items():
            with subtests.test(case=name, moduli=moduli):
                kinematics = affine_kinematics(dim, NE).kinematics
                material = law(E)

                sigma = material.compute_sigma_3d(kinematics)
                epsilon = material.compute_epsilon_3d(kinematics)

                assert (
                    rel_error(
                        reduce_vector(sigma, dim), material.compute_sigma(kinematics)
                    )
                    <= 1e-12
                )
                assert (
                    rel_error(reduce_vector(epsilon, dim), kinematics.compute_epsilon())
                    <= 1e-12
                )


OUT_OF_PLANE = np.setdiff1d(IDX[3], IDX[2])
"""Kelvin indices of zz, yz, xz."""


def test_elastic_compute_3d_constrained_components_are_zero(subtests):
    for name, dim, plane_stress, law in _cases_3d((2,)):
        for moduli, E in MODULI.items():
            with subtests.test(case=name, moduli=moduli):
                kinematics = affine_kinematics(dim, NE).kinematics
                material = law(E)

                if plane_stress:
                    constrained = material.compute_sigma_3d(kinematics)
                else:
                    constrained = material.compute_epsilon_3d(kinematics)

                assert not np.any(np.asarray(constrained)[..., OUT_OF_PLANE])


def test_elastic_plane_stress_out_of_plane_axes_shear_the_thickness():
    """Monoclinic in the plane: γyz, γxz ≠ 0 while σyz = σxz = 0."""
    kinematics = affine_kinematics(2, NE).kinematics
    material = _law(Orthotropic, "out-of-plane", True)

    epsilon = np.asarray(material.compute_epsilon_3d(kinematics))

    assert np.abs(epsilon[..., [3, 4]]).min() > 1e-3 * np.abs(epsilon).max()


def test_isotropic_plane_strain_sigma_zz_is_nu_trace():
    kinematics = affine_kinematics(2).kinematics
    material = Isotropic(v=0.3)

    sigma = np.asarray(material.compute_sigma_3d(kinematics))

    expected = material.v * (sigma[..., 0] + sigma[..., 1])
    assert rel_error(sigma[..., 2], expected) <= 1e-12


def test_isotropic_plane_stress_epsilon_zz_is_the_textbook_one():
    kinematics = affine_kinematics(2).kinematics
    material = Isotropic(v=0.3, formulation=PlaneStress())

    epsilon = np.asarray(material.compute_epsilon_3d(kinematics))

    v = material.v
    expected = -v / (1 - v) * (epsilon[..., 0] + epsilon[..., 1])
    assert rel_error(epsilon[..., 2], expected) <= 1e-12


def test_anisotropic_3x3_c_has_no_3d_stress():
    kinematics = affine_kinematics(2).kinematics
    material = Anisotropic(Isotropic().get_stiffness(2), False)

    assert not material.has_sigma3d
    with pytest.raises(ValueError, match="3D"):
        material.compute_sigma_3d(kinematics)
    assert material.has_epsilon3d
    epsilon = material.compute_epsilon_3d(kinematics)
    assert not np.any(np.asarray(epsilon)[..., OUT_OF_PLANE])


def _every_law():
    return {
        "Isotropic": lambda **kw: Isotropic(**kw),
        "TransverselyIsotropic": lambda **kw: TransverselyIsotropic(**TI, **kw),
        "Orthotropic": lambda **kw: Orthotropic(
            11580, 800, 500, 200, 450, 400, 0.3, 0.02, 0.03, **kw
        ),
        "Anisotropic": lambda **kw: Anisotropic(
            Isotropic().get_stiffness(3), False, **kw
        ),
    }


def test_elastic_formulation_defaults_to_a_new_plane_strain_per_law(subtests):
    for name, law in _every_law().items():
        with subtests.test(law=name):
            a, b = law(), law()
            assert type(a.formulation) is PlaneStrain
            assert a.formulation.thickness == 1.0
            assert a.formulation is not b.formulation
            a.formulation.thickness = 5
            assert b.formulation.thickness == 1.0


def test_elastic_formulation_is_ignored_in_3d(subtests):
    for name, law in _every_law().items():
        with subtests.test(law=name):
            strain = law(formulation=PlaneStrain())
            stress = law(formulation=PlaneStress(thickness=10))
            assert rel_error(strain.get_stiffness(3), stress.get_stiffness(3)) <= 1e-12
            assert (
                rel_error(strain.get_compliance(3), stress.get_compliance(3)) <= 1e-12
            )


def test_elastic_2d_matrices_are_the_formulation_reductions(subtests):
    for name, law in _every_law().items():
        for formulation in (PlaneStrain(), PlaneStress()):
            with subtests.test(law=name, formulation=type(formulation).__name__):
                material = law(formulation=formulation)
                C3 = material.get_stiffness(3)
                S3 = material.get_compliance(3)
                assert (
                    rel_error(
                        material.get_stiffness(2), formulation.reduce_stiffness(C3)
                    )
                    <= 1e-12
                )
                assert (
                    rel_error(
                        material.get_compliance(2), formulation.reduce_compliance(S3)
                    )
                    <= 1e-12
                )


def test_elastic_get_stiffness_rejects_any_other_dim(subtests):
    for name, law in _every_law().items():
        for dim in (0, 1, 4):
            with subtests.test(law=name, dim=dim):
                with pytest.raises(ValueError, match="dim"):
                    law().get_stiffness(dim)
                with pytest.raises(ValueError, match="dim"):
                    law().get_compliance(dim)


def test_elastic_a_bare_planar_raises(subtests):
    for name, law in _every_law().items():
        with subtests.test(law=name):
            with pytest.raises(TypeError, match="Planar"):
                law(formulation=Planar())


def test_elastic_removed_keywords_raise(subtests):
    for name, law in _every_law().items():
        for keyword, value in (("plane_stress", True), ("thickness", 2.0), ("dim", 2)):
            with subtests.test(law=name, keyword=keyword):
                with pytest.raises(TypeError):
                    law(**{keyword: value})
    with pytest.raises(TypeError):
        Isotropic(2, 210e3, 0.3)  # dim as a leading positional argument


def test_elastic_thickness_is_the_formulation_thickness_and_read_only(subtests):
    for name, law in _every_law().items():
        with subtests.test(law=name):
            material = law(formulation=PlaneStress(thickness=4))
            assert material.thickness == 4
            material.formulation.thickness = 6
            assert material.thickness == 6
            with pytest.raises(AttributeError):
                material.thickness = 2.0


def test_elastic_a_formulation_change_requests_an_update(subtests):
    for name, law in _every_law().items():
        with subtests.test(law=name):
            material = law()
            material.request_update(False)
            material.formulation.thickness = 2
            assert material.needs_update

            material.request_update(False)
            old = material.formulation
            material.formulation = PlaneStress()
            assert material.needs_update

            # the old formulation no longer notifies the law
            material.request_update(False)
            old.thickness = 7
            assert not material.needs_update


def test_elastic_a_swap_changes_the_2d_matrices():
    material = Isotropic()
    plane_strain = material.get_stiffness(2)
    material.formulation = PlaneStress()
    plane_stress = material.get_stiffness(2)

    assert (
        rel_error(plane_stress, Isotropic(formulation=PlaneStress()).get_stiffness(2))
        <= 1e-12
    )
    assert rel_error(plane_strain, plane_stress) > 1e-3


def test_elastic_a_formulation_shared_by_two_laws_updates_both():
    shared = PlaneStress()
    a, b = (
        Isotropic(formulation=shared),
        Orthotropic(
            11580, 800, 500, 200, 450, 400, 0.3, 0.02, 0.03, formulation=shared
        ),
    )
    a.request_update(False)
    b.request_update(False)

    shared.thickness = 3

    assert a.needs_update and b.needs_update


def test_elastic_str_shows_the_formulation_and_its_thickness():
    text = str(Isotropic(formulation=PlaneStress(thickness=10)))
    assert "PlaneStress" in text
    assert "thickness = 10" in text

# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.


import numpy as np
import pytest

from easyfea.fem._kelvin_mandel import IDX, reduce_matrix, reduce_vector
from easyfea.models.mechanics import apply_pmat, get_pmat
from easyfea.models.mechanics.elastic import (
    Anisotropic,
    Isotropic,
    Orthotropic,
    TransverselyIsotropic,
    _Elastic,
)

from tests._checks import rel_error
from tests.models.mechanics.elastic._checks import kelvin_of, voigt_scale

from .conftest import NE, TI

TOL = 1e-12
SHAPES = [(), (11,), (11, 4)]
HYPOTHESES = [(2, False), (2, True), (3, False)]
"""(dim, plane_stress) of every hypothesis."""
MODULI = {"uniform": 1.0, "(Ne,)": np.linspace(1, 2, NE)}
OUT_OF_PLANE = np.setdiff1d(IDX[3], IDX[2])
"""Kelvin indices of zz, yz, xz."""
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
_a = np.deg2rad(30)
ALIGNED = (np.array([1, 0, 0]), np.array([0, 1, 0]))
ROTATED = (
    np.array([np.cos(_a), np.sin(_a), 0]),
    np.array([-np.sin(_a), np.cos(_a), 0]),
)


def test__Elastic(every_law, elastic_law, subtests):
    for name, law in every_law.items():
        with subtests.test("is_plane_strain defaults to True", law=name):
            assert law().is_plane_strain is True
        for value in (1, None, "True", np.True_):
            with subtests.test("is_plane_strain must be a bool", law=name, value=value):
                with pytest.raises(AssertionError, match="boolean"):
                    law(is_plane_strain=value)
        for keyword, value in (
            ("plane_stress", True),
            ("thickness", 2.0),
            ("dim", 2),
            ("formulation", None),
        ):
            with subtests.test("removed keywords raise", law=name, keyword=keyword):
                with pytest.raises(TypeError):
                    law(**{keyword: value})
        with subtests.test("a change of is_plane_strain requests an update", law=name):
            material = law()
            material.request_update(False)
            material.is_plane_strain = False
            assert material.needs_update
            material.request_update(False)
            with pytest.raises(AssertionError):
                material.is_plane_strain = 0  # type: ignore[assignment]
            assert not material.needs_update
            assert material.is_plane_strain is False
    with subtests.test("no leading dim: E and v are the positionals"):
        law = Isotropic(210e3, 0.3)
        assert law.E == 210e3 and law.v == 0.3
    for name, make in {
        "Isotropic": lambda E: Isotropic(E=E, v=0.3),
        "TransverselyIsotropic": lambda E: TransverselyIsotropic(
            El=E, Et=800, Gl=500, vl=0.3, vt=0.4
        ),
        "Orthotropic": lambda E: Orthotropic(
            E, 800, 500, 200, 300, 400, 0.3, 0.25, 0.4
        ),
    }.items():
        for shape in SHAPES:
            with subtests.test(
                "str prints a field as its shape and range", law=name, shape=shape
            ):
                expected = (
                    "2.1e+05" if shape == () else f"{shape} in [2.1e+05, 2.1e+05]"
                )
                assert f"= {expected}\n" in str(make(np.full(shape, 210e3)))
    with subtests.test("Orthotropic str prints both axes"):
        material = Orthotropic(
            1, 2, 3, 4, 5, 6, 0.1, 0.2, 0.3, axis_1=(1, 0, 0), axis_2=(0, 1, 0)
        )
        assert "axis_2 = [0. 1. 0.]" in str(material)


def test__Elastic_list_available_laws():
    assert _Elastic.list_available_laws() == [
        Isotropic,
        TransverselyIsotropic,
        Orthotropic,
        Anisotropic,
    ]


def test__Elastic__get_local_stiffness(every_law, elastic_law, subtests):
    for name, law in every_law.items():
        with subtests.test("is a 6 x 6 Kelvin matrix", law=name):
            assert law()._get_local_stiffness().shape == (6, 6)
    for law in (TransverselyIsotropic, Orthotropic):
        with subtests.test("is C in the material frame", law=law.__name__):
            local = elastic_law(law, "out-of-plane")._get_local_stiffness()
            assert rel_error(local, elastic_law(law).get_stiffness(3)) <= TOL


def test__Elastic_get_stiffness(every_law, elastic_law, elastic_cases, subtests):
    w3, w2 = voigt_scale(3), voigt_scale(2)
    for name, law, dim, plane_stress, axes in elastic_cases():
        for moduli, E in MODULI.items():
            with subtests.test(
                "3D rebuilds the law as Anisotropic", case=name, moduli=moduli
            ):
                material = elastic_law(law, axes, plane_stress, E)
                aniso = Anisotropic(
                    material.get_stiffness(3) / np.outer(w3, w3),
                    True,
                    is_plane_strain=not plane_stress,
                )
                assert (
                    rel_error(aniso.get_stiffness(dim), material.get_stiffness(dim))
                    <= TOL
                )
                assert (
                    rel_error(aniso.get_compliance(dim), material.get_compliance(dim))
                    <= TOL
                )
    for name, law, dim, plane_stress, axes in elastic_cases((2,)):
        for moduli, E in MODULI.items():
            with subtests.test(
                "2D rebuilds the law as Anisotropic", case=name, moduli=moduli
            ):
                material = elastic_law(law, axes, plane_stress, E)
                aniso = Anisotropic(material.get_stiffness(2) / np.outer(w2, w2), True)
                assert (
                    rel_error(aniso.get_stiffness(2), material.get_stiffness(2)) <= TOL
                )
                assert (
                    rel_error(aniso.get_compliance(2), material.get_compliance(2))
                    <= TOL
                )
    for name, law in every_law.items():
        with subtests.test("is_plane_strain is ignored in 3D", law=name):
            strain, stress = law(is_plane_strain=True), law(is_plane_strain=False)
            assert rel_error(strain.get_stiffness(3), stress.get_stiffness(3)) <= TOL
        with subtests.test("2D is the plane strain reduction", law=name):
            material = law(is_plane_strain=True)
            C2 = reduce_matrix(material.get_stiffness(3), 2)  # εzz = 0
            assert rel_error(material.get_stiffness(2), C2) <= TOL
        with subtests.test("2D is the plane stress reduction", law=name):
            material = law(is_plane_strain=False)
            S2 = reduce_matrix(material.get_compliance(3), 2)  # σzz = 0
            assert rel_error(material.get_stiffness(2), np.linalg.inv(S2)) <= 1e-10
        for dim in (0, 1, 4):
            with subtests.test("rejects any other dim", law=name, dim=dim):
                with pytest.raises(ValueError, match="dim"):
                    law().get_stiffness(dim)
    with subtests.test("a swap of is_plane_strain changes the 2D matrices"):
        material = Isotropic()
        plane_strain = material.get_stiffness(2)
        material.is_plane_strain = False
        plane_stress = material.get_stiffness(2)
        assert (
            rel_error(plane_stress, Isotropic(is_plane_strain=False).get_stiffness(2))
            <= TOL
        )
        assert rel_error(plane_strain, plane_stress) > 1e-3
    with subtests.test("a 6x6 Anisotropic takes plane stress in 2D"):
        aniso = Anisotropic(Isotropic().get_stiffness(3), False)
        assert rel_error(aniso.get_stiffness(2), Isotropic().get_stiffness(2)) <= TOL
        aniso.is_plane_strain = False
        stress = Isotropic(is_plane_strain=False).get_stiffness(2)
        assert rel_error(aniso.get_stiffness(2), stress) <= TOL
    with subtests.test("a 3x3 Anisotropic is 2D only"):
        C = Isotropic().get_stiffness(2)
        aniso = Anisotropic(C, False)
        assert rel_error(aniso.get_stiffness(2), C) <= TOL
        assert aniso.get_compliance(2).shape == (3, 3)
        with pytest.raises(ValueError, match="2D"):
            aniso.get_stiffness(3)
        aniso.is_plane_strain = False
        with pytest.raises(ValueError, match="plane stress"):
            aniso.get_stiffness(2)
        aniso.is_plane_strain = True
        assert rel_error(aniso.get_stiffness(2), C) <= TOL


def test__Elastic_get_compliance(every_law, elastic_law, subtests):
    for dim, plane_stress in HYPOTHESES:
        with subtests.test(
            "is the inverse of the stiffness", dim=dim, plane_stress=plane_stress
        ):
            material = elastic_law(Orthotropic, "out-of-plane", plane_stress)
            C, S = material.get_stiffness(dim), material.get_compliance(dim)
            assert rel_error(C @ S, np.eye(C.shape[-1])) <= TOL
    for name, law in every_law.items():
        with subtests.test("2D is the plane stress reduction", law=name):
            material = law(is_plane_strain=False)
            S2 = reduce_matrix(material.get_compliance(3), 2)
            assert rel_error(material.get_compliance(2), S2) <= TOL
        with subtests.test("2D is the inverse of the plane strain stiffness", law=name):
            material = law(is_plane_strain=True)
            C2 = reduce_matrix(material.get_stiffness(3), 2)
            assert rel_error(material.get_compliance(2), np.linalg.inv(C2)) <= 1e-10
        for dim in (0, 1, 4):
            with subtests.test("rejects any other dim", law=name, dim=dim):
                with pytest.raises(ValueError, match="dim"):
                    law().get_compliance(dim)


def test__Elastic_is_heterogeneous(every_law, elastic_law, subtests):
    for name, law in every_law.items():
        with subtests.test("uniform moduli", law=name):
            assert law().is_heterogeneous is False
    for law in (Isotropic, TransverselyIsotropic, Orthotropic):
        with subtests.test("a field modulus", law=law.__name__):
            assert elastic_law(law, E=np.linspace(1, 2, NE)).is_heterogeneous is True
    with subtests.test("per-element axes alone don't: C is local to the frame"):
        assert elastic_law(TransverselyIsotropic, "(Ne,3)").is_heterogeneous is False


def test__Elastic_compute_sigma(affine_kinematics, subtests):
    for dim in (2, 3):
        with subtests.test("is C epsilon", dim=dim):
            affine = affine_kinematics(dim)
            material = Isotropic()
            sigma = material.compute_sigma(affine.kinematics)
            expected = np.broadcast_to(
                material.get_stiffness(dim) @ affine.epsilon, sigma.shape
            )
            assert rel_error(sigma, expected) <= TOL


def test__Elastic_compute_psi(affine_kinematics, subtests):
    for dim in (2, 3):
        with subtests.test("is half sigma epsilon", dim=dim):
            affine = affine_kinematics(dim)
            material = Isotropic()
            psi = material.compute_psi(affine.kinematics)
            C = material.get_stiffness(dim)
            expected = 0.5 * affine.epsilon @ C @ affine.epsilon
            assert rel_error(psi, np.full(psi.shape, expected)) <= TOL


def test__Elastic_has_sigma3d(every_law, subtests):
    for name, law in every_law.items():
        with subtests.test("defined except for a 2D-only C", law=name):
            assert law().has_sigma3d is True
    with subtests.test("a 3x3 Anisotropic has none"):
        assert Anisotropic(Isotropic().get_stiffness(2), False).has_sigma3d is False


def test__Elastic_has_epsilon3d(every_law, subtests):
    for name, law in every_law.items():
        with subtests.test("always", law=name):
            assert law().has_epsilon3d is True
    with subtests.test("a 3x3 Anisotropic too"):
        assert Anisotropic(Isotropic().get_stiffness(2), False).has_epsilon3d is True


def test__Elastic_compute_sigma_3d(
    affine_kinematics, elastic_law, elastic_cases, subtests
):
    for name, law, dim, plane_stress, axes in elastic_cases(anisotropic=True):
        for moduli, E in MODULI.items():
            with subtests.test("is C3 compute_epsilon_3d", case=name, moduli=moduli):
                kinematics = affine_kinematics(dim, NE).kinematics
                material = elastic_law(law, axes, plane_stress, E)
                sigma = np.asarray(material.compute_sigma_3d(kinematics))
                epsilon = np.asarray(material.compute_epsilon_3d(kinematics))
                assert sigma.shape == epsilon.shape == (NE, 4 if dim == 2 else 8, 6)
                C3 = material.get_stiffness(3)
                C3 = C3 if C3.ndim == 2 else C3[:, np.newaxis]
                expected = np.einsum("...ij,...j->...i", C3, epsilon)
                assert rel_error(sigma, expected) <= TOL
            with subtests.test(
                "in-plane part is compute_sigma", case=name, moduli=moduli
            ):
                kinematics = affine_kinematics(dim, NE).kinematics
                material = elastic_law(law, axes, plane_stress, E)
                sigma = material.compute_sigma_3d(kinematics)
                assert (
                    rel_error(
                        reduce_vector(sigma, dim), material.compute_sigma(kinematics)
                    )
                    <= TOL
                )
    for name, law, dim, plane_stress, axes in elastic_cases((2,), anisotropic=True):
        if plane_stress:
            with subtests.test("the constrained components are zero", case=name):
                kinematics = affine_kinematics(dim, NE).kinematics
                material = elastic_law(law, axes, plane_stress)
                constrained = material.compute_sigma_3d(kinematics)
                assert not np.any(np.asarray(constrained)[..., OUT_OF_PLANE])
    with subtests.test("isotropic plane strain: σzz is ν tr σ"):
        kinematics = affine_kinematics(2).kinematics
        material = Isotropic(v=0.3)
        sigma = np.asarray(material.compute_sigma_3d(kinematics))
        expected = material.v * (sigma[..., 0] + sigma[..., 1])
        assert rel_error(sigma[..., 2], expected) <= TOL
    with subtests.test("a 3x3 Anisotropic refuses it"):
        kinematics = affine_kinematics(2).kinematics
        material = Anisotropic(Isotropic().get_stiffness(2), False)
        with pytest.raises(ValueError, match="3D"):
            material.compute_sigma_3d(kinematics)


def test__Elastic_compute_epsilon_3d(
    affine_kinematics, elastic_law, elastic_cases, subtests
):
    for name, law, dim, plane_stress, axes in elastic_cases(anisotropic=True):
        for moduli, E in MODULI.items():
            with subtests.test(
                "in-plane part is the 2D strain", case=name, moduli=moduli
            ):
                kinematics = affine_kinematics(dim, NE).kinematics
                material = elastic_law(law, axes, plane_stress, E)
                epsilon = material.compute_epsilon_3d(kinematics)
                assert (
                    rel_error(reduce_vector(epsilon, dim), kinematics.compute_epsilon())
                    <= TOL
                )
    for name, law, dim, plane_stress, axes in elastic_cases((2,), anisotropic=True):
        if not plane_stress:
            with subtests.test("the constrained components are zero", case=name):
                kinematics = affine_kinematics(dim, NE).kinematics
                material = elastic_law(law, axes, plane_stress)
                constrained = material.compute_epsilon_3d(kinematics)
                assert not np.any(np.asarray(constrained)[..., OUT_OF_PLANE])
    with subtests.test("plane stress: out-of-plane axes shear the thickness"):
        # monoclinic in the plane: γyz, γxz ≠ 0 while σyz = σxz = 0
        kinematics = affine_kinematics(2, NE).kinematics
        material = elastic_law(Orthotropic, "out-of-plane", True)
        epsilon = np.asarray(material.compute_epsilon_3d(kinematics))
        assert np.abs(epsilon[..., [3, 4]]).min() > 1e-3 * np.abs(epsilon).max()
    with subtests.test("isotropic plane stress: εzz is the textbook one"):
        kinematics = affine_kinematics(2).kinematics
        material = Isotropic(v=0.3, is_plane_strain=False)
        epsilon = np.asarray(material.compute_epsilon_3d(kinematics))
        v = material.v
        expected = -v / (1 - v) * (epsilon[..., 0] + epsilon[..., 1])
        assert rel_error(epsilon[..., 2], expected) <= TOL
    with subtests.test("a 3x3 Anisotropic has no εzz constraint"):
        kinematics = affine_kinematics(2).kinematics
        material = Anisotropic(Isotropic().get_stiffness(2), False)
        epsilon = material.compute_epsilon_3d(kinematics)
        assert not np.any(np.asarray(epsilon)[..., OUT_OF_PLANE])


def test__Elastic_compute_walpole_decomposition(elastic_law, subtests):
    for law in (TransverselyIsotropic, Orthotropic):
        with subtests.test("sums to C at every point", law=law.__name__):
            material = elastic_law(law, "(Ne,3)")
            ci, Ei = material.compute_walpole_decomposition()
            assert Ei.shape == (len(ci), NE, 6, 6)
            C = material.get_stiffness(3)
            assert rel_error(np.einsum("k,k...->...", ci, Ei), C) <= TOL
        with subtests.test("heterogeneous moduli", law=law.__name__):
            material = elastic_law(law, E=np.linspace(1, 2, NE))
            ci, Ei = material.compute_walpole_decomposition()
            assert (
                rel_error(np.tensordot(ci, Ei, axes=(0, 0)), material.get_stiffness(3))
                <= TOL
            )


def test__Elastic_get_sqrt_stiffness_compliance(subtests):
    # whatever the leading axes of C, (11, 4) being properties per quadrature point
    for shape in SHAPES:
        with subtests.test("square back", shape=shape):
            n = int(np.prod(shape))
            E = 210e9 if shape == () else np.linspace(200e9, 220e9, n).reshape(shape)
            material = Isotropic(E=E, v=0.3)
            sqrtC, sqrtS = material.get_sqrt_stiffness_compliance(3)
            C, S = material.get_stiffness(3), material.get_compliance(3)
            assert sqrtC.shape == shape + (6, 6)
            assert np.linalg.norm(sqrtC @ sqrtC - C) / np.linalg.norm(C) < TOL
            assert np.linalg.norm(sqrtS @ sqrtS - S) / np.linalg.norm(S) < TOL
            assert np.linalg.norm(sqrtC @ sqrtS - np.eye(6)) < TOL


def test__Elastic__get_axes(every_law, subtests):
    for name in ("Isotropic", "Anisotropic"):
        with subtests.test("x and y by default", law=name):
            axis1, axis2 = every_law[name]()._get_axes()
            assert np.array_equal(axis1, [1, 0, 0]) and np.array_equal(axis2, [0, 1, 0])


def test__Elastic__get_unit_axes(axes_of, subtests):
    with subtests.test("x, y and z by default"):
        e1, e2, e3 = Isotropic()._get_unit_axes()
        assert np.array_equal(e3, [0, 0, 1])
    with subtests.test("an orthonormal right-handed frame"):
        axis1, axis2 = axes_of("(Ne,3)")
        e1, e2, e3 = TransverselyIsotropic(
            **TI, axis_l=3 * axis1, axis_t=axis2
        )._get_unit_axes()
        assert e1.shape == (NE, 1, 3)
        assert rel_error(np.asarray(e1)[:, 0], axis1) <= TOL
        assert rel_error(np.einsum("...i,...i", e1, e2), 0.0, 1.0) <= TOL
        assert rel_error(e3, np.cross(e1, e2), 1.0) <= TOL


def test__Elastic__compute_walpole(elastic_law, subtests):
    material = elastic_law(TransverselyIsotropic)
    ci, Ei = material.compute_walpole_decomposition()
    with subtests.test("sums to C"):
        ci_, Ei_ = material._compute_walpole(list(ci), list(Ei))
        assert (
            rel_error(np.tensordot(ci_, Ei_, axes=1), material.get_stiffness(3)) <= TOL
        )
    with subtests.test("rejects moduli that do not sum to C"):
        with pytest.raises(AssertionError):
            material._compute_walpole(list(2 * ci), list(Ei))


def test_Isotropic(subtests):
    with subtests.test("C is the closed form"):
        E, v = 210000.0, 0.3
        l3, mu = E * v / ((1 + v) * (1 - 2 * v)), E / (2 * (1 + v))
        for dim, plane_stress in HYPOTHESES:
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
                C = Isotropic(field, v, is_plane_strain=not plane_stress).get_stiffness(
                    dim
                )
                expected = np.broadcast_to(ref, (*np.shape(field), *ref.shape))
                assert rel_error(C, expected) <= TOL


def test_Isotropic_get_lambda(subtests):
    E, v = 210000.0, 0.3
    with subtests.test("is the closed form"):
        assert np.isclose(Isotropic(E, v).get_lambda(), E * v / ((1 + v) * (1 - 2 * v)))
    for is_plane_strain in (True, False):
        with subtests.test(
            "is 3D under both plane hypotheses", is_plane_strain=is_plane_strain
        ):
            material = Isotropic(E, v, is_plane_strain=is_plane_strain)
            assert np.isclose(material.get_lambda(), E * v / ((1 + v) * (1 - 2 * v)))


def test_Isotropic_get_mu():
    E, v = 210000.0, 0.3
    assert np.isclose(Isotropic(E, v).get_mu(), E / (2 * (1 + v)))


def test_Isotropic_get_bulk(subtests):
    E, v = 210000.0, 0.3
    with subtests.test("is the closed form"):
        assert np.isclose(Isotropic(E, v).get_bulk(), E / (3 * (1 - 2 * v)))
    for is_plane_strain in (True, False):
        with subtests.test(
            "is lambda + 2 mu / 3 under both plane hypotheses",
            is_plane_strain=is_plane_strain,
        ):
            material = Isotropic(E, v, is_plane_strain=is_plane_strain)
            assert np.isclose(
                material.get_bulk(), material.get_lambda() + 2 * material.get_mu() / 3
            )


def test_Isotropic__get_local_stiffness():
    material = Isotropic(210e3, 0.3)
    assert rel_error(material._get_local_stiffness(), material.get_stiffness(3)) <= TOL


def test_Isotropic_compute_walpole_decomposition():
    material = Isotropic(210e3, 0.3)
    ci, Ei = material.compute_walpole_decomposition()
    assert (
        rel_error(np.tensordot(ci, Ei, axes=(0, 0)), material.get_stiffness(3)) <= TOL
    )


def test_TransverselyIsotropic(axes_of, subtests):
    def along_x(m):
        return [
            [m.El + 4 * m.vl**2 * m.kt, 2 * m.kt * m.vl, 0],
            [2 * m.kt * m.vl, m.kt + m.Gt, 0],
            [0, 0, 2 * m.Gl],
        ]

    def along_y(m):
        return [
            [m.kt + m.Gt, 2 * m.kt * m.vl, 0],
            [2 * m.kt * m.vl, m.El + 4 * m.vl**2 * m.kt, 0],
            [0, 0, 2 * m.Gl],
        ]

    def out_of_plane(m):
        return [
            [m.kt + m.Gt, m.kt - m.Gt, 0],
            [m.kt - m.Gt, m.kt + m.Gt, 0],
            [0, 0, 2 * m.Gt],
        ]

    for axis_l, axis_t, closed_form in [
        ([1, 0, 0], [0, 1, 0], along_x),
        ([0, 1, 0], [1, 0, 0], along_y),
        ([0, 0, 1], [1, 0, 0], out_of_plane),
    ]:
        with subtests.test(
            "plane strain C is the closed form", closed_form=closed_form.__name__
        ):
            material = TransverselyIsotropic(**TI, axis_l=axis_l, axis_t=axis_t)
            expected = np.array(closed_form(material))
            assert rel_error(material.get_stiffness(2), expected) <= TOL
    E, v = 210e3, 0.3
    for dim, plane_stress in HYPOTHESES:
        iso = Isotropic(E=E, v=v, is_plane_strain=not plane_stress)
        for axes in ("none", "in-plane", "out-of-plane", "(Ne,3)"):
            with subtests.test(
                "isotropic moduli are isotropic under any axes",
                dim=dim,
                plane_stress=plane_stress,
                axes=axes,
            ):
                axis_l, axis_t = axes_of(axes)
                ti = TransverselyIsotropic(
                    El=E,
                    Et=E,
                    Gl=E / (2 * (1 + v)),
                    vl=v,
                    vt=v,
                    axis_l=axis_l,
                    axis_t=axis_t,
                    is_plane_strain=not plane_stress,
                )
                ti_C = ti.get_stiffness(dim)
                assert (
                    rel_error(ti_C, np.broadcast_to(iso.get_stiffness(dim), ti_C.shape))
                    <= TOL
                )
    with subtests.test("axes of different shapes raise"):
        axis1, axis2 = axes_of("(Ne,3)")
        with pytest.raises(ValueError, match="shape"):
            TransverselyIsotropic(**TI, axis_l=axis1[0], axis_t=axis2).get_stiffness(3)
    with subtests.test("axes per quadrature point"):
        axis1, axis2 = axes_of("(Ne,3)")
        nq = 3
        axis1_p, axis2_p = [np.repeat(a[:, np.newaxis], nq, 1) for a in (axis1, axis2)]
        ti = TransverselyIsotropic(**TI, axis_l=axis1, axis_t=axis2)
        ti_p = TransverselyIsotropic(**TI, axis_l=axis1_p, axis_t=axis2_p)
        C = np.repeat(ti.get_stiffness(3)[:, np.newaxis], nq, 1)
        assert rel_error(ti_p.get_stiffness(3), C) <= TOL
    with subtests.test("axes not perpendicular raise"):
        with pytest.raises(ValueError, match="perpendicular"):
            TransverselyIsotropic(
                **TI, axis_l=(1, 0, 0), axis_t=(1, 1, 0)
            ).get_stiffness(3)
    with subtests.test("setting an axis updates C"):
        ti = TransverselyIsotropic(**TI)
        ti_r = TransverselyIsotropic(**TI, axis_l=(0, 1, 0), axis_t=(1, 0, 0))
        ti.get_stiffness(3)
        ti.axis_l, ti.axis_t = np.array([0.0, 1, 0]), np.array([1.0, 0, 0])
        assert rel_error(ti.get_stiffness(3), ti_r.get_stiffness(3)) <= TOL
    with subtests.test("Orthotropic with TI moduli is TI"):
        El, Et, Gl, vl, vt = (TI[k] for k in ("El", "Et", "Gl", "vl", "vt"))
        for dim, axis_l, axis_t in [
            (3, [1, 0, 0], [0, 1, 0]),
            (2, [0, 1, 0], [1, 0, 0]),
        ]:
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
            assert rel_error(ortho.get_stiffness(dim), ti.get_stiffness(dim)) <= TOL
            assert rel_error(ortho.get_compliance(dim), ti.get_compliance(dim)) <= TOL


def test_TransverselyIsotropic_Gt():
    ti = TransverselyIsotropic(**TI)
    assert np.isclose(ti.Gt, TI["Et"] / (2 * (1 + TI["vt"])))


def test_TransverselyIsotropic_kt(subtests):
    with subtests.test("is the closed form"):
        El, Et, vl, vt = (TI[k] for k in ("El", "Et", "vl", "vt"))
        ti = TransverselyIsotropic(**TI)
        assert np.isclose(ti.kt, El * Et / (2 * (1 - vt) * El - 4 * vl**2 * Et))
    with subtests.test("is the plane strain bulk of the transverse plane"):
        iso = Isotropic()
        ti = TransverselyIsotropic(
            El=iso.E, Et=iso.E, Gl=iso.get_mu(), vl=iso.v, vt=iso.v
        )
        assert np.isclose(ti.kt, iso.get_lambda() + iso.get_mu())


def test_TransverselyIsotropic__get_axes(axes_of):
    axis1, axis2 = axes_of("out-of-plane")
    ti = TransverselyIsotropic(**TI, axis_l=axis1, axis_t=axis2)
    assert np.allclose(ti._get_axes()[0], axis1) and np.allclose(
        ti._get_axes()[1], axis2
    )


def test_TransverselyIsotropic__get_local_stiffness(elastic_law):
    local = elastic_law(TransverselyIsotropic, "out-of-plane")._get_local_stiffness()
    assert rel_error(local, elastic_law(TransverselyIsotropic).get_stiffness(3)) <= TOL


def test_TransverselyIsotropic_compute_walpole_decomposition(elastic_law):
    material = elastic_law(TransverselyIsotropic, "out-of-plane")
    ci, Ei = material.compute_walpole_decomposition()
    assert (
        rel_error(np.tensordot(ci, Ei, axes=(0, 0)), material.get_stiffness(3)) <= TOL
    )


def test_Orthotropic(subtests):
    with subtests.test("equal moduli is isotropic"):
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
        assert rel_error(ortho.get_compliance(3), isot.get_compliance(3)) <= TOL
    with subtests.test("bounds raise"):
        material = Orthotropic(1, 100, 1, 1, 1, 1, 0.3, 0.3, 0.3)
        with pytest.raises(ValueError, match="v12"):
            material.get_stiffness(3)


def test_Orthotropic__get_axes(axes_of):
    axis1, axis2 = axes_of("out-of-plane")
    ortho = Orthotropic(1, 2, 3, 4, 5, 6, 0.1, 0.2, 0.3, axis_1=axis1, axis_2=axis2)
    assert np.allclose(ortho._get_axes()[0], axis1) and np.allclose(
        ortho._get_axes()[1], axis2
    )


def test_Orthotropic__get_local_stiffness(elastic_law):
    local = elastic_law(Orthotropic, "out-of-plane")._get_local_stiffness()
    assert rel_error(local, elastic_law(Orthotropic).get_stiffness(3)) <= TOL


def test_Orthotropic_compute_walpole_decomposition(elastic_law):
    material = elastic_law(Orthotropic, "out-of-plane")
    ci, Ei = material.compute_walpole_decomposition()
    assert (
        rel_error(np.tensordot(ci, Ei, axes=(0, 0)), material.get_stiffness(3)) <= TOL
    )


def test_Anisotropic(subtests):
    anisotropic = {
        "2D": (2, Anisotropic(C_VOIGT_2D, True)),
        "2D-rotated": (
            2,
            Anisotropic(apply_pmat(get_pmat(*ROTATED), kelvin_of(C_VOIGT_3D)), False),
        ),
        "3D-aligned": (
            3,
            Anisotropic(apply_pmat(get_pmat(*ALIGNED), kelvin_of(C_VOIGT_3D)), False),
        ),
        "3D-rotated": (
            3,
            Anisotropic(apply_pmat(get_pmat(*ROTATED), kelvin_of(C_VOIGT_3D)), False),
        ),
    }
    for name, (dim, material) in anisotropic.items():
        with subtests.test("C is symmetric", material=name):
            C = material.get_stiffness(dim)
            assert rel_error(C.T, C) <= TOL
    for dim in (2, 3):
        with subtests.test("from Voigt is the Kelvin C", dim=dim):
            C_kelvin = Isotropic(E=210e3, v=0.3).get_stiffness(dim)
            scale = np.ones(C_kelvin.shape[0])
            scale[dim:] = np.sqrt(2)
            aniso = Anisotropic(C_kelvin / np.outer(scale, scale), True)
            np.testing.assert_allclose(aniso.get_stiffness(dim), C_kelvin, atol=1e-6)


def test_Anisotropic_set_stiffness(subtests):
    with subtests.test("replaces the stiffness"):
        C = Isotropic().get_stiffness(3)
        aniso = Anisotropic(C, False)
        aniso.get_stiffness(3)
        aniso.set_stiffness(2 * C, False)
        assert rel_error(aniso.get_stiffness(3), 2 * C) <= TOL
    with subtests.test("rejects a bad matrix"):
        with pytest.raises(ValueError, match="C must be a"):
            Anisotropic(np.eye(4), False)
        with pytest.raises(ValueError, match="symmetric"):
            Anisotropic(np.triu(np.ones((6, 6))), False)


def test_Anisotropic__get_local_stiffness():
    C = Isotropic().get_stiffness(3)
    assert rel_error(Anisotropic(C, False)._get_local_stiffness(), C) <= TOL


def test_Anisotropic_compute_walpole_decomposition():
    aniso = Anisotropic(Isotropic().get_stiffness(2), False)
    with pytest.raises(NotImplementedError):
        aniso.compute_walpole_decomposition()

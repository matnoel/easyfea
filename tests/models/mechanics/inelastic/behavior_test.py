# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.


"""The behavior contract: one Update at one 3D point, lifted by EasyFEA. Every test uses the `jax` fixture, which skips it when jax is absent."""

import pickle
import subprocess
import sys

import numpy as np
import pytest

from easyfea.fem import FeArray
from easyfea.fem._kelvin_mandel import INDEX, expand_vector, reduce_vector
from easyfea.models.mechanics.elastic import Anisotropic, Isotropic
from easyfea.models.mechanics.inelastic import (
    MaterialPoint,
    PointUpdate,
    Plasticity,
    compute_deviator,
    compute_von_mises_stress,
    newton,
    trace,
)
from easyfea.models.mechanics.inelastic.isotropic_hardening import (
    Linear as LinearIsotropic,
)
from easyfea.models.mechanics.inelastic.yield_surfaces import VonMises
from easyfea.utilities import Event

from tests._checks import rel_error
from tests.models.mechanics._checks import at_every_point

from .conftest import ALPHA, C, E, EPS, NU

ZZ = INDEX["zz"]
SHEAR_OUT = [INDEX["yz"], INDEX["xz"]]
EPS_2D = EPS[[0, 1, 5]]


def test_trace(jax):
    uniaxial = jax.numpy.array([300.0, 0, 0, 0, 0, 0])
    assert float(trace(uniaxial)) == 300.0


def test_compute_deviator(jax):
    uniaxial = jax.numpy.array([300.0, 0, 0, 0, 0, 0])
    assert np.allclose(compute_deviator(uniaxial), [200.0, -100, -100, 0, 0, 0])


def test_compute_von_mises_stress(jax, subtests):
    uniaxial = jax.numpy.array([300.0, 0, 0, 0, 0, 0])
    with subtests.test("is the uniaxial stress"):
        assert np.isclose(float(compute_von_mises_stress(uniaxial)), 300.0)
    with subtests.test("is differentiable at zero"):
        gradient = jax.grad(compute_von_mises_stress)(jax.numpy.zeros(6))
        assert np.all(np.isfinite(gradient))


def test_newton(jax, subtests):
    jnp = jax.numpy
    with subtests.test("solves a state, and its derivative goes through the root"):

        def solve(c):
            return newton(lambda x: (x[0] ** 2 - c, x[1] - 2 * x[0]), (1.0, 0.0))

        a, b = solve(4.0)
        assert np.isclose(float(a), 2.0) and np.isclose(float(b), 4.0)
        # b = 2 sqrt(c), so db/dc = 1 / sqrt(c)
        assert np.isclose(float(jax.grad(lambda c: solve(c)[1])(4.0)), 0.5)
    with subtests.test("leaves an inactive point at its guess"):
        x = newton(lambda x: x**2 - 4.0, jnp.array([1.0]), active=False)
        assert np.allclose(x, 1.0)
    with subtests.test("flags a missing root as NaN"):
        assert np.isnan(newton(lambda x: x**2 + 1.0, jnp.array([1.0]))).all()


def test_PointUpdate(linear, elastic_of, jax):
    update = MaterialPoint(linear(elastic_of())).update(EPS)
    assert isinstance(update, PointUpdate)
    assert PointUpdate._fields == ("stress", "tangent", "internals")
    assert np.allclose(update.stress, C @ EPS) and update.internals == {}


def test_MaterialPoint(elastic_of, jax, subtests):
    with subtests.test("refuses what is not a behavior"):
        with pytest.raises(AssertionError, match="behavior must be a _Behavior"):
            MaterialPoint(elastic_of())  # type: ignore[arg-type]


def test_MaterialPoint_update(
    linear, damage, thermo_elastic, no_root, elastic_of, jax, subtests
):
    with subtests.test("without internals is elastic"):
        sig, C_alg, z = MaterialPoint(linear(elastic_of())).update(EPS)
        assert np.allclose(sig, C @ EPS) and np.allclose(C_alg, C) and z == {}
    with subtests.test("holds the state by name"):
        z = MaterialPoint(damage(elastic_of())).update(EPS).internals
        assert list(z) == ["eps_old", "d"]
        assert np.allclose(z["eps_old"], EPS) and np.isclose(z["d"], 0.1)
    with subtests.test("gives plain arrays at one point"):
        stress, tangent, internals = MaterialPoint(damage(elastic_of())).update(EPS)
        assert np.allclose(stress, 0.9 * C @ EPS) and np.allclose(tangent, 0.9 * C)
        assert not isinstance(stress, FeArray) and stress.shape == (6,)
        assert np.isclose(internals["d"], 0.1)
    with subtests.test("continues from the given internals"):
        point = MaterialPoint(damage(elastic_of()))
        internals = point.update(EPS).internals
        assert np.isclose(point.update(EPS, internals).internals["d"], 0.2)
    for plane_stress in (False, True):
        with subtests.test("runs a 2D behavior", plane_stress=plane_stress):
            update = MaterialPoint(linear(elastic_of(plane_stress))).update(EPS_2D)
            ref = elastic_of(plane_stress).get_stiffness(2)
            assert np.allclose(update.stress, ref @ EPS_2D)
            assert np.allclose(update.tangent, ref)
    with subtests.test("refuses a strain of the wrong size"):
        with pytest.raises(AssertionError, match="strain"):
            MaterialPoint(linear(elastic_of())).update(EPS[:4])
    with subtests.test("refuses missing or unknown external variables"):
        point = MaterialPoint(thermo_elastic(elastic_of()))
        with pytest.raises(AssertionError, match="missing"):
            point.update(EPS)
        with pytest.raises(AssertionError, match="reads no"):
            point.update(EPS, T=1.0, P=1.0)
    with subtests.test("reports a local solve with no root"):
        with pytest.raises(AssertionError, match="did not converge"):
            MaterialPoint(no_root(elastic_of())).update(EPS)


def test_MaterialPoint_run(linear, damage, thermo_elastic, elastic_of, jax, subtests):
    with subtests.test("ignores the plane hypothesis"):
        strain = {"xx": np.array([1e-3, 2e-3])}
        stress = MaterialPoint(linear(elastic_of(True))).run(strain=strain)
        strain_ = MaterialPoint(linear(elastic_of())).run(strain=strain)
        assert np.allclose(stress["stress"], strain_["stress"])
    with subtests.test("solves uniaxial stress"):
        # eps_xx driven, everything else free: sig_xx = E eps_xx, lateral strain -nu eps_xx
        path = np.array([1e-3, 2e-3])
        res = MaterialPoint(linear(elastic_of())).run(strain={"xx": path})
        assert np.allclose(res["stress"][:, 0], E * path)
        assert np.allclose(res["stress"][:, 1:], 0.0, atol=1e-6)
        assert np.allclose(res["strain"][:, 1], -NU * path)
    with subtests.test("reads the external variables at each step"):
        # fully constrained heating: sigma = -3 K alpha T on the diagonal
        T, zero = np.array([0.0, 10.0, 20.0]), np.zeros(3)
        res = MaterialPoint(thermo_elastic(elastic_of())).run(
            strain={"xx": zero, "yy": zero, "zz": zero}, external={"T": T}
        )
        K = E / (3 * (1 - 2 * NU))
        assert np.allclose(res["stress"][:, :3], (-3 * K * ALPHA * T)[:, None])
    with subtests.test("returns each internal variable"):
        res = MaterialPoint(damage(elastic_of())).run(
            strain={"xx": np.zeros(3), "yy": np.zeros(3)}
        )
        assert np.allclose(res["d"], [0.1, 0.2, 0.3])
        assert res["eps_old"].shape == (3, 6)


def test__Behavior(linear, damage, elastic_of, jax, subtests):
    with subtests.test("importing easyfea does not pull jax"):
        # in a subprocess, because this module imports jax itself
        code = "import easyfea, sys; sys.exit('jax' in sys.modules)"
        assert subprocess.run([sys.executable, "-c", code]).returncode == 0
    with subtests.test("solve settings are checked"):
        behavior = linear(elastic_of())
        with pytest.raises(AssertionError):
            behavior._tol = -1.0
        with pytest.raises(AssertionError):
            behavior._max_iter = -1
    with subtests.test("survives a pickle round trip"):
        # `load_simu` pickles the material with the simulation, after its kernel is built
        behavior = damage(elastic_of(True))
        before = MaterialPoint(behavior).update(EPS_2D)
        reloaded = pickle.loads(pickle.dumps(behavior))
        assert not reloaded.elastic.is_plane_strain
        sig, C_alg, z = MaterialPoint(reloaded).update(EPS_2D)
        assert np.allclose(sig, before[0]) and np.allclose(C_alg, before[1])
        assert all(np.allclose(z[name], before[2][name]) for name in z)
    with subtests.test("plane stress keeps eps_zz in the state"):
        # elastic plane stress: eps_zz = -nu / (1 - nu) (eps_xx + eps_yy)
        z = MaterialPoint(damage(elastic_of(True))).update(EPS_2D).internals
        assert np.isclose(z["eps_zz"], -NU / (1 - NU) * (EPS[0] + EPS[1]))
    with subtests.test("plane stress never in 3D"):
        behavior = damage(elastic_of(True))
        z = behavior.create_virgin_internals_at_quadrature_points(1, 1, 3)
        assert "eps_zz" not in z
        assert np.allclose(MaterialPoint(behavior).update(EPS).tangent, 0.9 * C)


def test__Behavior_elastic(linear, elastic_of, jax):
    elastic = elastic_of()
    assert linear(elastic).elastic is elastic


def test__Behavior_C(linear, elastic_of, jax, subtests):
    with subtests.test("is the 3D stiffness"):
        assert np.allclose(linear(elastic_of()).C, C)
    with subtests.test("needs a 3D stiffness"):
        behavior = linear(
            Anisotropic(elastic_of().get_stiffness(2), use_voigt_notation=False)
        )
        with pytest.raises(ValueError, match="no 3D stiffness"):
            behavior.C


def test__Behavior_external_names(linear, thermo_elastic, elastic_of, jax, subtests):
    with subtests.test("follow the declaration"):
        assert thermo_elastic(elastic_of()).external_names == ("T",)
        assert linear(elastic_of()).external_names == ()


def test__Behavior__update(linear, elastic_of, jax, subtests):
    with subtests.test("raises on an unhandled event"):
        behavior = linear(elastic_of())
        with pytest.raises(NotImplementedError, match="Linear.*SIMULATION_MODIFIED"):
            behavior._update(behavior.elastic, Event.SIMULATION_MODIFIED)
    with subtests.test("a modified elastic law rebuilds the kernel"):
        elastic = elastic_of()
        point = MaterialPoint(linear(elastic))
        point.update(EPS)
        elastic.E = 2 * E
        assert np.allclose(point.update(EPS).stress, 2 * C @ EPS)
    with subtests.test("a modified is_plane_strain rebuilds the kernel"):
        elastic = elastic_of()
        point = MaterialPoint(linear(elastic))
        point.update(EPS_2D)
        elastic.is_plane_strain = False
        expected = elastic_of(True).get_stiffness(2) @ EPS_2D
        assert np.allclose(point.update(EPS_2D).stress, expected)


def test__Behavior_update(linear, howto_behavior, elastic_of, jax, subtests):
    with subtests.test("returns the stress and the new state"):
        behavior = linear(elastic_of())
        sig, z = behavior.update(EPS, behavior.create_virgin_internals(), 0.0)
        assert np.allclose(sig, C @ EPS)
    with subtests.test("the how-to example matches Plasticity"):
        try:
            mine = howto_behavior(elastic_of(), 250.0, 1e3)
            ref = Plasticity(elastic_of(), VonMises(250.0), LinearIsotropic(1e3))
            path = {"xx": np.linspace(0, 5e-3, 20)}  # uniaxial stress, through yield
            a, b = MaterialPoint(mine).run(path), MaterialPoint(ref).run(path)
            assert np.allclose(a["stress"], b["stress"], rtol=1e-10, atol=1e-8)
            assert np.allclose(a["p"], b["p"], rtol=1e-10, atol=1e-14)
        except Exception as error:
            raise AssertionError(
                "LinearHardening no longer matches Plasticity: fix it, then copy the "
                "updated version into docs/howto/create_models.md"
            ) from error


def test__Behavior_stress(damage, elastic_of, jax):
    behavior = damage(elastic_of())
    sig, new = behavior.update(EPS, behavior.create_virgin_internals(), 0.0)
    assert np.allclose(behavior.stress(EPS, new), sig)


def test__Behavior_create_virgin_internals(damage, elastic_of, jax):
    z = damage(elastic_of()).create_virgin_internals()
    assert np.array_equal(z.eps_old, np.zeros(6)) and z.d == 0.0


def test__Behavior_create_virgin_internals_at_quadrature_points(
    damage, elastic_of, jax, subtests
):
    for plane_stress in (False, True):
        with subtests.test("adds eps_zz in plane stress", plane_stress=plane_stress):
            behavior = damage(elastic_of(plane_stress))
            z = behavior.create_virgin_internals_at_quadrature_points(5, 4, 2)
            assert z["eps_old"].shape == (5, 4, 6) and z["d"].shape == (5, 4)
            assert ("eps_zz" in z) is plane_stress


def test__Behavior_request_update(linear, elastic_of, jax):
    behavior = linear(elastic_of())
    point = MaterialPoint(behavior)
    point.update(EPS)
    behavior.k = 2.0
    behavior.request_update()
    assert np.allclose(point.update(EPS).stress, 2 * C @ EPS)


def test__Behavior_integrate(
    damage, linear, elastic_of, affine_kinematics, jax, subtests
):
    with subtests.test("every quadrature point"):
        affine = affine_kinematics(3)
        sig, C_alg, z = damage(elastic_of()).integrate(affine.kinematics)
        assert isinstance(sig, FeArray) and sig.shape == (1, 8, 6)
        assert C_alg.shape == (1, 8, 6, 6)
        assert z["eps_old"].shape == (1, 8, 6) and z["d"].shape == (1, 8)
        assert np.allclose(sig, 0.9 * C @ affine.epsilon)
    with subtests.test("a heterogeneous elastic model, point by point"):
        # C scales with E, so sigma = E / E_ref C_ref eps at each point
        affine = affine_kinematics(3, ne=2)
        per_point = np.random.default_rng(0).uniform(0.5, 3.0, (2, 8))
        per_element = per_point[:, :1].repeat(8, axis=1)
        for scale, E_e_q in [
            (per_element, E * per_element[:, 0]),
            (per_point, E * per_point),
        ]:
            behavior = linear(Isotropic(E=E_e_q, v=NU))
            sig, C_alg, _ = behavior.integrate(affine.kinematics)
            assert np.allclose(sig, scale[..., None] * (C @ affine.epsilon))
            assert np.allclose(C_alg, scale[..., None, None] * C)


def test__Behavior__integrate(linear, elastic_of, jax):
    eps_e_q = np.broadcast_to(EPS, (2, 3, 6))
    sig, C_alg, z = linear(elastic_of(), k=2.0)._integrate(eps_e_q)
    assert sig.shape == (2, 3, 6) and np.allclose(sig, 2 * C @ EPS)
    assert np.allclose(C_alg, 2 * C) and z == {}


def test__Behavior_compute_sigma(damage, elastic_of, affine_kinematics, jax):
    affine = affine_kinematics(3)
    behavior = damage(elastic_of())
    _, _, z = behavior.integrate(affine.kinematics)
    got = behavior.compute_sigma(affine.kinematics, z)
    assert np.allclose(got, 0.9 * C @ affine.epsilon)


def test__Behavior_has_sigma3d(linear, elastic_of, jax):
    assert linear(elastic_of()).has_sigma3d


def test__Behavior_has_epsilon3d(linear, elastic_of, jax):
    assert linear(elastic_of()).has_epsilon3d


def test__Behavior_compute_sigma_3d(plane, subtests):
    for plane_stress in (False, True):
        behavior, affine, z = plane(plane_stress)
        sigma = behavior.compute_sigma_3d(affine.kinematics, z)
        with subtests.test("in-plane part is the 2D stress", plane_stress=plane_stress):
            assert isinstance(sigma, FeArray) and sigma.shape == (1, 4, 6)
            expected = behavior.compute_sigma(affine.kinematics, z)
            assert rel_error(reduce_vector(sigma, 2), expected) <= 1e-12
    with subtests.test("plane stress: sigma_zz is zero"):
        behavior, affine, z = plane(True)
        sigma = np.asarray(behavior.compute_sigma_3d(affine.kinematics, z))
        assert np.abs(sigma[..., ZZ]).max() <= 1e-9 * np.abs(sigma).max()
    with subtests.test("plane strain: sigma_zz is the 3D point at eps_zz = 0"):
        behavior, affine, z = plane(False)
        sigma = np.asarray(behavior.compute_sigma_3d(affine.kinematics, z))
        plasticity_3d = Plasticity(
            behavior.elastic, VonMises(250.0), LinearIsotropic(1e3)
        )
        expected = MaterialPoint(plasticity_3d).update(expand_vector(affine.epsilon, 2))
        assert at_every_point(sigma, expected.stress) <= 1e-10


def test__Behavior_compute_epsilon_3d(plane, subtests):
    for plane_stress in (False, True):
        behavior, affine, z = plane(plane_stress)
        epsilon = behavior.compute_epsilon_3d(affine.kinematics, z)
        with subtests.test("in-plane part is the 2D strain", plane_stress=plane_stress):
            assert epsilon.shape == (1, 4, 6)
            expected = affine.kinematics.compute_epsilon()
            assert rel_error(reduce_vector(epsilon, 2), expected) <= 1e-12
    with subtests.test("plane stress: eps_zz is the state"):
        behavior, affine, z = plane(True)
        epsilon = np.asarray(behavior.compute_epsilon_3d(affine.kinematics, z))
        assert np.array_equal(epsilon[..., ZZ], np.asarray(z["eps_zz"]))
        assert not np.any(epsilon[..., SHEAR_OUT])
    with subtests.test("plane strain: no out-of-plane strain"):
        behavior, affine, z = plane(False)
        epsilon = np.asarray(behavior.compute_epsilon_3d(affine.kinematics, z))
        assert not np.any(epsilon[..., [ZZ, *SHEAR_OUT]])

# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.


"""Plasticity, Norton and Chaboche on the behavior contract, against closed forms. Every test uses the `jax` fixture, which skips it when jax is absent."""

import numpy as np
import pytest
from scipy.optimize import brentq

from easyfea.fem._kelvin_mandel import INDEX
from easyfea.models.mechanics.elastic import Orthotropic
from easyfea.models.mechanics.inelastic import (
    Chaboche,
    MaterialPoint,
    Norton,
    Plasticity,
)
from easyfea.models.mechanics.inelastic.isotropic_hardening import (
    Linear,
    Perfect,
    Swift,
    Voce,
)
from easyfea.models.mechanics.inelastic.yield_surfaces import (
    DruckerPrager,
    Hill,
    VonMises,
)

from .conftest import E, H, SIGMA_Y

EPS_Y = SIGMA_Y / E
EPS = np.array([3e-3, -5e-4, -5e-4, 1e-4, -2e-4, 3e-4])
EPS_2D = np.array([4e-3, -1e-3, 5e-4])
HILL = Hill(SIGMA_Y, F=0.7, G=0.4, H=0.6, L=1.8, M=1.2, N=1.4)
SURFACES = {
    "VonMises": VonMises(SIGMA_Y),
    "DruckerPrager": DruckerPrager(SIGMA_Y, 0.2),
    "Hill": HILL,
}
Q, B = 150.0, 30.0
K, N_SWIFT, EPS0 = 600.0, 0.2, 1e-4
HARDENINGS = {
    "Linear": (Linear(H), lambda p: H * p),
    "Voce": (Voce(Q, B), lambda p: Q * (1 - np.exp(-B * p))),
    "Swift": (Swift(K, N_SWIFT), lambda p: K * ((EPS0 + p) ** N_SWIFT - EPS0**N_SWIFT)),
}
COMPONENTS = [(60000.0, 500.0), (20000.0, 100.0), (2000.0, 0.0)]
C_KIN = 20000.0


def test_Plasticity(elastic_of, uniaxial, assert_tangent, jax, subtests):
    elastic = elastic_of()
    with subtests.test("the uniaxial bar matches the closed form"):
        # sigma = E (sigma_y + H eps) / (E + H) once yielding
        behavior = Plasticity(elastic, VonMises(SIGMA_Y), Linear(H))
        sig = uniaxial(behavior, [0.5 * EPS_Y, 5 * EPS_Y])["stress"][:, 0]
        assert np.isclose(sig[0], 0.5 * SIGMA_Y, rtol=1e-9)
        assert np.isclose(sig[1], E * (SIGMA_Y + H * 5 * EPS_Y) / (E + H), rtol=1e-9)
    for name, surface in SURFACES.items():
        with subtests.test("the tangent matches finite differences", surface=name):
            assert_tangent(Plasticity(elastic, surface, Linear(H)), EPS)
    path = np.linspace(0.0, 30 * EPS_Y, 40)
    for name, (law, R) in HARDENINGS.items():
        with subtests.test("uniaxial tension matches each hardening", hardening=name):
            # sigma = E (eps - p) with sigma = sigma_y + R(p), one scalar root per step
            res = uniaxial(Plasticity(elastic, VonMises(SIGMA_Y), law), path)
            for e, sig in zip(path[path > EPS_Y], res["stress"][path > EPS_Y, 0]):
                p = brentq(lambda p: E * (e - p) - SIGMA_Y - R(p), 0.0, e, xtol=1e-15)
                assert np.isclose(sig, E * (e - p), rtol=1e-10)
    with subtests.test("perfect plasticity caps the stress"):
        res = uniaxial(Plasticity(elastic, VonMises(SIGMA_Y)), [20 * EPS_Y])
        assert np.isclose(res["stress"][0, 0], SIGMA_Y, rtol=1e-9)
    with subtests.test("unloading is elastic"):
        # unloading follows E and leaves the plastic strain behind
        behavior = Plasticity(elastic, VonMises(SIGMA_Y), Linear(H))
        res = uniaxial(behavior, [5 * EPS_Y, 4 * EPS_Y])
        assert np.isclose(
            res["stress"][0, 0] - res["stress"][1, 0], E * EPS_Y, rtol=1e-9
        )
        assert np.allclose(res["eps_p"][0], res["eps_p"][1], rtol=0, atol=1e-15)
        assert res["p"][1] == res["p"][0]
    with subtests.test("the plastic strain is deviatoric and p is its equivalent"):
        behavior = Plasticity(elastic, VonMises(SIGMA_Y), Linear(H))
        eps_p = uniaxial(behavior, [5 * EPS_Y])["eps_p"][0]
        p = uniaxial(behavior, [5 * EPS_Y])["p"][0]
        assert abs(eps_p[:3].sum()) < 1e-15
        assert np.isclose(p, np.sqrt(2 / 3 * eps_p @ eps_p), rtol=1e-10)
    with subtests.test("an orthotropic elasticity flows with the right tangent"):
        # the normal is recomputed inside the solve, so nothing assumes C is isotropic
        ortho = Orthotropic(
            E1=E,
            E2=E / 2,
            E3=E / 3,
            G12=E / 4,
            G13=E / 5,
            G23=E / 6,
            v12=0.3,
            v13=0.2,
            v23=0.1,
        )
        assert_tangent(Plasticity(ortho, VonMises(SIGMA_Y), Linear(H)), EPS)
    for plane_stress in (False, True):
        with subtests.test(
            "the 2D tangent matches finite differences", plane_stress=plane_stress
        ):
            behavior = Plasticity(
                elastic_of(plane_stress), VonMises(SIGMA_Y), Linear(H)
            )
            assert_tangent(behavior, EPS_2D)
    with subtests.test("plane stress holds sigma_zz at zero once flowing"):
        # the 3D behavior at the solved eps_zz gives back the 2D stress and sig_zz = 0
        plane = Plasticity(elastic_of(True), VonMises(SIGMA_Y), Linear(H))
        sig2, _, z = MaterialPoint(plane).update(EPS_2D)
        assert z["p"] > 0.0
        eps6 = np.zeros(6)
        eps6[[0, 1, 5]] = EPS_2D
        eps6[2] = z["eps_zz"]
        three_d = Plasticity(elastic, VonMises(SIGMA_Y), Linear(H))
        sig6 = MaterialPoint(three_d).update(eps6).stress
        assert abs(sig6[2]) < 1e-9 * SIGMA_Y
        assert np.allclose(sig6[[0, 1, 5]], sig2, rtol=1e-12)
    with subtests.test("plane stress flows from a committed plastic state"):
        # reloading from a plastic state: eps_zz starts from the committed one
        plane_stress = elastic_of(True)
        behavior = Plasticity(plane_stress, VonMises(SIGMA_Y), Voce(Q, B))
        point = MaterialPoint(behavior)
        z = point.update(EPS_2D).internals
        assert_tangent(behavior, 1.2 * EPS_2D, z)
        # unloading from it is elastic
        _, C_alg, z_new = point.update(0.9 * EPS_2D, z)
        assert np.allclose(z_new["p"], z["p"], rtol=0, atol=1e-14)
        assert np.allclose(C_alg, plane_stress.get_stiffness(2))


def test_Plasticity__compute_overstress(elastic_of, jax):
    behavior = Plasticity(elastic_of(), VonMises(SIGMA_Y), Linear(H))
    assert behavior._compute_overstress(3.0, 1e-3, 1.0) == 3.0


def test_Plasticity__compute_residual(elastic_of, converged, jax):
    behavior = Plasticity(elastic_of(), VonMises(SIGMA_Y), Linear(H))
    z, new = converged(behavior, EPS, 0.0)
    dz = jax.tree_util.tree_map(lambda a, b: b - a, z, new)
    assert new.p > 0.0
    for r in behavior._compute_residual(EPS, z, dz, 0.0):
        assert np.abs(r).max() < 1e-9


def test_Norton(norton, assert_tangent, uniaxial, elastic_of, jax, subtests):
    with subtests.test("parameters must be strictly positive"):
        with pytest.raises(AssertionError, match="> 0"):
            Norton(elastic_of(), VonMises(SIGMA_Y), A=0.0)
    with subtests.test("changing a parameter rebuilds the kernel"):
        behavior = Norton(elastic_of(), VonMises(SIGMA_Y), A=1.0, n=3.0, sigma_0=100.0)
        point = MaterialPoint(behavior)
        sig = point.update(EPS, dt=1.0).stress
        behavior.A = 100.0
        sigA = point.update(EPS, dt=1.0).stress
        assert not np.allclose(sigA, sig)
        behavior.surface = VonMises(2 * SIGMA_Y)
        assert not np.allclose(point.update(EPS, dt=1.0).stress, sigA)
    with subtests.test("relaxes onto the rate-independent answer"):
        # held strain: the overstress bleeds off, monotonically, down to sigma_y + H p
        eps_0 = 3 * EPS_Y
        sig = uniaxial(norton(1e-2), np.full(60, eps_0), dt=0.5)["stress"][:, 0]
        assert np.all(np.diff(sig) <= 0)
        assert np.isclose(sig[-1], (SIGMA_Y + H * eps_0) / (1 + H / E), rtol=1e-8)
    with subtests.test("creeps at its rate under held stress"):
        # n = 1, no hardening: the creep rate is A (sigma - sigma_y) / sigma_0
        A, held, dt = 1e-2, 1.2 * SIGMA_Y, 0.5
        res = MaterialPoint(norton(A, hardening=Linear(0.0))).run(
            strain={"yz": np.zeros(10)}, stress={"xx": np.full(10, held)}, dt=dt
        )
        rate = np.diff(res["strain"][:, 0]) / dt
        assert np.allclose(rate, A * (held - SIGMA_Y) / SIGMA_Y, rtol=0, atol=1e-12)
    with subtests.test("a fast Norton is rate independent"):
        sig_visc = MaterialPoint(norton(1e8)).update(EPS, dt=1.0).stress
        plastic = Plasticity(elastic_of(), VonMises(SIGMA_Y), Linear(H))
        sig_plas = MaterialPoint(plastic).update(EPS).stress
        assert np.allclose(sig_visc, sig_plas, rtol=1e-6)
    for n in (1.0, 3.0):
        with subtests.test("the tangent matches finite differences", n=n):
            assert_tangent(norton(1e-2, n), EPS, dt=1.0)


def test_Norton__integrate(norton, jax, subtests):
    with subtests.test("needs a time increment"):
        with pytest.raises(AssertionError, match="positive time increment"):
            MaterialPoint(norton(1e-3)).update(EPS, dt=0.0)


def test_Norton_creep(norton, jax):
    A, n, dp, dt = 1e-2, 3.0, 2e-4, 0.5
    assert np.isclose(norton(A, n).creep(dp, dt), SIGMA_Y * (dp / dt / A) ** (1 / n))


def test_Norton__compute_flows(norton, jax):
    behavior = norton(1e-2, 3.0)
    assert behavior._compute_flows(1.0) and not behavior._compute_flows(-1.0)
    assert not bool(behavior._compute_flows(0.0))


def test_Norton__compute_overstress(norton, jax):
    A, n, dp, dt = 1e-2, 3.0, 2e-4, 0.5
    behavior = norton(A, n)
    assert np.isclose(
        behavior._compute_overstress(5.0, dp, dt), 5.0 - behavior.creep(dp, dt)
    )


def test_Norton__get_first_guess(norton, elastic_of, converged, jax):
    # von Mises and linear hardening: dp = f_trial / (3 mu + H), the exact rate-independent answer
    behavior = norton(1e8)
    z = behavior.create_virgin_internals()
    f_trial = VonMises(SIGMA_Y)(elastic_of().get_stiffness(3) @ EPS, 0.0)
    guess = behavior._get_first_guess(EPS, f_trial, z, 1.0, True)
    plasticity = Plasticity(elastic_of(), VonMises(SIGMA_Y), Linear(H))
    _, plastic = converged(plasticity, EPS, 0.0)
    assert np.isclose(guess.p, plastic.p, rtol=1e-10)


def test_Chaboche(chaboche, elastic_of, uniaxial, assert_tangent, jax, subtests):
    with subtests.test("rejects a field for back-stresses"):
        msg = "one C_X and one gamma per back-stress"
        with pytest.raises(AssertionError, match=msg):
            Chaboche(elastic_of(), VonMises(SIGMA_Y), np.ones((5, 4)), np.ones((5, 4)))
    with subtests.test("Prager hardens like linear isotropic in monotonic tension"):
        path = np.linspace(0.0, 6 * EPS_Y, 20)
        kin = uniaxial(chaboche([(C_KIN, 0.0)]), path)["stress"][:, 0]
        iso = uniaxial(Plasticity(elastic_of(), VonMises(SIGMA_Y), Linear(C_KIN)), path)
        assert np.allclose(kin, iso["stress"][:, 0], rtol=0, atol=1e-6)
    with subtests.test("Prager keeps the elastic range at two sigma_y"):
        # the Bauschinger effect: the surface moves instead of growing
        path = np.concatenate([[8 * EPS_Y], np.linspace(8 * EPS_Y, -8 * EPS_Y, 400)])
        res = uniaxial(chaboche([(C_KIN, 0.0)]), path)
        sig, p = res["stress"][:, 0], res["p"]
        resumed = int(np.argmax(p > p[0] + 1e-12))
        assert sig[0] - sig[resumed - 1] <= 2 * SIGMA_Y <= sig[0] - sig[resumed]
    with subtests.test("back-stresses saturate and sit on the surface"):
        peak = 8 * EPS_Y
        cycle = np.concatenate(
            [np.linspace(0, peak, 20), np.linspace(peak, -peak, 40)[1:]]
        )
        res = uniaxial(chaboche(COMPONENTS), cycle)
        X = np.stack(
            [2 / 3 * C * res["alpha"][:, i, 0] for i, (C, _) in enumerate(COMPONENTS)]
        )
        for (C, gamma), Xi in zip(COMPONENTS, X):
            if gamma > 0:
                assert np.abs(Xi).max() <= 2 * C / (3 * gamma) * (1 + 1e-9)
        # gamma = 0: alpha is the plastic strain
        assert np.allclose(res["alpha"][:, 2], res["eps_p"], rtol=0, atol=1e-15)
        k = int(np.argmax(np.abs(res["stress"][:, 0])))
        assert np.isclose(
            abs(res["stress"][k, 0]), SIGMA_Y + 1.5 * abs(X[:, k].sum()), rtol=1e-10
        )
    with subtests.test("the tangent matches finite differences"):
        # three back-stresses couple through the flow direction
        assert_tangent(chaboche(COMPONENTS, Linear(H)), EPS)


def test_Chaboche_create_virgin_internals(chaboche, jax, subtests):
    behavior = chaboche(COMPONENTS)
    with subtests.test("is sized by its components"):
        assert behavior.create_virgin_internals().alpha.shape == (3, 6)
    with subtests.test("at the quadrature points"):
        z = behavior.create_virgin_internals_at_quadrature_points(5, 4, 3)
        assert z["alpha"].shape == (5, 4, 3, 6)


def test_Chaboche__compute_surface_stress(chaboche, converged, jax):
    behavior = chaboche(COMPONENTS, Linear(H))
    _, new = converged(behavior, EPS, 0.0)
    X = 2 / 3 * behavior.C_X @ new.alpha
    assert np.allclose(
        behavior._compute_surface_stress(EPS, new), behavior.stress(EPS, new) - X
    )


def test_Chaboche__compute_residual(chaboche, converged, jax):
    behavior = chaboche(COMPONENTS, Linear(H))
    z, new = converged(behavior, EPS, 0.0)
    dz = jax.tree_util.tree_map(lambda a, b: b - a, z, new)
    assert new.p > 0.0
    for r in behavior._compute_residual(EPS, z, dz, 0.0):
        assert np.abs(r).max() < 1e-9


def test__Plastic_stress(elastic_of, converged, chaboche, jax, subtests):
    behavior = Plasticity(elastic_of(), VonMises(SIGMA_Y), Linear(H))
    with subtests.test("is C (eps - eps_p)"):
        _, new = converged(behavior, EPS, 0.0)
        expected = behavior.C @ (EPS - new.eps_p)
        assert np.allclose(behavior.stress(EPS, new), expected)


def test__Plastic__compute_flows(elastic_of, jax, subtests):
    behavior = Plasticity(elastic_of(), VonMises(SIGMA_Y), Linear(H))
    with subtests.test("a point on the surface flows"):
        assert behavior._compute_flows(1.0)
        assert not behavior._compute_flows(-1.0)
        assert bool(behavior._compute_flows(0.0))


def test__Plastic__compute_surface_stress(elastic_of, converged, jax):
    behavior = Plasticity(elastic_of(), VonMises(SIGMA_Y), Linear(H))
    _, new = converged(behavior, EPS, 0.0)
    assert np.allclose(
        behavior._compute_surface_stress(EPS, new), behavior.stress(EPS, new)
    )


def test__Plastic__compute_residual(elastic_of, converged, norton, jax, subtests):
    for name, (behavior, dt) in {
        "Plasticity": (Plasticity(elastic_of(), VonMises(SIGMA_Y), Linear(H)), 0.0),
        "Norton": (norton(1e-2, 3.0), 1.0),
    }.items():
        with subtests.test("vanishes at the returned state", behavior=name):
            z, new = converged(behavior, EPS, dt)
            dz = jax.tree_util.tree_map(lambda a, b: b - a, z, new)
            assert new.p > 0.0
            for r in behavior._compute_residual(EPS, z, dz, dt):
                assert np.abs(r).max() < 1e-9


def test__Plastic__get_first_guess(elastic_of, jax, subtests):
    behavior = Plasticity(elastic_of(), VonMises(SIGMA_Y), Linear(H))
    with subtests.test("is zero for Plasticity"):
        z = behavior.create_virgin_internals()
        guess = behavior._get_first_guess(EPS, 1.0, z, 0.0, True)
        assert all(np.all(np.asarray(g) == 0.0) for g in guess)


def test__Plastic_update(elastic_of, affine_kinematics, jax, subtests):
    with subtests.test("plane strain: flow drives sigma_zz to the in-plane mean"):
        # isochoric shear past yield: s_zz decays, so sig_zz -> (sig_xx + sig_yy) / 2
        behavior = Plasticity(elastic_of(), VonMises(SIGMA_Y), Perfect())
        stretch = np.diag([0.5 * EPS_Y, 0.0])

        def kinematics(grad_u):
            return affine_kinematics(2, grad_u=grad_u).kinematics

        z = behavior.integrate(kinematics(stretch))[2]

        def gap(kinematics):
            sigma = np.asarray(behavior.compute_sigma_3d(kinematics, z))
            sig = {name: sigma[..., i] for name, i in INDEX.items()}
            return np.abs(sig["zz"] - (sig["xx"] + sig["yy"]) / 2).max() / SIGMA_Y

        assert gap(kinematics(stretch)) > 0.1
        for gamma in np.linspace(0.0, 20 * EPS_Y, 41)[1:]:
            shear = stretch + np.array([[0.0, gamma], [0.0, 0.0]])
            current = kinematics(shear)
            z = behavior.integrate(current, z)[2]
        assert np.all(np.asarray(z["p"]) > 0.0)
        assert gap(current) < 1e-3

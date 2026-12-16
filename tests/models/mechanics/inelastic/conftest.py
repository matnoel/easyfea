# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""The inelastic behaviors the tests drive. The classes sit at module level, since a behavior pickles by module and name, and import jax only when called, so this file imports without it."""

from typing import Callable, NamedTuple

import numpy as np
import pytest

from easyfea import ElemType, Mesh
from easyfea.fem import Kinematics
from easyfea.models.mechanics.elastic import Isotropic, _Elastic
from easyfea.models.mechanics.inelastic import (
    ONE,
    Chaboche,
    Norton,
    ZERO_SCALAR,
    ZERO_TENSOR,
    MaterialPoint,
    Plasticity,
    _Behavior,
    compute_von_mises_stress,
    newton,
)
from easyfea.models.mechanics.inelastic.isotropic_hardening import (
    Linear as LinearHardening,
    Perfect,
)
from easyfea.models.mechanics.inelastic.yield_surfaces import VonMises

from tests.models._checks import AffineKinematics
from tests.models.mechanics.inelastic._checks import assert_point_tangent_matches_fd

E, NU = 210000.0, 0.3
EPS = np.array([1e-3, -2e-4, 3e-4, 1e-4, -5e-5, 2e-4])
"""A full 3D strain."""
C = Isotropic(E=E, v=NU).get_stiffness(3)
ALPHA = 1e-5
"""Temperature expansion of `ThermoElastic`."""


class Linear(_Behavior):
    """No internal variable: sigma = k C eps."""

    def __init__(self, elastic: _Elastic, k: float = 1.0):
        super().__init__(elastic)
        self.k = k

    def update(self, eps, z, dt, **external):
        return self.stress(eps, z), z

    def stress(self, eps, z, **external):
        return self.k * self.C @ eps


class Damage(_Behavior):
    """A tensor and a scalar internal variable, to check the packing."""

    class Internals(NamedTuple):
        eps_old: np.ndarray = ZERO_TENSOR
        d: np.ndarray = ZERO_SCALAR

    def update(self, eps, z, dt, **external):
        new = Damage.Internals(eps_old=eps, d=z.d + 0.1)
        return self.stress(eps, new), new

    def stress(self, eps, z, **external):
        return (1 - z.d) * (self.C @ eps)


class NoRoot(_Behavior):
    """A local solve with no root."""

    def update(self, eps, z, dt, **external):
        import jax.numpy as jnp

        x = newton(lambda x: x**2 + 1.0, jnp.array([1.0]))
        return self.C @ eps + x[0], z

    def stress(self, eps, z, **external):
        return self.C @ eps


class ThermoElastic(_Behavior):
    """Reads the temperature change T."""

    class Externals(NamedTuple):
        T: float

    def update(self, eps, z, dt, T):
        return self.stress(eps, z, T=T), z

    def stress(self, eps, z, T):
        return self.C @ (eps - ALPHA * T * ONE)


class LinearHardeningBehavior(_Behavior):
    """The how-to's example: keep it identical to docs/howto/create_models.md."""

    class Internals(NamedTuple):
        eps_p: np.ndarray = ZERO_TENSOR  # plastic strain
        p: np.ndarray = ZERO_SCALAR  # accumulated plastic strain

    def __init__(self, elastic, sigma_y, H):
        super().__init__(elastic)
        self.sigma_y = sigma_y
        self.H = H

    def stress(self, eps, z):
        return self.C @ (eps - z.eps_p)  # C: the 3D stiffness, even in 2D

    def update(self, eps, z, dt):
        import jax

        def f(sig, p):
            return compute_von_mises_stress(sig) - self.sigma_y - self.H * p

        def residual(new):
            sig = self.stress(eps, new)
            N = jax.grad(f)(sig, new.p)
            return LinearHardeningBehavior.Internals(
                eps_p=new.eps_p - z.eps_p - (new.p - z.p) * N,
                p=f(sig, new.p) / self.sigma_y,
            )

        flows = f(self.stress(eps, z), z.p) > 0  # elsewhere, the internal state stays z
        new = newton(residual, z, flows)
        return self.stress(eps, new), new


@pytest.fixture(scope="session")
def jax():
    """jax in float64, or a skip when jax is absent."""
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    return jax


@pytest.fixture
def elastic_of() -> Callable[..., Isotropic]:
    """`elastic_of(plane_stress=False)`: the steel-like isotropic law."""
    return lambda plane_stress=False: Isotropic(
        E=E, v=NU, is_plane_strain=not plane_stress
    )


@pytest.fixture
def linear() -> type[Linear]:
    return Linear


@pytest.fixture
def damage() -> type[Damage]:
    return Damage


@pytest.fixture
def no_root() -> type[NoRoot]:
    return NoRoot


@pytest.fixture
def thermo_elastic() -> type[ThermoElastic]:
    return ThermoElastic


@pytest.fixture
def howto_behavior() -> type[LinearHardeningBehavior]:
    return LinearHardeningBehavior


@pytest.fixture
def uniaxial() -> Callable[..., dict]:
    """`uniaxial(behavior, path, **kwargs)`: the material point driven in `eps_xx` along `path`, everything else free."""

    def run(behavior, path, **kwargs) -> dict:
        return MaterialPoint(behavior).run(strain={"xx": np.asarray(path)}, **kwargs)

    return run


@pytest.fixture
def assert_tangent() -> Callable[..., None]:
    """`assert_tangent(behavior, eps, z=None, dt=0.0)`: the consistent tangent matches finite differences, at a point that really flows."""

    def check(behavior, eps, z=None, dt: float = 0.0) -> None:
        update = assert_point_tangent_matches_fd(MaterialPoint(behavior), eps, z, dt)
        assert update.internals["p"] > 0.0

    return check


@pytest.fixture(scope="module")
def plane(jax, construct_mesh: Callable[..., Mesh]) -> Callable[[bool], tuple]:
    """`plane(plane_stress)`: a 2D Plasticity flowing under the affine kinematics of the 2D `GRAD_U`, with those kinematics and its committed state; computed once per module."""
    from tests._checks import affine, mandel
    from tests.models._checks import GRAD_U

    cache: dict = {}

    def build(plane_stress: bool):
        if plane_stress not in cache:
            behavior = Plasticity(
                Isotropic(E=E, v=NU, is_plane_strain=not plane_stress),
                VonMises(250.0),
                LinearHardening(1e3),
            )
            mesh = construct_mesh(ElemType.QUAD4)
            G = np.zeros((3, 3))
            G[:2, :2] = GRAD_U[:2, :2]
            kinematics = Kinematics(mesh.group_elem, affine(mesh.coord, G[:2, :2]))
            affine_ = AffineKinematics(kinematics, mandel(G, 2), np.eye(3) + G)
            _, _, z = behavior.integrate(kinematics)
            assert np.all(np.asarray(z["p"]) > 0.0)
            cache[plane_stress] = (behavior, affine_, z)
        return cache[plane_stress]

    return build


@pytest.fixture
def hold() -> Callable[..., np.ndarray]:
    """`hold(behavior, eps, nstep, dt)`: the stress after `nstep` steps of `dt` at the held strain `eps`."""

    def run(behavior, eps, nstep: int, dt: float) -> np.ndarray:
        point, z = MaterialPoint(behavior), None
        for _ in range(nstep):
            sig, _, z = point.update(eps, z, dt)
        return sig

    return run


SIGMA_Y, H = 250.0, 2000.0


@pytest.fixture
def norton(elastic_of) -> Callable[..., Norton]:
    """`norton(A, n=1.0, hardening=Linear(H))`: a Norton flow on von Mises, with `sigma_0 = SIGMA_Y`."""

    def construct(A: float, n: float = 1.0, hardening=None) -> Norton:
        return Norton(
            elastic_of(),
            VonMises(SIGMA_Y),
            LinearHardening(H) if hardening is None else hardening,
            A=A,
            n=n,
            sigma_0=SIGMA_Y,
        )

    return construct


@pytest.fixture
def chaboche(elastic_of) -> Callable[..., Chaboche]:
    """`chaboche(components, hardening=Perfect())`: Armstrong-Frederick back-stresses, one `(C_X, gamma)` per component."""

    def construct(components, hardening=None) -> Chaboche:
        C_X, gamma = zip(*components)
        return Chaboche(
            elastic_of(),
            VonMises(SIGMA_Y),
            C_X,
            gamma,
            Perfect() if hardening is None else hardening,
        )

    return construct


@pytest.fixture
def converged() -> Callable[..., tuple]:
    """`converged(behavior, eps, dt)`: the virgin state and the one `update` returns from it at `eps`."""

    def run(behavior, eps, dt: float):
        z = behavior.create_virgin_internals()
        _, new = behavior.update(eps, z, dt)
        return z, new

    return run

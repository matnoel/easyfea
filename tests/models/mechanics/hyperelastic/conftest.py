# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

from typing import Callable, NamedTuple

import numpy as np
import pytest

from easyfea import ElemType, MatrixType, Mesh
from easyfea.fem import FeArray, Kinematics
from easyfea.models.mechanics.hyperelastic import (
    AutoDiff,
    CiarletGeymonat,
    HolzapfelOgden,
    MooneyRivlin,
    NeoHookean,
    SaintVenantKirchhoff,
    _Hyperelastic,
    create_hyperelastic_potential,
)

from tests._checks import rel_error

LMBDA, MU = 121153.0, 80769.0
K, K1, K2 = 200.0, 30.0, 8.0
TAU = 0.5
FIBER = np.array([1.0, 2.0, 2.0])

# passive myocardium, Holzapfel & Ogden (2009), in Pa
HO = dict(
    C0=19.0 / 2 / 8.023,
    C1=8.023,
    C2=6157.0 / 2 / 16.026,
    C3=16.026,
    C4=827.0 / 2 / 11.12,
    C5=11.12,
    C6=72.0 / 2 / 11.436,
    C7=11.436,
    K=1e6,
    Mu1=0.0,
    Mu2=0.0,
    ks=100.0,
)
T1 = np.array([1.0, 0.0, 0.0])
T2 = np.array([0.0, 1.0, 0.0])

METHODS = ["compute_strain_energy", "compute_dWde", "compute_d2Wde"]
DIMS = (1, 2, 3)

PLANE_GRAD_U = np.array([[0.1, 0.05, 0.0], [0.02, -0.06, 0.0], [0.0, 0.0, 0.0]])
F_PLANE = np.eye(3) + PLANE_GRAD_U


class Law(NamedTuple):
    """A shipped law with its jax potential: `potential(C, *aux)`, `make()` the law, the `aux` and the `in_axes` of the potential."""

    potential: Callable
    make: Callable[[], _Hyperelastic]
    aux: tuple
    in_axes: object


def ciarlet_geymonat_potential(C):
    """The Ciarlet-Geymonat potential in jax, at module level: `AutoDiff` pickles it by module and name."""
    import jax.numpy as jnp

    I1 = jnp.trace(C)
    I2 = (I1**2 - jnp.trace(C @ C)) / 2
    I3 = jnp.linalg.det(C)
    J1, J2, J = I1 * I3 ** (-1 / 3), I2 * I3 ** (-2 / 3), jnp.sqrt(I3)
    return K1 * (J1 - 3) + K2 * (J2 - 3) + K * (J - 1 - jnp.log(J))


@pytest.fixture
def jnp():
    """`jax.numpy` in float64, or a skip when jax is absent."""
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    return jax.numpy


@pytest.fixture
def potentials(jnp) -> dict[str, Callable]:
    """The jax potentials of the shipped laws, restated once, by law name. The names follow ComputeHyperelasticLaws.py, the sympy source of the hand-written derivatives."""

    def invariants(C):
        I1 = jnp.trace(C)
        return I1, (I1**2 - jnp.trace(C @ C)) / 2, jnp.linalg.det(C)

    def reduced(I1, I2, I3):
        return I1 * I3 ** (-1 / 3), I2 * I3 ** (-2 / 3), jnp.sqrt(I3)

    def neo_hookean(C):
        J1, _, _ = reduced(*invariants(C))
        return K * (J1 - 3)

    def mooney_rivlin(C):
        J1, J2, J = reduced(*invariants(C))
        return K1 * (J1 - 3) + K2 * (J2 - 3) + K * (J - 1) ** 2

    def saint_venant_kirchhoff(C):
        I1, I2, I3 = invariants(C)
        return (
            I1**2 * (LMBDA / 8 + MU / 4)
            - I1 * (3 * LMBDA / 4 + MU / 2)
            - I2 * MU / 2
            + 0.5 * K * (I3 - 1) ** 2
            + 9 * LMBDA / 8
            + 3 * MU / 4
        )

    def holzapfel_ogden(C, T1, T2):
        """Two fibre directions, three anisotropic invariants, and a sigmoid tension/compression switch."""
        J1, J2, J = reduced(*invariants(C))
        I4 = T1 @ C @ T1
        I6 = T2 @ C @ T2
        I8 = T1 @ C @ T2

        def chi(Ii):
            return 1 / (1 + jnp.exp(-HO["ks"] * (Ii - 1)))

        return (
            HO["C0"] * (jnp.exp(HO["C1"] * (J1 - 3)) - 1)
            + HO["C2"] * chi(I4) * (jnp.exp(HO["C3"] * (I4 - 1) ** 2) - 1)
            + HO["C4"] * chi(I6) * (jnp.exp(HO["C5"] * (I6 - 1) ** 2) - 1)
            + HO["C6"] * (jnp.exp(HO["C7"] * I8**2) - 1)
            + HO["K"] / 4 * (J**2 - 1 - 2 * jnp.log(J))
            + HO["Mu1"] * (J1 - 3)
            + HO["Mu2"] * (J2 - 3)
        )

    return {
        "NeoHookean": neo_hookean,
        "MooneyRivlin": mooney_rivlin,
        "CiarletGeymonat": ciarlet_geymonat_potential,
        "SaintVenantKirchhoff": saint_venant_kirchhoff,
        "HolzapfelOgden": holzapfel_ogden,
    }


@pytest.fixture
def laws(potentials) -> dict[str, Law]:
    """Every shipped law with its jax potential."""
    return {
        "HolzapfelOgden": Law(
            potentials["HolzapfelOgden"],
            lambda: HolzapfelOgden(T1=T1, T2=T2, **HO),
            (T1, T2),
            (0, None, None),
        ),
        "NeoHookean": Law(potentials["NeoHookean"], lambda: NeoHookean(K=K), (), 0),
        "MooneyRivlin": Law(
            potentials["MooneyRivlin"],
            lambda: MooneyRivlin(K1=K1, K2=K2, K=K),
            (),
            0,
        ),
        "CiarletGeymonat": Law(
            potentials["CiarletGeymonat"],
            lambda: CiarletGeymonat(K1=K1, K2=K2, K=K),
            (),
            0,
        ),
        "SaintVenantKirchhoff": Law(
            potentials["SaintVenantKirchhoff"],
            lambda: SaintVenantKirchhoff(lmbda=LMBDA, mu=MU, K=K),
            (),
            0,
        ),
    }


@pytest.fixture
def laws_of_k() -> dict[str, Callable]:
    """Each law that has a `K`, as a function of it."""
    return {
        "NeoHookean": lambda k_arg: NeoHookean(k_arg),
        "MooneyRivlin": lambda k_arg: MooneyRivlin(K1, K2, k_arg),
        "CiarletGeymonat": lambda k_arg: CiarletGeymonat(K1, K2, k_arg),
        "SaintVenantKirchhoff": lambda k_arg: SaintVenantKirchhoff(LMBDA, MU, k_arg),
        "HolzapfelOgden": lambda k_arg: HolzapfelOgden(
            **{**HO, "K": k_arg}, T1=T1, T2=T2
        ),
    }


@pytest.fixture
def every_law(potentials) -> dict[str, Callable[..., _Hyperelastic]]:
    """Every shipped law and `AutoDiff`, built from its material parameters and the keyword options."""
    return {
        "NeoHookean": lambda **kw: NeoHookean(K, **kw),
        "MooneyRivlin": lambda **kw: MooneyRivlin(K1, K2, K, **kw),
        "CiarletGeymonat": lambda **kw: CiarletGeymonat(K1, K2, K, **kw),
        "SaintVenantKirchhoff": lambda **kw: SaintVenantKirchhoff(LMBDA, MU, K, **kw),
        "HolzapfelOgden": lambda **kw: HolzapfelOgden(T1=T1, T2=T2, **HO, **kw),
        "AutoDiff": lambda **kw: AutoDiff(potentials["CiarletGeymonat"], **kw),
    }


@pytest.fixture
def kinematics_of(construct_mesh: Callable[..., Mesh]) -> Callable[..., Kinematics]:
    """`kinematics_of(dim, seed=0)`: six one-point elements under a random displacement: one (ne, nq) in every dimension, so jax compiles each potential once."""

    def construct(dim: int, seed: int = 0) -> Kinematics:
        if dim == 1:
            mesh = construct_mesh(ElemType.SEG2, num_cells=6)
        elif dim == 2:
            mesh = construct_mesh(ElemType.TRI3, num_cells=(3, 1))
        else:
            mesh = construct_mesh(ElemType.TETRA4)
        u = np.random.default_rng(seed).normal(0.0, 0.02, mesh.num_nodes * dim)
        return Kinematics(mesh.group_elem, u, MatrixType.RIGI)

    return construct


@pytest.fixture
def kinematics(kinematics_of) -> Kinematics:
    """The 3D `kinematics_of`, for the tests that do not vary the dimension."""
    return kinematics_of(3)


@pytest.fixture
def affine3(affine_kinematics) -> Kinematics:
    """3D affine kinematics, whose Green-Lagrange strain is `(F^T F - I) / 2` of `F_3D`."""
    return affine_kinematics(3).kinematics


@pytest.fixture
def plane_strain(affine_kinematics) -> Callable[..., Kinematics]:
    """`plane_strain(dim, scale=1.0)`: `affine_kinematics` of the in-plane `PLANE_GRAD_U`, F33 = 1, in 3D as in 2D."""

    def construct(dim: int, scale: float = 1.0) -> Kinematics:
        return affine_kinematics(dim, scale=scale, grad_u=PLANE_GRAD_U).kinematics

    return construct


@pytest.fixture
def fibers() -> Callable[..., tuple[FeArray, FeArray]]:
    """`fibers(kinematics, scale=1.0)`: in-plane fibre pairs rotating from element to element, `scale` long."""

    def construct(kinematics: Kinematics, scale: float = 1.0):
        ne, nq = kinematics.compute_jacobian().shape
        angle = np.linspace(-np.pi / 3, np.pi / 3, ne)[:, None] * np.ones((1, nq))
        zero = np.zeros_like(angle)
        T1_e_q = np.stack([np.cos(angle), np.sin(angle), zero], -1)
        T2_e_q = np.stack([-np.sin(angle), np.cos(angle), zero], -1)
        return FeArray.asfearray(scale * T1_e_q), FeArray.asfearray(scale * T2_e_q)

    return construct


@pytest.fixture
def active() -> Callable[..., _Hyperelastic]:
    """`active(kinematics, tau=TAU)`: SVK with a fibre along `FIBER`, 3 long, under the active stress `tau`."""

    def construct(kinematics: Kinematics, tau=TAU) -> _Hyperelastic:
        ne, nq = kinematics.compute_jacobian().shape
        material = SaintVenantKirchhoff(LMBDA, MU)
        material.set_active_stress_vec(
            FeArray.asfearray(np.broadcast_to(FIBER, (ne, nq, 3)))
        )
        material.active_stress = tau
        return material

    return construct


TOL = 1e-12


@pytest.fixture
def matches_autodiff(laws, kinematics_of, subtests) -> Callable[[str, str], None]:
    """`matches_autodiff(law_name, method)`: `method` of the law, in every dimension, is the autodiff of its jax potential."""

    def check(law_name: str, method: str) -> None:
        potential, make, aux, in_axes = laws[law_name]
        reference = create_hyperelastic_potential(potential, in_axes)[
            METHODS.index(method)
        ]
        for dim in DIMS:
            kinematics = kinematics_of(dim)
            with subtests.test(
                "matches autodiff of the jax potential", law=law_name, dim=dim
            ):
                actual = getattr(make(), method)(kinematics)
                assert rel_error(reference(kinematics, *aux), actual) < TOL

    return check


@pytest.fixture
def checks_k_field(laws_of_k, kinematics, subtests) -> Callable[[str], None]:
    """`checks_k_field(method)`: a `K` held as a field is each point's own law, and a field of another shape raises at the computation, for every law that has a `K`."""

    def check(method: str) -> None:
        # TETRA4 at mass: 4 points per element, so per element and per point differ
        at_points = Kinematics(
            kinematics.group_elem, kinematics.displacement, MatrixType.MASS
        )
        ne, nq = at_points.compute_I1().shape
        K_e = 100.0 * np.arange(1, ne + 1)
        K_e_q = K_e[:, None] + np.arange(nq)
        for name, law in laws_of_k.items():
            for shape, k_arg in (("(Ne,)", K_e), ("(Ne, Nq)", K_e_q)):
                with subtests.test(
                    "K as a field is each point's own law", law=name, shape=shape
                ):
                    actual = getattr(law(k_arg), method)(at_points)
                    for e, q in ((0, 0), (0, nq - 1), (ne - 1, 0)):
                        K_point = float(K_e_q[e, q] if k_arg is K_e_q else K_e[e])
                        expected = getattr(law(K_point), method)(at_points)
                        assert np.array_equal(actual[e, q], expected[e, q])
            with subtests.test(
                "a K field of another shape raises at the computation", law=name
            ):
                with pytest.raises(ValueError, match="leading axes"):
                    getattr(law(np.ones(ne + 1)), method)(kinematics)
                with pytest.raises(ValueError, match="leading axes"):
                    getattr(law(np.ones((ne, 1, 2))), method)(kinematics)

    return check

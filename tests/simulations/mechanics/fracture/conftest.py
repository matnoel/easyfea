# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""The phase-field simulations of these tests: bars carrying an injected state, and the loading steps."""

from typing import Callable

import numpy as np
import pytest

from easyfea import ElemType, Mesh, models, simulations
from easyfea.fem import FeArray
from easyfea.geoms import Rectangle
from easyfea.models.mechanics.fracture import phasefield


E, v = 210e3, 0.3
GC, L0 = 2.7, 0.1
DAMAGE = 0.3
"""Uniform damage of the affine states."""
STRAIN = 0.02  # past the AT1 threshold, so both regularizations damage

PhaseField = simulations.mechanics.fracture.PhaseField


@pytest.fixture
def bar(construct_mesh) -> Mesh:
    """4 QUAD4 in a row."""
    return construct_mesh(ElemType.QUAD4, num_cells=(4, 1))


@pytest.fixture
def crack_bar() -> Mesh:
    """A 1 × h bar of 200 QUAD4 in a row, h = L0 / 20: resolves a crack profile from x = 0."""
    h = L0 / 20
    contour = Rectangle((0, 0), (1, h), h)
    return contour.create_mesh_2d([], ElemType.QUAD4, is_organised=True)


class _AllTensile(phasefield.split._Split):
    """A user split: all of C is tensile, Bourdin's stiffnesses without its zz rules."""

    def compute(self, law, epsilon):
        C = self._get_stiffness(law, epsilon)
        return C, FeArray.zeros(*C.shape)


@pytest.fixture
def all_tensile_split() -> phasefield.split._Split:
    """A user split that implements only `compute`: all of C is tensile."""
    return _AllTensile()


@pytest.fixture
def he_at1_model() -> Callable[[], phasefield.PhaseField]:
    """`he_at1_model()`: 2D He split, AT1, Gc = 1, l0 = 0.01."""
    return lambda: phasefield.PhaseField(
        1,
        0.01,
        split=phasefield.split.He(),
        regularization=phasefield.regularization.AT1(),
    )


@pytest.fixture
def bar_phasefield(make_phasefield, inject_bar) -> Callable[..., PhaseField]:
    """`bar_phasefield(mesh, split=Bourdin(), regularization=AT2(), d=0.0, strain=STRAIN)`: a bar pulled by `strain`, its exact displacement and a uniform damage `d` injected: never solved."""

    def make(
        mesh: Mesh,
        split=None,
        regularization=None,
        d: float = 0.0,
        strain: float = STRAIN,
    ) -> PhaseField:
        pfm = phasefield.PhaseField(
            GC,
            L0,
            split=split or phasefield.split.Bourdin(),
            regularization=regularization or phasefield.regularization.AT2(),
        )
        simu = make_phasefield(mesh, model=pfm)
        inject_bar(simu, strain, v)
        simu._set_dofs_values(
            simu.D, np.full(mesh._get_function_space(simu.D).num_nodes, d)
        )
        return simu

    return make


@pytest.fixture
def affine_phasefield(make_phasefield, inject_affine) -> Callable[..., PhaseField]:
    """`affine_phasefield(mesh, split, d=DAMAGE)`: an isotropic (plane strain) phase field with an affine displacement and a uniform damage `d` injected: never solved."""

    def make(mesh: Mesh, split, d: float = DAMAGE) -> PhaseField:
        pfm = phasefield.PhaseField(
            GC, L0, split=split, regularization=phasefield.regularization.AT2()
        )
        simu = make_phasefield(mesh, models.mechanics.elastic.Isotropic(E, v), pfm)
        inject_affine(simu, simu.U)
        simu._set_dofs_values(
            simu.D, np.full(mesh._get_function_space(simu.D).num_nodes, d)
        )
        return simu

    return make


@pytest.fixture
def two_groups(make_phasefield, construct_mesh) -> Callable[[], PhaseField]:
    """`two_groups()`: a Bourdin AT2 phase field (plane stress) on a bar of QUAD4 beside TRI3: two groups."""

    def make() -> PhaseField:
        pfm = phasefield.PhaseField(
            GC,
            L0,
            split=phasefield.split.Bourdin(),
            regularization=phasefield.regularization.AT2(),
        )
        mesh = construct_mesh(ElemType.QUAD4, ElemType.TRI3, num_cells=(2, 1))
        return make_phasefield(mesh, model=pfm)

    return make


@pytest.fixture
def pulled_steps(add_bar_supports) -> Callable[..., None]:
    """`pulled_steps(simu, loads, save=lambda step: True, between=lambda simu: None)`: pulls the bar end to each of `loads` (in units of `L0`), twice as far at its top, converged on d alone; calls `between` after each solve and saves the steps `save` picks."""

    def pull(simu: PhaseField, loads, save=lambda step: True, between=lambda s: None):
        mesh = simu.mesh
        length, height = mesh.coord[:, :2].max(0)
        nodes_pulled = mesh.get_nodes_where(lambda x, y, z: x == length)
        for step, ud in enumerate(loads):
            simu.reset_bc()
            add_bar_supports(simu)
            simu.add_dirichlet(
                nodes_pulled, [lambda x, y, z: ud * L0 * (1 + y / height)], ["x"]
            )
            simu.solve(tol_conv=1e-6, conv_option=0)
            between(simu)
            if save(step):
                simu.save_iter()

    return pull

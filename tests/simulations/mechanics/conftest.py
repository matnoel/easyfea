# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""The mechanics simulations the tests of this package build, and the states they inject."""

import functools
from typing import Callable

import numpy as np
import pytest

from easyfea import ElemType, Mesh, models, simulations
from easyfea.geoms import Circle
from easyfea.simulations import _Simu

from tests._checks import GRAD, affine_u, bar_displacement, nearest_rows, node_dofs

E, v = 210e3, 0.3


# ----------------------------------------------
# Constructors: a test that has its constructor under test builds through these
# ----------------------------------------------


@pytest.fixture
def make_elastic() -> Callable[..., simulations.mechanics.Elastic]:
    """`make_elastic(mesh, material=None, **kwargs)`: an `Elastic` of `material` (default isotropic, E = 210e3, v = 0.3, plane strain)."""

    def make(mesh: Mesh, material=None, **kwargs):
        if material is None:
            material = models.mechanics.elastic.Isotropic(E, v)
        return simulations.mechanics.Elastic(mesh, material, **kwargs)

    return make


@pytest.fixture
def make_hyperelastic() -> Callable[..., simulations.mechanics.Hyperelastic]:
    """`make_hyperelastic(mesh, material=None, **kwargs)`: a `Hyperelastic` of `material` (default NeoHookean, K = 5e4)."""

    def make(mesh: Mesh, material=None, **kwargs):
        if material is None:
            material = models.mechanics.hyperelastic.NeoHookean(K=5e4)
        return simulations.mechanics.Hyperelastic(mesh, material, **kwargs)

    return make


@pytest.fixture
def make_incompressible() -> Callable[
    ..., simulations.mechanics.IncompressibleHyperelastic
]:
    """`make_incompressible(mesh, material=None)`: an `IncompressibleHyperelastic` of `material` (default NeoHookean, K = 1)."""

    def make(mesh: Mesh, material=None, **kwargs):
        if material is None:
            material = models.mechanics.hyperelastic.NeoHookean(1.0)
        return simulations.mechanics.IncompressibleHyperelastic(
            mesh, material, **kwargs
        )

    return make


@pytest.fixture
def make_inelastic() -> Callable[..., simulations.mechanics.Inelastic]:
    """`make_inelastic(mesh, behavior)`: an `Inelastic` of `behavior`."""

    def make(mesh: Mesh, behavior, **kwargs):
        return simulations.mechanics.Inelastic(mesh, behavior, **kwargs)

    return make


@pytest.fixture
def make_phasefield() -> Callable[..., simulations.mechanics.fracture.PhaseField]:
    """`make_phasefield(mesh, material, model)`: a `PhaseField` of an isotropic material and a phase-field model."""

    def make(mesh: Mesh, material=None, model=None, **kwargs):
        if material is None:
            material = models.mechanics.elastic.Isotropic(E, v, is_plane_strain=False)
        return simulations.mechanics.fracture.PhaseField(
            mesh, material, model, **kwargs
        )

    return make


# ----------------------------------------------
# Bars, supports and injected states
# ----------------------------------------------


@pytest.fixture
def bar_meshes(construct_mesh) -> dict[str, Mesh]:
    """A bar in one group (TRI3), and two bars of two groups (QUAD4 beside TRI3, HEXA8 beside PRISM6)."""
    return {
        "TRI3": construct_mesh(ElemType.TRI3, num_cells=(4, 1)),
        "QUAD4+TRI3": construct_mesh(ElemType.QUAD4, ElemType.TRI3, num_cells=(2, 1)),
        "HEXA8+PRISM6": construct_mesh(
            ElemType.HEXA8, ElemType.PRISM6, num_cells=(2, 1, 1)
        ),
    }


@pytest.fixture
def add_bar_supports() -> Callable[[_Simu], None]:
    """`add_bar_supports(simu)`: rollers on the x = 0, y = 0 (and z = 0) planes, so the bar expands freely and any homogeneous state is exact."""
    planes = (
        lambda x, y, z: x == 0,
        lambda x, y, z: y == 0,
        lambda x, y, z: z == 0,
    )

    def add(simu: _Simu) -> None:
        mesh = simu.mesh
        for unknown, plane in zip(("x", "y", "z")[: mesh.dim], planes):
            simu.add_dirichlet(mesh.get_nodes_where(plane), [0], [unknown])

    return add


@pytest.fixture
def pull_bar(add_bar_supports) -> Callable[[_Simu, float], None]:
    """`pull_bar(simu, ud)`: the supports of `add_bar_supports` and ux = `ud` on the far end x = L."""

    def pull(simu: _Simu, ud: float) -> None:
        mesh = simu.mesh
        length = mesh.coord[:, 0].max()
        add_bar_supports(simu)
        simu.add_dirichlet(
            mesh.get_nodes_where(lambda x, y, z: x == length), [ud], ["x"]
        )

    return pull


@pytest.fixture
def inject_bar() -> Callable[..., _Simu]:
    """`inject_bar(simu, strain, lateral=v)`: the exact displacement of a bar of strain `strain` along x set as `simu`'s u, never solved; `lateral` is the contraction ratio (v in plane stress and in 3D, v / (1 - v) in plane strain)."""

    def inject(simu: _Simu, strain: float, lateral: float = v) -> _Simu:
        coord = simu.mesh._get_function_space(simu.problem_type).get_mesh().coord
        length = coord[:, 0].max()
        u = bar_displacement(coord, length, strain * length, lateral, simu.mesh.dim)
        simu._set_dofs_values(simu.problem_type, u.ravel())
        return simu

    return inject


@pytest.fixture
def pulled_bar(
    make_elastic, inject_bar
) -> Callable[..., simulations.mechanics.Elastic]:
    """`pulled_bar(mesh, ud=1e-3)`: an isotropic `Elastic` (E = 210e3, v = 0.3, plane stress) of `mesh` pulled by `ud` at its far end, its exact displacement injected: never solved."""

    def pull(mesh: Mesh, ud: float = 1e-3) -> simulations.mechanics.Elastic:
        material = models.mechanics.elastic.Isotropic(E, v, is_plane_strain=False)
        simu = make_elastic(mesh, material)
        return inject_bar(simu, ud / mesh.coord[:, 0].max())

    return pull


@pytest.fixture
def inject_affine() -> Callable[..., None]:
    """`inject_affine(simu, problem_type, grad=GRAD)`: the affine displacement of `grad` set as the `problem_type` solution of `simu`, never solved."""

    def inject(simu: _Simu, problem_type, grad: np.ndarray = GRAD) -> None:
        coord = simu.mesh._get_function_space(problem_type).get_mesh().coord
        simu._set_dofs_values(problem_type, affine_u(coord, simu.mesh.dim, grad))

    return inject


@pytest.fixture
def inject_uneven_stretch() -> Callable[[_Simu, float], None]:
    """`inject_uneven_stretch(simu, amplitude)`: ux = `amplitude`·x(1 + yz) on the space of the 3D `simu`, a state no solve gave."""

    def inject(simu: _Simu, amplitude: float) -> None:
        space = simu.mesh._get_function_space(simu.problem_type)
        x, y, z = space.get_mesh().coord.T
        u = np.zeros((x.size, 3))
        u[:, 0] = amplitude * x * (1 + y * z)
        simu._set_dofs_values(simu.problem_type, u.ravel())

    return inject


@pytest.fixture
def dofs_of_iso() -> Callable[[_Simu, _Simu], np.ndarray]:
    """`dofs_of_iso(simu, iso)`: the DOFs of `iso` at the points of `simu`'s space, in `simu`'s order."""

    def dofs(simu: _Simu, iso: _Simu) -> np.ndarray:
        coord = simu.mesh._get_function_space(simu.problem_type).get_mesh().coord
        rows = nearest_rows(coord, iso.mesh.coord)
        return node_dofs(rows, simu.get_num_dofs_per_node())

    return dofs


@functools.cache
def _cylinder(elem_type: ElemType) -> Mesh:
    circle = Circle((0, 0), 2.0, 0.6)
    return circle.create_mesh_extrusion([], (0, 0, 0.5), [2], elem_type)


@pytest.fixture
def cylinder() -> Callable[[ElemType], Mesh]:
    """`cylinder(elem_type)`: unit radius, height 0.5, coarse: curved sides on a quadratic geometry."""
    return lambda elem_type: _cylinder(elem_type).copy()

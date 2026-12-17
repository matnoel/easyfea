# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""The mechanics simulations the tests of this package build, and the states they inject."""

import functools
import itertools
from typing import Callable, NamedTuple

import numpy as np
import pytest

from scipy import sparse

from easyfea import ElemType, Mesh, models, simulations
from easyfea.fem import GroupElemFactory, operators
from easyfea.geoms import Circle
from easyfea.models.mechanics import inelastic
from easyfea.simulations import _Simu

from tests._checks import bar_displacement, nearest_rows, node_dofs
from tests.simulations.mechanics._checks import (
    GRAD,
    affine_u,
    inf_sup_beta,
    uniaxial_stretch,
    uniaxial_stretch_u,
    scatter,
)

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
            nodes = mesh.get_nodes_where(plane, problem_type=simu.problem_type)
            simu.add_dirichlet(nodes, [0], [unknown])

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


# ----------------------------------------------
# Incompressible hyperelasticity: pairs, stretch and inf-sup
# ----------------------------------------------

U = simulations.mechanics.Hyperelastic.problem_type
P = simulations.mechanics.IncompressibleHyperelastic.P
STRETCH = 1.1


@functools.cache
def _kuhn_cube(layers: int) -> Mesh:
    n = layers + 1
    coord = np.array(list(itertools.product(range(n), repeat=3))) / layers
    connect = []
    for cell in itertools.product(range(layers), repeat=3):
        for axes in itertools.permutations(np.eye(3, dtype=int)):
            tet = np.cumsum([np.array(cell), *axes], axis=0) @ [n * n, n, 1]
            connect.append(tet if np.linalg.det(axes) > 0 else tet[[0, 1, 3, 2]])
    group_elem = GroupElemFactory.create(ElemType.TETRA4, np.array(connect), coord)
    return Mesh({ElemType.TETRA4: group_elem})


@pytest.fixture
def kuhn_cube() -> Mesh:
    """TETRA4 unit cube of 2 × 2 × 2 cells, each split in 6 tets around its main diagonal: no tet without an interior vertex."""
    return _kuhn_cube(2).copy()


@pytest.fixture
def pair_meshes(construct_mesh) -> dict[str, Callable[[], Mesh]]:
    """The 5 Taylor–Hood pairs over their geometry, P2 u on a linear mesh, and the mixed groups."""
    T, Q, H, PR = ElemType.TRI6, ElemType.QUAD9, ElemType.HEXA27, ElemType.PRISM18
    return {
        "TRI6": lambda: construct_mesh(T, num_cells=2),
        "QUAD9": lambda: construct_mesh(Q, num_cells=2),
        "TETRA10": lambda: construct_mesh(ElemType.TETRA10, num_cells=2),
        "HEXA27": lambda: construct_mesh(H, num_cells=2),
        "PRISM18": lambda: construct_mesh(PR, num_cells=1),
        "P2 on TETRA4": lambda: construct_mesh(
            ElemType.TETRA4, num_cells=2
        )._with_function_space(U, 2),
        "TRI6+QUAD9": lambda: construct_mesh(Q, T, num_cells=2),
        "HEXA27+PRISM18": lambda: construct_mesh(H, PR, num_cells=(1, 2, 2)),
        "P2 on TETRA4+PRISM6": lambda: construct_mesh(
            ElemType.TETRA4, ElemType.PRISM6, num_cells=(2, 2, 1)
        )._with_function_space(U, 2),
    }


@pytest.fixture
def uniaxial_bcs() -> Callable[[_Simu], None]:
    """`uniaxial_bcs(simu)`: rollers on the x, y (and z) = 0 sides, the x = max side pulled to `STRETCH` times the length, the others free."""

    def add(simu: _Simu) -> None:
        mesh = simu.mesh
        length = mesh.coord[:, 0].max()
        nodes_pulled = mesh.get_nodes_where(lambda x, y, z: x == length, problem_type=U)
        simu.add_dirichlet(nodes_pulled, [(STRETCH - 1) * length], ["x"])
        for index, unknown in enumerate(simu.get_field_components()):
            nodes = mesh.get_nodes_where(lambda *xyz: xyz[index] == 0, problem_type=U)
            simu.add_dirichlet(nodes, [0], [unknown])

    return add


@pytest.fixture
def assembled_system() -> Callable[[_Simu, np.ndarray], tuple]:
    """`assembled_system(simu, x)`: tangent and right-hand side of ``[u | p]`` at `x`, standing in for Newton's current solution."""

    def assemble(simu: _Simu, x: np.ndarray) -> tuple[sparse.csr_matrix, np.ndarray]:
        size = simu.displacement.size
        return simu._assemble_solver_system((U, P), {U: x[:size], P: x[size:]})

    return assemble


def _smooth_map(coord: np.ndarray) -> np.ndarray:
    """Non-affine map of the box [0, n]^dim onto itself, its boundary fixed."""
    dim = 2 if np.allclose(coord[:, 2], 0) else 3
    size = np.where(coord.max(0) > 0, coord.max(0), 1.0)
    c = coord / size
    f = np.prod(np.sin(np.pi * c[:, :dim]), axis=1)
    mapped = c.copy()
    mapped[:, 0] += 0.15 * f * np.cos(np.pi * c[:, 1])
    mapped[:, 1] += 0.15 * f * np.cos(np.pi * c[:, 0])
    return mapped * size


@pytest.fixture
def smooth_map() -> Callable[[np.ndarray], np.ndarray]:
    """`smooth_map(coord)`: a non-affine map of a box onto itself, its boundary fixed."""
    return _smooth_map


@pytest.fixture
def inf_sup(make_incompressible) -> Callable[..., tuple[float, int]]:
    """`inf_sup(mesh, is_clamped, is_distorted=False)`: `inf_sup_beta` of the assembled K_pu at u = 0, against the vector H¹ seminorm and p's mass, with u = 0 where `is_clamped(coord)`; the mesh is distorted by `smooth_map` if asked."""

    def run(mesh: Mesh, is_clamped: Callable, is_distorted: bool = False):
        simu = make_incompressible(mesh)
        mesh = simu.mesh
        if is_distorted:
            mesh.coord = _smooth_map(mesh.coord)
        space_u = simu._get_function_space(U)
        space_p = simu._get_function_space(P)
        dim = mesh.dim
        nu, np_ = space_u.num_nodes * dim, space_p.num_nodes
        size = nu + np_

        x = np.zeros(size)
        K_pu = simu._assemble_solver_system((U, P), {U: x[:nu], P: x[nu:]})[0][nu:, :nu]
        H1 = sparse.csr_matrix((nu, nu))
        M = sparse.csr_matrix((np_, np_))
        for group_elem, u_group, p_group in zip(
            mesh.get_list_group_elem(dim),
            space_u.get_list_group_elem(dim),
            space_p.get_list_group_elem(dim),
        ):
            assembly_u = space_u.get_assembly(group_elem, dim)
            assembly_p = space_p.get_assembly(group_elem, 1)
            H1 = H1 + scatter(
                operators.bilinear.grad_u_grad_v(u_group, num_dofs_per_node=dim),
                assembly_u,
                assembly_u,
                (nu, nu),
            )
            M = M + scatter(
                operators.bilinear.uv(p_group), assembly_p, assembly_p, (np_, np_)
            )

        free = np.flatnonzero(~np.repeat(is_clamped(space_u.coord), dim))
        return inf_sup_beta(K_pu, H1, M, free)

    return run


# ----------------------------------------------
# Inelastic: behaviors written on the contract, and the step that commits them
# ----------------------------------------------

ALPHA = 1e-5
"""Thermal expansion of `_ThermoElastic`."""


class _Linear(inelastic._Behavior):
    """Linear elasticity written as a behavior: no internal variable."""

    def update(self, eps, z, dt, **external):
        return self.stress(eps, z), z

    def stress(self, eps, z, **external):
        return self.C @ eps


class _ThermoElastic(inelastic._Behavior):
    """Reads the temperature change T."""

    class Externals(NamedTuple):
        T: float

    def update(self, eps, z, dt, T):
        return self.stress(eps, z, T=T), z

    def stress(self, eps, z, T):
        return self.C @ (eps - ALPHA * T * inelastic.ONE)


@pytest.fixture
def linear_behavior() -> type[_Linear]:
    """The `_Linear` behavior class: `linear_behavior(elastic)`."""
    return _Linear


@pytest.fixture
def thermo_behavior() -> type[_ThermoElastic]:
    """The `_ThermoElastic` behavior class: `thermo_behavior(elastic)`, which reads the external T."""
    return _ThermoElastic


@pytest.fixture
def solve_step(add_bar_supports) -> Callable[..., None]:
    """`solve_step(simu, strain=None, clamped=False, save=False, conditions=None)`: resets the conditions, then solves, which commits the internal variables. `strain` pulls the far end x = L by `strain`·L (on symmetry rollers, so the stress stays uniaxial, or clamped at x = 0 if `clamped`); without it the bar is free to expand on the rollers. `conditions(simu)` sets the conditions instead."""

    def step(simu, strain=None, clamped=False, save=False, conditions=None) -> None:
        mesh = simu.mesh
        length = mesh.coord[:, 0].max()
        simu.reset_bc()
        if conditions is not None:
            conditions(simu)
        else:
            if clamped:
                nodes_clamped = mesh.get_nodes_where(
                    lambda x, y, z: x == 0, problem_type=simu.problem_type
                )
                simu.add_dirichlet(
                    nodes_clamped, [0] * mesh.dim, simu.get_field_components()
                )
            else:
                add_bar_supports(simu)
            if strain is not None:
                nodes_pulled = mesh.get_nodes_where(
                    lambda x, y, z: x == length, problem_type=simu.problem_type
                )
                simu.add_dirichlet(nodes_pulled, [strain * length], ["x"])
        simu.solve()
        if save:
            simu.save_iter()

    return step


@pytest.fixture
def commit_step(inject_bar, inject_affine) -> Callable[..., None]:
    """`commit_step(simu, strain=0.0, lateral=0.0, save=False, grad=None)`: a step with no solve. The uniform state of a bar of strain `strain` along x (or the affine one of `grad`) is set as `simu`'s u, and committed as the internal variables a converged solve would commit; `lateral` is the contraction ratio. `save` records it."""

    def step(simu, strain=0.0, lateral=0.0, save=False, grad=None) -> None:
        if grad is None:
            inject_bar(simu, strain, lateral)
        else:
            inject_affine(simu, simu.problem_type, grad)
        simu._commit_internal_and_external_states()
        if save:
            simu.save_iter()

    return step


@pytest.fixture
def plate(construct_mesh) -> Mesh:
    """4 QUAD4 in a row, in one group."""
    return construct_mesh(ElemType.QUAD4, num_cells=(4, 1))


@pytest.fixture
def block(construct_mesh) -> Mesh:
    """4 HEXA8 in a row."""
    return construct_mesh(ElemType.HEXA8, num_cells=(4, 1, 1))


@pytest.fixture
def plastic() -> Callable[..., inelastic.Plasticity]:
    """`plastic(elastic=None)`: von Mises plasticity (yield 250, linear hardening 2000) of `elastic` (default isotropic, E = 210e3, v = 0.3)."""

    def make(elastic=None) -> inelastic.Plasticity:
        if elastic is None:
            elastic = models.mechanics.elastic.Isotropic(E=E, v=v)
        return inelastic.Plasticity(
            elastic,
            inelastic.yield_surface.VonMises(250.0),
            inelastic.isotropic_hardening.Linear(2000.0),
        )

    return make


@pytest.fixture
def relaxed_plate(
    make_inelastic, construct_mesh, commit_step
) -> Callable[[], simulations.mechanics.Inelastic]:
    """`relaxed_plate()`: a Maxwell plate (plane stress, dt = 0.5) pulled and relaxed in 2 saved steps."""

    def make():
        plate = construct_mesh(ElemType.QUAD4, num_cells=(4, 1))
        elastic = models.mechanics.elastic.Isotropic(E=E, v=v, is_plane_strain=False)
        simu = make_inelastic(
            plate, inelastic.Maxwell(elastic, [0.3, 0.2], [1.0, 10.0])
        )
        simu.dt = 0.5
        for _ in range(2):
            commit_step(simu, 1 / 120, save=True)
        return simu

    return make


@pytest.fixture
def rotated_transversely_isotropic() -> Callable[
    ..., models.mechanics.elastic.TransverselyIsotropic
]:
    """`rotated_transversely_isotropic(plane_stress=False)`: a transversely isotropic law whose axes are turned by 0.4 rad in plane."""

    def make(plane_stress: bool = False):
        return models.mechanics.elastic.TransverselyIsotropic(
            El=30e3,
            Et=10e3,
            Gl=5e3,
            vl=0.25,
            vt=0.35,
            axis_l=(np.cos(0.4), np.sin(0.4), 0),
            axis_t=(-np.sin(0.4), np.cos(0.4), 0),
            is_plane_strain=not plane_stress,
        )

    return make


@pytest.fixture
def svk_bar(make_hyperelastic) -> Callable[..., simulations.mechanics.Hyperelastic]:
    """`svk_bar(mesh, strain=1e-4)`: a Saint-Venant-Kirchhoff bar (lmbda = 1e5, mu = 8e4) stretched along x alone (ux = strain·x), injected: never solved."""

    def make(mesh: Mesh, strain: float = 1e-4):
        material = models.mechanics.hyperelastic.SaintVenantKirchhoff(1e5, 8e4)
        simu = make_hyperelastic(mesh, material)
        u = np.zeros((mesh.num_nodes, mesh.dim))
        u[:, 0] = strain * mesh.coord[:, 0]
        simu._set_dofs_values(simu.problem_type, u.ravel())
        return simu

    return make


@pytest.fixture
def holzapfel_ogden() -> Callable[
    [float], models.mechanics.hyperelastic.HolzapfelOgden
]:
    """`holzapfel_ogden(K)`: both fibres along x: transversely isotropic, so a stretch along x stays uniaxial."""

    def make(K: float):
        return models.mechanics.hyperelastic.HolzapfelOgden(
            C0=1.0,
            C1=1.0,
            C2=1.0,
            C3=1.0,
            C4=1.0,
            C5=1.0,
            C6=1.0,
            C7=1.0,
            K=K,
            Mu1=1.0,
            Mu2=1.0,
            T1=np.array([1.0, 0, 0]),
            T2=np.array([1.0, 0, 0]),
        )

    return make


@pytest.fixture
def stretch_u() -> Callable[[_Simu], np.ndarray]:
    """`stretch_u(simu)`: u of the free uniaxial state (`STRETCH` along x, K = 1) on the space of `simu`."""
    return lambda simu: uniaxial_stretch_u(
        simu._get_function_space(U).coord, simu.mesh.dim, STRETCH, 1.0
    )


@pytest.fixture
def at_exact_stretch(
    make_incompressible, pair_meshes, stretch_u
) -> Callable[[str], simulations.mechanics.IncompressibleHyperelastic]:
    """`at_exact_stretch(name)`: the pair `name` of u and p injected at the free uniaxial state (NeoHookean K = 1, `STRETCH`): never solved."""

    def make(name: str):
        simu = make_incompressible(pair_meshes[name]())
        p = uniaxial_stretch(simu.mesh.dim, STRETCH, 1.0)[1]
        simu._set_dofs_values(U, stretch_u(simu))
        simu._set_dofs_values(P, np.full(simu.pressure.size, p))
        return simu

    return make

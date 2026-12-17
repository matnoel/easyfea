# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

from typing import Callable

import numpy as np
import pytest

from easyfea import ElemType, Mesh, Mesher, SolverType, models, simulations
from easyfea.fem import Field, FeArray, operators
from easyfea.geoms import Points
from easyfea.simulations import Term, _Simu
from easyfea.simulations import _iterations
from easyfea.simulations._state import _SimuState
from easyfea.solvers import Backend, Newton
from easyfea.simulations.problem import Problem
from easyfea.utilities import _params, mpi

from tests._checks import nearest_rows, node_dofs

FlagsReassembly = Callable[[_Simu, Callable[[], None]], None]


def _assert_change_flags_reassembly(simu: _Simu, change: Callable[[], None]) -> None:
    for field_name in simu.fields:
        simu.assemble(field_name)
    assert not simu.needs_update

    change()

    assert simu.needs_update


@pytest.fixture(scope="session")
def assert_change_flags_reassembly() -> FlagsReassembly:
    """Factory: `(simu, change)` assembles every problem of `simu`, then checks `change()` flags it for reassembly."""
    return _assert_change_flags_reassembly


# ----------------------------------------------
# The saved states of `state_test.py` and `iterations_test.py`
# ----------------------------------------------

_ELASTIC = "ELASTIC"
_HEAT = "HEAT"
_SLICES = {_ELASTIC: slice(0, 6), _HEAT: slice(6, 9)}


@pytest.fixture
def initial_state() -> _SimuState:
    """Zero state of an elastic (6 DOFs) and a heat (3 DOFs) problem."""
    return _SimuState.create_initial(
        {_ELASTIC: 6, _HEAT: 3}, {"num_newton_iterations": 0}
    )


@pytest.fixture
def full_state(initial_state: _SimuState) -> _SimuState:
    """`initial_state` solved (u = 1, v = 2, a load), with a next external T and an internal H on TRI3, committed."""
    internal = {ElemType.TRI3: {"H": FeArray.asfearray(np.ones((2, 3)))}}
    state = initial_state.with_solved_dofs_values(
        _SLICES, np.ones(9), v=np.full(9, 2.0), load=np.ones(9)
    )
    state = state.with_next_externals(T=np.arange(4.0)).with_iter_record(
        num_newton_iterations=3
    )
    return state.with_committed_state(internal, ("T",))


@pytest.fixture
def rank_pieces() -> Callable[[int], list[Mesh]]:
    """`rank_pieces(n)`: a triangle meshed with QUAD4 and TRI3, split in `n` pieces, each one rank's mesh."""

    def pieces(num_processes: int) -> list[Mesh]:
        contour = Points([(0, 0), (2, 0), (0.3, 1)], 0.3)
        mesher = Mesher()
        surfaces, _, _ = mesher._create_surfaces(contour)
        mesher._organize_surfaces(surfaces, ElemType.QUAD4)
        mesher._generate_mesh(2, ElemType.QUAD4)
        return mesher._get_meshes(num_processes)

    return pieces


@pytest.fixture
def rank_state() -> Callable[[Mesh], _SimuState]:
    """`rank_state(mesh)`: u = (x, y), T = x and H = the global element id on the rows the rank owns, NaN on its ghost rows."""

    def state(mesh: Mesh) -> _SimuState:
        space = mesh._get_function_space()
        ghost = space._dof_owners != space.rank
        u = mesh.coord[:, :2].copy()
        u[ghost] = np.nan
        T = mesh.coord[:, 0].copy()
        T[ghost] = np.nan
        internals = {}
        for group_elem in mesh.get_list_group_elem():
            H = np.repeat(group_elem._global_elements[:, None], 3, 1).astype(float)
            H[group_elem._element_owners != group_elem.rank] = np.nan
            internals[group_elem.elem_type] = {"H": FeArray.asfearray(H)}
        return _SimuState(
            {"u": {_ELASTIC: u.ravel()}},
            dict_internals=internals,
            dict_solved_externals={"T": T},
            dict_next_externals={"T": 2 * T},
        )

    return state


@pytest.fixture
def iteration_state() -> Callable[..., _SimuState]:
    """`iteration_state(value=1.0, size=4)`: a state whose elastic u is `value` on `size` DOFs."""
    U = "U"

    def state(value: float = 1.0, size: int = 4) -> _SimuState:
        saved = _SimuState.create_initial({U: size}, {})
        saved.dict_dofs_values["u"][U][:] = value
        return saved

    return state


@pytest.fixture
def append_iteration(iteration_state) -> Callable[..., None]:
    """`append_iteration(entries, folder="", value=1.0, **scalars)`: appends a state to `entries`."""

    def append(entries, folder="", value=1.0, **scalars) -> None:
        _iterations.append(entries, iteration_state(value), scalars, folder, None)

    return append


# ----------------------------------------------
# The simulations of `simu_test.py` and `custom_test.py`
# ----------------------------------------------

E, v = 210e3, 0.3
UD = 1e-3
"""Young's modulus, Poisson's ratio and the pull of `simu`."""


@pytest.fixture
def elastic_of(construct_mesh) -> Callable[..., simulations.mechanics.Elastic]:
    """`elastic_of(*elem_types, num_cells=1, order=None, thickness=1.0, folder="")`: an isotropic (E = 210e3, v = 0.3, plane stress) `Elastic` on `construct_mesh(*elem_types, num_cells)`, P`order` u if given, solved with scipy, no condition."""

    def make(
        *elem_types: ElemType,
        num_cells=1,
        order: int | None = None,
        thickness: float = 1.0,
        folder: str = "",
    ) -> simulations.mechanics.Elastic:
        mesh = construct_mesh(*elem_types, num_cells=num_cells)
        if order is not None:
            mesh = mesh._with_function_space(simulations.mechanics.Elastic.U, order)
        material = models.mechanics.elastic.Isotropic(E, v, is_plane_strain=False)
        simu = simulations.mechanics.Elastic(
            mesh, material, thickness=thickness, folder=folder
        )
        if mpi.SIZE == 1:
            simu.solver = SolverType.SCIPY
        return simu

    return make


def _pull_bar(simu: _Simu, ud: float = UD) -> None:
    """Rollers on x = 0 and y = 0 and ux = `ud` at x = 4: the bar expands freely, so its affine displacement is exact."""
    mesh = simu.mesh
    for unknown, select in (
        ("x", lambda x, y, z: x == 0),
        ("y", lambda x, y, z: y == 0),
    ):
        simu.add_dirichlet(mesh.get_nodes_where(select), [0], [unknown])
    nodes_pulled = mesh.get_nodes_where(lambda x, y, z: x == 4)
    simu.add_dirichlet(nodes_pulled, [ud], ["x"])


@pytest.fixture
def simu(elastic_of) -> simulations.mechanics.Elastic:
    """The bar [0, 4] × [0, 1] of 4 QUAD4, E = 210e3, v = 0.3, plane stress, pulled by `_pull_bar`. Unsolved; its exact displacement is the affine one of `bar_displacement`."""
    simu = elastic_of(ElemType.QUAD4, num_cells=(4, 1))
    _pull_bar(simu)
    return simu


@pytest.fixture
def hyperelastic(construct_mesh) -> simulations.mechanics.Hyperelastic:
    """The same bar, NeoHookean (K = 5e4): a nonlinear simulation, so a Newton solve takes more than one iteration. Unsolved."""
    mesh = construct_mesh(ElemType.QUAD4, num_cells=(4, 1))
    material = models.mechanics.hyperelastic.NeoHookean(K=5e4)
    simu = simulations.mechanics.Hyperelastic(mesh, material)
    if mpi.SIZE == 1:
        simu.solver = SolverType.SCIPY
    _pull_bar(simu)
    return simu


U, P = "U", "P"


@operators.bilinear.form
def _viscous(u, v, *, mu):
    return mu * u.grad.ddot(v.grad)


@operators.bilinear.form
def _pressure(p, v):
    return -(p * v.div)


@operators.bilinear.form
def _mass_balance(u, q):
    return q * u.div


@pytest.fixture
def custom() -> type[simulations.Custom]:
    """The `Custom` constructor: `custom_test.py` has it under test, with its own fields and terms."""
    return simulations.Custom


@pytest.fixture
def stokes(construct_mesh) -> simulations.Custom:
    """Stokes (mu = 2) on the channel [0, 2] × [0, 2] of 2 × 2 TRI6, u (2 dofs, P2) and p (1 dof, P1) as one monolithic problem, solved with scipy, no condition."""
    mesh = construct_mesh(ElemType.TRI6, num_cells=2)
    u, p = Field(U, 2), Field(P, 1, order=1)
    terms = [
        Term("K", _viscous, u=u, v=u, mu=2.0),
        Term("K", _pressure, p=p, v=u),
        Term("K", _mass_balance, u=u, q=p),
    ]
    simu = simulations.Custom(mesh, [u, p], terms)
    if mpi.SIZE == 1:
        simu.solver = SolverType.SCIPY
    return simu


@pytest.fixture
def stokes_values(stokes) -> np.ndarray:
    """Random [u | p] values set on `stokes`, returned end to end."""
    num_u = 2 * stokes.mesh.num_nodes
    num_p = stokes._get_function_space(P).num_nodes
    values = np.random.default_rng(1).random(num_u + num_p)
    stokes._set_dofs_values((U, P), values)
    return values


class _ThermoElastic(_Simu):
    """A user simulation declaring a heat model and an elastic material."""

    U = "THERMOELASTIC"
    fields = (U,)
    dict_dofs_values_names = {U: ("heat",)}

    material = _params.ObservedParameter(models.mechanics.elastic._Elastic)
    heat_model = _params.ObservedParameter(models.scalar.Heat)

    def __init__(self, mesh, material, heat_model):
        self.material = material
        self.heat_model = heat_model
        super().__init__(mesh)

    def get_field_components(self, field=None) -> list[str]:
        return ["t"]

    def get_list_term(self, x, field=None):
        return [
            Term(
                "K",
                operators.bilinear.grad_u_grad_v,
                coef=self.heat_model.k,
                is_constant=True,
            )
        ]

    def get_results_at_nodes_and_elements(self, details=False):
        return ["heat"], []


class _Poisson(_Simu):
    """A user simulation with no model at all."""

    U = "POISSON"
    fields = (U,)
    dict_dofs_values_names = {U: ("u",)}

    def get_field_components(self, field=None) -> list[str]:
        return ["u"]

    def get_list_term(self, x, field=None):
        return [Term("K", operators.bilinear.grad_u_grad_v, coef=1.0, is_constant=True)]

    def get_results_at_nodes_and_elements(self, details=False):
        return ["u"], []


class _Externals(_Poisson):
    """`_Poisson` reading one external variable, `T`."""

    @property
    def _external_names(self) -> tuple[str, ...]:
        return ("T",)


@pytest.fixture
def externals(construct_mesh) -> _Externals:
    """A user `_Simu` on the bar [0, 4] × [0, 1] reading the external variable `T`, none set."""
    return _Externals(construct_mesh(ElemType.QUAD4, num_cells=(4, 1)))


@pytest.fixture
def thermo_elastic(construct_mesh) -> _ThermoElastic:
    """A user `_Simu` on the bar [0, 4] × [0, 1], with an `Isotropic` material and a `Heat` model (k = c = 1)."""
    mesh = construct_mesh(ElemType.QUAD4, num_cells=(4, 1))
    material = models.mechanics.elastic.Isotropic(E, v)
    return _ThermoElastic(mesh, material, models.scalar.Heat(1.0, 1.0))


@pytest.fixture
def poisson(construct_mesh) -> _Poisson:
    """A user `_Simu` with no model on the bar [0, 4] × [0, 1], scipy, unconstrained."""
    simu = _Poisson(construct_mesh(ElemType.QUAD4, num_cells=(4, 1)))
    if mpi.SIZE == 1:
        simu.solver = SolverType.SCIPY
    return simu


class _RecordingNewton:
    """Newton recording the fields of each problem it solves, and its last x and norms."""

    def __init__(self) -> None:
        self.newton = Newton()
        self.fields: list[tuple[str, ...]] = []
        self.x = np.empty(0)
        self.norms: list[float] = []

    def __call__(
        self, problem: Problem, backend: Backend, x0: np.ndarray
    ) -> tuple[np.ndarray, list[float]]:
        self.fields.append(problem.field_names)
        self.x, self.norms = self.newton(problem, backend, x0)
        return self.x, self.norms


@pytest.fixture
def recording_newton() -> _RecordingNewton:
    """A nonlinear strategy that is Newton and records the fields of each problem it solves."""
    return _RecordingNewton()


@pytest.fixture
def inject() -> Callable[..., _Simu]:
    """`inject(simu, scale=1.0)`: `scale` times a smooth u, 2u, 3u on every problem of `simu`, a state no solve gave."""

    def smooth(simu: _Simu, field_name: str, scale: float) -> np.ndarray:
        """`scale·(1 + x/L)` times the dof index, on every node."""
        x = simu.mesh.coord[:, 0] / simu.mesh.coord[:, 0].max()
        dofs_per_node = simu.get_num_dofs_per_node(field_name)
        return scale * np.outer(1 + x, np.arange(1, dofs_per_node + 1)).ravel()

    def set_state(simu: _Simu, scale: float = 1.0) -> _Simu:
        for field_name in simu.fields:
            u = scale * smooth(
                simu, field_name, 0.1 if field_name == "damage" else 1e-3
            )
            simu._set_dofs_values(field_name, u, 2 * u, 3 * u)
        return simu

    return set_state


@pytest.fixture
def box_simu(elastic_of):
    """`box_simu(elem_type)`: an `Elastic` on the box of 2 × 1 (× 1) unit cells, a plane of thickness 3 in 2D; `box_simu.total(simu, unknown)` is the sum of its Neumann loads on `unknown`, `box_simu.depth(simu)` its out-of-plane length and `box_simu.load_vector(simu)` its Neumann conditions as one vector over the DOFs."""

    def make(elem_type: ElemType) -> simulations.mechanics.Elastic:
        is_plane = elem_type in ElemType.get_list_elem_type(2)
        num_cells = (2, 1) if is_plane else (2, 1, 1)
        return elastic_of(elem_type, num_cells=num_cells, thickness=3.0)

    def total(simu: _Simu, unknown: str) -> float:
        index = simu.get_field_components().index(unknown)
        step = simu.get_num_dofs_per_node()
        return float(simu.get_bc_vector_neumann()[index::step].sum())

    def depth(simu: _Simu) -> float:
        return 3.0 if simu.mesh.dim == 2 else 1.0

    def load_vector(simu: _Simu) -> np.ndarray:
        return np.bincount(
            simu.get_bc_dofs_neumann(simu.field),
            simu.get_bc_values_neumann(simu.field),
            minlength=simu.displacement.size,
        )

    def p2_pair(select, load) -> tuple[np.ndarray, np.ndarray]:
        """The load vector of `load` on the nodes `select` picks, for P2 u on a TETRA4 mesh and for the straight TETRA10 mesh it is the same as, both over the P2 DOFs of the first."""
        run = elastic_of(ElemType.TETRA4, num_cells=2, order=2)
        iso = elastic_of(ElemType.TETRA10, num_cells=2)
        load(run, run.mesh.get_nodes_where(select))
        load(iso, iso.mesh.get_nodes_where(select))
        coord = run.mesh._get_function_space(run.field).get_mesh().coord
        dofs = node_dofs(
            nearest_rows(coord, iso.mesh.coord), run.get_num_dofs_per_node()
        )
        return load_vector(run), load_vector(iso)[dofs]

    make.total, make.depth, make.load_vector = total, depth, load_vector
    make.p2_pair = p2_pair
    return make


@pytest.fixture
def phasefield(construct_mesh) -> simulations.mechanics.fracture.PhaseField:
    """The same bar, phase field (Gc = 1, l0 = 0.5, He split, AT2), pulled by 1e-2: two fields, u and damage. Unsolved."""
    mesh = construct_mesh(ElemType.QUAD4, num_cells=(4, 1))
    material = models.mechanics.elastic.Isotropic(E, v)
    pf = models.mechanics.fracture.phasefield
    model = pf.PhaseField(
        1.0, 0.5, split=pf.split.He(), regularization=pf.regularization.AT2()
    )
    simu = simulations.mechanics.fracture.PhaseField(mesh, material, model)
    if mpi.SIZE == 1:
        simu.solver = SolverType.SCIPY
    _pull_bar(simu, 1e-2)
    return simu

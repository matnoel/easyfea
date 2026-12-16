# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""`_Simu`, its members tested once here, over every simulation where they apply."""

import importlib.util
import os
import pickle
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable

import numpy as np
import pytest

from easyfea import (
    ElemType,
    Mesh,
    Mesher,
    models,
    simulations,
    SolverType,
    time_schemes,
)
from easyfea.fem import Field, LagrangeCondition, MatrixType, load_mesh, operators
from easyfea.geoms import Domain, Line
from easyfea.simulations import ProblemType, Term, integrate_terms
from easyfea.simulations.problem import Problem
from easyfea.solvers import Backend, Newton
from easyfea.utilities import Event, _params, mpi

from tests._builders import element_mesh, quads_beside_tris
from tests._numerics import rel_error, scatter
from tests._owned import owned_nodes
from . import _ranks, _reference
from ._fields import bar_mesh
from ._simus import (
    PRESSURE,
    assert_same_state,
    dofs_of_iso,
    every_result,
    incompressible_square,
    stretch_square,
    coupled_phasefield,
    coupling,
    laplacian,
    laplacian_form,
)

L, H, B = 2.0, 0.5, 1.0
E, v = 210e3, 0.3
UD = 1e-3


# ----------------------------------------------
# One simulation of each kind
# ----------------------------------------------


def _bar() -> Mesh:
    """4 QUAD4 in a row."""
    domain = Domain((0, 0), (L, H), H)
    return domain.create_mesh_2d([], ElemType.QUAD4, is_organised=True)


def _box() -> Mesh:
    domain = Domain((0, 0), (L, H), H)
    return domain.create_mesh_extrusion(
        [],
        [0, 0, B],
        [1],
        ElemType.HEXA8,
        is_organised=True,
    )


def _elastic_bar(
    dynamic: bool = False, mesh: Mesh | None = None
) -> simulations.mechanics.Elastic:
    mesh = _bar() if mesh is None else mesh
    material = models.mechanics.elastic.Isotropic(E, v, is_plane_strain=False)
    simu = simulations.mechanics.Elastic(mesh, material)
    simu.solver = SolverType.SCIPY
    if dynamic:
        simu.set_solver_hyperbolic_algorithm(0.1)
    _reference.pull_bar(simu, UD)
    return simu


def _hyperelastic(dynamic: bool) -> simulations.mechanics.Hyperelastic:
    material = models.mechanics.hyperelastic.NeoHookean(K=5e4)
    simu = simulations.mechanics.Hyperelastic(_bar(), material)
    if dynamic:
        simu.set_solver_hyperbolic_algorithm(0.1)
    _reference.pull_bar(simu, UD)
    return simu


def test_simu_solve_with_a_silent_newton_prints_no_iteration(capsys):
    simu = _hyperelastic(False)
    simu.set_solver_nonlinear_strategy(Newton(verbosity=False))

    simu.solve()

    assert "Newton iteration" not in capsys.readouterr().out


def _inelastic() -> simulations.mechanics.Inelastic:
    elastic = models.mechanics.elastic.Isotropic(E, v)
    behavior = models.mechanics.inelastic.Maxwell(elastic, [0.3], [1.0])
    simu = simulations.mechanics.Inelastic(_bar(), behavior)
    simu.dt = 0.5
    _reference.pull_bar(simu, UD)
    return simu


def _heat(simu: simulations._Simu, unknowns: list[str]) -> None:
    mesh = simu.mesh
    nodes_cold = mesh.get_nodes_where(lambda x, y, z: x == 0)
    nodes_hot = mesh.get_nodes_where(lambda x, y, z: x == L)
    simu.add_dirichlet(nodes_cold, [0], unknowns)
    simu.add_dirichlet(nodes_hot, [1], unknowns)


def _heat_simu(transient: bool = False) -> simulations.scalar.Heat:
    simu = simulations.scalar.Heat(_bar(), models.scalar.Heat(1, 1))
    simu.solver = SolverType.SCIPY
    if transient:
        simu.set_solver_parabolic_algorithm(0.1)
    _heat(simu, ["t"])
    return simu


def _phasefield(
    split: models.mechanics.fracture.phasefield.split._Split | None = None,
) -> simulations.mechanics.fracture.PhaseField:
    material = models.mechanics.elastic.Isotropic(E, v)
    pfm = models.mechanics.fracture.phasefield.PhaseField(
        1.0,
        0.5,
        split=split or models.mechanics.fracture.phasefield.split.He(),
        regularization=models.mechanics.fracture.phasefield.regularization.AT2(),
    )
    simu = simulations.mechanics.fracture.PhaseField(_bar(), material, pfm)
    _reference.pull_bar(simu, 1e-2)
    return simu


def _beam(
    dim: int, formulation=models.mechanics.structural.beam.EulerBernoulli()
) -> simulations.mechanics.structural.Beam:
    line = Line((0, 0), (10, 0), 1)
    domain = Domain((-0.5, -0.5), (0.5, 0.5))
    section = domain.create_mesh_2d()
    beam = models.mechanics.structural.beam.Isotropic(
        line,
        section,
        210e3,
        0.3,
        space_dim=dim,
        formulation=formulation,
    )
    list_beam = [beam]
    mesh = Mesher().create_mesh_beams(list_beam, elem_type=ElemType.SEG2)
    simu = simulations.mechanics.structural.Beam(mesh, list_beam)
    nodes_clamped = mesh.get_nodes_point((0, 0))
    nodes_tip = mesh.get_nodes_point((10, 0))
    simu.add_dirichlet(
        nodes_clamped, [0] * simu.get_num_dofs_per_node(), simu.get_unknowns()
    )
    loaded = [u for u in ("x", "y", "z") if u in simu.get_unknowns()]
    simu.add_neumann(nodes_tip, [-1] * len(loaded), loaded)
    return simu


def _custom(hyperbolic: bool = False) -> simulations.Custom:
    mesh = _bar()
    simu = laplacian(mesh)
    if hyperbolic:
        simu.set_solver_hyperbolic_algorithm(0.1)
    _heat(simu, simu.get_unknowns())
    return simu


HAS_JAX = importlib.util.find_spec("jax") is not None

SIMULATIONS: dict[str, Callable[[], simulations._Simu]] = {
    "Elastic": _elastic_bar,
    "Elastic hyperbolic": lambda: _elastic_bar(True),
    "Hyperelastic": lambda: _hyperelastic(False),
    "Hyperelastic hyperbolic": lambda: _hyperelastic(True),
    "Heat": _heat_simu,
    "Heat parabolic": lambda: _heat_simu(True),
    "PhaseField": _phasefield,
    "Beam 1D": lambda: _beam(1),
    "Beam 2D": lambda: _beam(2),
    "Beam 3D": lambda: _beam(3),
    "Beam 2D Timoshenko": lambda: _beam(
        2, models.mechanics.structural.beam.Timoshenko()
    ),
    "Beam 3D Timoshenko": lambda: _beam(
        3, models.mechanics.structural.beam.Timoshenko()
    ),
    "Custom": _custom,
}
if HAS_JAX:
    SIMULATIONS["Inelastic"] = _inelastic


def _smooth(simu: simulations._Simu, problem_type: str, scale: float) -> np.ndarray:
    """`scale·(1 + x/L)` times the dof index, on every node."""
    x = simu.mesh.coord[:, 0] / L
    dof_n = simu.get_num_dofs_per_node(problem_type)
    return scale * np.outer(1 + x, np.arange(1, dof_n + 1)).ravel()


def _inject(simu: simulations._Simu, scale: float = 1.0) -> simulations._Simu:
    """`scale` times a smooth u, 2u, 3u on every problem, damage in [0.1, 0.2]: a state no solve gave."""
    for problem_type in simu.problem_types:
        u = scale * _smooth(
            simu, problem_type, 0.1 if problem_type == "damage" else 1e-3
        )
        simu._set_dofs_values(problem_type, u, 2 * u, 3 * u)
    return simu


def _injected(name: str) -> simulations._Simu:
    return _inject(SIMULATIONS[name]())


def _bar_displacement(simu: simulations._Simu) -> np.ndarray:
    """The pulled bar's exact displacement, as a dof vector."""
    u = _reference.bar_displacement(
        simu.mesh.coord,
        L,
        UD,
        v,
        simu.mesh.dim,
    )
    return u.ravel()


# ----------------------------------------------
# _Simu
# ----------------------------------------------


def test_simu_describes_its_mesh_model_solver_and_conditions():
    simu = _elastic_bar()

    text = str(simu)

    for section in ("Mesh", "material", "solver", "Boundary Conditions", "Results"):
        assert section in text


def test_simu_describes_its_petsc_options():
    simu = _phasefield()
    simu.solver = SolverType.PETSC

    text = str(simu)

    for problem_type in simu.problem_types:
        ksp_type, pc_type, solver_type = simu._get_solver_petsc4py_options(problem_type)
        assert f"({problem_type}) {ksp_type}, {pc_type}, {solver_type}" in text


PROBLEM_TYPES = {
    "Elastic": ["displacement"],
    "Hyperelastic": ["displacement"],
    "Inelastic": ["displacement"],
    "Heat": ["heat"],
    "PhaseField": ["displacement", "damage"],
    "Beam": ["displacement"],
    "Custom": ["u"],
}


def _kind(name: str) -> str:
    return name.split()[0]


def test_simu_problem_types_names_each_problem_solved(subtests):
    for name, make in SIMULATIONS.items():
        with subtests.test(simulation=name):
            assert list(make().problem_types) == PROBLEM_TYPES[_kind(name)]


UNKNOWNS = {
    "Elastic": ["x", "y"],
    "Elastic hyperbolic": ["x", "y"],
    "Hyperelastic": ["x", "y"],
    "Hyperelastic hyperbolic": ["x", "y"],
    "Inelastic": ["x", "y"],
    "Heat": ["t"],
    "Heat parabolic": ["t"],
    "PhaseField": ["x", "y"],
    "Beam 1D": ["x"],
    "Beam 2D": ["x", "y", "rz"],
    "Beam 3D": ["x", "y", "z", "rx", "ry", "rz"],
    "Beam 2D Timoshenko": ["x", "y", "rz"],
    "Beam 3D Timoshenko": ["x", "y", "z", "rx", "ry", "rz"],
    "Custom": ["u"],
}


def test_simu_get_unknowns_of_the_default_problem(subtests):
    for name, make in SIMULATIONS.items():
        with subtests.test(simulation=name):
            assert make().get_unknowns() == UNKNOWNS[name]


def test_simu_get_unknowns_of_each_problem():
    simu = _phasefield()

    assert simu.get_unknowns("damage") == ["d"]
    with pytest.raises(ValueError):
        simu.get_unknowns("heat")


def test_simu_get_unknowns_of_a_vector_weak_form():
    plate, block = _bar(), _box()

    plate_simu = laplacian(plate, 2)
    block_simu = laplacian(block, 3)

    assert plate_simu.get_unknowns() == ["x", "y"]
    assert block_simu.get_unknowns() == ["x", "y", "z"]


def test_simu_get_num_dofs_per_node_counts_the_unknowns(subtests):
    for name, make in SIMULATIONS.items():
        with subtests.test(simulation=name):
            simu = make()
            for problem_type in simu.problem_types:
                dof_n = simu.get_num_dofs_per_node(problem_type)
                assert dof_n == len(simu.get_unknowns(problem_type))


def test_simu_get_field_is_the_declaration_of_each_problem_type():
    simu = _elastic_bar()
    assert simu.get_field() == Field(
        simu.problem_type, simu.get_num_dofs_per_node(), order=None
    )

    heat = _heat_simu()
    assert heat.get_field() == Field(heat.problem_type, 1, order=None)

    incompressible = incompressible_square()
    p_field = incompressible.get_field(incompressible.P)
    assert p_field.problem_type == incompressible.P
    assert p_field.num_dofs_per_node == 1
    assert p_field.order == incompressible._get_function_space(incompressible.P).order


def test_simu_get_field_reads_the_space_order():
    mesh = element_mesh(2, ElemType.TRI3)
    T = simulations.scalar.Heat.problem_type

    linear = simulations.scalar.Heat(mesh, models.scalar.Heat(1.0, 1.0))
    assert linear.get_field().order is None

    quadratic = simulations.scalar.Heat(
        mesh._with_function_space(T, 2), models.scalar.Heat(1.0, 1.0)
    )
    assert quadratic.get_field().order == 2


def test_simu_evaluate_matches_the_von_mises_result():
    simu = _elastic_bar()
    simu.solve()
    C = simu.material.get_stiffness(2)

    def von_mises(u):
        grad = u.grad
        exx, eyy = grad[..., 0, 0], grad[..., 1, 1]
        exy = 0.5 * (grad[..., 0, 1] + grad[..., 1, 0])
        eps = np.stack([exx, eyy, np.sqrt(2) * exy], axis=-1)
        sig = eps @ C.T
        xx, yy = sig[..., 0], sig[..., 1]
        xy = sig[..., 2] / np.sqrt(2)
        return np.sqrt(0.5 * ((xx - yy) ** 2 + yy**2 + xx**2 + 6 * xy**2))

    values_e = simu._evaluate(von_mises)

    expected = simu.get_result("Svm", at_nodes=False)
    assert rel_error(values_e, expected) < 1e-10


def test_simu_evaluate_covers_every_group_of_a_mixed_mesh():
    mesh = quads_beside_tris(ElemType.QUAD4, ElemType.TRI3)
    simu = simulations.scalar.Heat(mesh, models.scalar.Heat(1, 1))
    _heat(simu, ["t"])
    simu.solve()

    values_e = simu._evaluate(lambda u: u.grad)

    assert values_e.shape == (mesh.num_elements, mesh.dim)
    assert np.isfinite(values_e).all()
    assert np.abs(values_e).sum(axis=-1).min() > 0

    values_n = simu._evaluate_at_nodes(lambda u: u.grad)
    assert values_n.shape == (mesh.num_nodes, mesh.dim)
    assert np.isfinite(values_n).all()


def test_simu_evaluate_defaults_to_the_default_field():
    simu = _elastic_bar()
    simu.solve()

    np.testing.assert_allclose(
        simu._evaluate(lambda u: u()),
        simu._evaluate(lambda u: u(), simu.get_field()),
    )


def test_simu_evaluate_takes_the_matrix_type():
    domain = Domain((0, 0), (L, H), H)
    mesh = domain.create_mesh_2d([], ElemType.TRI3, is_organised=True)
    simu = simulations.scalar.Heat(mesh, models.scalar.Heat(1, 1))
    simu.solver = SolverType.SCIPY
    _heat(simu, ["t"])
    simu.solve()

    def squared(u):
        return u() ** 2

    mass_e_q = simu._evaluate(
        squared, matrix_type=MatrixType.MASS, return_mean_values=False
    )
    rigi_e_q = simu._evaluate(
        squared, matrix_type=MatrixType.RIGI, return_mean_values=False
    )
    # TRI3 P1: MASS integrates at 3 points, RIGI at 1
    assert mass_e_q.shape[1] > rigi_e_q.shape[1]

    mass_e = simu._evaluate(squared, matrix_type=MatrixType.MASS)
    rigi_e = simu._evaluate(squared, matrix_type=MatrixType.RIGI)
    assert not np.allclose(mass_e, rigi_e)
    np.testing.assert_allclose(
        simu._evaluate_at_nodes(squared, matrix_type=MatrixType.MASS),
        simu.mesh.get_node_values(mass_e),
    )


def test_simu_assembly_of_conduction_conserves_constants_and_heat():
    simu = _heat_simu()
    simu.rho = 2.0

    K, C, M, F = simu.assemble()

    assert rel_error(K @ np.ones(simu.mesh.num_nodes), 0.0, scale=1.0) < 1e-12
    assert rel_error(C.sum(), 2.0 * L * H) < 1e-12
    assert not M.data.any() and not F.any()


def test_simu_compute_energy_of_the_stiffness_is_the_strain_energy():
    """Half E·eps² over the bar, for its exact displacement."""
    simu = _elastic_bar()
    u = _bar_displacement(simu)

    energy = simu.compute_energy("K", u)

    assert rel_error(energy, E * (UD / L) ** 2 / 2 * L * H) < 1e-12
    assert energy == simu.compute_energy("K", u, dofs=simu.get_dofs())


def _reaction_at_x_l(simu: simulations._Simu, unknown: str) -> float:
    nodes = simu.mesh.get_nodes_where(lambda x, y, z: x == L)
    dofs = simu.get_nodes_dofs(nodes, [unknown])
    return simu.compute_resultant(dofs)


def test_simu_compute_reaction_balances_the_pulled_end():
    simu = _elastic_bar()
    simu.solve()

    assert rel_error(_reaction_at_x_l(simu, "x"), E * UD / L * H) < 1e-10


def test_simu_compute_reaction_adds_the_inertia_of_a_dynamic_scheme():
    """An equilibrated bar stays at rest, so its reaction is the static one."""
    simu = _elastic_bar()
    simu.solve()
    simu.set_solver_hyperbolic_algorithm(0.1)

    simu.solve()

    assert rel_error(_reaction_at_x_l(simu, "x"), E * UD / L * H) < 1e-10


def test_simu_compute_reaction_adds_the_capacity_of_a_parabolic_scheme():
    """A steady slab conducts k·ΔT/L·H through its hot end."""
    simu = _heat_simu(transient=True)
    simu.set_solver_elliptic_algorithm()
    simu.solve()
    simu.set_solver_parabolic_algorithm(0.1)

    simu.solve()

    assert rel_error(_reaction_at_x_l(simu, "t"), 1.0 / L * H) < 1e-10


def test_simu_compute_reaction_of_all_dofs_sums_to_zero_without_loads():
    simu = _elastic_bar()
    simu.solve()

    reaction = simu.compute_reaction()

    assert reaction.shape == (simu.mesh.num_nodes * 2,)
    assert abs(reaction.sum()) < 1e-10 * np.abs(reaction).max()


def test_simu_compute_resultant_is_the_sum_of_compute_reaction():
    simu = _elastic_bar()
    simu.solve()
    nodes = simu.mesh.get_nodes_where(lambda x, y, z: x == L)
    dofs = simu.get_nodes_dofs(nodes, ["x"])

    assert simu.compute_resultant(dofs) == np.sum(simu.compute_reaction(dofs))


def test_simu_compute_reaction_is_not_implemented_when_nonlinear():
    simu = _hyperelastic(False)
    simu.solve()

    with pytest.raises(NotImplementedError):
        simu.compute_reaction()


def test_simu_get_list_term_of_elastic_are_its_stiffness_mass_and_damping():
    simu = _elastic_bar()
    x = {simu.problem_type: simu.displacement}
    assert [term.slots for term in simu.get_list_term(x)] == [("K",), ("M",)]

    simu.set_rayleigh_damping_coefs(coef_m=0.1, coef_k=0.2)

    slots = [term.slots for term in simu.get_list_term(x)]
    assert slots == [("K",), ("M",), ("C",), ("C",)]
    assert [term.scale for term in simu.get_list_term(x)[2:]] == [0.2, 0.1]


def test_simu_get_list_term_integrates_to_one_contribution_per_group():
    mesh = bar_mesh("QUAD4+TRI3")
    simu = simulations.mechanics.Elastic(mesh, models.mechanics.elastic.Isotropic())

    pt = simu.problem_type
    x = {pt: simu.displacement}
    list_contribution = integrate_terms(simu, simu.get_list_term(x, pt), pt)
    Ks, Ms = (
        [
            contribution
            for contribution in list_contribution
            if contribution.slot == slot
        ]
        for slot in "KM"
    )

    assert (
        [contribution.group for contribution in Ks]
        == [contribution.group for contribution in Ms]
        == mesh.get_list_group_elem(2)
    )
    for contribution in Ks + Ms:
        n = contribution.group.num_nodes_per_element * 2
        assert contribution.block == (pt, pt)
        assert contribution.array.shape == (contribution.group.num_elements, n, n)
    assert {contribution.slot for contribution in list_contribution} == {"K", "M"}


def test_simu_save_iter_pins_memory_or_disk_per_entry(tmp_path):
    simu = _elastic_bar()
    simu.save_iter()
    simu.save_iter()
    simu.folder = str(tmp_path / "run")
    simu.save_iter()
    simu.save_iter()

    assert simu.num_iterations == 4
    assert all(
        "index_mesh" in simu._get_dict_results(i) for i in range(simu.num_iterations)
    )
    get_results_dir = os.path.join(simu.folder, "Results")
    assert sorted(os.listdir(get_results_dir)) == ["results2.pickle", "results3.pickle"]


def test_simu_save_iter_writes_to_the_folder_given_at_construction(tmp_path):
    mesh = _bar()
    folder = str(tmp_path / "run")
    simu = simulations.mechanics.Elastic(
        mesh, models.mechanics.elastic.Isotropic(), folder=folder
    )

    simu.save_iter()

    assert os.path.isfile(os.path.join(folder, "Results", "results0.pickle"))


def _mesh_files(folder: str) -> dict[str, int]:
    """Every mesh file in `folder`, by path relative to it, with its modification time."""
    return {
        str(path.relative_to(folder)): path.stat().st_mtime_ns
        for path in Path(folder).rglob("Meshes/*.pickle")
    }


def test_simu_mesh_set_under_a_folder_is_on_disk_before_any_save_iter(tmp_path):
    folder = str(tmp_path)
    simu = simulations.mechanics.Elastic(
        _bar(), models.mechanics.elastic.Isotropic(), folder=folder
    )
    simu.mesh = _bar()

    assert _mesh_files(folder).keys() == {
        os.path.join("Meshes", "mesh0.pickle"),
        os.path.join("Meshes", "mesh1.pickle"),
    }


def test_simu_folder_set_writes_the_current_mesh(tmp_path):
    simu = simulations.mechanics.Elastic(_bar(), models.mechanics.elastic.Isotropic())
    simu.mesh = _bar()

    simu.folder = str(tmp_path)

    assert _mesh_files(simu.folder).keys() == {os.path.join("Meshes", "mesh1.pickle")}


def test_simu_mesh_edited_after_save_iter_in_a_folder_is_a_new_mesh_index(tmp_path):
    simu = _injected("Elastic")
    simu.folder = str(tmp_path)
    coord = simu.mesh.coord.copy()
    simu.save_iter()

    simu.mesh.translate(dy=1)
    simu.save_iter()

    assert simu.num_meshes == 2
    for i, dy in enumerate((0, 1)):
        assert simu.set_iter(i)["index_mesh"] == i
        np.testing.assert_array_equal(simu.mesh.coord, coord + [0, dy, 0])


def test_simu_mesh_edited_with_no_iteration_saved_on_it_rewrites_its_file(tmp_path):
    simu = simulations.mechanics.Elastic(
        _bar(), models.mechanics.elastic.Isotropic(), str(tmp_path)
    )

    simu.mesh.translate(dy=1)

    assert simu.num_meshes == 1
    written = load_mesh(os.path.join(simu.folder, "Meshes", "mesh0.pickle"))
    np.testing.assert_array_equal(written.coord, simu.mesh.coord)


def test_simu_mesh_edited_without_a_folder_is_seen_by_the_saved_iterations():
    simu = _injected("Elastic")
    simu.save_iter()

    simu.mesh.translate(dy=1)
    simu.save_iter()

    assert simu.num_meshes == 1
    assert {simu._get_dict_results(i)["index_mesh"] for i in range(2)} == {0}


def test_simu_save_iter_never_creates_or_rewrites_a_mesh_file(tmp_path):
    folder = str(tmp_path)
    simu = simulations.mechanics.Elastic(
        _bar(), models.mechanics.elastic.Isotropic(), folder=folder
    )
    written = _mesh_files(folder)

    simu.save_iter()
    simu.save_iter()

    assert _mesh_files(folder) == written


def _saved_iterations(simu: simulations._Simu) -> list[dict]:
    return [simu._get_dict_results(i) for i in range(simu.num_iterations)]


def _assert_same_iterations(actual: list[dict], expected: list[dict]) -> None:
    assert len(actual) == len(expected)
    for a, e in zip(actual, expected):
        assert a.keys() == e.keys()
        for key in e:
            assert np.array_equal(a[key], e[key])


def test_simu_load_simu_reads_a_moved_run(tmp_path):
    simu = _hyperelastic(True)
    simu.folder = str(tmp_path / "cluster")
    for _ in range(3):
        simu.solve()
        simu.save_iter()
    saved = _saved_iterations(simu)
    simu.save(simu.folder)
    folder = str(tmp_path / "laptop")
    shutil.move(simu.folder, folder)

    simu = simulations.load_simu(folder)

    assert simu.folder == folder
    _assert_same_iterations(_saved_iterations(simu), saved)
    simu.solve()
    simu.save_iter()
    assert os.path.isfile(os.path.join(folder, "Results", "results3.pickle"))


def test_simu_load_simu_reads_a_moved_run_saved_under_another_spelling(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):
    """Written in the relative folder `cluster`, saved in the absolute one."""
    monkeypatch.chdir(tmp_path)
    simu = _injected("Elastic")
    simu.folder = "cluster"
    simu.save_iter()
    saved = _saved_iterations(simu)
    simu.save(str(tmp_path / "cluster"))
    folder = str(tmp_path / "laptop")
    shutil.move("cluster", folder)

    simu = simulations.load_simu(folder)

    _assert_same_iterations(_saved_iterations(simu), saved)


def test_simu_get_results_of_a_folder_run_is_a_copy_of_its_scalars(tmp_path):
    simu = _injected("Elastic")
    simu.folder = str(tmp_path)
    simu.save_iter({"loads": [1.0]})

    simu._get_dict_results(0)["loads"].append(2.0)

    assert simu._get_dict_results(0)["loads"] == [1.0]


def test_simu_folder_changed_mid_run_keeps_earlier_iterations_readable(tmp_path):
    simu = _injected("Elastic hyperbolic")
    simu.folder = str(tmp_path / "first")
    simu.save_iter({"load": 1.0})
    simu.folder = ""
    simu.save_iter({"load": 2.0})
    simu.folder = str(tmp_path / "second")
    simu.save_iter({"load": 3.0})
    saved = _saved_iterations(simu)

    simu.folder = ""

    _assert_same_iterations(_saved_iterations(simu), saved)
    assert [results["load"] for results in saved] == [1.0, 2.0, 3.0]


def test_simu_save_iter_records_the_newton_convergence():
    simu = _hyperelastic(False)
    simu.solve()

    simu.save_iter()

    results = simu._get_dict_results()
    assert results["num_newton_iterations"] == len(results["list_residual_norms"]) > 0


def test_simu_set_iter_restores_what_its_iteration_recorded():
    simu = _hyperelastic(False)
    for _ in range(2):
        simu.solve()
        simu.save_iter()

    simu.set_iter(0)
    simu.save_iter()

    first, second, restored = (simu._get_dict_results(i) for i in range(3))
    assert second["num_newton_iterations"] != first["num_newton_iterations"]
    assert restored["num_newton_iterations"] == first["num_newton_iterations"]
    assert restored["list_residual_norms"] == first["list_residual_norms"]


def test_simu_get_results_is_a_copy_of_a_saved_iteration():
    simu = _elastic_bar()
    simu.save_iter()

    simu._get_dict_results(0)["displacement"] = None

    assert simu._get_dict_results(-1)["displacement"] is not None
    with pytest.raises(AssertionError, match="iter"):
        simu._get_dict_results(1)


def test_simu_set_iter_restores_the_saved_solution():
    simu = _injected("Elastic")
    saved = simu.displacement.copy()
    simu.save_iter()
    simu._set_dofs_values(simu.problem_type, np.zeros_like(saved))

    results = simu.set_iter(0)

    assert np.array_equal(simu.displacement, saved)
    assert results["index_mesh"] == 0


def test_simu_set_iter_restores_the_mesh_of_the_iteration():
    simu = _heat_simu()
    first = simu.mesh
    simu.save_iter()
    simu.mesh = _box()
    simu.save_iter()

    simu.set_iter(0)

    assert simu.mesh is first


def test_simu_set_iter_restores_speed_and_accel_of_a_dynamic_step():
    simu = _injected("Elastic hyperbolic")
    simu.save_iter()
    velocity, accel = simu.velocity.copy(), simu.accel.copy()
    _states(simu)

    simu.set_iter(0)

    assert np.array_equal(simu.velocity, velocity) and np.array_equal(simu.accel, accel)


LOAD_SHARES = {
    "newmark": (time_schemes.hyperbolic.Newmark, {}, 1),
    "hht": (time_schemes.hyperbolic.HHT, {"alpha": 1 / 6}, 5 / 6),
    "midpoint": (time_schemes.hyperbolic.Midpoint, {}, 0.5),
    "euler_explicit": (time_schemes.hyperbolic.EulerExplicit, {}, 0),
}
"""Each scheme and the share of the end-of-step load its evaluation point takes."""


def _tip_loaded_step(simu: simulations.mechanics.Elastic, load: float) -> np.ndarray:
    """One step of the bar on its supports under a tip load `load` in x; the state (u, v, a) it reaches."""
    simu.reset_bc()
    _reference.add_bar_supports(simu)
    nodes_tip = simu.mesh.get_nodes_where(lambda x, y, z: x == L)
    simu.add_neumann(nodes_tip, [load], ["x"])
    simu.solve()
    return np.concatenate([simu.displacement, simu.velocity, simu.accel])


def test_simu_solve_reads_the_external_load_at_the_evaluation_point(subtests):
    """A tip load stepping from P0 to P1 acts as the scheme's blend of the two; after set_iter the previous load is forgotten, so the step reads its own load whole."""
    P0, P1 = 1.0, 3.0
    for name, (scheme, params, share) in LOAD_SHARES.items():
        with subtests.test(scheme=name):
            simu = _elastic_bar()
            simu.set_solver_hyperbolic_algorithm(0.1, scheme, **params)
            _tip_loaded_step(simu, P0)
            simu.save_iter()

            jumped = _tip_loaded_step(simu, P1)
            simu.set_iter(0)
            blended = _tip_loaded_step(simu, share * P1 + (1 - share) * P0)

            assert rel_error(jumped, blended) < 1e-10


NEWTON_KEYS = {"num_newton_iterations", "time_iter", "list_residual_norms"}

SAVED_KEYS = {
    "Elastic": {"displacement"},
    "Elastic hyperbolic": {"displacement", "velocity", "accel"},
    "Hyperelastic": {"displacement"} | NEWTON_KEYS,
    "Hyperelastic hyperbolic": {"displacement", "velocity", "accel"} | NEWTON_KEYS,
    "Heat": {"heat"},
    "Heat parabolic": {"heat", "heat_rate"},
    "PhaseField": {
        "displacement",
        "damage",
        "num_staggered_iterations",
        "time_iter",
        "conv_iter",
        "damage_max",
    },
    "Beam 1D": {"displacement"},
    "Beam 2D": {"displacement"},
    "Beam 3D": {"displacement"},
    "Beam 2D Timoshenko": {"displacement"},
    "Beam 3D Timoshenko": {"displacement"},
    "Custom": {"u"},
    "Custom hyperbolic": {"u", "du_dt", "d2u_dt2"},
    "Inelastic": {"displacement"} | NEWTON_KEYS,
    "IncompressibleHyperelastic": {"displacement", "pressure"} | NEWTON_KEYS,
}
"""`_get_dict_results` keys of each simulation, saved before any solve, internal and external variables aside."""


EVERY_SIMULATION = {
    **SIMULATIONS,
    "Custom hyperbolic": lambda: _custom(hyperbolic=True),
    "IncompressibleHyperelastic": lambda: incompressible_square(),
}


def test_simu_get_results_keeps_the_key_names_of_each_simulation(subtests):
    for name, make in EVERY_SIMULATION.items():
        with subtests.test(simulation=name):
            simu = make()
            simu.save_iter()

            keys = {
                key
                for key in simu._get_dict_results()
                if not key.startswith(("internal/", "external/"))
            }
            assert keys == SAVED_KEYS[name] | {"index_mesh"}


ALGORITHMS: dict[str, tuple[int, Callable[[simulations._Simu], None]]] = {
    "elliptic": (1, lambda simu: simu.set_solver_elliptic_algorithm()),
    "parabolic": (2, lambda simu: simu.set_solver_parabolic_algorithm(0.1)),
    "hyperbolic": (3, lambda simu: simu.set_solver_hyperbolic_algorithm(0.1)),
}
"""Number of roles (u, v, a) each algorithm integrates, and how to set it."""


def _u_v_a(simu: simulations._Simu) -> dict[str, tuple[np.ndarray, ...]]:
    return {
        problem_type: (
            simu._get_u(problem_type),
            simu._get_v(problem_type),
            simu._get_a(problem_type),
        )
        for problem_type in simu.problem_types
    }


def _set_u_v_a(simu: simulations._Simu, seed: int) -> dict[str, tuple[np.ndarray, ...]]:
    """Distinct random u, v, a on every problem."""
    rng = np.random.default_rng(seed)
    for problem_type in simu.problem_types:
        n = simu._get_u(problem_type).size
        simu._set_dofs_values(problem_type, *rng.standard_normal((3, n)))
    return _u_v_a(simu)


def test_simu_set_iter_restores_the_roles_its_algorithm_saves(subtests):
    """u always, v from parabolic on, a from hyperbolic on, as far as declared; every other role as zero."""
    for name, make in EVERY_SIMULATION.items():
        for algo, (num_roles, set_algo) in ALGORITHMS.items():
            with subtests.test(simulation=name, algo=algo):
                simu = make()
                set_algo(simu)
                saved = _set_u_v_a(simu, 0)
                simu.save_iter()
                _set_u_v_a(simu, 1)

                simu.set_iter(0)

                restored = _u_v_a(simu)
                for problem_type, names in simu.dict_dofs_values_names.items():
                    kept = min(num_roles, len(names))
                    for role, (value, live) in enumerate(
                        zip(saved[problem_type], restored[problem_type])
                    ):
                        expected = value if role < kept else np.zeros_like(value)
                        assert np.array_equal(live, expected), (problem_type, role)


def test_simu_set_iter_shares_no_array_with_the_saved_iteration():
    """In memory, `set_iter` copies the saved arrays: a write into either leaves the other as it was."""
    simu = _elastic_bar(dynamic=True)
    _set_u_v_a(simu, 0)
    simu.save_iter()
    simu.set_iter(0)
    live = _u_v_a(simu)

    for value in simu._get_dict_results(0).values():
        if isinstance(value, np.ndarray):
            value[:] = np.nan

    for before, after in zip(live[simu.problem_type], _u_v_a(simu)[simu.problem_type]):
        assert np.array_equal(before, after)


def test_simu_results_available_include_the_displacement_matrix(subtests):
    for name, make in SIMULATIONS.items():
        with subtests.test(simulation=name):
            assert "displacement_matrix" in make().get_results_available()


def test_simu_result_computes_every_available_result(subtests):
    """Per node or per element (dof vectors flattened), or a scalar."""
    for name in SIMULATIONS:
        simu = _injected(name)
        for result in simu.get_results_available():
            with subtests.test(simulation=name, result=result):
                for node_values, N in (
                    (True, simu.mesh.num_nodes),
                    (False, simu.mesh.num_elements),
                ):
                    values = simu.get_result(result, at_nodes=node_values)
                    assert values is not None
                    assert np.isfinite(values).all()
                    assert np.ndim(values) == 0 or np.shape(values)[0] % N == 0


def test_simu_result_of_an_unknown_name_raises():
    with pytest.raises(ValueError, match="unknown"):
        _elastic_bar().get_result("unknown")


def test_simu_result_at_an_iteration_reads_that_iteration():
    simu = _heat_simu()
    simu.save_iter()
    _inject(simu)
    simu.save_iter()

    assert np.all(simu.get_result("heat", iter=0) == 0)
    assert np.array_equal(simu.get_result("heat", iter=1), simu.heat)


def _saved_twice(name: str) -> simulations._Simu:
    """Iterations 0 and 1 saved with the injected state times 1 and 2, then times 3 live, unsaved."""
    simu = SIMULATIONS[name]()
    for scale in (1, 2):
        _inject(simu, scale).save_iter()
    return _inject(simu, 3)


def test_simu_result_at_an_iteration_leaves_the_simulation_where_it_is(subtests):
    for name in SIMULATIONS:
        with subtests.test(simulation=name):
            simu = _saved_twice(name)
            live, live_results = _u_v_a(simu), every_result(simu)

            read = [
                {key: np.asarray(simu.get_result(*key, iter=i)) for key in live_results}
                for i in range(simu.num_iterations)
            ]

            for problem_type, roles in live.items():
                for before, after in zip(roles, _u_v_a(simu)[problem_type]):
                    assert np.array_equal(before, after)
            assert_same_state(every_result(simu), live_results)
            for i, values in enumerate(read):
                simu.set_iter(i)
                assert_same_state(values, every_result(simu))


def test_simu_result_at_two_iterations_subtract():
    simu = _saved_twice("Elastic")

    difference = simu.get_result("ux", iter=1) - simu.get_result("ux", iter=0)

    assert np.array_equal(difference, simu.get_result("ux", iter=0))


def test_simu_results_iter_summary_is_empty_by_default():
    assert _injected("Elastic").get_results_iter_summary() == ([], [])


def _solved_phasefield() -> simulations.mechanics.fracture.PhaseField:
    """Solved and saved: a phase-field iteration records what only its staggered solve knows."""
    simu = _phasefield()
    simu.solve()
    simu.save_iter()
    return simu


def test_simu_results_iter_summary_of_phase_field_follows_each_iteration():
    simu = _solved_phasefield()
    simu.solve()
    simu.save_iter()

    iterations, label_values = simu.get_results_iter_summary()

    assert iterations == [0, 1]
    assert all(values.shape == (2,) for _, values in label_values)
    damage = dict(label_values)[r"$\phi$"]
    assert damage[1] == simu.damage.max()


def test_simu_save_iter_of_phase_field_stores_the_max_of_the_damage_it_saves():
    simu = _phasefield()
    for _ in range(2):
        simu.solve()
        simu.save_iter()
    simu.set_iter(0)
    simu.save_iter()

    damage = [simu._get_dict_results(i)["damage"] for i in range(simu.num_iterations)]
    assert damage[1].max() != damage[0].max()
    for i, d in enumerate(damage):
        assert simu._get_dict_results(i)["damage_max"] == d.max()


def test_simu_results_iter_summary_of_a_folder_run_reads_no_result_file(tmp_path):
    simu = _phasefield()
    simu.folder = str(tmp_path)
    for _ in range(2):
        simu.solve()
        simu.save_iter()
    iterations, label_values = simu.get_results_iter_summary()

    shutil.rmtree(os.path.join(simu.folder, "Results"))

    assert simu.get_results_iter_summary()[0] == iterations
    for (label, values), (_, expected) in zip(
        simu.get_results_iter_summary()[1], label_values
    ):
        assert np.array_equal(values, expected), label


def test_simu_results_dict_energy_per_simulation():
    elastic = _injected("Elastic")
    phasefield = _injected("PhaseField")

    assert elastic.get_results_dict_energy() == {
        r"$\Psi_{elas}$": elastic.get_result("strain_energy")
    }
    energies = list(phasefield.get_results_dict_energy().values())
    assert energies[2] == energies[0] + energies[1]
    assert _injected("Heat").get_results_dict_energy() == {}


def test_simu_results_displacement_matrix_pads_the_translations_to_three_columns():
    simu = _injected("Elastic")
    nn = simu.mesh.num_nodes

    matrix = simu.get_results_displacement_matrix()

    assert matrix.shape == (nn, 3)
    assert np.array_equal(matrix[:, :2], simu.displacement.reshape(nn, 2))
    assert np.all(matrix[:, 2] == 0)


def test_simu_results_node_fields_element_fields_are_available_results(subtests):
    for name, make in SIMULATIONS.items():
        simu = make()
        for details in (False, True):
            with subtests.test(simulation=name, details=details):
                nodes_field, elements_field = (
                    simu.get_results_node_fields_element_fields(details)
                )
                assert set(nodes_field + elements_field) <= set(
                    simu.get_results_available()
                )


def test_simu__check_dofs_rejects_an_unknown_direction():
    simu = _elastic_bar()

    simu._check_dofs(simu.problem_type, ["x", "y"])
    with pytest.raises(AssertionError, match="z"):
        simu._check_dofs(simu.problem_type, ["z"])


def test_simu_material_is_the_given_model():
    material = models.mechanics.elastic.Isotropic()

    assert simulations.mechanics.Elastic(_bar(), material).material is material


def test_simu_model_raises_attribute_error():
    with pytest.raises(AttributeError):
        _ = _elastic_bar().model


def test_simu_material_write_needs_an_update():
    simu = _elastic_bar()
    simu.assemble()
    assert not simu.needs_update

    simu.material.E = 70e3

    assert simu.needs_update


def test_simu_material_swap_uses_the_new_one_and_forgets_the_old():
    simu = _elastic_bar()
    old = simu.material
    simu.assemble()
    other = models.mechanics.elastic.Isotropic(E, v)
    assert not simu.needs_update

    simu.material = other

    assert simu.material is other
    assert simu.needs_update

    simu.assemble()
    assert not simu.needs_update

    old.E = 70e3
    assert not simu.needs_update


def test_simu_material_rejects_a_heat_model():
    simu = _elastic_bar()
    material = simu.material

    with pytest.raises(TypeError, match="material"):
        simu.material = models.scalar.Heat(1.0)

    assert simu.material is material


def test_simu_material_edit_after_load_needs_an_update():
    simu = _elastic_bar()
    simu.assemble()
    loaded = pickle.loads(pickle.dumps(simu))
    loaded.assemble()
    assert not loaded.needs_update

    loaded.material.E = 70e3

    assert loaded.needs_update


class ThermoElastic(simulations._Simu):
    """A user simulation declaring a heat model and an elastic material."""

    U = simulations.ProblemType("thermoelastic")
    problem_types = (U,)
    dict_dofs_values_names = {U: ("heat",)}

    material = _params.ObservedParameter(models.mechanics.elastic._Elastic)
    heat_model = _params.ObservedParameter(models.scalar.Heat)

    def __init__(self, mesh, material, heat_model):
        self.material = material
        self.heat_model = heat_model
        super().__init__(mesh)

    def get_unknowns(self, problem_type=None) -> list[str]:
        return ["t"]

    def get_list_term(self, x, problem_type=None):
        return [
            simulations.Term(
                "K",
                operators.bilinear.grad_u_grad_v,
                coef=self.heat_model.k,
                is_constant=True,
            )
        ]

    def get_results_node_fields_element_fields(self, details=False):
        return ["heat"], []


def test_simu_user_simulation_declares_two_models():
    material = models.mechanics.elastic.Isotropic(E, v)
    heat_model = models.scalar.Heat(1.0, 1.0)
    simu = ThermoElastic(_bar(), material, heat_model)

    assert simu.material is material and simu.heat_model is heat_model
    text = str(simu)
    assert "material" in text and "heat_model" in text

    simu.assemble()
    assert not simu.needs_update

    simu.material.E = 70e3
    assert simu.needs_update

    simu.assemble()
    simu.heat_model.k = 2.0
    assert simu.needs_update


def test_simu_user_simulation_conduction_scales_with_the_thickness():
    material = models.mechanics.elastic.Isotropic(E, v)
    thin = ThermoElastic(_bar(), material, models.scalar.Heat(1.0, 1.0))
    thick = ThermoElastic(_bar(), material, models.scalar.Heat(1.0, 1.0))

    thick.thickness = 2.0

    assert (
        rel_error(thick.assemble()[0].toarray(), 2 * thin.assemble()[0].toarray())
        < 1e-12
    )


class Poisson(simulations._Simu):
    """A user simulation with no model at all."""

    U = simulations.ProblemType("poisson")
    problem_types = (U,)
    dict_dofs_values_names = {U: ("u",)}

    def get_unknowns(self, problem_type=None) -> list[str]:
        return ["u"]

    def get_list_term(self, x, problem_type=None):
        return [
            simulations.Term(
                "K", operators.bilinear.grad_u_grad_v, coef=1.0, is_constant=True
            )
        ]

    def get_results_node_fields_element_fields(self, details=False):
        return ["u"], []


def test_simu_user_simulation_without_a_model_solves_poisson():
    simu = Poisson(_bar())
    simu.solver = SolverType.SCIPY
    simu.add_dirichlet(simu.mesh.get_nodes_where(lambda x, y, z: x == 0), [0], ["u"])
    simu.add_dirichlet(simu.mesh.get_nodes_where(lambda x, y, z: x == L), [1], ["u"])

    assert "material" not in str(simu)
    K = simu.assemble()[0]
    u = simu.solve()

    assert K.shape == (simu.mesh.num_nodes, simu.mesh.num_nodes)
    assert rel_error(u, simu.mesh.coord[:, 0] / L) < 1e-10


@pytest.mark.parametrize(
    ("name", "new_name"),
    [
        ("get_terms", "get_list_term"),
        ("dict_dof_fields", "dict_dofs_values_names"),
    ],
)
def test_simu_subclass_defining_an_old_name_raises(name, new_name):
    with pytest.raises(TypeError, match=f"{name}.*{new_name}"):
        type("Old", (simulations._Simu,), {name: None})


def test_simu__update_raises_on_an_unhandled_event():
    simu = _elastic_bar()

    with pytest.raises(NotImplementedError, match="Elastic.*SIMULATION_MODIFIED"):
        simu._update(simu.material, Event.SIMULATION_MODIFIED)


def test_simu_mass_is_rho_times_the_volume():
    rho, thickness = 7.8, 3.0
    plate = simulations.mechanics.Elastic(
        _bar(),
        models.mechanics.elastic.Isotropic(),
        thickness=thickness,
    )
    block = simulations.mechanics.Elastic(_box(), models.mechanics.elastic.Isotropic())
    for simu in (plate, block):
        simu.rho = rho

    assert rel_error(plate.mass, rho * L * H * thickness) < 1e-12
    assert rel_error(block.mass, rho * L * H * B) < 1e-12
    assert _beam(1).mass is None
    assert _beam(2).mass is None

    line = Mesher().create_mesh_1d([Line((0, 0), (1, 0), 3)], ElemType.SEG2)
    bar = simulations.scalar.Heat(line, models.scalar.Heat(1.0))
    assert bar.mass is None


def test_simu_center_is_the_centroid():
    plate = simulations.mechanics.Elastic(_bar(), models.mechanics.elastic.Isotropic())
    block = simulations.mechanics.Elastic(_box(), models.mechanics.elastic.Isotropic())

    assert rel_error(plate.center, [L / 2, H / 2, 0]) < 1e-12
    assert rel_error(block.center, [L / 2, H / 2, B / 2]) < 1e-12
    assert _beam(1).center is None
    assert _beam(2).center is None

    line = Mesher().create_mesh_1d([Line((0, 0), (1, 0), 3)], ElemType.SEG2)
    bar = simulations.scalar.Heat(line, models.scalar.Heat(1.0))
    assert bar.center is None


def test_simu_folder_is_created_and_can_be_unset(tmp_path):
    simu = _elastic_bar()
    folder = str(tmp_path / "run")

    simu.folder = folder
    simu.save_iter()
    simu.folder = ""
    simu.save_iter()

    assert os.path.isdir(folder)
    assert all("index_mesh" in simu._get_dict_results(i) for i in range(2))
    with pytest.raises(AssertionError):
        simu.folder = None


def test_simu_num_iter_counts_the_saved_iterations():
    simu = _heat_simu()
    assert simu.num_iterations == 0

    for _ in range(3):
        simu.save_iter()

    assert simu.num_iterations == 3


def test_simu_get_lb_ub_bounds_only_a_bound_constrained_damage():
    simu = _phasefield()
    assert [b.size for b in simu.get_lb_ub(simu.D)] == [0, 0]
    simu.irreversibility = (
        simulations.mechanics.fracture.Irreversibility.BOUND_CONSTRAIN
    )
    solver = simu.solver

    lb, ub = simu.get_lb_ub(simu.D)

    assert lb.size == ub.size == simu.mesh.num_nodes and np.all(ub == 1)
    assert simu.solver == solver
    assert [b.size for b in _heat_simu().get_lb_ub("heat")] == [0, 0]


def test_simu_problem_type_is_the_first_problem_type():
    assert _elastic_bar().problem_type == "displacement"


def test_simu_time_scheme_follows_the_solver_setters():
    simu = _heat_simu()
    assert simu.time_scheme == time_schemes.Elliptic()

    simu.set_solver_parabolic_algorithm(0.1)
    assert simu.time_scheme == time_schemes.Parabolic(0.1)
    simu.set_solver_hyperbolic_algorithm(0.1, hyperbolic.HHT, alpha=0.2)
    assert simu.time_scheme == hyperbolic.HHT(0.1, alpha=0.2)
    simu.set_solver_elliptic_algorithm()
    assert simu.time_scheme == time_schemes.Elliptic()


def test_simu_in_dim_is_the_space_the_unknowns_live_in():
    assert _heat_simu().in_dim == 2
    assert simulations.scalar.Heat(_box(), models.scalar.Heat(1)).in_dim == 3
    assert _beam(1).in_dim == 2 and _beam(3).in_dim == 3


TRANSFORMS = {
    "rotate": lambda mesh: mesh.rotate(45, mesh.center),
    "translate": lambda mesh: mesh.translate(dy=-10),
    "symmetry": lambda mesh: mesh.mirror(mesh.center, (1, 0)),
}


def test_simu_mesh_transform_flags_reassembly(subtests):
    for name, transform in TRANSFORMS.items():
        with subtests.test(transform=name):
            simu = _heat_simu()
            simu.assemble()

            transform(simu.mesh)

            assert simu.needs_update


def test_simu_mesh_change_resets_the_conditions_and_the_solution():
    simu = _injected("Heat")
    simu.assemble()

    simu.mesh = _box()

    assert simu.needs_update
    assert simu.list_bc_dirichlet == []
    assert np.all(simu.heat == 0) and simu.heat.size == simu.mesh.num_nodes


def test_simu_num_meshes_counts_the_meshes_set():
    simu = _heat_simu()

    simu.mesh = _box()
    simu.mesh = simu.mesh

    assert simu.num_meshes == 3


def test_simu_is_gathered_in_serial():
    assert _heat_simu().is_gathered


def test_simu__gather_keeps_the_mesh_in_serial():
    simu = _heat_simu()
    mesh = simu.mesh

    simu._gather()

    assert simu.mesh is mesh


def test_simu_dim_raises_attribute_error():
    with pytest.raises(AttributeError):
        _ = _elastic_bar().dim


def test_simu_thickness_defaults_to_one():
    assert _elastic_bar().thickness == 1.0


def test_simu_thickness_is_ignored_on_a_3d_mesh():
    simu = simulations.mechanics.Elastic(
        _box(), models.mechanics.elastic.Isotropic(), thickness=3.0
    )
    assert simu.thickness == 1.0
    simu.thickness = 5.0
    assert simu.thickness == 1.0


def _loaded_bar(thickness: float) -> simulations.mechanics.Elastic:
    """The bar clamped at x=0 under an edge load at x=L."""
    material = models.mechanics.elastic.Isotropic(E, v)
    simu = simulations.mechanics.Elastic(_bar(), material, thickness=thickness)
    simu.solver = SolverType.SCIPY
    nodes_clamped = simu.mesh.get_nodes_where(lambda x, y, z: x == 0)
    simu.add_dirichlet(nodes_clamped, [0, 0], ["x", "y"])
    simu.add_surface_load(_end_face(simu), [7.0], ["y"])
    return simu


def test_simu_doubling_the_thickness_doubles_the_stiffness_and_the_edge_load():
    thin, thick = _loaded_bar(1.0), _loaded_bar(2.0)

    assert (
        rel_error(thick.assemble()[0].toarray(), 2 * thin.assemble()[0].toarray())
        < 1e-12
    )
    assert (
        rel_error(thick.get_bc_vector_neumann(), 2 * thin.get_bc_vector_neumann())
        < 1e-12
    )
    assert rel_error(thick.solve(), thin.solve()) < 1e-8


def test_simu_a_thickness_write_needs_an_update():
    simu = _elastic_bar()
    simu.assemble()
    assert not simu.needs_update

    simu.thickness = 2.0

    assert simu.thickness == 2.0
    assert simu.needs_update


def test_simu_a_non_positive_thickness_raises(subtests):
    for value in (0.0, -1.0):
        with subtests.test(value=value):
            with pytest.raises(AssertionError):
                simulations.mechanics.Elastic(
                    _bar(), models.mechanics.elastic.Isotropic(), thickness=value
                )
            simu = _elastic_bar()
            simu.assemble()
            with pytest.raises(AssertionError):
                simu.thickness = value
            assert simu.thickness == 1.0
            assert not simu.needs_update


def test_simu_thickness_scales_only_plane_problems():
    plate = simulations.mechanics.Elastic(
        _bar(),
        models.mechanics.elastic.Isotropic(),
        thickness=3.0,
    )
    heat = simulations.scalar.Heat(_bar(), models.scalar.Heat(1), thickness=3.0)
    mesh = _bar()
    custom = simulations.Custom(
        mesh,
        [Field(ProblemType("u"), 1)],
        [Term("K", laplacian_form)],
        thickness=3.0,
    )

    assert plate.thickness == heat.thickness == 3.0
    assert custom.thickness == 3.0
    assert (
        simulations.mechanics.Elastic(
            _box(), models.mechanics.elastic.Isotropic()
        ).thickness
        == 1.0
    )
    assert _beam(2).thickness == 1.0


def test_simu__solver_assemble_system_subtracts_an_internal_force_assembly_leaves_out(
    monkeypatch,
):
    domain = Domain((0, 0), (1, 1))
    mesh = domain.create_mesh_2d()
    simu = simulations.scalar.Heat(mesh, models.scalar.Heat(1, 1))

    def ones(group_elem):
        K_e = np.zeros(
            (
                group_elem.num_elements,
                group_elem.num_nodes_per_element,
                group_elem.num_nodes_per_element,
            )
        )
        return K_e, np.ones((group_elem.num_elements, group_elem.num_nodes_per_element))

    def f_b(slots: str) -> tuple[np.ndarray, np.ndarray]:
        terms = [simulations.Term(slots, ones)]
        monkeypatch.setattr(simu, "get_list_term", lambda x, problem_type=None: terms)
        simu.request_update()
        return simu.assemble()[3], simu._assemble_solver_system()[1]

    simu.set_solver_nonlinear_strategy(Newton())
    (load, b_load), (F, b_force) = f_b("KF"), f_b("KR")

    assert np.abs(load).max() > 0
    assert np.array_equal(b_load, load)
    assert not F.any()
    assert np.array_equal(b_force, -load)


def test_simu_assembly_over_two_fields_places_each_block_at_its_offsets():
    U = simulations.mechanics.fracture.PhaseField.U
    D = simulations.mechanics.fracture.PhaseField.D
    simu = coupled_phasefield(simulations.Term("K", coupling, problem_types=((D, U),)))
    mesh = simu.mesh
    group_elem = mesh.group_elem
    num_u_dofs, num_d_dofs = 2 * mesh.num_nodes, mesh.num_nodes
    K_u, _, _, F_u = simu.assemble(U)
    K_d, _, _, F_d = coupled_phasefield(mesh=mesh).assemble(D)

    K, C, M, F = simu.assemble((U, D))

    K_du = scatter(
        coupling(group_elem),
        group_elem.get_assembly(1),
        group_elem.get_assembly(2),
        (num_d_dofs, num_u_dofs),
    )
    dense = K.toarray()
    assert (
        K.shape
        == C.shape
        == M.shape
        == (num_u_dofs + num_d_dofs, num_u_dofs + num_d_dofs)
    )
    assert np.allclose(dense[:num_u_dofs, :num_u_dofs], K_u.toarray())
    assert np.allclose(dense[num_u_dofs:, num_u_dofs:], K_d.toarray())
    assert np.allclose(dense[num_u_dofs:, :num_u_dofs], K_du.toarray())
    assert not dense[:num_u_dofs, num_u_dofs:].any()
    assert np.allclose(F, np.concatenate([F_u, F_d]))


def test_simu_assembly_raises_on_a_block_outside_its_fields():
    U = simulations.mechanics.fracture.PhaseField.U
    D = simulations.mechanics.fracture.PhaseField.D
    simu = coupled_phasefield(simulations.Term("K", coupling, problem_types=((D, U),)))

    with pytest.raises(ValueError, match="couples to"):
        simu.assemble(D)


def test_simu_assembly_rejects_a_field_given_twice():
    simu = _elastic_bar()
    pt = simu.problem_type

    with pytest.raises(ValueError, match="twice"):
        simu.assemble((pt, pt))


def test_simu__solver_assemble_system_takes_the_matrices_of_a_term_declaring_no_r_at_the_newton_iterate():
    domain = Domain((0, 0), (1, 1))
    mesh = domain.create_mesh_2d()
    simu = laplacian(mesh)
    simu.set_solver_nonlinear_strategy(Newton())
    u = np.arange(mesh.num_nodes, dtype=float)

    K = simu.assemble()[0]
    _, b = simu._assemble_solver_system(x={simu.problem_type: u})

    assert np.abs(b).max() > 0
    assert np.allclose(b, -K @ u)


def test_simu__solver_assemble_system_reads_the_newton_iterate_on_the_field_space():
    domain = Domain((0, 0), (1, 1))
    mesh = domain.create_mesh_2d([], ElemType.TRI6)
    mesh_p1 = mesh._with_function_space(ProblemType("u"), 1)
    simu = laplacian(mesh_p1)
    simu.set_solver_nonlinear_strategy(Newton())
    # the vertices only: fewer DOFs than nodes
    u = np.arange(mesh_p1._get_function_space(simu.problem_type).num_nodes, dtype=float)

    K = simu.assemble()[0]
    _, b = simu._assemble_solver_system(x={simu.problem_type: u})

    assert u.size < mesh_p1.num_nodes
    assert np.abs(b).max() > 0
    assert np.allclose(b, -K @ u)


def test_simu__solver_assemble_system_reads_a_block_term_on_its_column_field(
    monkeypatch,
):
    U = simulations.mechanics.fracture.PhaseField.U
    D = simulations.mechanics.fracture.PhaseField.D
    simu = coupled_phasefield(simulations.Term("K", coupling, problem_types=((D, U),)))
    mesh = simu.mesh
    x = {U: np.arange(2 * mesh.num_nodes) / 7.0, D: np.ones(mesh.num_nodes)}
    monkeypatch.setattr(simu, "_get_monolithic_problems", lambda: [(U, D)])
    simu.set_solver_nonlinear_strategy(Newton())

    K, _, _, F = simu.assemble((U, D))
    _, b = simu._assemble_solver_system((U, D), x)

    x_ud = np.concatenate([x[U], x[D]])
    assert np.abs(K[2 * mesh.num_nodes :, : 2 * mesh.num_nodes] @ x[U]).max() > 0
    assert np.allclose(b, F - K @ x_ud)


def test_simu_in_parallel_requires_petsc4py(monkeypatch: pytest.MonkeyPatch):
    _simu = importlib.import_module("easyfea.simulations._simu")
    _mpi = importlib.import_module("easyfea.utilities.mpi")
    monkeypatch.setattr(_mpi, "SIZE", 2)
    monkeypatch.setattr(_simu, "_get_petsc", lambda: None)

    with pytest.raises(ModuleNotFoundError, match="petsc4py"):
        _heat_simu()


_SWEEP = """
import sys
import numpy as np
from mpi4py import MPI
from easyfea import ElemType, models, simulations, SolverType
from easyfea.geoms import Domain

rank = MPI.COMM_WORLD.Get_rank()
domain = Domain((0, 0), (4, 1), 1)
mesh = domain.create_mesh_2d([], ElemType.QUAD4, is_organised=True)
simu = simulations.scalar.Heat(mesh, models.scalar.Heat(1, 1))
simu.solver = SolverType.PETSC
nodesCold = mesh.get_nodes_where(lambda x, y, z: x == 0)
nodesHot = mesh.get_nodes_where(lambda x, y, z: x == 4)
simu.add_dirichlet(nodesCold, [0], ["t"])
simu.add_dirichlet(nodesHot, [rank + 1], ["t"])
simu.solve()
np.save(f"{sys.argv[1]}/rank{rank}.npy", simu.heat - (rank + 1) * mesh.coord[:, 0] / 4)
"""


def test_simu_solve_with_petsc_runs_one_simulation_per_process_under_easyfea_mpi_off(
    tmp_path,
):
    pytest.importorskip("petsc4py")
    pytest.importorskip("mpi4py")
    mpirun = shutil.which("mpirun")
    if mpirun is None or mpi.SIZE > 1:
        pytest.skip("needs mpirun, outside of it")
    script = tmp_path / "sweep.py"
    script.write_text(_SWEEP)
    env = {**os.environ, "EASYFEA_MPI": "off"}

    subprocess.run(
        [mpirun, "-n", "2", sys.executable, str(script), str(tmp_path)],
        env=env,
        check=True,
        timeout=120,
    )

    for rank in range(2):
        # its own case, linear along x
        assert np.abs(np.load(tmp_path / f"rank{rank}.npy")).max() < 1e-6


def test_simu_solver_keeps_its_value_on_an_unknown_one():
    simu = _heat_simu()

    simu.solver = "unknown"

    assert simu.solver == SolverType.SCIPY


def test_simu_solver_set_elliptic_algorithm_solves_k_u_f():
    simu = _heat_simu(transient=True)
    simu.set_solver_elliptic_algorithm()

    simu.solve()

    expected = _reference.slab_temperature(simu.mesh.coord[:, 0], L, 0, 1)
    assert rel_error(simu.heat, expected) < 1e-12


def _insulated_heating(alpha: float) -> simulations.scalar.Heat:
    simu = simulations.scalar.Heat(_bar(), models.scalar.Heat(1.0, 3.0))
    simu.rho = 2.0
    simu.solver = SolverType.SCIPY
    simu.set_solver_parabolic_algorithm(0.1, alpha)
    simu.add_volume_load(simu.mesh.nodes, [12.0], ["t"])
    return simu


def test_simu_solver_set_parabolic_algorithm_heats_an_insulated_body_exactly(
    subtests,
):
    """From rest, c·ṫ = r gives t_n = (n - 1 + alpha)·dt·r / (rho c) under the alpha scheme."""
    rate = 12.0 / (2.0 * 3.0)
    for alpha in (0.5, 1.0):
        simu = _insulated_heating(alpha)
        for n in range(1, 4):
            with subtests.test(alpha=alpha, step=n):
                simu.solve()

                assert rel_error(simu.heat, (n - 1 + alpha) * 0.1 * rate) < 1e-10
                assert rel_error(simu.heat_rate, rate) < 1e-10


def test_simu_solver_set_parabolic_algorithm_rejects_a_non_positive_step():
    with pytest.raises(AssertionError, match="> 0"):
        _heat_simu().set_solver_parabolic_algorithm(0.0)


hyperbolic = time_schemes.hyperbolic
HYPERBOLIC: dict[type[hyperbolic._Hyperbolic], dict[str, float]] = {
    hyperbolic.Newmark: {},
    hyperbolic.Midpoint: {},
    hyperbolic.HHT: {"alpha": 0.1},
    hyperbolic.EulerImplicit: {},
    hyperbolic.EulerExplicit: {},
}
"""Every hyperbolic scheme, with the parameters the tests set it with."""


def test_simu_solver_set_hyperbolic_algorithm_keeps_an_equilibrium_at_rest(subtests):
    for scheme, params in HYPERBOLIC.items():
        with subtests.test(scheme=scheme.__name__):
            simu = _elastic_bar()
            static = simu.solve().copy()

            simu.set_solver_hyperbolic_algorithm(0.1, scheme, **params)
            simu.solve()

            assert rel_error(simu.displacement, static) < 1e-10
            assert rel_error(simu.velocity, 0.0, scale=UD / 0.1) < 1e-10


DT, G = 0.1, -3.0
EXACT = lambda n: (G * (n * DT) ** 2 / 2, G * n * DT, G)  # noqa: E731
FREE_FALLS = {
    hyperbolic.Newmark: EXACT,
    hyperbolic.Midpoint: EXACT,
    hyperbolic.HHT: EXACT,
    hyperbolic.EulerImplicit: lambda n: (G * DT**2 * n * (n + 1) / 2, G * n * DT, G),
    hyperbolic.EulerExplicit: lambda n: (G * DT**2 * n * (n - 1) / 2, G * n * DT, G),
}


def test_simu_solver_set_hyperbolic_algorithm_free_fall_follows_the_scheme(subtests):
    """An unsupported body under a uniform body force, from rest with its acceleration: second-order schemes are exact on a quadratic motion, the Euler ones follow their own recurrence."""
    mesh = _bar()
    zeros = np.zeros(mesh.num_nodes * 2)
    for scheme, exact in FREE_FALLS.items():
        with subtests.test(scheme=scheme.__name__):
            simu = simulations.mechanics.Elastic(
                mesh, models.mechanics.elastic.Isotropic(E, v)
            )
            simu.rho = 2.0
            simu.solver = SolverType.SCIPY
            simu.set_solver_hyperbolic_algorithm(DT, scheme, **HYPERBOLIC[scheme])
            simu.add_volume_load(mesh.nodes, [2.0 * G], ["y"])
            accel0 = np.tile([0, G], mesh.num_nodes)
            simu._set_dofs_values(simu.problem_type, zeros, zeros, accel0)

            for n in range(1, 4):
                simu.solve()

                u, speed, accel = exact(n)
                assert rel_error(simu.get_result("uy"), u, scale=abs(G) * DT**2) < 1e-10
                assert (
                    rel_error(simu.get_result("vy"), speed, scale=abs(G) * DT) < 1e-10
                )
                assert rel_error(simu.get_result("ay"), accel) < 1e-10


def test_simu_solver_set_hyperbolic_algorithm_rejects_what_its_schemes_cannot_do():
    simu = _elastic_bar()
    with pytest.raises(TypeError, match="hyperbolic"):
        simu.set_solver_hyperbolic_algorithm(0.1, time_schemes.Parabolic)  # type: ignore [arg-type]
    with pytest.raises(AssertionError, match="> 0"):
        simu.set_solver_hyperbolic_algorithm(0.0)
    with pytest.raises(AssertionError, match="0.333"):
        simu.set_solver_hyperbolic_algorithm(0.1, hyperbolic.HHT, alpha=0.5)
    with pytest.raises(AssertionError, match="linear"):
        _hyperelastic(False).set_solver_hyperbolic_algorithm(
            0.1, hyperbolic.EulerExplicit
        )


def _states(simu: simulations._Simu) -> tuple[np.ndarray, ...]:
    """Distinct u_n, v_n, a_n set on `simu`, and a next iterate u_tnp1."""
    n = simu.mesh.num_nodes * simu.get_num_dofs_per_node()
    u_n, v_n, a_n, u_np1 = np.random.default_rng(0).standard_normal((4, n))
    simu._set_dofs_values(simu.problem_type, u_n, v_n, a_n)
    return u_n, v_n, a_n, u_np1


def test_simu__get_trial_fields_at_t_is_the_solution_alone_when_static():
    simu = _injected("Heat")

    u_t, v_t, a_t = simu._get_trial_fields_at_t()

    assert np.array_equal(u_t, simu.heat) and v_t is None and a_t is None


def test_simu__get_trial_fields_at_t_evaluates_the_trial_solution_at_the_scheme_point():
    simu = _hyperelastic(False)
    simu.set_solver_hyperbolic_algorithm(0.1, hyperbolic.Midpoint)
    u_n, v_n, a_n, u_np1 = _states(simu)

    u_t, _, _ = simu._get_trial_fields_at_t(x={simu.problem_type: u_np1})

    assert rel_error(u_t, (u_n + u_np1) / 2) < 1e-15


def test_simu_solver_set_nonlinear_strategy_solves_a_linear_problem():
    linear = _elastic_bar()
    newton = _elastic_bar()

    newton.set_solver_nonlinear_strategy(Newton())

    assert newton.is_nonlinear
    assert rel_error(newton.solve(), linear.solve()) < 1e-10


def test_simu_is_nonlinear_per_simulation():
    assert not _elastic_bar().is_nonlinear
    assert _hyperelastic(False).is_nonlinear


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
        self.fields.append(problem.problem_types)
        self.x, self.norms = self.newton(problem, backend, x0)
        return self.x, self.norms


def _phasefield_bounded() -> simulations.mechanics.fracture.PhaseField:
    """Unsplit (u linear given d), solved directly, the damage bounded by `lsq_linear`."""
    simu = _phasefield(models.mechanics.fracture.phasefield.split.Bourdin())
    simu.irreversibility = (
        simulations.mechanics.fracture.Irreversibility.BOUND_CONSTRAIN
    )
    simu.solver = SolverType.SCIPY
    return simu


def _second_solve(
    simu: simulations.mechanics.fracture.PhaseField,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """The damage grows from the history the first solve leaves."""
    simu.solve()
    return simu.solve()


def test_simu_solver_set_nonlinear_strategy_calls_a_custom_strategy():
    simu = _hyperelastic(False)
    strategy = _RecordingNewton()

    simu.set_solver_nonlinear_strategy(strategy)
    u = simu.solve()

    record = simu._state.dict_iter_record
    assert strategy.fields == [(simu.problem_type,)]
    assert record["num_newton_iterations"] == len(strategy.norms) > 1
    assert record["list_residual_norms"] == strategy.norms
    assert np.array_equal(u, strategy.x)


def test_simu_solver_set_nonlinear_strategy_on_one_key_leaves_the_other_linear():
    U, D = (
        simulations.mechanics.fracture.PhaseField.U,
        simulations.mechanics.fracture.PhaseField.D,
    )
    simu = _phasefield_bounded()
    strategy = _RecordingNewton()

    simu.set_solver_nonlinear_strategy(strategy, U)
    u, d, _ = _second_solve(simu)

    expected_u, expected_d, _ = _second_solve(_phasefield_bounded())
    assert strategy.fields and set(strategy.fields) == {(U,)}
    assert simu._get_solver_nonlinear_strategy(D) is None
    assert d.any()
    assert rel_error(u, expected_u) < 1e-10
    assert rel_error(d, expected_d) < 1e-10


def test_simu_solver_set_nonlinear_strategy_none_reverts_to_linear():
    simu = _hyperelastic(False)

    simu.set_solver_nonlinear_strategy(None)

    assert not simu.is_nonlinear
    assert simu._get_solver_nonlinear_strategy() is None
    with pytest.raises(ValueError, match="needs a nonlinear strategy"):
        simu.solve()


def test_simu_solver_set_nonlinear_strategy_none_on_one_key_keeps_the_other():
    U, D = (
        simulations.mechanics.fracture.PhaseField.U,
        simulations.mechanics.fracture.PhaseField.D,
    )
    simu = _phasefield()
    newton = Newton()
    simu.set_solver_nonlinear_strategy(newton)

    simu.set_solver_nonlinear_strategy(None, D)

    assert simu._get_solver_nonlinear_strategy(U) is newton
    assert simu._get_solver_nonlinear_strategy(D) is None


def test_simu_solver_set_nonlinear_strategy_is_unused_once_the_problems_regroup(
    monkeypatch: pytest.MonkeyPatch,
):
    U, D = (
        simulations.mechanics.fracture.PhaseField.U,
        simulations.mechanics.fracture.PhaseField.D,
    )
    simu = _phasefield()
    strategy = _RecordingNewton()
    monkeypatch.setattr(simu, "_get_monolithic_problems", lambda: [(U, D)])

    simu.set_solver_nonlinear_strategy(strategy)
    monkeypatch.undo()
    simu._solve_problem_type(U)

    assert not simu.is_nonlinear
    assert simu._get_solver_nonlinear_strategy(U) is None
    assert strategy.fields == []


def test_simu_solve_from_a_converged_x0_takes_one_newton_iteration():
    converged = _hyperelastic(False)
    u = converged.solve()
    simu = _hyperelastic(False)

    simu.solve(x0={simu.problem_type: u})

    assert converged._state.dict_iter_record["num_newton_iterations"] > 1
    assert simu._state.dict_iter_record["num_newton_iterations"] == 1
    assert rel_error(simu.displacement, u) < 1e-12


def test_simu_solve_refuses_x0_on_a_linear_problem_before_any_solve():
    U, D = (
        simulations.mechanics.fracture.PhaseField.U,
        simulations.mechanics.fracture.PhaseField.D,
    )
    simu = _phasefield()
    strategy = _RecordingNewton()
    simu.set_solver_nonlinear_strategy(strategy, U)

    # PhaseField.solve takes no x0: the base Solve, U solved before D
    with pytest.raises(ValueError, match="is linear"):
        simulations._Simu.solve(simu, x0={D: np.zeros(simu.mesh.num_nodes)})

    assert strategy.fields == []
    assert not simu.displacement.any()


def test_simu_solve_returns_the_solution(subtests):
    """On `_Simu` and on the subclasses overriding it."""
    for name in ("Elastic", "Inelastic"):
        if name not in SIMULATIONS:
            continue
        with subtests.test(simulation=name):
            simu = SIMULATIONS[name]()

            u = simu.solve()

            assert u.any() and np.array_equal(u, simu.displacement)
    with subtests.test(simulation="PhaseField"):
        simu = _phasefield()

        u, d, converged = simu.solve()

        assert np.array_equal(u, simu.displacement)
        assert np.array_equal(d, simu.damage)
        assert u.any()
        assert converged


def test_simu__set_dofs_values_sets_the_given_fields_only():
    simu = _elastic_bar(dynamic=True)
    u_n, v_n, a_n, _ = _states(simu)

    simu._set_dofs_values(simu.problem_type, 2 * u_n)

    assert np.array_equal(simu.displacement, 2 * u_n)
    assert np.array_equal(simu.velocity, v_n) and np.array_equal(simu.accel, a_n)
    with pytest.raises(AssertionError, match="size"):
        simu._set_dofs_values(simu.problem_type, u_n[1:])


def test_simu__solver_solve_problem_type_solves_one_problem():
    simu = _phasefield()

    u = simu._solve_problem_type(simu.U)

    assert np.abs(u).max() > 0 and np.array_equal(u, simu.displacement)
    assert np.all(simu.damage == 0)


def test_simu_solve_newton_accepts_a_zero_first_residual(recwarn):
    """An unloaded solve starts at equilibrium: the relative norm must not divide by zero."""
    mesh = _bar()
    simu = simulations.mechanics.Hyperelastic(
        mesh, models.mechanics.hyperelastic.NeoHookean(K=1e3)
    )
    nodes0 = mesh.get_nodes_where(lambda x, y, z: x == 0)
    simu.add_dirichlet(nodes0, [0, 0], simu.get_unknowns())

    u = simu.solve()
    record = simu._state.dict_iter_record

    assert np.all(u == 0) and record["num_newton_iterations"] == 1
    assert record["list_residual_norms"] == [0.0]
    assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]


def test_simu_solve_newton_raises_when_it_does_not_converge():
    simu = _hyperelastic(False)
    simu.set_solver_nonlinear_strategy(
        Newton(abs_tol=1e-14, rel_tol=1e-14, inc_tol=1e-14, max_iter=2)
    )
    simu.reset_bc()
    _reference.pull_bar(simu, 0.5)

    with pytest.raises(AssertionError, match="Newton did not converge"):
        simu.solve()


def test_simu__solver_assemble_system_is_the_load_when_static():
    simu = _elastic_bar()
    nodes = simu.mesh.get_nodes_where(lambda x, y, z: x == L)
    simu.add_neumann(nodes, [5.0], ["y"])

    _, b = simu._assemble_solver_system()

    assert b.shape == (simu.mesh.num_nodes * 2,)
    assert np.array_equal(b, simu.get_bc_vector_neumann())


INVALID_PETSC = {
    "unknown ksp": (("unknown", "gamg", "petsc"), "ksp_type"),
    "unknown pc": (("cg", "unknown", "petsc"), "pc_type"),
    "unknown solver": (("cg", "gamg", "unknown"), "solver_type"),
    "lu iterated": (("cg", "lu", "petsc"), "preonly"),
    "backend without factorization": (("cg", "gamg", "mumps"), "requires"),
}


def test_simu__solver_set_petsc4py_options_rejects_an_invalid_combination(subtests):
    simu = _heat_simu()
    for name, (options, match) in INVALID_PETSC.items():
        with subtests.test(options=name):
            with pytest.raises(ValueError, match=match):
                simu._set_solver_petsc4py_options(*options)


def test_simu__solver_set_petsc4py_options_sets_one_or_every_problem():
    simu = _phasefield()

    simu._set_solver_petsc4py_options("gmres", "bjacobi")
    simu._set_solver_petsc4py_options("preonly", "lu", problem_type="damage")

    assert simu._get_solver_petsc4py_options("displacement") == (
        "gmres",
        "bjacobi",
        "petsc",
    )
    assert simu._get_solver_petsc4py_options("damage") == ("preonly", "lu", "petsc")


def test_simu__solver_get_petsc4py_options_defaults_per_problem_size():
    assert _heat_simu()._get_solver_petsc4py_options() == ("cg", "gamg", "petsc")
    assert _elastic_bar()._get_solver_petsc4py_options()[:2] == ("preonly", "lu")


@pytest.mark.parametrize(
    "size, available, expected",
    [
        (1, {"mumps", "superlu"}, ("preonly", "lu", "mumps")),
        (1, {"superlu", "superlu_dist"}, ("preonly", "lu", "superlu")),
        (1, {"superlu_dist"}, ("preonly", "lu", "petsc")),
        (2, {"mumps", "superlu_dist"}, ("preonly", "lu", "mumps")),
        (2, {"superlu", "superlu_dist"}, ("preonly", "lu", "superlu_dist")),
        (2, {"superlu"}, ("cg", "gamg", "petsc")),
    ],
)
def test_simu__solver_get_petsc4py_options_picks_the_first_pivoting_lu(
    monkeypatch, size, available, expected
):
    simu = _elastic_bar()
    monkeypatch.setattr(mpi, "SIZE", size)
    monkeypatch.setattr(
        "easyfea.simulations._simu._has_petsc_package", available.__contains__
    )
    assert simu._get_solver_petsc4py_options() == expected


def test_simu_get_dofs_are_every_dof_in_serial():
    simu = _phasefield()

    assert np.array_equal(
        simu.get_dofs("displacement"), np.arange(simu.mesh.num_nodes * 2)
    )
    assert np.array_equal(simu.get_dofs("damage"), np.arange(simu.mesh.num_nodes))


# ----------------------------------------------
# Monolithic problems
# ----------------------------------------------


def _direct_solvers() -> list[SolverType]:
    """The solvers a saddle point accepts that this environment has."""
    solvers = [SolverType.SCIPY]
    if importlib.util.find_spec("pypardiso"):
        solvers.append(SolverType.PYPARDISO)
    if importlib.util.find_spec("petsc4py"):
        try:
            incompressible_square()._set_solver_petsc4py_options(
                "preonly", "lu", "mumps"
            )
            solvers.append(SolverType.PETSC)
        except ValueError:  # this PETSc build has no mumps
            pass
    return solvers


def test_simu__get_function_space_is_the_space_of_the_problem_type():
    simu = incompressible_square()
    mesh = simu.mesh

    assert simu._get_function_space(PRESSURE) is mesh._get_function_space(PRESSURE)
    assert simu._get_function_space(PRESSURE).num_nodes == 9
    assert simu._get_function_space().num_nodes == mesh.num_nodes == 25


def test_simu_dict_dofs_values_names_are_the_saved_dof_vectors(subtests):
    for name, simu in (
        ("Elastic", _elastic_bar()),
        ("Heat", _heat_simu()),
        ("PhaseField", _phasefield()),
        ("u/p", incompressible_square()),
    ):
        with subtests.test(name):
            simu.save_iter()
            results = simu._get_dict_results()

            for problem_type, names in simu.dict_dofs_values_names.items():
                saved = [key for key in names if key in results]
                assert saved
                num_dofs = simu.mesh._get_function_space(problem_type).num_nodes
                num_dofs *= simu.get_num_dofs_per_node(problem_type)
                for key in saved:
                    assert results[key].size == num_dofs


def test_simu__get_monolithic_problems_is_one_per_problem_type(subtests):
    for name, simu in (("Elastic", _elastic_bar()), ("PhaseField", _phasefield())):
        with subtests.test(name):
            expected = [(problem_type,) for problem_type in simu.problem_types]
            assert simu._get_monolithic_problems() == expected


def test_simu_solve_runs_one_newton_over_coupled_fields(subtests):
    # plane-strain incompressible stretch λ: u = ((λ−1)x, (1/λ−1)y); S = 2K(I − I1/3 C⁻¹) − pC⁻¹, S_yy = 0 at the free top
    stretch = 1.1
    I1 = stretch**2 + stretch**-2 + 1
    for solver in _direct_solvers():
        with subtests.test(str(solver)):
            simu = incompressible_square()
            simu.solver = solver
            stretch_square(simu, stretch)

            u = simu.solve()

            coord = simu.mesh.coord
            p = simu._get_u(PRESSURE)
            expected = np.column_stack(
                [(stretch - 1) * coord[:, 0], (1 / stretch - 1) * coord[:, 1]]
            )
            assert np.array_equal(u, simu.displacement)
            assert np.abs(u - expected.ravel()).max() < 1e-12
            assert np.abs(p - 2 * (stretch**-2 - I1 / 3)).max() < 1e-12
            assert simu.assemble()[0].shape == (u.size + p.size,) * 2


def test_simu_solve_pins_a_field_left_free_up_to_a_constant(subtests):
    # clamped boundary under the weight −g: u = 0, ∇p = f ⇒ p = g(1/2 − y) at zero mean
    g = 2.0
    for solver in _direct_solvers():
        with subtests.test(str(solver)):
            simu = incompressible_square()
            simu.solver = solver
            mesh = simu.mesh
            nodes_boundary = mesh.get_nodes_where(
                lambda x, y, z: (x == 0) | (x == 1) | (y == 0) | (y == 1)
            )
            nodes_all = mesh.get_nodes_where(lambda x, y, z: x >= 0)
            simu.add_dirichlet(nodes_boundary, [0, 0], ["x", "y"])
            simu.add_volume_load(nodes_all, [-g], ["y"])

            u = simu.solve()

            space = mesh._get_function_space(PRESSURE)
            y = space.coord[owned_nodes(space), 1]
            assert np.abs(u).max() < 1e-12
            assert np.abs(simu._get_u(PRESSURE) - g * (0.5 - y)).max() < 1e-12


def test_simu_solve_of_a_saddle_point_rejects_an_iterative_solver(subtests):
    iterative = [SolverType.CG, SolverType.BICG, SolverType.GMRES, SolverType.LGMRES]
    for solver in iterative:
        with subtests.test(str(solver)):
            simu = incompressible_square()
            simu.solver = solver
            stretch_square(simu, 1.1)
            with pytest.raises(ValueError, match="saddle point"):
                simu.solve()

    if importlib.util.find_spec("petsc4py"):
        with subtests.test("petsc cg"):
            simu = incompressible_square()
            simu.solver = SolverType.PETSC
            simu._set_solver_petsc4py_options("cg", "gamg")
            stretch_square(simu, 1.1)
            with pytest.raises(ValueError, match="saddle point"):
                simu.solve()


def test_simu_solve_of_coupled_fields_requires_the_elliptic_algorithm():
    simu = incompressible_square()
    stretch_square(simu, 1.1)
    simu.set_solver_hyperbolic_algorithm(0.1)

    with pytest.raises(NotImplementedError, match="elliptic"):
        simu.solve()


def test_simu_solve_of_coupled_fields_rejects_lagrange_conditions():
    simu = incompressible_square()
    stretch_square(simu, 1.1)
    nodes_tied = simu.mesh.get_nodes_where(lambda x, y, z: (y == 1) & (x != 0.5))
    simu._add_bc_lagrange(_tie(simu, nodes_tied[:2], "y"))

    with pytest.raises(NotImplementedError, match="Lagrange"):
        simu.solve()


# ----------------------------------------------
# Boundary conditions
# ----------------------------------------------


ELASTIC = simulations.mechanics.Elastic.problem_type


def _elastic_box(
    elem_type: ElemType, order: int | None = None
) -> simulations.mechanics.Elastic:
    """Elastic unit box of 2 × 2 × 2 cells, P`order` u if given."""
    mesh = element_mesh(3, elem_type, layers=2)
    if order is not None:
        mesh = mesh._with_function_space(ELASTIC, order)
    return simulations.mechanics.Elastic(mesh, models.mechanics.elastic.Isotropic())


def _load_vector(simu: simulations._Simu) -> np.ndarray:
    """The Neumann conditions as one vector over the DOFs."""
    return np.bincount(
        simu.get_bc_dofs_neumann(simu.problem_type),
        simu.get_bc_values_neumann(simu.problem_type),
        minlength=simu.displacement.size,
    )


def test_simu_loads_integrate_with_the_space_of_the_field(subtests):
    # P2 on TETRA4 is the straight TETRA10: same load vector, whatever the load
    def is_right(x, y, z):
        return x == 1

    def is_all(x, y, z):
        return x >= 0

    def is_edge(x, y, z):
        return (x == 1) & (y == 1)

    cases = {
        "volume": (
            is_all,
            lambda s, n: s.add_volume_load(n, [lambda x, y, z: 1 + x * y], ["z"]),
        ),
        "surface": (is_right, lambda s, n: s.add_surface_load(n, [2.0], ["y"])),
        "surface function": (
            is_right,
            lambda s, n: s.add_surface_load(n, [lambda x, y, z: y * z], ["y"]),
        ),
        "line": (is_edge, lambda s, n: s.add_line_load(n, [3.0], ["x"])),
        "pressure": (is_right, lambda s, n: s.add_pressure_load(n, 0.5)),
    }
    for name, (select, load) in cases.items():
        with subtests.test(name):
            simu = _elastic_box(ElemType.TETRA4, 2)
            iso = _elastic_box(ElemType.TETRA10)
            load(simu, simu.mesh.get_nodes_where(select))
            load(iso, iso.mesh.get_nodes_where(select))

            F, F_iso = _load_vector(simu), _load_vector(iso)[dofs_of_iso(simu, iso)]

            assert np.abs(F_iso).max() > 0
            assert rel_error(F, F_iso) < 1e-12


def test_simu_a_node_wise_load_is_interpolated_onto_the_points_of_the_space():
    def is_right(x, y, z):
        return x == 1

    simu = _elastic_box(ElemType.TETRA4, 2)
    iso = _elastic_box(ElemType.TETRA10)
    nodes = simu.mesh.get_nodes_where(is_right)
    nodes_iso = iso.mesh.get_nodes_where(is_right)

    # linear in y: the mid-edge values on TETRA10's nodes are the means of its vertices'
    simu.add_surface_load(nodes, [1 + simu.mesh.coord[nodes, 1]], ["y"])
    iso.add_surface_load(nodes_iso, [1 + iso.mesh.coord[nodes_iso, 1]], ["y"])

    F, F_iso = _load_vector(simu), _load_vector(iso)[dofs_of_iso(simu, iso)]
    assert rel_error(F, F_iso) < 1e-12


def test_simu_a_uniform_load_on_p2_triangles_sits_on_the_mid_edge_points():
    simu = _elastic_box(ElemType.TETRA4, 2)
    nodes_right = simu.mesh.get_nodes_where(lambda x, y, z: x == 1)

    simu.add_surface_load(nodes_right, [2.0], ["y"])

    F = _load_vector(simu).reshape(-1, 3)
    nn = simu.mesh.num_nodes
    assert np.abs(F[nodes_right, 1]).max() < 1e-14
    assert F[nn:, 1].sum() == pytest.approx(2.0)


def test_simu_load_on_a_rank_holding_no_element_of_the_selection_adds_nothing(
    monkeypatch,
):
    simu = _elastic_box(ElemType.TETRA4, 2)
    group_elem = simu.mesh.get_list_group_elem(2)[0]
    # one vertex: selected on this rank, no complete face over it
    nodes = group_elem.connect[0, :1]
    _mpi = importlib.import_module("easyfea.utilities.mpi")
    monkeypatch.setattr(_mpi, "SIZE", 2)

    simu.add_surface_load(nodes, [2.0], ["y"])

    assert simu.get_bc_dofs_neumann(simu.problem_type).size == 0


def test_simu_loads_of_p1_on_a_straight_tetra10_are_the_tetra4():
    def is_right(x, y, z):
        return x == 1

    simu = _elastic_box(ElemType.TETRA10, 1)
    iso = _elastic_box(ElemType.TETRA4)
    nodes_right = simu.mesh.get_nodes_where(is_right)
    nodes_right_iso = iso.mesh.get_nodes_where(is_right)
    simu.add_surface_load(nodes_right, [2.0], ["y"])
    iso.add_surface_load(nodes_right_iso, [2.0], ["y"])

    F, F_iso = _load_vector(simu), _load_vector(iso)[dofs_of_iso(simu, iso)]
    assert rel_error(F, F_iso) < 1e-12


def _tie(simu: simulations._Simu, nodes: np.ndarray, unknown: str) -> LagrangeCondition:
    """u(nodes[0]) - u(nodes[1]) = 0."""
    dofs = simu.get_nodes_dofs(nodes, [unknown])
    return LagrangeCondition(
        simu.problem_type,
        nodes,
        dofs,
        [unknown],
        np.array([0.0]),
        np.array([1.0, -1.0]),
        "tied",
    )


def _slab_corners(simu: simulations._Simu) -> np.ndarray:
    """A bottom node at x = L/4 and a top one at x = 3L/4."""
    mesh = simu.mesh
    node_a = mesh.get_nodes_point((L / 4, 0))
    node_b = mesh.get_nodes_point((3 * L / 4, H))
    return np.concatenate([node_a, node_b])


def test_simu__bc_add_lagrange_ties_two_temperatures():
    simu = _heat_simu()
    nodes = _slab_corners(simu)
    simu.assemble()

    simu._add_bc_lagrange(_tie(simu, nodes, "t"))
    simu.solve()

    assert simu.needs_update is False
    assert rel_error(simu.heat[nodes[0]], simu.heat[nodes[1]]) < 1e-12
    assert 0.25 < simu.heat[nodes[0]] < 0.75


def test_simu__bc_add_lagrange_takes_coefs_as_a_row():
    simu = _heat_simu()
    nodes = _slab_corners(simu)
    dofs = simu.get_nodes_dofs(nodes, ["t"])
    simu._add_bc_lagrange(
        LagrangeCondition(simu.problem_type, nodes, dofs, ["t"], [0.0], [[1.0, -1.0]])
    )

    simu.solve()

    assert rel_error(simu.heat[nodes[0]], simu.heat[nodes[1]]) < 1e-12


def test_simu_solve_with_petsc_follows_a_changed_set_of_known_dofs():
    pytest.importorskip("petsc4py")

    def hot_corner(simu: simulations.scalar.Heat) -> None:
        mesh = simu.mesh
        nodes_cold = mesh.get_nodes_where(lambda x, y, z: x == 0)
        nodes_hot = mesh.get_nodes_where(lambda x, y, z: (x == L) & (y == 0))
        simu.add_dirichlet(nodes_cold, [0], ["t"])
        simu.add_dirichlet(nodes_hot, [1], ["t"])

    simu = _heat_simu()
    simu.solver = SolverType.PETSC
    simu.solve()
    fresh = simulations.scalar.Heat(_bar(), models.scalar.Heat(1, 1))
    fresh.solver = SolverType.PETSC
    hot_corner(fresh)
    fresh.solve()

    simu.reset_bc()
    hot_corner(simu)
    simu.solve()

    np.testing.assert_array_equal(simu.heat, fresh.heat)


def test_simu_solve_with_petsc_follows_a_changed_stiffness():
    pytest.importorskip("petsc4py")

    def heated(k: float) -> simulations.scalar.Heat:
        mesh = _bar()
        simu = simulations.scalar.Heat(mesh, models.scalar.Heat(k, 1))
        simu.solver = SolverType.PETSC
        simu._set_solver_petsc4py_options("preonly", "lu", "petsc")
        nodes_cold = mesh.get_nodes_where(lambda x, y, z: x == 0)
        nodes_heated = mesh.get_nodes_where(lambda x, y, z: x == L)
        simu.add_dirichlet(nodes_cold, [0], ["t"])
        simu.add_neumann(nodes_heated, [1], ["t"])
        return simu

    simu = heated(1.0)
    simu.solve()
    fresh = heated(2.0)
    fresh.solve()

    simu.heat_model.k = 2.0
    simu.solve()

    np.testing.assert_array_equal(simu.heat, fresh.heat)


def test_simu_bc_init_clears_every_condition():
    simu = _beam(2)
    nodes_tip = simu.mesh.get_nodes_point((10, 0))
    simu.add_connection(nodes_tip, ["x"], "held")

    simu.reset_bc()

    assert simu.list_bc_dirichlet == simu.list_bc_neumann == simu.list_bc_lagrange == []
    assert simu.list_bc_display == []


def test_simu_bc_dirichlet_is_a_copy_of_the_conditions():
    simu = _heat_simu()

    simu.list_bc_dirichlet.clear()

    assert [bc.description for bc in simu.list_bc_dirichlet] == ["Dirichlet "] * 2


def test_simu_bc_neumann_is_a_copy_of_the_conditions():
    simu = _beam(2)

    simu.list_bc_neumann.clear()

    assert len(simu.list_bc_neumann) == 1


def test_simu_bc_lagrange_is_a_copy_of_the_conditions():
    simu = _heat_simu()
    simu._add_bc_lagrange(_tie(simu, _slab_corners(simu), "t"))

    simu.list_bc_lagrange.clear()

    assert [bc.description for bc in simu.list_bc_lagrange] == ["tied"]


def test_simu_bc_display_is_a_copy_of_the_conditions():
    simu = _heat_simu()
    simu._add_bc_display(simu.mesh.nodes[:2], ["t"], "shown")

    simu.list_bc_display.clear()

    assert [bc.description for bc in simu.list_bc_display] == ["shown"]


def test_simu__bc_add_display_marks_the_nodes():
    simu = _elastic_bar()
    nodes = simu.mesh.nodes[:2]

    simu._add_bc_display(nodes, ["y"], "shown")

    bc = simu.list_bc_display[0]
    assert np.array_equal(bc.dofs, simu.get_nodes_dofs(nodes, ["y"]))


def test_simu_bc_vector_dirichlet_spreads_the_values_over_the_dofs():
    simu = _heat_simu()

    vector = simu.get_bc_vector_dirichlet()

    nodes_hot = simu.mesh.get_nodes_where(lambda x, y, z: x == L)
    assert vector.shape == (simu.mesh.num_nodes,)
    assert vector.sum() == nodes_hot.size and np.all(vector[nodes_hot] == 1)


def test_simu_bc_vector_neumann_spreads_the_loads_over_the_dofs():
    simu = _beam(2)

    vector = simu.get_bc_vector_neumann()

    assert vector.shape == (simu.mesh.num_nodes * 3,) and vector.sum() == -2


def test_simu_bc_dofs_dirichlet_are_the_constrained_dofs():
    simu = _heat_simu()

    dofs = simu.get_bc_dofs_dirichlet()

    nodes = simu.mesh.get_nodes_where(lambda x, y, z: (x == 0) | (x == L))
    assert np.array_equal(np.sort(dofs), np.sort(nodes))


def test_simu_bc_values_dirichlet_follow_their_dofs():
    simu = _heat_simu()

    values = simu.get_bc_values_dirichlet()

    x = simu.mesh.coord[simu.get_bc_dofs_dirichlet(), 0]
    assert np.array_equal(values, x / L)


def test_simu_bc_dofs_neumann_are_the_loaded_dofs():
    simu = _beam(2)

    dofs = simu.get_bc_dofs_neumann()

    nodes_tip = simu.mesh.get_nodes_point((10, 0))
    assert np.array_equal(dofs, simu.get_nodes_dofs(nodes_tip, ["x", "y"]))


def test_simu_bc_values_neumann_follow_their_dofs():
    assert np.array_equal(_beam(2).get_bc_values_neumann(), [-1.0, -1.0])


def test_simu_bc_dofs_known_unknown_partition_the_dofs():
    simu = _elastic_bar()

    known, unknown = simu.get_known_and_unknown_dofs(simu.problem_type)

    assert np.array_equal(known, np.unique(simu.get_bc_dofs_dirichlet()))
    assert np.array_equal(np.sort(np.concatenate([known, unknown])), simu.get_dofs())


def test_simu_bc_dofs_nodes_numbers_node_by_node():
    simu = _beam(2)

    dofs = simu.get_nodes_dofs(np.array([2, 5]), ["y", "rz"])

    assert np.array_equal(dofs, [2 * 3 + 1, 2 * 3 + 2, 5 * 3 + 1, 5 * 3 + 2])
    assert simu.get_nodes_dofs(np.array([], dtype=int), ["y"]).size == 0


THICKNESS = 3.0
"""of the plane `_box_simu`"""


def _depth(simu: simulations._Simu) -> float:
    """Out-of-plane length of a `_box_simu`."""
    return THICKNESS if simu.mesh.dim == 2 else B


def _box_simu(elem_type: ElemType) -> simulations.mechanics.Elastic:
    domain = Domain((0, 0), (L, H), H)
    if elem_type in ElemType.get_list_elem_type(2):
        mesh = domain.create_mesh_2d([], elem_type)
    else:
        mesh = domain.create_mesh_extrusion(
            [],
            [0, 0, B],
            [2],
            elem_type,
        )
    material = models.mechanics.elastic.Isotropic(E, v)
    simu = simulations.mechanics.Elastic(mesh, material, thickness=THICKNESS)
    simu.solver = SolverType.SCIPY
    return simu


def _end_face(simu: simulations._Simu) -> np.ndarray:
    return simu.mesh.get_nodes_where(lambda x, y, z: x == L)


def _total(simu: simulations._Simu, unknown: str) -> float:
    """Sum of the Neumann loads on `unknown`."""
    index = simu.get_unknowns().index(unknown)
    return float(
        simu.get_bc_vector_neumann()[index :: simu.get_num_dofs_per_node()].sum()
    )


DIRICHLET_VALUES = {
    "constant": 2.0,
    "function": lambda x, y, z: 1 + x + 2 * y,
}


def test_simu_add_dirichlet_imposes_the_value_exactly(subtests):
    for elem_type in ElemType.get_list_elem_type(2) + ElemType.get_list_elem_type(3):
        simu = _box_simu(elem_type)
        nodes = _end_face(simu)
        dofs = simu.get_nodes_dofs(nodes, ["x"])
        coord = simu.mesh.coord[nodes]
        for name, value in DIRICHLET_VALUES.items():
            with subtests.test(elem_type=str(elem_type), value=name):
                simu.reset_bc()

                simu.add_dirichlet(
                    nodes, [value, 0, 0][: simu.mesh.dim], simu.get_unknowns()
                )

                expected = value(*coord.T) if callable(value) else value
                imposed = simu.get_bc_vector_dirichlet()[dofs]
                assert np.array_equal(imposed, np.broadcast_to(expected, nodes.shape))


def test_simu_add_dirichlet_takes_one_value_per_node():
    simu = _heat_simu()
    nodes = _end_face(simu)
    values = np.linspace(1, 2, nodes.size)

    simu.reset_bc()
    simu.add_dirichlet(nodes, [values], ["t"])

    assert np.array_equal(simu.get_bc_values_dirichlet(), values)


def test_simu_add_dirichlet_ignores_empty_nodes_and_rejects_mismatched_values():
    simu = _elastic_bar()
    simu.reset_bc()

    simu.add_dirichlet(np.array([], dtype=int), [0], ["x"])
    assert simu.list_bc_dirichlet == []
    with pytest.raises(AssertionError, match="len"):
        simu.add_dirichlet(_end_face(simu), [0, 0], ["x"])
    with pytest.raises(AssertionError, match="problem"):
        simu.add_dirichlet(_end_face(simu), [0], ["x"], problem_type="heat")


def test_simu_add_neumann_shares_the_force_between_the_nodes(subtests):
    for elem_type in ElemType.get_list_elem_type(2) + ElemType.get_list_elem_type(3):
        with subtests.test(elem_type=str(elem_type)):
            simu = _box_simu(elem_type)
            nodes = _end_face(simu)

            simu.add_neumann(nodes, [-7.0], ["y"])

            assert rel_error(_total(simu, "y"), -7.0) < 1e-12
            assert rel_error(simu.get_bc_values_neumann(), -7.0 / nodes.size) < 1e-12


LINE_LOADS = {
    "constant": (5.0, 5.0 * H),
    "function": (lambda x, y, z: 3 * y, 3 * H**2 / 2),
}


def test_simu_add_line_load_sums_to_the_load_times_the_length(subtests):
    """On the edges of a 2D mesh."""
    for elem_type in ElemType.get_list_elem_type(2):
        simu = _box_simu(elem_type)
        nodes = _end_face(simu)
        for name, (value, total) in LINE_LOADS.items():
            with subtests.test(elem_type=str(elem_type), value=name):
                simu.reset_bc()

                simu.add_line_load(nodes, [value], ["y"])

                assert rel_error(_total(simu, "y"), total) < 1e-12


def test_simu_add_line_load_interpolates_nodal_values():
    """y at the nodes, integrated along the edge: H²/2."""
    simu = _box_simu(ElemType.QUAD8)
    nodes = _end_face(simu)

    simu.add_line_load(nodes, [simu.mesh.coord[nodes, 1]], ["y"])

    assert rel_error(_total(simu, "y"), H**2 / 2) < 1e-12


def test_simu_add_surf_load_sums_to_the_pressure_times_the_area(subtests):
    for elem_type in ElemType.get_list_elem_type(2) + ElemType.get_list_elem_type(3):
        with subtests.test(elem_type=str(elem_type)):
            simu = _box_simu(elem_type)
            nodes = _end_face(simu)
            area = H * _depth(simu)

            simu.add_surface_load(nodes, [4.0], ["x"])

            assert rel_error(_total(simu, "x"), 4.0 * area) < 1e-12


def test_simu_add_pressure_load_sums_to_the_pressure_times_the_area_along_the_normal(
    subtests,
):
    for elem_type in ElemType.get_list_elem_type(2) + ElemType.get_list_elem_type(3):
        with subtests.test(elem_type=str(elem_type)):
            simu = _box_simu(elem_type)
            nodes = _end_face(simu)
            area = H * _depth(simu)

            simu.add_pressure_load(nodes, 4.0)

            assert rel_error(abs(_total(simu, "x")), 4.0 * area) < 1e-12
            assert abs(_total(simu, "y")) < 1e-12 * area


@pytest.mark.xfail(
    strict=True,
    reason="pressure follows the boundary elements' own normals: inward on a counterclockwise 2D contour, outward on 3D faces",
)
def test_simu_add_pressure_load_pushes_the_same_way_in_2d_and_3d():
    plate = _box_simu(ElemType.QUAD4)
    block = _box_simu(ElemType.HEXA8)

    for simu in (plate, block):
        simu.add_pressure_load(_end_face(simu), 1.0)

    assert np.sign(_total(plate, "x")) == np.sign(_total(block, "x"))


def test_simu_add_pressure_load_ignores_a_zero_pressure_and_a_1d_simulation():
    simu = _elastic_bar()
    simu.add_pressure_load(_end_face(simu), 0.0)
    beam = _beam(1)
    beam.reset_bc()
    beam.add_pressure_load(beam.mesh.nodes, 1.0)

    assert simu.list_bc_neumann == beam.list_bc_neumann == []


def test_simu_add_volume_load_sums_to_the_force_times_the_volume(subtests):
    for elem_type in ElemType.get_list_elem_type(2) + ElemType.get_list_elem_type(3):
        with subtests.test(elem_type=str(elem_type)):
            simu = _box_simu(elem_type)
            volume = L * H * _depth(simu)

            simu.add_volume_load(simu.mesh.nodes, [-2.0], ["y"])

            assert rel_error(_total(simu, "y"), -2.0 * volume) < 1e-12


def test_simu__bc_add_neumann_adds_the_given_dofs_and_values():
    simu = _elastic_bar()
    nodes = np.array([3, 4])
    dofs = simu.get_nodes_dofs(nodes, ["y"])

    simu._add_bc_neumann(simu.problem_type, nodes, np.array([1.0, 2.0]), dofs, ["y"])

    assert np.array_equal(simu.get_bc_dofs_neumann(), dofs)
    assert np.array_equal(simu.get_bc_values_neumann(), [1.0, 2.0])


def test_simu_add_dirichlet_adds_the_given_dofs_and_values():
    simu = _heat_simu()
    simu.reset_bc()
    nodes = np.array([3, 4])

    simu.add_dirichlet(nodes, [1.0], ["t"])

    assert np.array_equal(simu.get_bc_dofs_dirichlet(), nodes)
    assert np.array_equal(simu.get_bc_values_dirichlet(), [1.0, 1.0])


# ----------------------------------------------
# Results
# ----------------------------------------------


def test_simu__results_check_available():
    simu = _heat_simu()

    assert simu._check_results_available("heat")
    assert not simu._check_results_available("Svm")


def test_simu_results_set_iteration_summary_prints_it(capsys):
    _heat_simu().set_results_iteration_summary("step 1")

    assert "step 1" in capsys.readouterr().out


def test_simu_results_get_iteration_summary_is_empty_by_default():
    assert _heat_simu().get_results_iteration_summary() == ""


def test_simu_results_get_iteration_summary_of_phase_field_reports_the_step(capsys):
    simu = _solved_phasefield()

    simu.set_results_iteration_summary(0, 1.0, "mm", percentage=0.5)

    summary = simu.get_results_iteration_summary()
    assert "conv_option = 2" in summary and "1: 1.000mm" in summary
    assert "1: 1.000mm" in capsys.readouterr().out


def test_simu_results_set_bc_summary_is_kept_by_phase_field():
    simu = _phasefield()

    simu.set_results_bc_summary("pulled")

    assert simu.get_results_bc_summary() == "pulled"


def test_simu_results_get_bc_summary_is_empty_by_default():
    simu = _heat_simu()
    simu.set_results_bc_summary()

    assert simu.get_results_bc_summary() == ""


def _bar_quad4() -> simulations.mechanics.Elastic:
    domain = Domain((0, 0), (L, H), H / 2)
    mesh = domain.create_mesh_2d([], ElemType.QUAD4, is_organised=True)
    return _elastic_bar(mesh=mesh)


def _hexa27() -> simulations.mechanics.Elastic:
    """One HEXA27: 27 nodes, one element, so that every node size is an element one."""
    domain = Domain((0, 0), (1, 1), 1)
    mesh = domain.create_mesh_extrusion(
        [],
        [0, 0, 1],
        [1],
        ElemType.HEXA27,
        is_organised=True,
    )
    return simulations.mechanics.Elastic(mesh, models.mechanics.elastic.Isotropic(E, v))


def test_simu__results_from_nodes_averages_node_values_over_each_element():
    simu = _bar_quad4()
    mesh = simu.mesh

    x_e = simu._get_results_from_nodes(mesh.coord[:, 0], False)
    assert rel_error(x_e, mesh.coord[mesh.connect, 0].mean(1)) < 1e-15
    assert simu._get_results_from_nodes(np.ones(mesh.num_nodes * 2), False).shape == (
        mesh.num_elements * 2,
    )
    assert simu._get_results_from_nodes(np.ones((mesh.num_nodes, 2)), True).shape == (
        mesh.num_nodes,
        2,
    )
    with pytest.raises(ValueError, match="nodes"):
        simu._get_results_from_nodes(np.ones(mesh.num_nodes + 1), False)


def test_simu__results_from_nodes_reads_node_values_when_sizes_coincide():
    simu = _hexa27()

    values_e = simu._get_results_from_nodes(simu.mesh.coord[:, 0], False)

    np.testing.assert_allclose(values_e, [0.5])


def test_simu__results_from_elements_averages_element_values_at_nodes():
    simu = _bar_quad4()
    mesh = simu.mesh

    values_n = simu._get_results_from_elements(np.full(mesh.num_elements, 5.0), True)
    assert rel_error(values_n, 5.0) < 1e-15
    assert simu._get_results_from_elements(
        np.ones((mesh.num_elements, 2)), True
    ).shape == (
        mesh.num_nodes,
        2,
    )
    assert simu._get_results_from_elements(
        np.ones(mesh.num_elements * 2), False
    ).shape == (mesh.num_elements * 2,)
    with pytest.raises(ValueError, match="elements"):
        simu._get_results_from_elements(np.ones(mesh.num_elements + 1), True)


def test_simu__results_from_elements_reads_element_values_when_sizes_coincide():
    simu = _hexa27()

    values_n = simu._get_results_from_elements(np.ones((1, 27)), True)

    np.testing.assert_allclose(values_n, np.ones((simu.mesh.num_nodes, 27)))


# ----------------------------------------------
# Save, load_simu
# ----------------------------------------------


def test_simu_save_writes_the_simulation_its_meshes_and_a_summary(tmp_path):
    simu = _injected("Elastic")
    simu.save_iter()
    folder = str(tmp_path)

    path = simu.save(folder, additional_infos="pulled bar")

    assert path == os.path.join(folder, "simulation.pickle")
    assert os.path.isdir(os.path.join(folder, "Meshes"))
    with open(os.path.join(folder, "summary.txt"), encoding="utf8") as file:
        summary = file.read()
    assert "version" in summary and "pulled bar" in summary


def test_load_simu_restores_the_saved_results(tmp_path):
    simu = _injected("Elastic")
    simu.save_iter()
    simu.mesh = _bar()
    simu.save_iter()
    simu.save(str(tmp_path), "bar")

    loaded = simulations.load_simu(str(tmp_path), "bar")

    assert loaded.num_iterations == 2 and loaded.num_meshes == 2
    loaded.set_iter(0)
    assert (
        rel_error(loaded.displacement, simu._get_dict_results(0)["displacement"])
        < 1e-15
    )


def test_load_simu_rejects_a_missing_simulation(tmp_path):
    with pytest.raises(AssertionError, match="cannot be found"):
        simulations.load_simu(str(tmp_path))


def test_simu_add_pressure_load_on_a_selection_of_the_space_is_on_the_geometry():
    simu = _elastic_box(ElemType.TETRA4, 2)
    nodes = simu.mesh.get_nodes_where(lambda x, y, z: x == 1)
    nodes_space = simu.mesh.get_nodes_where(
        lambda x, y, z: x == 1, problem_type=ELASTIC
    )
    assert nodes_space.size > nodes.size

    simu.add_pressure_load(nodes, 2.0)
    F = _load_vector(simu)
    simu.reset_bc()
    simu.add_pressure_load(nodes_space, 2.0)

    assert np.abs(_load_vector(simu) - F).max() < 1e-14


def test_simu_add_dirichlet_skips_the_nodes_another_field_s_space_adds():
    domain = Domain((0, 0), (1, 1), 0.5)
    mesh = domain.create_mesh_2d([], ElemType.TRI3)
    nodes_geometry = mesh.get_nodes_tags("L0")
    mesh = mesh._with_function_space(ELASTIC, 2)
    nodes = mesh.get_nodes_tags("L0", problem_type=ELASTIC)
    assert nodes.size > nodes_geometry.size

    simu = simulations.scalar.Heat(mesh, models.scalar.Heat(k=1.0, c=0.0))
    simu.add_dirichlet(nodes, [1.0], ["t"])

    held = simu.list_bc_dirichlet[0].nodes
    assert np.array_equal(np.sort(held), np.sort(nodes_geometry))


# ----------------------------------------------
# Over the ranks (`mpi` marker)
# ----------------------------------------------

_memory_or_folder = pytest.mark.parametrize(
    "in_folder", [False, True], ids=["memory", "folder"]
)


@pytest.mark.mpi
@pytest.mark.usefixtures("petsc")
def test_simu__gather_twice_leaves_every_rank_as_the_first_did():
    simu = _ranks.elastic()
    simu._gather()
    displacement = simu.displacement.copy()

    simu._gather()

    assert simu.mesh.is_partitioned == (simu.mesh.comm is not None)
    np.testing.assert_array_equal(simu.displacement, displacement)


@pytest.mark.mpi
@pytest.mark.usefixtures("petsc")
def test_simu__gather_refuses_a_parameter_per_node():
    simu = _ranks.elastic()
    simu.rho = np.ones(simu.mesh.num_nodes)

    with pytest.raises(NotImplementedError, match="rho"):
        simu._gather()


@pytest.mark.mpi
def test_simu_set_iter_over_the_ranks_reads_an_earlier_mesh_of_an_order_2_space(folder):
    lives: list = []
    simu = _ranks.two_meshes(folder, lives)

    for i, live in enumerate(lives):
        simu.set_iter(i)
        np.testing.assert_array_equal(simu.displacement, live)


@pytest.mark.mpi
def test_simu_set_iter_over_the_ranks_raises_on_every_rank_when_a_file_is_missing(
    folder,
):
    simu = _ranks.history("plastic", folder, steps=[1])
    comm = simu.mesh.comm
    if comm.Get_rank() == 0:
        Path(
            folder, f"Rank{comm.Get_size() - 1}", "Results", "results0.pickle"
        ).unlink()
    comm.Barrier()

    with pytest.raises(ValueError, match="No such file"):
        simu.set_iter(0)


@pytest.mark.mpi
def test_simu_save_iter_over_the_ranks_never_creates_or_rewrites_a_mesh_file(folder):
    simu = _ranks.history("plastic", folder, steps=[])
    rank_folder = os.path.join(folder, f"Rank{simu.mesh.comm.Get_rank()}")
    written = _mesh_files(rank_folder)

    _ranks.load_steps(simu, "plastic", [2])

    assert written.keys() == {os.path.join("Meshes", "mesh0.pickle")}
    assert _mesh_files(rank_folder) == written
    assert not Path(folder, "Meshes").exists()


@pytest.mark.mpi
def test_simu_mesh_edited_over_the_ranks_after_save_iter_is_a_new_mesh_index(folder):
    simu = _ranks.history("plastic", folder, steps=[1])
    coord = simu.mesh.coord.copy()

    simu.mesh.translate(dy=1)
    _ranks.load_steps(simu, "plastic", [2])

    assert simu.num_meshes == 2
    for i, dy in enumerate((0, 1)):
        simu.set_iter(i)
        np.testing.assert_array_equal(simu.mesh.coord, coord + [0, dy, 0])


@pytest.mark.mpi
def test_simu_set_iter_over_the_ranks_refuses_a_file_of_another_partition(folder):
    simu = _ranks.history("plastic", folder, steps=[1])
    comm = simu.mesh.comm
    if comm.Get_rank() == 0:
        path = Path(folder, "Rank0", "Results", "results0.pickle")
        saved = pickle.loads(path.read_bytes())
        for fields in saved.dict_internals.values():
            for name in fields:
                fields[name] = fields[name][1:]
        path.write_bytes(pickle.dumps(saved))
    comm.Barrier()

    with pytest.raises(ValueError, match="Rank0.*saved over another partition"):
        simu.set_iter(0)


@pytest.mark.mpi
def test_load_simu_over_another_rank_count_raises(folder):
    simu = _ranks.history("plastic", folder, steps=[1])
    simu.save(folder)
    comm = simu.mesh.comm
    if comm.Get_rank() == 0:
        last = Path(folder, f"Rank{comm.Get_size() - 1}")
        last.rename(Path(folder, "moved"))
    comm.Barrier()

    with pytest.raises(ValueError, match="saved over .* rank"):
        simulations.load_simu(folder)


@pytest.mark.mpi
def test_simu_save_over_the_ranks_removes_an_earlier_serial_save(folder):
    simu = _ranks.history("plastic", folder, steps=[1])
    comm = simu.mesh.comm
    if comm.Get_rank() == 0:
        Path(folder, "simulation.pickle").write_bytes(b"serial")
    comm.Barrier()

    simu.save(folder)
    comm.Barrier()

    assert not Path(folder, "simulation.pickle").exists()


@pytest.mark.mpi
def test_load_simu_over_the_ranks_raises_on_every_rank_when_one_file_is_empty(folder):
    simu = _ranks.history("plastic", folder, steps=[1])
    simu.save(folder)
    comm = simu.mesh.comm
    if comm.Get_rank() == comm.Get_size() - 1:
        Path(folder, f"Rank{comm.Get_rank()}", "simulation.pickle").write_bytes(b"")
    comm.Barrier()

    with pytest.raises(ValueError, match="empty"):
        simulations.load_simu(folder)


@pytest.mark.mpi
@pytest.mark.parametrize("case", ["plastic", "two_meshes"])
@_memory_or_folder
def test_simu__gather_after_a_restart_gives_the_serial_iterations(
    case, in_folder, folder
):
    simu = _ranks.RUNS[case](folder if in_folder else "")
    simu.save(folder)
    simu = simulations.load_simu(folder)
    comm = simu.mesh.comm
    serial = _ranks.serial_run_here("iterations", case) if comm.Get_rank() == 0 else {}

    simu._gather()

    if comm.Get_rank() == 0:
        _ranks.assert_iterations_equal(_ranks.iterations_of(simu, case), serial)

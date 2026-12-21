# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""`_Simu`: its members, one test each, on the Elastic `simu` bar and the Stokes `stokes`."""

import importlib
import importlib.util
import os
import pickle
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

from easyfea import ElemType, SolverType, models, simulations
from easyfea.fem import Field, LagrangeCondition, MatrixType, load_mesh
from easyfea.simulations import integrate_terms, time_schemes
from easyfea.solvers import Newton
from easyfea.utilities import Event, mpi

from tests import _ranks
from tests._checks import node_dofs, nearest_rows, bar_displacement, owned_nodes
from tests._checks import rel_error

hyperbolic = time_schemes.hyperbolic

L, H = 4.0, 1.0
E, v = 210e3, 0.3
UD = 1e-3
"""of the `simu` bar"""

U, P = "U", "P"
"""of the `stokes` simulation"""

HYPERBOLIC = {
    hyperbolic.Newmark: {},
    hyperbolic.Midpoint: {},
    hyperbolic.HHT: {"alpha": 0.1},
    hyperbolic.EulerImplicit: {},
    hyperbolic.EulerExplicit: {},
}
"""Every hyperbolic scheme, with the parameters the tests set it with."""

DT, G = 0.1, -3.0
EXACT = lambda n: (G * (n * DT) ** 2 / 2, G * n * DT, G)  # noqa: E731
FREE_FALLS = {
    hyperbolic.Newmark: EXACT,
    hyperbolic.Midpoint: EXACT,
    hyperbolic.HHT: EXACT,
    hyperbolic.EulerImplicit: lambda n: (G * DT**2 * n * (n + 1) / 2, G * n * DT, G),
    hyperbolic.EulerExplicit: lambda n: (G * DT**2 * n * (n + 1) / 2, G * n * DT, G),
}
"""Each scheme's displacement, speed and acceleration of a free fall at step n."""

NEWTON_KEYS = {"num_newton_iterations", "time_iter", "list_residual_norms"}


def test__Simu(
    simu,
    stokes,
    phasefield,
    thermo_elastic,
    poisson,
    elastic_of,
    construct_mesh,
    monkeypatch,
    subtests,
):
    with subtests.test("describes its mesh, material, solver and conditions"):
        text = str(simu)

        for section in ("Mesh", "material", "solver", "Boundary Conditions", "Results"):
            assert section in text

    with subtests.test("describes a phase field before any solve"):
        text = str(phasefield)

        assert "Mesh" in text and "tol_conv" not in text

    if importlib.util.find_spec("petsc4py"):
        with subtests.test("describes its petsc options"):
            simu.solver = SolverType.PETSC
            ksp_type, pc_type, solver_type = simu._get_solver_petsc4py_options()
            assert f"solver: {ksp_type}, {pc_type}, {solver_type}" in str(simu)
            simu.solver = SolverType.SCIPY

            stokes.solver = SolverType.PETSC
            ksp_type, pc_type, solver_type = stokes._get_solver_petsc4py_options((U, P))
            assert f"({U}, {P}) {ksp_type}, {pc_type}, {solver_type}" in str(stokes)

    with subtests.test("names the field it solves for first"):
        assert simu.field == "U"
        assert list(simu.fields) == ["U"]

    with subtests.test("has no dim and no model"):
        with pytest.raises(AttributeError):
            _ = simu.dim
        with pytest.raises(AttributeError):
            _ = simu.model

    with subtests.test("an edit of the material after a load needs an update"):
        simu.assemble()
        loaded = pickle.loads(pickle.dumps(simu))
        loaded.assemble()
        assert not loaded.needs_update

        loaded.material.E = 70e3

        assert loaded.needs_update

    with subtests.test("a user simulation declares two models"):
        material, heat_model = thermo_elastic.material, thermo_elastic.heat_model

        text = str(thermo_elastic)
        assert "material" in text and "heat_model" in text

        thermo_elastic.assemble()
        assert not thermo_elastic.needs_update
        material.E = 70e3
        assert thermo_elastic.needs_update

        thermo_elastic.assemble()
        heat_model.k = 2.0
        assert thermo_elastic.needs_update

    with subtests.test("a user simulation without a model solves Poisson"):
        mesh = poisson.mesh
        poisson.add_dirichlet(mesh.get_nodes_where(lambda x, y, z: x == 0), [0], ["u"])
        poisson.add_dirichlet(mesh.get_nodes_where(lambda x, y, z: x == L), [1], ["u"])

        assert "material" not in str(poisson)
        K = poisson.assemble()[0]
        u = poisson.solve()

        assert K.shape == (mesh.num_nodes, mesh.num_nodes)
        assert rel_error(u, mesh.coord[:, 0] / L) < 1e-10

    with subtests.test("in parallel requires petsc4py"):
        _simu = importlib.import_module("easyfea.simulations._simu")
        _mpi = importlib.import_module("easyfea.utilities.mpi")
        monkeypatch.setattr(_mpi, "SIZE", 2)
        monkeypatch.setattr(_simu, "_get_petsc", lambda: None)

        with pytest.raises(ModuleNotFoundError, match="petsc4py"):
            elastic_of(ElemType.QUAD4)
        monkeypatch.undo()


def test__Simu_get_field_components(simu, stokes, phasefield, subtests):
    with subtests.test("of the default problem"):
        assert simu.get_field_components() == ["x", "y"]

    with subtests.test("of a given problem"):
        assert stokes.get_field_components(U) == ["x", "y"]
        assert stokes.get_field_components(P) == ["P"]
        assert phasefield.get_field_components(phasefield.D) == ["d"]
        with pytest.raises(ValueError):
            phasefield.get_field_components("HEAT")


def test__Simu_get_num_dofs_per_node(simu, stokes, subtests):
    for name, s in (("Elastic", simu), ("Stokes", stokes)):
        with subtests.test("counts the components", simulation=name):
            for field_name in s.fields:
                dof_n = s.get_num_dofs_per_node(field_name)
                assert dof_n == len(s.get_field_components(field_name))


def test__Simu_get_field(simu, stokes, elastic_of, subtests):
    with subtests.test("is the declaration of each field"):
        assert simu.get_field() == Field(
            simu.field, simu.get_num_dofs_per_node(), order=None
        )

        p_field = stokes.get_field(P)
        assert p_field.name == P
        assert p_field.num_dofs_per_node == 1
        assert p_field.order == stokes._get_function_space(P).order

    with subtests.test("reads the space order"):
        quadratic = elastic_of(ElemType.TRI3, order=2)

        assert quadratic.get_field().order == 2
        assert simu.get_field().order is None


def _declare(*missing: str, **members) -> type[simulations._Simu]:
    """A `_Simu` subclass implementing every abstract member, but those `missing`, and the given `members`."""
    namespace = {
        "fields": ("U",),
        "dict_dofs_values_names": {"U": ("u",)},
        "get_field_components": lambda self, field=None: ["U"],
        "get_list_term": lambda self, x, field=None: [],
        "get_results_at_nodes_and_elements": lambda self, details=False: (["u"], []),
        **members,
    }
    for name in missing:
        del namespace[name]
    return type("Declared", (simulations._Simu,), namespace)


def test__Simu_fields(simu, stokes, construct_mesh, subtests):
    mesh = construct_mesh(ElemType.TRI3, num_cells=2)

    with subtests.test("are the names of the fields, the default first"):
        assert simu.fields == (simu.U,) == ("U",)
        assert stokes.fields == ("U", "P")

    with subtests.test("a subclass declaring none cannot be instantiated"):
        with pytest.raises(TypeError, match="fields"):
            _declare("fields")(mesh)

    with subtests.test("a subclass still declaring field_keys cannot be instantiated"):
        with pytest.raises(TypeError, match="fields"):
            _declare("fields", field_keys=("U",))(mesh)


def test__Simu_field(simu, stokes, subtests):
    with subtests.test("is the first of fields"):
        assert simu.field == simu.U == "U"
        assert stokes.field == stokes.fields[0] == "U"


def test__Simu_dict_dofs_values_names(simu, stokes, construct_mesh, subtests):
    with subtests.test("names each field's dofs values by role"):
        assert simu.dict_dofs_values_names == {
            "U": ("displacement", "velocity", "accel")
        }
        assert set(stokes.dict_dofs_values_names) == set(stokes.fields)

    with subtests.test("a subclass declaring none cannot be instantiated"):
        mesh = construct_mesh(ElemType.TRI3, num_cells=2)
        with pytest.raises(TypeError, match="dict_dofs_values_names"):
            _declare("dict_dofs_values_names")(mesh)


def test__Simu__as_field_name(stokes, elastic_of, subtests):
    quadratic = elastic_of(ElemType.TRI3, order=2)
    U_ = quadratic.U

    with subtests.test("takes the simulation's field or its name"):
        assert quadratic.get_num_dofs_per_node(field=Field(U_, 2, order=2)) == 2
        assert quadratic.get_num_dofs_per_node(field=U_) == 2

    with subtests.test("takes a custom simulation's field as given"):
        u, p = Field("U", 2), Field("P", 1, order=1)
        assert stokes.get_num_dofs_per_node(field=u) == 2
        assert stokes.get_num_dofs_per_node(field=p) == 1

    with subtests.test("refuses a field the simulation does not solve for"):
        with pytest.raises(ValueError, match=r"Field\(.*order=None.*order=2"):
            quadratic.get_num_dofs_per_node(field=Field(U_, 2))


def test__Simu__evaluate(simu, stokes, elastic_of, inject, subtests):
    inject(simu)

    with subtests.test("matches the von Mises result"):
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

    with subtests.test("covers every group of a mixed mesh"):
        mixed = elastic_of(ElemType.QUAD4, ElemType.TRI3)
        mesh = mixed.mesh
        u = np.outer(1 + mesh.coord[:, 0], [1.0, 2.0]).ravel()
        mixed._set_dofs_values(mixed.field, u)

        values_e = mixed._evaluate(lambda u: u())

        assert values_e.shape == (mesh.num_elements, 2)
        assert np.isfinite(values_e).all()
        assert np.abs(values_e).sum(axis=-1).min() > 0

    with subtests.test("defaults to the default field"):
        np.testing.assert_allclose(
            simu._evaluate(lambda u: u()),
            simu._evaluate(lambda u: u(), simu.get_field()),
        )

    with subtests.test("of a scalar field's gradient is its spatial gradient"):
        stokes_p = stokes.get_field(P)
        values_e = stokes._evaluate(lambda p: p.grad, stokes_p)

        assert values_e.shape == (stokes.mesh.num_elements, 2)

    with subtests.test("takes the matrix type"):
        tri = elastic_of(ElemType.TRI3, num_cells=(2, 1))
        tri._set_dofs_values(tri.field, tri.mesh.coord[:, :2].ravel())

        def squared(u):
            return u() ** 2

        mass_e_q = tri._evaluate(
            squared, matrix_type=MatrixType.MASS, return_mean_values=False
        )
        rigi_e_q = tri._evaluate(
            squared, matrix_type=MatrixType.RIGI, return_mean_values=False
        )
        # TRI3 P1: MASS integrates at 3 points, RIGI at 1
        assert mass_e_q.shape[1] > rigi_e_q.shape[1]

        mass_e = tri._evaluate(squared, matrix_type=MatrixType.MASS)
        rigi_e = tri._evaluate(squared, matrix_type=MatrixType.RIGI)
        assert not np.allclose(mass_e, rigi_e)


def test__Simu__evaluate_at_nodes(elastic_of, subtests):
    with subtests.test("covers every group of a mixed mesh"):
        mixed = elastic_of(ElemType.QUAD4, ElemType.TRI3)
        mesh = mixed.mesh
        u = np.outer(1 + mesh.coord[:, 0], [1.0, 2.0]).ravel()
        mixed._set_dofs_values(mixed.field, u)

        values_n = mixed._evaluate_at_nodes(lambda u: u())

        assert values_n.shape == (mesh.num_nodes, 2)
        assert np.isfinite(values_n).all()

    with subtests.test("takes the matrix type"):
        tri = elastic_of(ElemType.TRI3, num_cells=(2, 1))
        tri._set_dofs_values(tri.field, tri.mesh.coord[:, :2].ravel())

        def squared(u):
            return u() ** 2

        mass_e = tri._evaluate(squared, matrix_type=MatrixType.MASS)
        np.testing.assert_allclose(
            tri._evaluate_at_nodes(squared, matrix_type=MatrixType.MASS),
            tri.mesh.get_node_values(mass_e),
        )


def test__Simu_assemble(simu, stokes, phasefield, subtests):
    with subtests.test("conserves constants and mass"):
        simu.rho = 2.0

        K, C, M, F = simu.assemble()

        translation = np.tile([1.0, 0.0], simu.mesh.num_nodes)
        assert np.abs(K @ translation).max() < 1e-12 * abs(K).max()
        assert rel_error(translation @ M @ translation, 2.0 * L * H) < 1e-12
        assert not C.data.any() and not F.any()

    with subtests.test("rejects a field given twice"):
        with pytest.raises(ValueError, match="twice"):
            simu.assemble(simu.field, simu.field)

    with subtests.test("rejects a tuple"):
        with pytest.raises(TypeError, match=r"assemble\(U, P\)"):
            stokes.assemble((U, P))

    with subtests.test("rejects fields of two problems"):
        with pytest.raises(ValueError, match="two problems"):
            phasefield.assemble(phasefield.U, phasefield.D)

    with subtests.test("places each block of two fields at its offsets"):
        mesh = stokes.mesh
        num_u, num_p = 2 * mesh.num_nodes, stokes._get_function_space(P).num_nodes

        K, C, M, F = stokes.assemble(U, P)

        assert K.shape == (num_u + num_p, num_u + num_p)
        dense = K.toarray()
        K_uu, K_up, K_pu = (
            dense[:num_u, :num_u],
            dense[:num_u, num_u:],
            dense[num_u:, :num_u],
        )
        assert K_uu.any() and K_up.any()
        # the pressure block is minus the divergence block
        np.testing.assert_allclose(K_up, -K_pu.T, atol=1e-12 * abs(dense).max())
        assert not dense[num_u:, num_u:].any()

    with subtests.test("of one field is its block of the coupled system"):
        num_u = 2 * stokes.mesh.num_nodes
        whole = stokes.assemble(U, P)

        for name, block in ((U, slice(0, num_u)), (P, slice(num_u, None))):
            part = stokes.assemble(name)

            for matrix, matrix_whole in zip(part[:3], whole[:3]):
                np.testing.assert_array_equal(
                    matrix.toarray(), matrix_whole.toarray()[block, block]
                )
            np.testing.assert_array_equal(part[3], whole[3][block])

    with subtests.test("of fields given in another order follows it"):
        K = stokes.assemble(P, U)[0].toarray()
        K_whole = stokes.assemble(U, P)[0].toarray()
        num_p = stokes._get_function_space(P).num_nodes

        np.testing.assert_array_equal(K[num_p:, :num_p], K_whole[:-num_p, -num_p:])


def test__Simu_compute_energy(simu, stokes, subtests):
    with subtests.test("of the stiffness is the strain energy"):
        # half E·eps² over the bar, for its exact displacement
        u = bar_displacement(simu.mesh.coord, L, UD, v, 2).ravel()

        energy = simu.compute_energy("K", u)

        assert rel_error(energy, E * (UD / L) ** 2 / 2 * L * H) < 1e-12
        assert energy == simu.compute_energy("K", u, dofs=simu.get_dofs())

    with subtests.test("of a coupled field is its block's"):
        num_u = 2 * stokes.mesh.num_nodes
        u = np.random.default_rng(0).random(num_u)
        K_uu = stokes.assemble(U, P)[0][:num_u, :num_u]

        energy = stokes.compute_energy("K", u, U)

        assert rel_error(energy, 0.5 * u @ K_uu @ u) < 1e-12


def test__Simu_compute_reaction(simu, hyperelastic, stokes, stokes_values, subtests):
    mesh = simu.mesh
    u = bar_displacement(mesh.coord, L, UD, v, 2).ravel()
    simu._set_dofs_values(simu.field, u)
    nodes = mesh.get_nodes_where(lambda x, y, z: x == L)
    dofs = simu.get_nodes_dofs(nodes, ["x"])
    pulled = E * UD / L * H

    with subtests.test("balances the pulled end"):
        assert rel_error(np.sum(simu.compute_reaction(dofs)), pulled) < 1e-10

    with subtests.test("of all the dofs sums to zero without loads"):
        reaction = simu.compute_reaction()

        assert reaction.shape == (mesh.num_nodes * 2,)
        assert abs(reaction.sum()) < 1e-10 * np.abs(reaction).max()

    with subtests.test("adds the inertia of a dynamic scheme"):
        # an equilibrated bar stays at rest, so its reaction is the static one
        simu.set_solver_hyperbolic_algorithm(0.1)
        simu._set_dofs_values(simu.field, u, 0 * u, 0 * u)

        assert rel_error(np.sum(simu.compute_reaction(dofs)), pulled) < 1e-10

    with subtests.test("adds the capacity of a parabolic scheme"):
        simu.set_rayleigh_damping_coefs(coef_m=0.1, coef_k=0.2)
        simu.set_solver_parabolic_algorithm(0.1)
        simu._set_dofs_values(simu.field, u, 0 * u)

        assert rel_error(np.sum(simu.compute_reaction(dofs)), pulled) < 1e-10

    with subtests.test("is not implemented when nonlinear"):
        with pytest.raises(NotImplementedError):
            hyperelastic.compute_reaction()

    with subtests.test("of a coupled field is its part of the problem's"):
        num_u = 2 * stokes.mesh.num_nodes
        values = stokes_values
        reaction = stokes.assemble(U, P)[0] @ values

        np.testing.assert_allclose(stokes.compute_reaction(field=U), reaction[:num_u])
        np.testing.assert_allclose(
            stokes.compute_reaction(np.arange(3), P), reaction[num_u : num_u + 3]
        )


def test__Simu_compute_resultant(simu, stokes, stokes_values, subtests):
    with subtests.test("is the sum of compute_reaction"):
        u = bar_displacement(simu.mesh.coord, L, UD, v, 2).ravel()
        simu._set_dofs_values(simu.field, u)
        nodes = simu.mesh.get_nodes_where(lambda x, y, z: x == L)
        dofs = simu.get_nodes_dofs(nodes, ["x"])

        assert simu.compute_resultant(dofs) == np.sum(simu.compute_reaction(dofs))

    with subtests.test("of a coupled field sums its part"):
        values = stokes_values
        reaction = stokes.assemble(U, P)[0] @ values
        # a few x dofs: over all of them the sum is zero
        dofs = np.arange(0, 10, 2)

        resultant = stokes.compute_resultant(dofs, U)

        assert rel_error(resultant, reaction[dofs].sum()) < 1e-12


def test__Simu_get_list_term(simu, elastic_of, subtests):
    with subtests.test("of Elastic are its stiffness, mass and damping"):
        x = {simu.field: simu.displacement}
        assert [term.slots for term in simu.get_list_term(x)] == [("K",), ("M",)]

        simu.set_rayleigh_damping_coefs(coef_m=0.1, coef_k=0.2)

        slots = [term.slots for term in simu.get_list_term(x)]
        assert slots == [("K",), ("M",), ("C",), ("C",)]
        assert [term.scale for term in simu.get_list_term(x)[2:]] == [0.2, 0.1]

    with subtests.test("integrates to one contribution per group"):
        mixed = elastic_of(ElemType.QUAD4, ElemType.TRI3)
        mesh = mixed.mesh
        pt = mixed.field
        x = {pt: mixed.displacement}

        list_contribution = integrate_terms(mixed, mixed.get_list_term(x, pt), pt)

        Ks, Ms = ([c for c in list_contribution if c.slot == slot] for slot in "KM")
        assert (
            [c.group for c in Ks]
            == [c.group for c in Ms]
            == mesh.get_list_group_elem(2)
        )
        for contribution in Ks + Ms:
            n = contribution.group.num_nodes_per_element * 2
            assert contribution.block == (pt, pt)
            assert contribution.array.shape == (contribution.group.num_elements, n, n)
        assert {c.slot for c in list_contribution} == {"K", "M"}


@pytest.mark.mpi(serial=True)
def test__Simu_save_iter(
    simu, hyperelastic, elastic_of, inject, tmp_path, request, subtests
):
    def mesh_files(folder: str) -> dict[str, int]:
        """Every mesh file in `folder`, by path relative to it, with its modification time."""
        return {
            str(path.relative_to(folder)): path.stat().st_mtime_ns
            for path in Path(folder).rglob("Meshes/*.pickle")
        }

    if mpi.SIZE > 1:
        with subtests.test("never creates or rewrites a mesh file over the ranks"):
            folder = os.path.join(request.getfixturevalue("folder"), "save_iter")
            run = _ranks.history("plastic", folder, steps=[])
            rank_folder = os.path.join(folder, f"Rank{run.mesh.comm.Get_rank()}")
            written = mesh_files(rank_folder)

            _ranks.load_steps(run, "plastic", [2])

            assert written.keys() == {os.path.join("Meshes", "mesh0.pickle")}
            assert mesh_files(rank_folder) == written
            assert not Path(folder, "Meshes").exists()
        return

    with subtests.test("pins memory or disk per entry"):
        simu.save_iter()
        simu.save_iter()
        simu.folder = str(tmp_path / "run")
        simu.save_iter()
        simu.save_iter()

        assert simu.num_iterations == 4
        assert all(
            "index_mesh" in simu._get_dict_results(i)
            for i in range(simu.num_iterations)
        )
        results_dir = os.path.join(simu.folder, "Results")
        assert sorted(os.listdir(results_dir)) == ["results2.pickle", "results3.pickle"]
        simu.folder = ""

    with subtests.test("writes to the folder given at construction"):
        folder = str(tmp_path / "construction")
        built = elastic_of(ElemType.QUAD4, folder=folder)

        built.save_iter()

        assert os.path.isfile(os.path.join(folder, "Results", "results0.pickle"))

    with subtests.test("never creates or rewrites a mesh file"):
        folder = str(tmp_path / "meshes")
        built = elastic_of(ElemType.QUAD4, folder=folder)
        written = mesh_files(folder)

        built.save_iter()
        built.save_iter()

        assert mesh_files(folder) == written

    with subtests.test("records the newton convergence"):
        hyperelastic.solve()

        hyperelastic.save_iter()

        results = hyperelastic._get_dict_results()
        assert (
            results["num_newton_iterations"] == len(results["list_residual_norms"]) > 0
        )


@pytest.mark.mpi(serial=True)
def test__Simu_set_iter(
    simu, hyperelastic, elastic_of, inject, construct_mesh, request, subtests
):
    def u_v_a(s):
        return {
            field_name: (
                s._get_u(field_name),
                s._get_v(field_name),
                s._get_a(field_name),
            )
            for field_name in s.fields
        }

    def set_u_v_a(s, seed):
        """Distinct random u, v, a on every problem."""
        rng = np.random.default_rng(seed)
        for field_name in s.fields:
            s._set_dofs_values(
                field_name, *rng.standard_normal((3, s._get_u(field_name).size))
            )
        return u_v_a(s)

    if mpi.SIZE > 1:
        folder = request.getfixturevalue("folder")

        with subtests.test("reads an earlier mesh of an order-2 space over the ranks"):
            lives: list = []
            run = _ranks.two_meshes(os.path.join(folder, "two_meshes"), lives)

            for i, live in enumerate(lives):
                run.set_iter(i)
                np.testing.assert_array_equal(run.displacement, live)

        with subtests.test("raises on every rank when a file is missing"):
            run = _ranks.history("plastic", os.path.join(folder, "missing"), steps=[1])
            comm = run.mesh.comm
            if comm.Get_rank() == 0:
                Path(
                    folder,
                    "missing",
                    f"Rank{comm.Get_size() - 1}",
                    "Results",
                    "results0.pickle",
                ).unlink()
            comm.Barrier()

            with pytest.raises(ValueError, match="No such file"):
                run.set_iter(0)

        with subtests.test("refuses a file of another partition"):
            run = _ranks.history(
                "plastic", os.path.join(folder, "partition"), steps=[1]
            )
            comm = run.mesh.comm
            if comm.Get_rank() == 0:
                path = Path(folder, "partition", "Rank0", "Results", "results0.pickle")
                saved = pickle.loads(path.read_bytes())
                for fields in saved.dict_internals.values():
                    for name in fields:
                        fields[name] = fields[name][1:]
                path.write_bytes(pickle.dumps(saved))
            comm.Barrier()

            with pytest.raises(ValueError, match="Rank0.*saved over another partition"):
                run.set_iter(0)
        return

    inject(simu)

    with subtests.test("restores the saved solution"):
        saved = simu.displacement.copy()
        simu.save_iter()
        simu._set_dofs_values(simu.field, np.zeros_like(saved))

        results = simu.set_iter(0)

        assert np.array_equal(simu.displacement, saved)
        assert results["index_mesh"] == 0

    with subtests.test("restores the mesh of the iteration"):
        first = simu.mesh
        simu.save_iter()
        simu.mesh = construct_mesh(ElemType.QUAD4, num_cells=(4, 1))
        simu.save_iter()

        simu.set_iter(1)

        assert simu.mesh is first

    with subtests.test("restores the roles its algorithm saves"):
        # u always, v from parabolic on, a from hyperbolic on; every other role as zero
        algorithms = {
            "elliptic": (1, lambda: simu.set_solver_elliptic_algorithm()),
            "parabolic": (2, lambda: simu.set_solver_parabolic_algorithm(0.1)),
            "hyperbolic": (3, lambda: simu.set_solver_hyperbolic_algorithm(0.1)),
        }
        for name, (num_roles, set_algorithm) in algorithms.items():
            set_algorithm()
            saved = set_u_v_a(simu, 0)
            simu.save_iter()
            set_u_v_a(simu, 1)

            simu.set_iter(simu.num_iterations - 1)

            restored = u_v_a(simu)
            for pt, names in simu.dict_dofs_values_names.items():
                kept = min(num_roles, len(names))
                for role, (value, live) in enumerate(zip(saved[pt], restored[pt])):
                    expected = value if role < kept else np.zeros_like(value)
                    assert np.array_equal(live, expected), (name, pt, role)

    with subtests.test("restores the speed and acceleration of a dynamic step"):
        simu.set_solver_hyperbolic_algorithm(0.1)
        inject(simu)
        simu.save_iter()
        velocity, accel = simu.velocity.copy(), simu.accel.copy()
        set_u_v_a(simu, 2)

        simu.set_iter(simu.num_iterations - 1)

        assert np.array_equal(simu.velocity, velocity)
        assert np.array_equal(simu.accel, accel)

    with subtests.test("shares no array with the saved iteration"):
        # in memory, set_iter copies the saved arrays: a write into either leaves the other as it was
        set_u_v_a(simu, 0)
        simu.save_iter()
        last = simu.num_iterations - 1
        simu.set_iter(last)
        live = u_v_a(simu)[simu.field]

        for value in simu._get_dict_results(last).values():
            if isinstance(value, np.ndarray):
                value[:] = np.nan

        for before, after in zip(live, u_v_a(simu)[simu.field]):
            assert np.array_equal(before, after)

    with subtests.test("restores what its iteration recorded"):
        for _ in range(2):
            hyperelastic.solve()
            hyperelastic.save_iter()

        hyperelastic.set_iter(0)
        hyperelastic.save_iter()

        first, second, restored = (hyperelastic._get_dict_results(i) for i in range(3))
        assert second["num_newton_iterations"] != first["num_newton_iterations"]
        assert restored["num_newton_iterations"] == first["num_newton_iterations"]
        assert restored["list_residual_norms"] == first["list_residual_norms"]


def test__Simu_mesh(simu, elastic_of, construct_mesh, inject, tmp_path, subtests):
    def mesh_files(folder: str) -> set[str]:
        return {
            str(path.relative_to(folder))
            for path in Path(folder).rglob("Meshes/*.pickle")
        }

    with subtests.test("set under a folder is on disk before any save_iter"):
        folder = str(tmp_path / "set")
        built = elastic_of(ElemType.QUAD4, folder=folder)

        built.mesh = construct_mesh(ElemType.QUAD4)

        assert mesh_files(folder) == {
            os.path.join("Meshes", "mesh0.pickle"),
            os.path.join("Meshes", "mesh1.pickle"),
        }

    with subtests.test("edited after save_iter in a folder is a new mesh index"):
        inject(simu)
        simu.folder = str(tmp_path / "edited")
        coord = simu.mesh.coord.copy()
        simu.save_iter()

        simu.mesh.translate(dy=1)
        simu.save_iter()

        assert simu.num_meshes == 2
        for i, dy in enumerate((0, 1)):
            assert simu.set_iter(i)["index_mesh"] == i
            np.testing.assert_array_equal(simu.mesh.coord, coord + [0, dy, 0])
        simu.folder = ""

    with subtests.test("edited with no iteration saved on it rewrites its file"):
        built = elastic_of(ElemType.QUAD4, folder=str(tmp_path / "rewrite"))

        built.mesh.translate(dy=1)

        assert built.num_meshes == 1
        written = load_mesh(os.path.join(built.folder, "Meshes", "mesh0.pickle"))
        np.testing.assert_array_equal(written.coord, built.mesh.coord)

    with subtests.test("edited without a folder is seen by the saved iterations"):
        built = elastic_of(ElemType.QUAD4)
        built.save_iter()

        built.mesh.translate(dy=1)
        built.save_iter()

        assert built.num_meshes == 1
        assert {built._get_dict_results(i)["index_mesh"] for i in range(2)} == {0}

    for name, transform in (
        ("rotates", lambda mesh: mesh.rotate(45, mesh.center)),
        ("translates", lambda mesh: mesh.translate(dy=-10)),
        ("mirrors", lambda mesh: mesh.mirror(mesh.center, (1, 0))),
    ):
        with subtests.test("a transform flags the reassembly", transform=name):
            built = elastic_of(ElemType.QUAD4)
            built.assemble()

            transform(built.mesh)

            assert built.needs_update

    with subtests.test("a change resets the conditions and the solution"):
        inject(simu)
        simu.assemble()

        simu.mesh = construct_mesh(ElemType.HEXA8)

        assert simu.needs_update
        assert simu.list_bc_dirichlet == []
        assert np.all(simu.displacement == 0)
        assert simu.displacement.size == 3 * simu.mesh.num_nodes

    if mpi.SIZE > 1:
        pytest.skip("covered below")


def test__Simu_num_meshes(simu, construct_mesh, subtests):
    with subtests.test("counts the meshes set"):
        simu.mesh = construct_mesh(ElemType.QUAD4)
        simu.mesh = simu.mesh

        assert simu.num_meshes == 3


def test__Simu_folder(simu, elastic_of, inject, tmp_path, subtests):
    with subtests.test("is created and can be unset"):
        folder = str(tmp_path / "run")

        simu.folder = folder
        simu.save_iter()
        simu.folder = ""
        simu.save_iter()

        assert os.path.isdir(folder)
        assert all("index_mesh" in simu._get_dict_results(i) for i in range(2))
        with pytest.raises(AssertionError):
            simu.folder = None

    with subtests.test("set writes the current mesh"):
        simu.mesh = simu.mesh.copy()

        simu.folder = str(tmp_path / "mesh")

        assert {
            str(path.relative_to(simu.folder))
            for path in Path(simu.folder).rglob("Meshes/*.pickle")
        } == {os.path.join("Meshes", "mesh1.pickle")}
        simu.folder = ""

    with subtests.test("changed mid-run keeps the earlier iterations readable"):
        run = inject(elastic_of(ElemType.QUAD4, num_cells=(4, 1)))
        run.set_solver_hyperbolic_algorithm(0.1)
        run.folder = str(tmp_path / "first")
        run.save_iter({"load": 1.0})
        run.folder = ""
        run.save_iter({"load": 2.0})
        run.folder = str(tmp_path / "second")
        run.save_iter({"load": 3.0})
        saved = [run._get_dict_results(i) for i in range(3)]

        run.folder = ""

        for i, expected in enumerate(saved):
            actual = run._get_dict_results(i)
            assert actual.keys() == expected.keys()
            for key in expected:
                assert np.array_equal(actual[key], expected[key])
        assert [results["load"] for results in saved] == [1.0, 2.0, 3.0]


def test__Simu_num_iterations(simu, subtests):
    with subtests.test("counts the saved iterations"):
        assert simu.num_iterations == 0

        for _ in range(3):
            simu.save_iter()

        assert simu.num_iterations == 3


def test__Simu__get_sampled_iterations(simu, subtests):
    with subtests.test("no saved iteration, no sample"):
        assert simu._get_sampled_iterations().size == 0

    for _ in range(5):
        simu.save_iter()

    with subtests.test("every saved iteration by default"):
        assert np.array_equal(simu._get_sampled_iterations(), [0, 1, 2, 3, 4])

    with subtests.test("at most num_samples, the first and last included"):
        assert np.array_equal(simu._get_sampled_iterations(3), [0, 2, 4])
        assert np.array_equal(simu._get_sampled_iterations(10), [0, 1, 2, 3, 4])


@pytest.mark.mpi(serial=True)
def test__Simu_save(simu, inject, tmp_path, request, subtests):
    if mpi.SIZE > 1:
        folder = request.getfixturevalue("folder")

        with subtests.test("over the ranks removes an earlier serial save"):
            run = _ranks.history("plastic", os.path.join(folder, "removes"), steps=[1])
            comm = run.mesh.comm
            if comm.Get_rank() == 0:
                Path(folder, "removes", "simulation.pickle").write_bytes(b"serial")
            comm.Barrier()

            run.save(os.path.join(folder, "removes"))
            comm.Barrier()

            assert not Path(folder, "removes", "simulation.pickle").exists()
        return

    with subtests.test("writes the simulation, its meshes and a summary"):
        inject(simu)
        simu.save_iter()
        folder = str(tmp_path)

        path = simu.save(folder, additional_infos="pulled bar")

        assert path == os.path.join(folder, "simulation.pickle")
        assert os.path.isdir(os.path.join(folder, "Meshes"))
        with open(os.path.join(folder, "summary.txt"), encoding="utf8") as file:
            summary = file.read()
        assert "version" in summary and "pulled bar" in summary


@pytest.mark.mpi(serial=True)
def test_load_simu(
    simu, elastic_of, inject, construct_mesh, monkeypatch, tmp_path, request, subtests
):
    def saved_iterations(s) -> list[dict]:
        return [s._get_dict_results(i) for i in range(s.num_iterations)]

    def assert_same_iterations(actual: list[dict], expected: list[dict]) -> None:
        assert len(actual) == len(expected)
        for a, e in zip(actual, expected):
            assert a.keys() == e.keys()
            for key in e:
                assert np.array_equal(a[key], e[key])

    if mpi.SIZE > 1:
        folder = request.getfixturevalue("folder")

        with subtests.test("over another rank count raises"):
            run = _ranks.history("plastic", os.path.join(folder, "count"), steps=[1])
            run.save(os.path.join(folder, "count"))
            comm = run.mesh.comm
            if comm.Get_rank() == 0:
                last = Path(folder, "count", f"Rank{comm.Get_size() - 1}")
                last.rename(Path(folder, "count", "moved"))
            comm.Barrier()

            with pytest.raises(ValueError, match="saved over .* rank"):
                simulations.load_simu(os.path.join(folder, "count"))

        with subtests.test(
            "over the ranks raises on every rank when one file is empty"
        ):
            run = _ranks.history("plastic", os.path.join(folder, "empty"), steps=[1])
            run.save(os.path.join(folder, "empty"))
            comm = run.mesh.comm
            if comm.Get_rank() == comm.Get_size() - 1:
                Path(
                    folder, "empty", f"Rank{comm.Get_rank()}", "simulation.pickle"
                ).write_bytes(b"")
            comm.Barrier()

            with pytest.raises(ValueError, match="empty"):
                simulations.load_simu(os.path.join(folder, "empty"))

        for case in ("plastic", "two_meshes"):
            for in_folder in (False, True):
                with subtests.test(
                    "gathers the serial iterations after a restart",
                    case=case,
                    in_folder=in_folder,
                ):
                    where = os.path.join(folder, f"restart_{case}_{in_folder}")
                    run = _ranks.RUNS[case](where if in_folder else "")
                    run.save(where)
                    run = simulations.load_simu(where)
                    comm = run.mesh.comm
                    serial = (
                        _ranks.serial_run_here("iterations", case)
                        if comm.Get_rank() == 0
                        else {}
                    )

                    run._gather()

                    if comm.Get_rank() == 0:
                        _ranks.assert_iterations_equal(
                            _ranks.iterations_of(run, case), serial
                        )
        return

    with subtests.test("restores the saved results"):
        inject(simu)
        simu.save_iter()
        simu.mesh = construct_mesh(ElemType.QUAD4, num_cells=(4, 1))
        simu.save_iter()
        simu.save(str(tmp_path), "bar")

        loaded = simulations.load_simu(str(tmp_path), "bar")

        assert loaded.num_iterations == 2 and loaded.num_meshes == 2
        loaded.set_iter(0)
        assert (
            rel_error(loaded.displacement, simu._get_dict_results(0)["displacement"])
            < 1e-15
        )

    with subtests.test("the loaded mesh is observed by it alone"):
        sibling = simulations.mechanics.Elastic(simu.mesh, simu.material)
        assert len(simu.mesh.observers) == 2 and len(simu.material.observers) == 2
        simu.save(str(tmp_path), "sibling")

        loaded = simulations.load_simu(str(tmp_path), "sibling")

        assert loaded.mesh.observers == [loaded]
        assert loaded.material.observers == [loaded]
        assert simu.mesh.observers == [simu, sibling]
        assert simu.material.observers == [simu, sibling]

    with subtests.test("a loaded simulation answers to its model"):
        loaded.request_update(False)
        loaded.material.E = 2 * E

        assert loaded.needs_update

    with subtests.test("rejects a missing simulation"):
        with pytest.raises(AssertionError, match="cannot be found"):
            simulations.load_simu(str(tmp_path / "nothing"))

    with subtests.test("reads a moved run"):
        run = elastic_of(ElemType.QUAD4, num_cells=(4, 1))
        run.set_solver_hyperbolic_algorithm(0.1)
        run.folder = str(tmp_path / "cluster")
        for scale in (1, 2, 3):
            inject(run, scale).save_iter()
        saved = saved_iterations(run)
        run.save(run.folder)
        folder = str(tmp_path / "laptop")
        shutil.move(run.folder, folder)

        loaded = simulations.load_simu(folder)

        assert loaded.folder == folder
        assert_same_iterations(saved_iterations(loaded), saved)
        inject(loaded).save_iter()
        assert os.path.isfile(os.path.join(folder, "Results", "results3.pickle"))

    with subtests.test("reads a moved run saved under another spelling"):
        # written in the relative folder `cluster`, saved in the absolute one
        monkeypatch.chdir(tmp_path)
        run = elastic_of(ElemType.QUAD4, num_cells=(4, 1))
        run.folder = "relative"
        inject(run).save_iter()
        saved = saved_iterations(run)
        run.save(str(tmp_path / "relative"))
        moved = str(tmp_path / "moved")
        shutil.move("relative", moved)

        loaded = simulations.load_simu(moved)

        assert_same_iterations(saved_iterations(loaded), saved)


def test__Simu__get_dict_results(simu, stokes, elastic_of, inject, tmp_path, subtests):
    def saved_keys(s) -> set[str]:
        s.save_iter()
        return {
            key
            for key in s._get_dict_results()
            if not key.startswith(("internal/", "external/"))
        }

    with subtests.test("keeps the key names of each algorithm"):
        assert saved_keys(simu) == {"displacement", "index_mesh"}
        simu.set_solver_hyperbolic_algorithm(0.1)
        assert saved_keys(simu) == {"displacement", "velocity", "accel", "index_mesh"}
        assert saved_keys(stokes) == {"U", "P", "index_mesh"}
        stokes.set_solver_hyperbolic_algorithm(0.1)
        assert saved_keys(stokes) == {
            "U",
            "dU_dt",
            "d2U_dt2",
            "P",
            "dP_dt",
            "d2P_dt2",
            "index_mesh",
        }

    with subtests.test("names the saved dof vectors"):
        for s in (simu, stokes):
            results = s._get_dict_results()

            for field_name, names in s.dict_dofs_values_names.items():
                saved = [key for key in names if key in results]
                assert saved
                num_dofs = s._get_function_space(field_name).num_nodes
                num_dofs *= s.get_num_dofs_per_node(field_name)
                for key in saved:
                    assert results[key].size == num_dofs

    with subtests.test("is a copy of a saved iteration"):
        run = elastic_of(ElemType.QUAD4)
        run.save_iter()

        run._get_dict_results(0)["displacement"] = None

        assert run._get_dict_results(-1)["displacement"] is not None
        with pytest.raises(AssertionError, match="iter"):
            run._get_dict_results(1)

    with subtests.test("of a folder run is a copy of its scalars"):
        run = inject(elastic_of(ElemType.QUAD4))
        run.folder = str(tmp_path)
        run.save_iter({"loads": [1.0]})

        run._get_dict_results(0)["loads"].append(2.0)

        assert run._get_dict_results(0)["loads"] == [1.0]


def test__Simu_get_results_available(stokes, poisson, subtests):
    for name, s_ in (("Stokes", stokes), ("a user simulation", poisson)):
        with subtests.test("include the displacement matrix", simulation=name):
            assert "displacement_matrix" in s_.get_results_available()

    with subtests.test("list the dof-field results of the simulation"):
        assert poisson.get_results_available() == ["u", "displacement_matrix"]


def test__Simu_get_result(simu, stokes, poisson, elastic_of, inject, subtests):
    # per node or per element (dof vectors flattened), or a scalar
    inject(poisson)
    for name, s_ in (("Stokes", stokes), ("a user simulation", poisson)):
        for result in s_.get_results_available():
            with subtests.test(
                "computes every available result", simulation=name, result=result
            ):
                for at_nodes, N in (
                    (True, s_.mesh.num_nodes),
                    (False, s_.mesh.num_elements),
                ):
                    values = s_.get_result(result, at_nodes=at_nodes)
                    assert values is not None
                    assert np.isfinite(values).all()
                    assert np.ndim(values) == 0 or np.shape(values)[0] % N == 0
    inject(simu, 0)

    with subtests.test("of an unknown name raises"):
        with pytest.raises(ValueError, match="unknown"):
            simu.get_result("unknown")

    run = elastic_of(ElemType.QUAD4, num_cells=(4, 1))
    for scale in (1, 2):
        inject(run, scale).save_iter()
    inject(run, 3)

    def every_result(s):
        return {
            (result, at_nodes): np.asarray(s.get_result(result, at_nodes))
            for result in s.get_results_available()
            for at_nodes in (True, False)
        }

    def live_state(s):
        state = {
            (pt, i): np.copy(get(pt))
            for pt in s.fields
            for i, get in enumerate((s._get_u, s._get_v, s._get_a))
        }
        return state

    with subtests.test("at an iteration reads that iteration"):
        assert np.array_equal(
            run.get_result("ux", iter=1), 2 * run.get_result("ux", iter=0)
        )
        assert not np.array_equal(run.get_result("ux"), run.get_result("ux", iter=1))

    with subtests.test("at two iterations subtract"):
        difference = run.get_result("ux", iter=1) - run.get_result("ux", iter=0)

        assert np.array_equal(difference, run.get_result("ux", iter=0))

    with subtests.test("at an iteration leaves the simulation where it is"):
        live, live_results = live_state(run), every_result(run)

        read = [
            {key: np.asarray(run.get_result(*key, iter=i)) for key in live_results}
            for i in range(run.num_iterations)
        ]

        for key, value in live_state(run).items():
            assert np.array_equal(value, live[key])
        for key, value in every_result(run).items():
            assert np.array_equal(value, live_results[key], equal_nan=True)
        for i, values in enumerate(read):
            run.set_iter(i)
            for key, value in every_result(run).items():
                assert np.array_equal(values[key], value, equal_nan=True), key


def test__Simu_get_results_iter_summary(simu, inject, subtests):
    with subtests.test("is empty by default"):
        assert inject(simu).get_results_iter_summary() == ([], [])


def test__Simu_get_results_dict_energy(poisson, subtests):
    with subtests.test("is empty by default"):
        assert poisson.get_results_dict_energy() == {}


def test__Simu_get_results_displacement_matrix(stokes, poisson, subtests):
    with subtests.test("is zero by default, one row per node and three columns"):
        matrix = poisson.get_results_displacement_matrix()

        assert matrix.shape == (poisson.mesh.num_nodes, 3)
        assert not matrix.any()

    with subtests.test("is one row per node and three columns for Stokes"):
        assert stokes.get_results_displacement_matrix().shape == (
            stokes.mesh.num_nodes,
            3,
        )


def test__Simu_get_results_at_nodes_and_elements(stokes, poisson, subtests):
    for name, s_ in (("Stokes", stokes), ("a user simulation", poisson)):
        for details in (False, True):
            with subtests.test(
                "are available results", simulation=name, details=details
            ):
                nodes_field, elements_field = s_.get_results_at_nodes_and_elements(
                    details
                )

                assert set(nodes_field + elements_field) <= set(
                    s_.get_results_available()
                )


def test__Simu__check_dofs(simu, subtests):
    with subtests.test("rejects an unknown direction"):
        simu._check_dofs(simu.field, ["x", "y"])

        with pytest.raises(AssertionError, match="z"):
            simu._check_dofs(simu.field, ["z"])


def test__Simu__check_results_available(simu, subtests):
    with subtests.test("tells a result of this simulation from another"):
        assert simu._check_results_available("displacement")
        assert not simu._check_results_available("heat")


def test__Simu_set_results_iteration_summary(poisson, capsys, subtests):
    with subtests.test("prints it"):
        poisson.set_results_iteration_summary("step 1")

        assert "step 1" in capsys.readouterr().out


def test__Simu_get_results_iteration_summary(poisson, subtests):
    with subtests.test("is empty by default"):
        assert poisson.get_results_iteration_summary() == ""


def test__Simu_set_results_bc_summary(poisson, subtests):
    with subtests.test("does nothing by default"):
        poisson.set_results_bc_summary()

        assert poisson.get_results_bc_summary() == ""


def test__Simu_get_results_bc_summary(poisson, subtests):
    with subtests.test("is empty by default"):
        poisson.set_results_bc_summary()

        assert poisson.get_results_bc_summary() == ""


def test__Simu__get_results_from_nodes(elastic_of, subtests):
    with subtests.test("averages node values over each element"):
        simu = elastic_of(ElemType.QUAD4, num_cells=(2, 1))
        mesh = simu.mesh

        x_e = simu._get_results_from_nodes(mesh.coord[:, 0], False)
        assert rel_error(x_e, mesh.coord[mesh.connect, 0].mean(1)) < 1e-15
        ones = np.ones(mesh.num_nodes * 2)
        assert simu._get_results_from_nodes(ones, False).shape == (
            mesh.num_elements * 2,
        )
        assert simu._get_results_from_nodes(
            np.ones((mesh.num_nodes, 2)), True
        ).shape == (
            mesh.num_nodes,
            2,
        )
        with pytest.raises(ValueError, match="nodes"):
            simu._get_results_from_nodes(np.ones(mesh.num_nodes + 1), False)

    with subtests.test("reads node values when the sizes coincide"):
        # one HEXA27: 27 nodes, one element, so that every node size is an element one
        simu = elastic_of(ElemType.HEXA27)

        values_e = simu._get_results_from_nodes(simu.mesh.coord[:, 0], False)

        np.testing.assert_allclose(values_e, [0.5])


def test__Simu__get_results_from_elements(elastic_of, subtests):
    with subtests.test("averages element values at nodes"):
        simu = elastic_of(ElemType.QUAD4, num_cells=(2, 1))
        mesh = simu.mesh

        values_n = simu._get_results_from_elements(
            np.full(mesh.num_elements, 5.0), True
        )
        assert rel_error(values_n, 5.0) < 1e-15
        assert simu._get_results_from_elements(
            np.ones((mesh.num_elements, 2)), True
        ).shape == (mesh.num_nodes, 2)
        assert simu._get_results_from_elements(
            np.ones(mesh.num_elements * 2), False
        ).shape == (mesh.num_elements * 2,)
        with pytest.raises(ValueError, match="elements"):
            simu._get_results_from_elements(np.ones(mesh.num_elements + 1), True)

    with subtests.test("reads element values when the sizes coincide"):
        simu = elastic_of(ElemType.HEXA27)

        values_n = simu._get_results_from_elements(np.ones((1, 27)), True)

        np.testing.assert_allclose(values_n, np.ones((simu.mesh.num_nodes, 27)))


def test__Simu_mass(elastic_of, custom, construct_mesh, subtests):
    with subtests.test("is rho times the volume"):
        rho, thickness = 7.8, 3.0
        plate = elastic_of(ElemType.QUAD4, num_cells=(4, 1), thickness=thickness)
        block = elastic_of(ElemType.HEXA8, num_cells=(4, 1, 1))
        for simu in (plate, block):
            simu.rho = rho

        assert rel_error(plate.mass, rho * 4 * 1 * thickness) < 1e-12
        assert rel_error(block.mass, rho * 4 * 1 * 1) < 1e-12

    with subtests.test("is None on a 1D mesh"):
        bar = custom(construct_mesh(ElemType.SEG2, num_cells=3), [Field(U, 1)], [])

        assert bar.mass is None


def test__Simu_center(elastic_of, custom, construct_mesh, subtests):
    with subtests.test("is the centroid"):
        plate = elastic_of(ElemType.QUAD4, num_cells=(4, 1))
        block = elastic_of(ElemType.HEXA8, num_cells=(4, 1, 1))

        assert rel_error(plate.center, [2, 0.5, 0]) < 1e-12
        assert rel_error(block.center, [2, 0.5, 0.5]) < 1e-12

    with subtests.test("is None on a 1D mesh"):
        bar = custom(construct_mesh(ElemType.SEG2, num_cells=3), [Field(U, 1)], [])

        assert bar.center is None


def test__Simu_get_lb_ub(simu, monkeypatch, subtests):
    with subtests.test("bounds nothing by default"):
        assert [b.size for b in simu.get_lb_ub(simu.field)] == [0, 0]

    with subtests.test("the bounds constrain a solve"):
        # one bound per dof, the imposed ones included
        _, unknown = simu.get_known_and_unknown_dofs(simu.field)
        free_x = unknown % 2 == 0
        num_dofs = simu.displacement.size
        lb, ub = np.full(num_dofs, -np.inf), np.full(num_dofs, np.inf)
        ub[unknown[free_x]] = 0.5 * UD
        monkeypatch.setattr(simu, "get_lb_ub", lambda field_name: (lb, ub))
        simu.solver = SolverType.LSQ_LINEAR

        simu.solve()

        free_ux = simu.displacement[unknown[free_x]]
        assert free_ux.max() <= 0.5 * UD + 1e-12
        assert rel_error(free_ux.max(), 0.5 * UD) < 1e-6


def test__Simu_time_scheme(simu, subtests):
    with subtests.test("follows the solver setters"):
        assert simu.time_scheme == time_schemes.Elliptic()

        simu.set_solver_parabolic_algorithm(0.1)
        assert simu.time_scheme == time_schemes.Parabolic(0.1)
        simu.set_solver_hyperbolic_algorithm(0.1, hyperbolic.HHT, alpha=0.2)
        assert simu.time_scheme == hyperbolic.HHT(0.1, alpha=0.2)
        simu.set_solver_elliptic_algorithm()
        assert simu.time_scheme == time_schemes.Elliptic()


def test__Simu_in_dim(simu, elastic_of, subtests):
    with subtests.test("is the space the components live in"):
        assert simu.in_dim == 2
        assert elastic_of(ElemType.HEXA8).in_dim == 3


def test__Simu_is_gathered(simu, subtests):
    with subtests.test("in serial"):
        assert simu.is_gathered


@pytest.mark.mpi(serial=True)
def test__Simu__gather(simu, request, subtests):
    if mpi.SIZE > 1:
        request.getfixturevalue("petsc")

        with subtests.test("twice leaves every rank as the first did"):
            run = _ranks.elastic()
            run._gather()
            displacement = run.displacement.copy()

            run._gather()

            assert run.mesh.is_partitioned == (run.mesh.comm is not None)
            np.testing.assert_array_equal(run.displacement, displacement)

        with subtests.test("refuses a parameter per node"):
            run = _ranks.elastic()
            run.rho = np.ones(run.mesh.num_nodes)

            with pytest.raises(NotImplementedError, match="rho"):
                run._gather()
        return

    with subtests.test("keeps the mesh in serial"):
        mesh = simu.mesh

        simu._gather()

        assert simu.mesh is mesh


def test__Simu_thickness(simu, stokes, elastic_of, subtests):
    with subtests.test("defaults to one"):
        assert simu.thickness == 1.0

    with subtests.test("is ignored on a 3D mesh"):
        block = elastic_of(ElemType.HEXA8, thickness=3.0)
        assert block.thickness == 1.0

        block.thickness = 5.0

        assert block.thickness == 1.0

    with subtests.test("scales only plane problems"):
        plate = elastic_of(ElemType.QUAD4, thickness=3.0)
        stokes.thickness = 3.0

        assert plate.thickness == stokes.thickness == 3.0

    with subtests.test("doubles the stiffness and the edge load when doubled"):
        thin = elastic_of(ElemType.QUAD4, num_cells=(4, 1), thickness=1.0)
        thick = elastic_of(ElemType.QUAD4, num_cells=(4, 1), thickness=2.0)
        for s in (thin, thick):
            nodes_end = s.mesh.get_nodes_where(lambda x, y, z: x == L)
            s.add_surface_load(nodes_end, [7.0], ["y"])

        assert (
            rel_error(thick.assemble()[0].toarray(), 2 * thin.assemble()[0].toarray())
            < 1e-12
        )
        assert (
            rel_error(thick.get_bc_vector_neumann(), 2 * thin.get_bc_vector_neumann())
            < 1e-12
        )

    with subtests.test("each instance has its own default"):
        first = elastic_of(ElemType.QUAD4)
        second = elastic_of(ElemType.QUAD4)

        first.thickness = 3.0

        assert second.thickness == 1.0

    with subtests.test("a write needs an update"):
        simu.assemble()
        assert not simu.needs_update

        simu.thickness = 2.0

        assert simu.thickness == 2.0
        assert simu.needs_update
        simu.thickness = 1.0

    for value in (0.0, -1.0):
        with subtests.test("a non-positive one raises", value=value):
            with pytest.raises(AssertionError):
                elastic_of(ElemType.QUAD4, thickness=value)
            simu.assemble()
            with pytest.raises(AssertionError):
                simu.thickness = value
            assert simu.thickness == 1.0
            assert not simu.needs_update


def test__Simu_solver(simu, subtests):
    with subtests.test("keeps its value on an unknown one"):
        simu.solver = "unknown"

        assert simu.solver == SolverType.SCIPY

    expected = bar_displacement(simu.mesh.coord, L, UD, v, 2).ravel()
    solvers = {
        SolverType.PETSC: (1e-4, "petsc4py"),
        SolverType.PYPARDISO: (1e-10, "pypardiso"),
        SolverType.SCIPY: (1e-10, None),
        SolverType.CG: (1e-4, None),
        SolverType.BICG: (1e-4, None),
        SolverType.GMRES: (1e-4, None),
        SolverType.LGMRES: (1e-4, None),
    }
    for solver, (tol, module) in solvers.items():
        with subtests.test(
            "every solver gives the exact displacement", solver=str(solver)
        ):
            # direct solvers to round-off, iterative ones to their default tolerance
            if module is not None and importlib.util.find_spec(module) is None:
                pytest.skip(f"{module} not installed")
            simu.solver = solver

            simu.solve()

            assert rel_error(simu.displacement, expected) < tol

    nodes_x0 = simu.mesh.get_nodes_where(lambda x, y, z: x == 0)
    nodes_xl = simu.mesh.get_nodes_where(lambda x, y, z: x == L)

    with subtests.test("petsc follows a changed set of known dofs"):
        pytest.importorskip("petsc4py")
        simu.solver = SolverType.PETSC
        simu.solve()
        fresh_u = simu.displacement.copy()

        simu.reset_bc()
        simu.add_dirichlet(nodes_x0, [0, 0], ["x", "y"])
        simu.add_dirichlet(nodes_xl, [2 * UD], ["x"])
        simu.solve()

        # the bar is pulled twice as far, clamped at x = 0 (plane stress): ux is linear in x
        assert np.abs(simu.displacement).max() > np.abs(fresh_u).max()
        assert rel_error(simu.displacement[0::2][nodes_xl], 2 * UD) < 1e-4

    with subtests.test("petsc follows a changed stiffness"):
        pytest.importorskip("petsc4py")
        simu.solver = SolverType.PETSC
        simu.reset_bc()
        simu.add_dirichlet(nodes_x0, [0, 0], ["x", "y"])
        simu.add_surface_load(nodes_xl, [1.0], ["x"])
        simu._set_solver_petsc4py_options("preonly", "lu", "petsc")
        simu.solve()
        soft = simu.displacement.copy()

        simu.material.E = 2 * E
        simu.solve()

        np.testing.assert_allclose(simu.displacement, soft / 2, rtol=1e-9)
        simu.material.E = E
        simu.solver = SolverType.SCIPY


def test__Simu__set_solver_petsc4py_options(simu, stokes, subtests):
    invalid = {
        "unknown ksp": (("unknown", "gamg", "petsc"), "ksp_type"),
        "unknown pc": (("cg", "unknown", "petsc"), "pc_type"),
        "unknown solver": (("cg", "gamg", "unknown"), "solver_type"),
        "lu iterated": (("cg", "lu", "petsc"), "preonly"),
        "backend without factorization": (("cg", "gamg", "mumps"), "requires"),
    }
    for name, (options, match) in invalid.items():
        with subtests.test("rejects an invalid combination", options=name):
            with pytest.raises(ValueError, match=match):
                simu._set_solver_petsc4py_options(*options)

    with subtests.test("sets one problem or every one"):
        stokes._set_solver_petsc4py_options("gmres", "bjacobi")
        assert stokes._get_solver_petsc4py_options((U, P)) == (
            "gmres",
            "bjacobi",
            "petsc",
        )

        stokes._set_solver_petsc4py_options("preonly", "lu", field_name=(U, P))

        assert stokes._get_solver_petsc4py_options((U, P)) == ("preonly", "lu", "petsc")


def test__Simu__get_solver_petsc4py_options(simu, elastic_of, monkeypatch, subtests):
    with subtests.test("defaults per problem size"):
        assert simu._get_solver_petsc4py_options()[:2] == ("preonly", "lu")

    cases = [
        (1, {"mumps", "superlu"}, ("preonly", "lu", "mumps")),
        (1, {"superlu", "superlu_dist"}, ("preonly", "lu", "superlu")),
        (1, {"superlu_dist"}, ("preonly", "lu", "petsc")),
        (2, {"mumps", "superlu_dist"}, ("preonly", "lu", "mumps")),
        (2, {"superlu", "superlu_dist"}, ("preonly", "lu", "superlu_dist")),
        (2, {"superlu"}, ("cg", "gamg", "petsc")),
    ]
    for size, available, expected in cases:
        with subtests.test(
            "picks the first pivoting LU", size=size, available=sorted(available)
        ):
            run = elastic_of(ElemType.QUAD4)
            monkeypatch.setattr(mpi, "SIZE", size)
            monkeypatch.setattr(
                "easyfea.simulations._simu._has_petsc_package", available.__contains__
            )

            assert run._get_solver_petsc4py_options() == expected
            monkeypatch.undo()


def test__Simu_set_solver_elliptic_algorithm(simu, subtests):
    with subtests.test("solves K u = F"):
        simu.set_solver_parabolic_algorithm(0.1)
        simu.set_solver_elliptic_algorithm()

        simu.solve()

        expected = bar_displacement(simu.mesh.coord, L, UD, v, 2).ravel()
        assert rel_error(simu.displacement, expected) < 1e-10


def test__Simu_set_solver_parabolic_algorithm(simu, subtests):
    with subtests.test("rejects a non-positive step"):
        with pytest.raises(AssertionError, match="> 0"):
            simu.set_solver_parabolic_algorithm(0.0)

    with subtests.test("heats an insulated body exactly"):
        # from rest, C v = r gives u_n = (n - 1 + alpha)·dt·r / (rho c) under the alpha scheme
        simu.reset_bc()
        simu.rho, capacity, force = 2.0, 3.0, 12.0
        simu.set_rayleigh_damping_coefs(coef_m=capacity, coef_k=0.0)
        nodes = simu.mesh.nodes
        simu.add_volume_load(nodes, [force], ["y"])
        rate = force / (simu.rho * capacity)
        for alpha in (0.5, 1.0):
            simu.set_solver_parabolic_algorithm(0.1, alpha)
            simu._set_dofs_values(
                simu.field, np.zeros(2 * nodes.size), np.zeros(2 * nodes.size)
            )
            for n in range(1, 4):
                simu.solve()

                uy = simu.get_result("uy")
                assert rel_error(uy, (n - 1 + alpha) * 0.1 * rate) < 1e-10, (alpha, n)
                assert rel_error(simu.get_result("vy"), rate) < 1e-10


def test__Simu_set_solver_hyperbolic_algorithm(
    simu, hyperelastic, elastic_of, subtests
):
    for scheme, params in HYPERBOLIC.items():
        with subtests.test("keeps an equilibrium at rest", scheme=scheme.__name__):
            run = elastic_of(ElemType.QUAD4, num_cells=(4, 1))
            nodes_x0 = run.mesh.get_nodes_where(lambda x, y, z: x == 0)
            nodes_xl = run.mesh.get_nodes_where(lambda x, y, z: x == L)
            run.add_dirichlet(nodes_x0, [0, 0], ["x", "y"])
            run.add_dirichlet(nodes_xl, [UD], ["x"])
            static = run.solve().copy()

            run.set_solver_hyperbolic_algorithm(0.1, scheme, **params)
            run.solve()

            assert rel_error(run.displacement, static) < 1e-10
            assert rel_error(run.velocity, 0.0, scale=UD / 0.1) < 1e-10

    # an unsupported body under a uniform body force, from rest with its acceleration:
    # second-order schemes are exact on a quadratic motion, the Euler ones follow their own recurrence
    for scheme, exact in FREE_FALLS.items():
        with subtests.test("free fall follows the scheme", scheme=scheme.__name__):
            run = elastic_of(ElemType.QUAD4, num_cells=(4, 1))
            mesh = run.mesh
            zeros = np.zeros(mesh.num_nodes * 2)
            run.rho = 2.0
            run.set_solver_hyperbolic_algorithm(DT, scheme, **HYPERBOLIC[scheme])
            run.add_volume_load(mesh.nodes, [2.0 * G], ["y"])
            accel0 = np.tile([0, G], mesh.num_nodes)
            run._set_dofs_values(run.field, zeros, zeros, accel0)

            for n in range(1, 4):
                run.solve()

                u, speed, accel = exact(n)
                # dt is far above the explicit stability limit: rounding errors grow ~1e4 per step
                tol = 1e-6 if scheme is hyperbolic.EulerExplicit else 1e-10
                assert rel_error(run.get_result("uy"), u, scale=abs(G) * DT**2) < tol
                assert rel_error(run.get_result("vy"), speed, scale=abs(G) * DT) < tol
                assert rel_error(run.get_result("ay"), accel) < tol

    with subtests.test("rejects what its schemes cannot do"):
        with pytest.raises(TypeError, match="hyperbolic"):
            simu.set_solver_hyperbolic_algorithm(0.1, time_schemes.Parabolic)  # type: ignore [arg-type]
        with pytest.raises(AssertionError, match="> 0"):
            simu.set_solver_hyperbolic_algorithm(0.0)
        with pytest.raises(AssertionError, match="0.333"):
            simu.set_solver_hyperbolic_algorithm(0.1, hyperbolic.HHT, alpha=0.5)
        with pytest.raises(AssertionError, match="linear"):
            hyperelastic.set_solver_hyperbolic_algorithm(0.1, hyperbolic.EulerExplicit)


def test__Simu__get_trial_fields_at_t(simu, inject, subtests):
    with subtests.test("is the solution alone when static"):
        inject(simu)

        u_t, v_t, a_t = simu._get_trial_fields_at_t()

        assert np.array_equal(u_t, simu.displacement) and v_t is None and a_t is None

    with subtests.test("evaluates the trial solution at the scheme point"):
        simu.set_solver_hyperbolic_algorithm(0.1, hyperbolic.Midpoint)
        n = simu.mesh.num_nodes * simu.get_num_dofs_per_node()
        u_n, v_n, a_n, u_np1 = np.random.default_rng(0).standard_normal((4, n))
        simu._set_dofs_values(simu.field, u_n, v_n, a_n)

        u_t, _, _ = simu._get_trial_fields_at_t(x={simu.field: u_np1})

        assert rel_error(u_t, (u_n + u_np1) / 2) < 1e-15


def test__Simu_set_solver_nonlinear_strategy(
    simu, hyperelastic, stokes, phasefield, recording_newton, subtests
):
    with subtests.test("solves a linear problem"):
        linear = simu.solve().copy()
        simu.set_solver_nonlinear_strategy(Newton())

        assert simu.is_nonlinear
        assert rel_error(simu.solve(), linear) < 1e-10

    with subtests.test("calls a custom strategy"):
        hyperelastic.set_solver_nonlinear_strategy(recording_newton)

        u = hyperelastic.solve()

        record = hyperelastic._state.dict_iter_record
        assert recording_newton.fields == [(hyperelastic.field,)]
        assert record["num_newton_iterations"] == len(recording_newton.norms) > 1
        assert record["list_residual_norms"] == recording_newton.norms
        assert np.array_equal(u, recording_newton.x)

    with subtests.test("None reverts to linear"):
        simu.set_solver_nonlinear_strategy(None)

        assert not simu.is_nonlinear
        assert simu._get_solver_nonlinear_strategy() is None
        hyperelastic.set_solver_nonlinear_strategy(None)
        with pytest.raises(ValueError, match="needs a nonlinear strategy"):
            hyperelastic.solve()

    with subtests.test("takes one whole problem"):
        stokes.set_solver_nonlinear_strategy(Newton(), U, P)

        assert stokes._get_solver_nonlinear_strategy((U, P)) is not None
        with pytest.raises(ValueError, match="U is solved with P: pass U, P"):
            stokes.set_solver_nonlinear_strategy(Newton(), U)
        with pytest.raises(
            TypeError, match=r"set_solver_nonlinear_strategy\(strategy, U, P\)"
        ):
            stokes.set_solver_nonlinear_strategy(Newton(), (U, P))
        stokes.set_solver_nonlinear_strategy(None)
        assert not stokes.is_nonlinear

    with subtests.test("of one problem leaves the others"):
        newton = Newton()
        phasefield.set_solver_nonlinear_strategy(newton, phasefield.D)

        assert phasefield._get_solver_nonlinear_strategy(phasefield.D) is newton
        assert phasefield._get_solver_nonlinear_strategy(phasefield.U) is None
        with pytest.raises(ValueError, match="two problems"):
            phasefield.set_solver_nonlinear_strategy(newton, phasefield.U, phasefield.D)


def test__Simu_is_nonlinear(simu, hyperelastic, subtests):
    with subtests.test("is per simulation"):
        assert not simu.is_nonlinear
        assert hyperelastic.is_nonlinear


@pytest.mark.mpi(serial=True)
def test__Simu_solve(simu, hyperelastic, stokes, capsys, tmp_path, subtests):
    if mpi.SIZE > 1:
        with subtests.test("over the ranks is the serial solve"):
            _ranks.check_solve("custom")
            _ranks.check_gather("custom")
        return

    nodes_x0 = simu.mesh.get_nodes_where(lambda x, y, z: x == 0)

    with subtests.test("returns the solution"):
        u = simu.solve()

        assert u.any() and np.array_equal(u, simu.displacement)

    with subtests.test("refuses an x0 on a linear problem"):
        with pytest.raises(ValueError, match="is linear"):
            simu.solve(x0={simu.field: np.zeros(2 * simu.mesh.num_nodes)})

    with subtests.test("a silent Newton prints no iteration"):
        hyperelastic.set_solver_nonlinear_strategy(Newton(verbosity=False))

        hyperelastic.solve()

        assert "Newton iteration" not in capsys.readouterr().out
        zeros = np.zeros_like(hyperelastic.displacement)
        hyperelastic._set_dofs_values(hyperelastic.field, zeros)

    with subtests.test("from a converged x0 takes one Newton iteration"):
        converged = hyperelastic.solve().copy()
        assert hyperelastic._state.dict_iter_record["num_newton_iterations"] > 1

        hyperelastic.solve(x0={hyperelastic.field: converged})

        assert hyperelastic._state.dict_iter_record["num_newton_iterations"] == 1
        assert rel_error(hyperelastic.displacement, converged) < 1e-12

    with subtests.test("accepts a zero first residual"):
        # an unloaded solve starts at equilibrium: the relative norm must not divide by zero
        hyperelastic.reset_bc()
        hyperelastic.add_dirichlet(nodes_x0, [0, 0], ["x", "y"])
        zeros = np.zeros_like(hyperelastic.displacement)
        hyperelastic._set_dofs_values(hyperelastic.field, zeros)

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            u = hyperelastic.solve()

        record = hyperelastic._state.dict_iter_record
        assert np.all(u == 0) and record["num_newton_iterations"] == 1
        assert record["list_residual_norms"] == [0.0]

    with subtests.test("raises when Newton does not converge"):
        hyperelastic.set_solver_nonlinear_strategy(
            Newton(abs_tol=1e-14, rel_tol=1e-14, inc_tol=1e-14, max_iter=2)
        )
        hyperelastic.reset_bc()
        nodes_xl = hyperelastic.mesh.get_nodes_where(lambda x, y, z: x == L)
        hyperelastic.add_dirichlet(nodes_x0, [0, 0], ["x", "y"])
        hyperelastic.add_dirichlet(nodes_xl, [0.5], ["x"])

        with pytest.raises(AssertionError, match="Newton did not converge"):
            hyperelastic.solve()

    with subtests.test("reads the external load at the evaluation point"):
        # a tip load stepping from P0 to P1 acts as the scheme's blend of the two;
        # after set_iter the previous load is forgotten, so the step reads its own load whole
        P0, P1 = 1.0, 3.0
        shares = {
            "newmark": (hyperbolic.Newmark, {}, 1),
            "hht": (hyperbolic.HHT, {"alpha": 1 / 6}, 5 / 6),
            "midpoint": (hyperbolic.Midpoint, {}, 0.5),
            "euler_explicit": (hyperbolic.EulerExplicit, {}, 0),
        }
        nodes_tip = simu.mesh.get_nodes_where(lambda x, y, z: x == L)
        nodes_y0 = simu.mesh.get_nodes_where(lambda x, y, z: y == 0)

        def tip_loaded_step(load: float) -> np.ndarray:
            """One step of the bar on its supports under a tip load `load` in x."""
            simu.reset_bc()
            simu.add_dirichlet(nodes_x0, [0], ["x"])
            simu.add_dirichlet(nodes_y0, [0], ["y"])
            simu.add_point_load(nodes_tip, [load], ["x"])
            simu.solve()
            return np.concatenate([simu.displacement, simu.velocity, simu.accel])

        for name, (scheme, params, share) in shares.items():
            with subtests.test("scheme", scheme=name):
                simu.set_solver_hyperbolic_algorithm(0.1, scheme, **params)
                start = simu.num_iterations
                tip_loaded_step(P0)
                simu.save_iter()

                jumped = tip_loaded_step(P1)
                simu.set_iter(start)
                blended = tip_loaded_step(share * P1 + (1 - share) * P0)

                assert rel_error(jumped, blended) < 1e-10

    # a saddle point: Stokes in a channel, no-slip walls
    def no_slip(run, G=0.0):
        mesh = run.mesh
        for y in (0.0, 2.0):
            nodes = mesh.get_nodes_where(lambda x, yy, z, y=y: yy == y)
            run.add_dirichlet(nodes, [0, 0], ["x", "y"], field=U)

    def direct_solvers() -> list[SolverType]:
        """The solvers a saddle point accepts that this environment has."""
        solvers = [SolverType.SCIPY]
        if importlib.util.find_spec("pypardiso"):
            solvers.append(SolverType.PYPARDISO)
        if importlib.util.find_spec("petsc4py"):
            try:
                stokes._set_solver_petsc4py_options("preonly", "lu", "mumps")
                solvers.append(SolverType.PETSC)
            except ValueError:  # this PETSc build has no mumps
                pass
        return solvers

    for solver in direct_solvers():
        with subtests.test("solves coupled fields as one problem", solver=str(solver)):
            # driven by a body force G: u_x = G/(2 mu) y (H - y), p = 0
            stokes.reset_bc()
            stokes.solver = solver
            no_slip(stokes)
            stokes.add_dirichlet([0], [0], ["P"], field=P)
            stokes.add_volume_load(stokes.mesh.nodes, [1.0], ["x"], field=U)

            u = stokes.solve()

            y = stokes.mesh.coord[:, 1]
            assert np.abs(u[0::2] - y * (2 - y) / 4).max() < 1e-10
            assert np.abs(stokes._get_u(P)).max() < 1e-10
            assert (
                stokes.assemble(U, P)[0].shape == (u.size + stokes._get_u(P).size,) * 2
            )

        with subtests.test(
            "pins a field left free up to a constant", solver=str(solver)
        ):
            # clamped boundary under the weight -g: u = 0, grad p = f, so p = g (1 - y) at zero mean
            g = 2.0
            stokes.reset_bc()
            stokes.solver = solver
            mesh = stokes.mesh
            nodes_boundary = mesh.get_nodes_where(
                lambda x, y, z: (x == 0) | (x == 2) | (y == 0) | (y == 2)
            )
            stokes.add_dirichlet(nodes_boundary, [0, 0], ["x", "y"], field=U)
            stokes.add_volume_load(mesh.nodes, [-g], ["y"], field=U)

            u = stokes.solve()

            space = stokes._get_function_space(P)
            y = space.coord[owned_nodes(space), 1]
            assert np.abs(u).max() < 1e-12
            assert np.abs(stokes._get_u(P) - g * (1 - y)).max() < 1e-10
    stokes.solver = SolverType.SCIPY

    with subtests.test("under Newton solves coupled fields in one problem"):
        stokes.reset_bc()
        no_slip(stokes)
        stokes.add_dirichlet([0], [0], ["P"], field=P)
        stokes.add_volume_load(stokes.mesh.nodes, [1.0], ["x"], field=U)
        linear = stokes.solve().copy()
        stokes.set_solver_nonlinear_strategy(Newton())

        assert rel_error(stokes.solve(), linear) < 1e-8
        stokes.set_solver_nonlinear_strategy(None)

    iterative = [SolverType.CG, SolverType.BICG, SolverType.GMRES, SolverType.LGMRES]
    for solver in iterative:
        with subtests.test(
            "rejects an iterative solver on a saddle point", solver=str(solver)
        ):
            stokes.solver = solver
            with pytest.raises(ValueError, match="saddle point"):
                stokes.solve()

    if importlib.util.find_spec("petsc4py"):
        with subtests.test("rejects petsc cg on a saddle point"):
            stokes.solver = SolverType.PETSC
            stokes._set_solver_petsc4py_options("cg", "gamg")
            with pytest.raises(ValueError, match="saddle point"):
                stokes.solve()
    stokes.solver = SolverType.SCIPY

    with subtests.test("of coupled fields requires the elliptic algorithm"):
        stokes.set_solver_hyperbolic_algorithm(0.1)

        with pytest.raises(NotImplementedError, match="elliptic"):
            stokes.solve()
        stokes.set_solver_elliptic_algorithm()

    with subtests.test("of coupled fields rejects Lagrange conditions"):
        nodes = stokes.mesh.get_nodes_where(lambda x, y, z: (y == 2) & (x != 1))
        dofs = stokes.get_nodes_dofs(nodes[:2], ["y"])
        stokes._add_bc_lagrange(
            LagrangeCondition(
                U,
                nodes[:2],
                dofs,
                ["y"],
                np.array([0.0]),
                np.array([1.0, -1.0]),
                "tied",
            )
        )

        with pytest.raises(NotImplementedError, match="Lagrange"):
            stokes.solve()

    with subtests.test("solves one simulation per process under EASYFEA_MPI=off"):
        pytest.importorskip("petsc4py")
        pytest.importorskip("mpi4py")
        mpirun = shutil.which("mpirun")
        if mpirun is None or mpi.SIZE > 1:
            pytest.skip("needs mpirun, outside of it")
        script = tmp_path / "sweep.py"
        script.write_text(_ranks.SWEEP)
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


def test__Simu__set_dofs_values(simu, subtests):
    with subtests.test("sets the given fields only"):
        simu.set_solver_hyperbolic_algorithm(0.1)
        n = simu.mesh.num_nodes * 2
        u_n, v_n, a_n = np.random.default_rng(0).standard_normal((3, n))
        simu._set_dofs_values(simu.field, u_n, v_n, a_n)

        simu._set_dofs_values(simu.field, 2 * u_n)

        assert np.array_equal(simu.displacement, 2 * u_n)
        assert np.array_equal(simu.velocity, v_n) and np.array_equal(simu.accel, a_n)
        with pytest.raises(AssertionError, match="size"):
            simu._set_dofs_values(simu.field, u_n[1:])


def test__Simu__assemble_solver_system(simu, stokes, monkeypatch, elastic_of, subtests):
    with subtests.test("is the load when static"):
        nodes = simu.mesh.get_nodes_where(lambda x, y, z: x == L)
        simu.add_point_load(nodes, [5.0], ["y"])

        _, b = simu._assemble_solver_system()

        assert b.shape == (simu.mesh.num_nodes * 2,)
        assert np.array_equal(b, simu.get_bc_vector_neumann())

    with subtests.test(
        "takes the matrices of a term declaring no r at the Newton iterate"
    ):
        simu.reset_bc()
        simu.set_solver_nonlinear_strategy(Newton())
        u = np.arange(simu.mesh.num_nodes * 2, dtype=float)

        K = simu.assemble()[0]
        _, b = simu._assemble_solver_system(x={simu.field: u})

        assert np.abs(b).max() > 0
        assert np.allclose(b, -K @ u)

    with subtests.test("reads the Newton iterate on the field space"):
        # the vertices only: fewer DOFs than nodes
        run = elastic_of(ElemType.TRI6, order=1)
        run.set_solver_nonlinear_strategy(Newton())
        space = run.mesh._get_function_space(run.field)
        u = np.arange(2 * space.num_nodes, dtype=float)

        K = run.assemble()[0]
        _, b = run._assemble_solver_system(x={run.field: u})

        assert u.size < 2 * run.mesh.num_nodes
        assert np.abs(b).max() > 0
        assert np.allclose(b, -K @ u)

    with subtests.test("subtracts an internal force assembly leaves out"):
        run = elastic_of(ElemType.TRI3)

        def ones(group_elem):
            n = 2 * group_elem.num_nodes_per_element
            K_e = np.zeros((group_elem.num_elements, n, n))
            return K_e, np.ones((group_elem.num_elements, n))

        def f_b(slots: str):
            terms = [simulations.Term(slots, ones)]
            monkeypatch.setattr(run, "get_list_term", lambda x, field_name=None: terms)
            run.request_update()
            return run.assemble()[3], run._assemble_solver_system()[1]

        run.set_solver_nonlinear_strategy(Newton())
        (load, b_load), (F, b_force) = f_b("KF"), f_b("KR")

        assert np.abs(load).max() > 0
        assert np.array_equal(b_load, load)
        assert not F.any()
        assert np.array_equal(b_force, -load)

    with subtests.test("takes a nonlinear term's tangents in K and M"):
        run = elastic_of(ElemType.TRI3)
        n_dofs = 2 * run.mesh.num_nodes

        def cubic(group_elem, u, a):
            """R_e = u_e³ + a_e³, a diagonal internal force, with its tangents in K and M."""
            u_e, a_e = group_elem.locate_sol(u, 2), group_elem.locate_sol(a, 2)
            K_e = np.einsum("ei,ij->eij", 3 * u_e**2, np.eye(u_e.shape[1]))
            M_e = np.einsum("ei,ij->eij", 3 * a_e**2, np.eye(a_e.shape[1]))
            return K_e, u_e**3 + a_e**3, M_e

        def get_list_term(x, field_name=None):
            u_t, _, a_t = run._get_trial_fields_at_t(field_name, x)
            return [simulations.Term("KRM", cubic, u=u_t, a=a_t)]

        monkeypatch.setattr(run, "get_list_term", get_list_term)
        run._set_solver_time_scheme(hyperbolic.Newmark(0.1))
        run.set_solver_nonlinear_strategy(Newton())
        rng = np.random.default_rng(0)
        run._set_dofs_values(run.field, *rng.standard_normal((3, n_dofs)))
        x = rng.standard_normal(n_dofs)

        def b_at(x):
            return run._assemble_solver_system(x={run.field: x})[1]

        A = run._assemble_solver_system(x={run.field: x})[0].toarray()
        h = 1e-6
        J = np.column_stack(
            [-(b_at(x + h * e) - b_at(x - h * e)) / (2 * h) for e in np.eye(n_dofs)]
        )

        assert rel_error(A, J) < 1e-6

    with subtests.test("reads a block term on its column field"):
        stokes.set_solver_nonlinear_strategy(Newton())
        mesh = stokes.mesh
        n_u, n_p = 2 * mesh.num_nodes, stokes._get_function_space(P).num_nodes
        x = {U: np.arange(n_u) / 7.0, P: np.ones(n_p)}

        K, _, _, F = stokes.assemble(U, P)
        _, b = stokes._assemble_solver_system((U, P), x)

        x_up = np.concatenate([x[U], x[P]])
        assert np.abs(K[n_u:, :n_u] @ x[U]).max() > 0
        assert np.allclose(b, F - K @ x_up)


def test__Simu_get_dofs(simu, stokes, subtests):
    with subtests.test("are every dof in serial"):
        assert np.array_equal(simu.get_dofs("U"), np.arange(simu.mesh.num_nodes * 2))
        assert np.array_equal(
            stokes.get_dofs(P), np.arange(stokes._get_function_space(P).num_nodes)
        )


def test__Simu__get_function_space(stokes, subtests):
    with subtests.test("is the space of the field"):
        mesh = stokes.mesh

        assert stokes._get_function_space(P) is mesh._get_function_space(P)
        assert stokes._get_function_space(P).num_nodes == 9
        assert stokes._get_function_space().num_nodes == mesh.num_nodes == 25


def test__Simu__get_monolithic_problems(simu, stokes, subtests):
    with subtests.test("is one per field, or one for coupled fields"):
        assert simu._get_monolithic_problems() == [("U",)]
        assert stokes._get_monolithic_problems() == [(U, P)]


def test__Simu_reset_bc(simu, subtests):
    with subtests.test("clears every condition"):
        nodes = simu.mesh.get_nodes_where(lambda x, y, z: x == L)
        simu.add_point_load(nodes, [1.0], ["y"])
        simu._add_bc_display(nodes, ["y"], "shown")

        simu.reset_bc()

        assert (
            simu.list_bc_dirichlet
            == simu.list_bc_neumann
            == simu.list_bc_lagrange
            == simu.list_bc_display
            == []
        )


def test__Simu_list_bc_dirichlet(simu, subtests):
    with subtests.test("is a copy of the conditions"):
        count = len(simu.list_bc_dirichlet)

        simu.list_bc_dirichlet.clear()

        assert len(simu.list_bc_dirichlet) == count > 0


def test__Simu_list_bc_neumann(simu, subtests):
    with subtests.test("is a copy of the conditions"):
        simu.add_point_load(simu.mesh.nodes[:1], [1.0], ["y"])

        simu.list_bc_neumann.clear()

        assert len(simu.list_bc_neumann) == 1


def test__Simu__add_bc_lagrange(simu, subtests):
    nodes = np.concatenate(
        [
            simu.mesh.get_nodes_point((L / 4, 0)),
            simu.mesh.get_nodes_point((3 * L / 4, H)),
        ]
    )

    with subtests.test("ties two displacements"):
        simu.reset_bc()
        simu.add_dirichlet(
            simu.mesh.get_nodes_where(lambda x, y, z: x == 0), [0, 0], ["x", "y"]
        )
        simu.add_surface_load(
            simu.mesh.get_nodes_where(lambda x, y, z: x == L), [-100.0], ["y"]
        )
        simu.assemble()
        dofs = simu.get_nodes_dofs(nodes, ["y"])
        condition = LagrangeCondition(
            simu.field,
            nodes,
            dofs,
            ["y"],
            np.array([0.0]),
            np.array([1.0, -1.0]),
            "tied",
        )

        simu._add_bc_lagrange(condition)
        simu.solve()

        assert simu.needs_update is False
        assert rel_error(simu.displacement[dofs[0]], simu.displacement[dofs[1]]) < 1e-12
        assert abs(simu.displacement[dofs[0]]) > 0

    with subtests.test("takes the coefs as a row"):
        simu.reset_bc()
        simu.add_dirichlet(
            simu.mesh.get_nodes_where(lambda x, y, z: x == 0), [0, 0], ["x", "y"]
        )
        simu.add_surface_load(
            simu.mesh.get_nodes_where(lambda x, y, z: x == L), [-100.0], ["y"]
        )
        simu._add_bc_lagrange(
            LagrangeCondition(simu.field, nodes, dofs, ["y"], [0.0], [[1.0, -1.0]])
        )

        simu.solve()

        assert rel_error(simu.displacement[dofs[0]], simu.displacement[dofs[1]]) < 1e-12


def test__Simu_list_bc_lagrange(simu, subtests):
    with subtests.test("is a copy of the conditions"):
        nodes = simu.mesh.nodes[:2]
        dofs = simu.get_nodes_dofs(nodes, ["y"])
        simu._add_bc_lagrange(
            LagrangeCondition(
                simu.field,
                nodes,
                dofs,
                ["y"],
                np.array([0.0]),
                np.array([1.0, -1.0]),
                "tied",
            )
        )

        simu.list_bc_lagrange.clear()

        assert [bc.description for bc in simu.list_bc_lagrange] == ["tied"]


def test__Simu_list_bc_display(simu, subtests):
    with subtests.test("is a copy of the conditions"):
        simu._add_bc_display(simu.mesh.nodes[:2], ["x"], "shown")

        simu.list_bc_display.clear()

        assert [bc.description for bc in simu.list_bc_display] == ["shown"]


def test__Simu__add_bc_display(simu, subtests):
    with subtests.test("marks the nodes"):
        nodes = simu.mesh.nodes[:2]

        simu._add_bc_display(nodes, ["y"], "shown")

        bc = simu.list_bc_display[0]
        assert np.array_equal(bc.dofs, simu.get_nodes_dofs(nodes, ["y"]))


def test__Simu_get_bc_vector_dirichlet(simu, subtests):
    with subtests.test("spreads the values over the dofs"):
        vector = simu.get_bc_vector_dirichlet()

        nodes_pulled = simu.mesh.get_nodes_where(lambda x, y, z: x == L)
        assert vector.shape == (simu.mesh.num_nodes * 2,)
        assert vector[simu.get_nodes_dofs(nodes_pulled, ["x"])].tolist() == [UD] * len(
            nodes_pulled
        )
        assert np.count_nonzero(vector) == nodes_pulled.size


def test__Simu_get_bc_vector_neumann(simu, subtests):
    with subtests.test("spreads the loads over the dofs"):
        nodes = simu.mesh.get_nodes_where(lambda x, y, z: x == L)
        simu.add_point_load(nodes, [-2.0], ["y"])

        vector = simu.get_bc_vector_neumann()

        assert vector.shape == (simu.mesh.num_nodes * 2,)
        assert vector.sum() == pytest.approx(-2.0)


def test__Simu_get_bc_dofs_dirichlet(simu, subtests):
    with subtests.test("are the constrained dofs"):
        dofs = simu.get_bc_dofs_dirichlet()

        nodes_x0 = simu.mesh.get_nodes_where(lambda x, y, z: x == 0)
        nodes_y0 = simu.mesh.get_nodes_where(lambda x, y, z: y == 0)
        nodes_xl = simu.mesh.get_nodes_where(lambda x, y, z: x == L)
        expected = np.concatenate(
            [
                simu.get_nodes_dofs(nodes_x0, ["x"]),
                simu.get_nodes_dofs(nodes_y0, ["y"]),
                simu.get_nodes_dofs(nodes_xl, ["x"]),
            ]
        )
        assert np.array_equal(np.sort(dofs), np.sort(expected))


def test__Simu_get_bc_values_dirichlet(simu, subtests):
    with subtests.test("follow their dofs"):
        values = simu.get_bc_values_dirichlet()
        dofs = simu.get_bc_dofs_dirichlet()

        x = simu.mesh.coord[dofs // 2, 0]
        is_x = dofs % 2 == 0
        assert np.array_equal(values[is_x], np.where(x[is_x] == L, UD, 0.0))
        assert not values[~is_x].any()


def test__Simu_get_bc_dofs_neumann(simu, subtests):
    with subtests.test("are the loaded dofs"):
        nodes = simu.mesh.get_nodes_where(lambda x, y, z: x == L)
        simu.add_point_load(nodes, [1.0], ["y"])

        dofs = simu.get_bc_dofs_neumann()

        assert np.array_equal(dofs, simu.get_nodes_dofs(nodes, ["y"]))


def test__Simu_get_bc_values_neumann(simu, subtests):
    with subtests.test("follow their dofs"):
        nodes = simu.mesh.get_nodes_where(lambda x, y, z: x == L)
        simu.add_point_load(nodes, [-4.0], ["y"])

        assert np.array_equal(
            simu.get_bc_values_neumann(), np.full(nodes.size, -4.0 / nodes.size)
        )


def test__Simu_get_known_and_unknown_dofs(simu, subtests):
    with subtests.test("partition the dofs"):
        known, unknown = simu.get_known_and_unknown_dofs(simu.field)

        assert np.array_equal(known, np.unique(simu.get_bc_dofs_dirichlet()))
        assert np.array_equal(
            np.sort(np.concatenate([known, unknown])), simu.get_dofs()
        )


def test__Simu_get_nodes_dofs(simu, subtests):
    with subtests.test("number node by node"):
        dofs = simu.get_nodes_dofs(np.array([2, 5]), ["x", "y"])

        assert np.array_equal(dofs, [2 * 2, 2 * 2 + 1, 5 * 2, 5 * 2 + 1])
        assert simu.get_nodes_dofs(np.array([], dtype=int), ["y"]).size == 0


def test__Simu__add_bc_neumann(simu, subtests):
    with subtests.test("adds the given dofs and values"):
        simu.reset_bc()
        nodes = np.array([3, 4])
        dofs = simu.get_nodes_dofs(nodes, ["y"])

        simu._add_bc_neumann(simu.field, nodes, np.array([1.0, 2.0]), dofs, ["y"])

        assert np.array_equal(simu.get_bc_dofs_neumann(), dofs)
        assert np.array_equal(simu.get_bc_values_neumann(), [1.0, 2.0])


def test__Simu_add_dirichlet(simu, elastic_of, stokes, subtests):
    for elem_type in ElemType.get_list_elem_type(2) + ElemType.get_list_elem_type(3):
        run = elastic_of(
            elem_type,
            num_cells=(2, 1)
            if elem_type in ElemType.get_list_elem_type(2)
            else (2, 1, 1),
        )
        nodes = run.mesh.get_nodes_where(lambda x, y, z: x == 2)
        dofs = run.get_nodes_dofs(nodes, ["x"])
        coord = run.mesh.coord[nodes]
        for name, value in {
            "constant": 2.0,
            "function": lambda x, y, z: 1 + x + 2 * y,
        }.items():
            with subtests.test(
                "imposes the value exactly", elem_type=str(elem_type), value=name
            ):
                run.reset_bc()

                run.add_dirichlet(
                    nodes, [value, 0, 0][: run.mesh.dim], run.get_field_components()
                )

                expected = value(*coord.T) if callable(value) else value
                imposed = run.get_bc_vector_dirichlet()[dofs]
                assert np.array_equal(imposed, np.broadcast_to(expected, nodes.shape))

    with subtests.test("takes one value per node"):
        simu.reset_bc()
        nodes = simu.mesh.get_nodes_where(lambda x, y, z: x == L)
        values = np.linspace(1, 2, nodes.size)

        simu.add_dirichlet(nodes, [values], ["x"])

        assert np.array_equal(simu.get_bc_values_dirichlet(), values)

    with subtests.test("ignores empty nodes and rejects mismatched values"):
        simu.reset_bc()

        simu.add_dirichlet(np.array([], dtype=int), [0], ["x"])
        assert simu.list_bc_dirichlet == []
        with pytest.raises(AssertionError, match="len"):
            simu.add_dirichlet(nodes, [0, 0], ["x"])
        with pytest.raises(AssertionError, match="problem"):
            simu.add_dirichlet(nodes, [0], ["x"], field="HEAT")

    with subtests.test("adds the given dofs and values"):
        simu.reset_bc()

        simu.add_dirichlet(np.array([3, 4]), [1.0], ["x"])

        assert np.array_equal(simu.get_bc_dofs_dirichlet(), [6, 8])
        assert np.array_equal(simu.get_bc_values_dirichlet(), [1.0, 1.0])

    with subtests.test("skips the nodes another field's space adds"):
        mesh = stokes.mesh
        nodes = mesh.get_nodes_tags("L0")
        nodes_p = mesh.get_nodes_tags("L0", field=P)
        assert nodes.size > nodes_p.size

        stokes.add_dirichlet(nodes, [1.0], ["P"], field=P)

        held = stokes.list_bc_dirichlet[0].nodes
        assert np.array_equal(np.sort(held), np.sort(nodes_p))


def test__Simu_add_point_load(box_simu, subtests):
    for elem_type in ElemType.get_list_elem_type(2) + ElemType.get_list_elem_type(3):
        with subtests.test(
            "shares the force between the nodes", elem_type=str(elem_type)
        ):
            run = box_simu(elem_type)
            nodes = run.mesh.get_nodes_where(lambda x, y, z: x == 2)

            run.add_point_load(nodes, [-7.0], ["y"])

            assert rel_error(box_simu.total(run, "y"), -7.0) < 1e-12
            assert rel_error(run.get_bc_values_neumann(), -7.0 / nodes.size) < 1e-12


def test__Simu_add_line_load(box_simu, subtests):
    """On the edges of a 2D mesh."""
    cases = {
        "constant": (5.0, 5.0 * 1.0),
        "function": (lambda x, y, z: 3 * y, 3 * 1.0**2 / 2),
    }
    for elem_type in ElemType.get_list_elem_type(2):
        run = box_simu(elem_type)
        nodes = run.mesh.get_nodes_where(lambda x, y, z: x == 2)
        for name, (value, total) in cases.items():
            with subtests.test(
                "sums to the load times the length",
                elem_type=str(elem_type),
                value=name,
            ):
                run.reset_bc()

                run.add_line_load(nodes, [value], ["y"])

                assert rel_error(box_simu.total(run, "y"), total) < 1e-12

    with subtests.test("interpolates nodal values"):
        # y at the nodes, integrated along the edge: H²/2
        run = box_simu(ElemType.QUAD8)
        nodes = run.mesh.get_nodes_where(lambda x, y, z: x == 2)

        run.add_line_load(nodes, [run.mesh.coord[nodes, 1]], ["y"])

        assert rel_error(box_simu.total(run, "y"), 1.0**2 / 2) < 1e-12

    with subtests.test("integrates on the space of the field, P2 on TETRA4 is TETRA10"):
        F, F_iso = box_simu.p2_pair(
            lambda x, y, z: (x == 2) & (y == 2),
            lambda s, n: s.add_line_load(n, [3.0], ["x"]),
        )

        assert np.abs(F_iso).max() > 0
        assert rel_error(F, F_iso) < 1e-12


def test__Simu_add_surface_load(elastic_of, box_simu, monkeypatch, subtests):
    def is_right(x, y, z):
        return x == 2

    for elem_type in ElemType.get_list_elem_type(2) + ElemType.get_list_elem_type(3):
        with subtests.test(
            "sums to the pressure times the area", elem_type=str(elem_type)
        ):
            run = box_simu(elem_type)
            nodes = run.mesh.get_nodes_where(is_right)

            run.add_surface_load(nodes, [4.0], ["x"])

            assert (
                rel_error(box_simu.total(run, "x"), 4.0 * 1.0 * box_simu.depth(run))
                < 1e-12
            )

    with subtests.test("on a given field is on the default one"):
        given, default = (elastic_of(ElemType.QUAD4, num_cells=2) for _ in range(2))
        nodes = given.mesh.get_nodes_where(is_right)

        given.add_surface_load(nodes, [3.0], ["y"], field=given.field)
        default.add_surface_load(nodes, [3.0], ["y"])

        F = default.get_bc_vector_neumann()
        assert np.abs(F).max() > 0
        assert rel_error(given.get_bc_vector_neumann(), F) < 1e-14

    with subtests.test("integrates on the space of the field, P2 on TETRA4 is TETRA10"):
        for name, value in (("constant", 2.0), ("function", lambda x, y, z: y * z)):
            F, F_iso = box_simu.p2_pair(
                is_right, lambda s, n, v=value: s.add_surface_load(n, [v], ["y"])
            )

            assert np.abs(F_iso).max() > 0, name
            assert rel_error(F, F_iso) < 1e-12, name

    with subtests.test("a node-wise load is interpolated onto the points of the space"):
        # linear in y: the mid-edge values on TETRA10's nodes are the means of its vertices'
        F, F_iso = box_simu.p2_pair(
            is_right,
            lambda s, n: s.add_surface_load(n, [1 + s.mesh.coord[n, 1]], ["y"]),
        )

        assert rel_error(F, F_iso) < 1e-12

    with subtests.test("a uniform load on P2 triangles sits on the mid-edge points"):
        run = elastic_of(ElemType.TETRA4, num_cells=2, order=2)
        nodes_right = run.mesh.get_nodes_where(is_right)

        run.add_surface_load(nodes_right, [2.0], ["y"])

        F = box_simu.load_vector(run).reshape(-1, 3)
        nn = run.mesh.num_nodes
        assert np.abs(F[nodes_right, 1]).max() < 1e-14
        assert F[nn:, 1].sum() == pytest.approx(2.0 * 4.0)

    with subtests.test("a rank holding no element of the selection adds nothing"):
        run = elastic_of(ElemType.TETRA4, num_cells=2, order=2)
        group_elem = run.mesh.get_list_group_elem(2)[0]
        # one vertex: selected on this rank, no complete face over it
        nodes = group_elem.connect[0, :1]
        _mpi = importlib.import_module("easyfea.utilities.mpi")
        monkeypatch.setattr(_mpi, "SIZE", 2)

        run.add_surface_load(nodes, [2.0], ["y"])

        assert run.get_bc_dofs_neumann(run.field).size == 0
        monkeypatch.undo()

    with subtests.test("P1 on a straight TETRA10 is the TETRA4"):
        run = elastic_of(ElemType.TETRA10, num_cells=2, order=1)
        iso = elastic_of(ElemType.TETRA4, num_cells=2)
        run.add_surface_load(run.mesh.get_nodes_where(is_right), [2.0], ["y"])
        iso.add_surface_load(iso.mesh.get_nodes_where(is_right), [2.0], ["y"])
        coord = run.mesh._get_function_space(run.field).get_mesh().coord
        rows = nearest_rows(coord, iso.mesh.coord)
        dofs = node_dofs(rows, run.get_num_dofs_per_node())

        F = box_simu.load_vector(run)
        F_iso = box_simu.load_vector(iso)[dofs]

        assert rel_error(F, F_iso) < 1e-12


def test__Simu_add_pressure_load(
    box_simu, elastic_of, custom, construct_mesh, subtests
):
    for elem_type in ElemType.get_list_elem_type(2) + ElemType.get_list_elem_type(3):
        with subtests.test(
            "sums to the pressure times the area along the normal",
            elem_type=str(elem_type),
        ):
            run = box_simu(elem_type)
            nodes = run.mesh.get_nodes_where(lambda x, y, z: x == 2)
            area = 1.0 * box_simu.depth(run)

            run.add_pressure_load(nodes, 4.0)

            assert rel_error(abs(box_simu.total(run, "x")), 4.0 * area) < 1e-12
            assert abs(box_simu.total(run, "y")) < 1e-12 * area

    with subtests.test("known bug: pushes the other way in 2D and 3D"):
        # pressure follows the boundary elements' own normals: inward on a counterclockwise 2D contour, outward on 3D faces; if this fails, the two agree and the bug is fixed: see Hub EasyFEA/01_ideas/pressure-sign/README.md
        plate, block = box_simu(ElemType.QUAD4), box_simu(ElemType.HEXA8)

        for run in (plate, block):
            nodes = run.mesh.get_nodes_where(lambda x, y, z: x == 2)
            run.add_pressure_load(nodes, 1.0)

        assert np.sign(box_simu.total(plate, "x")) != np.sign(
            box_simu.total(block, "x")
        )

    with subtests.test("ignores a zero pressure and a 1D simulation"):
        run = elastic_of(ElemType.QUAD4)
        bar = custom(construct_mesh(ElemType.SEG2, num_cells=3), [Field(U, 1)], [])

        run.add_pressure_load(run.mesh.nodes, 0.0)
        bar.add_pressure_load(bar.mesh.nodes, 1.0)

        assert run.list_bc_neumann == bar.list_bc_neumann == []

    with subtests.test("on a selection of the space is on the geometry"):
        run = elastic_of(ElemType.TETRA4, num_cells=2, order=2)
        nodes = run.mesh.get_nodes_where(lambda x, y, z: x == 2)
        nodes_space = run.mesh.get_nodes_where(lambda x, y, z: x == 2, field=run.field)
        assert nodes_space.size > nodes.size

        run.add_pressure_load(nodes, 2.0)
        F = box_simu.load_vector(run)
        run.reset_bc()
        run.add_pressure_load(nodes_space, 2.0)

        assert np.abs(box_simu.load_vector(run) - F).max() < 1e-14

    with subtests.test("integrates on the space of the field, P2 on TETRA4 is TETRA10"):
        F, F_iso = box_simu.p2_pair(
            lambda x, y, z: x == 2, lambda s, n: s.add_pressure_load(n, 0.5)
        )

        assert np.abs(F_iso).max() > 0
        assert rel_error(F, F_iso) < 1e-12


def test__Simu_add_volume_load(box_simu, subtests):
    for elem_type in ElemType.get_list_elem_type(2) + ElemType.get_list_elem_type(3):
        with subtests.test(
            "sums to the force times the volume", elem_type=str(elem_type)
        ):
            run = box_simu(elem_type)
            volume = 2.0 * 1.0 * box_simu.depth(run)

            run.add_volume_load(run.mesh.nodes, [-2.0], ["y"])

            assert rel_error(box_simu.total(run, "y"), -2.0 * volume) < 1e-12

    with subtests.test("integrates on the space of the field, P2 on TETRA4 is TETRA10"):
        F, F_iso = box_simu.p2_pair(
            lambda x, y, z: x >= 0,
            lambda s, n: s.add_volume_load(n, [lambda x, y, z: 1 + x * y], ["z"]),
        )

        assert np.abs(F_iso).max() > 0
        assert rel_error(F, F_iso) < 1e-12


def test__Simu__get_list_group_elem(simu, stokes, subtests):
    with subtests.test("is the mesh's groups for an isoparametric field"):
        groups = simu._get_list_group_elem()

        assert [group.elem_type for group in groups] == [ElemType.QUAD4]
        assert groups[0].num_elements == simu.mesh.num_elements

    with subtests.test("is the groups of each field's space"):
        assert [g.elem_type for g in stokes._get_list_group_elem(U)] == [ElemType.TRI6]
        assert [g.elem_type for g in stokes._get_list_group_elem(P)] == [ElemType.TRI3]

    with subtests.test("is the simulation's field by default"):
        assert [g.elem_type for g in stokes._get_list_group_elem()] == [ElemType.TRI6]


def test__Simu__get_node_values(simu, stokes, inject, subtests):
    with subtests.test("is the current components of an isoparametric field"):
        inject(simu)

        assert np.array_equal(simu._get_node_values(), simu._get_u(simu.field))

    with subtests.test("is the values given, indexed by node id"):
        values = np.arange(2 * simu.mesh.num_nodes, dtype=float)

        assert np.array_equal(simu._get_node_values(simu.field, values), values)

    with subtests.test("holds 0 on the nodes a lower order field has no dof on"):
        space = stokes._get_function_space(P)
        values = 1.0 + np.arange(space.num_nodes)

        node_values = stokes._get_node_values(P, values)

        assert node_values.shape == (stokes.mesh.num_nodes,)
        assert np.count_nonzero(node_values) == values.size
        assert node_values.sum() == values.sum()


def test__Simu__get_results_scalars(simu, subtests):
    with subtests.test("is the scalars of the last saved iteration"):
        simu._iter_record(num_newton_iterations=3)
        simu.save_iter()
        simu._iter_record(num_newton_iterations=5)
        simu.save_iter()

        assert simu._get_results_scalars()["num_newton_iterations"] == 5
        assert simu._get_results_scalars()["index_mesh"] == 0

    with subtests.test("reads the iteration asked"):
        assert simu._get_results_scalars(0)["num_newton_iterations"] == 3

    with subtests.test("is a copy"):
        simu._get_results_scalars(0)["num_newton_iterations"] = 99

        assert simu._get_results_scalars(0)["num_newton_iterations"] == 3

    with subtests.test("is held by the saved iterations only"):
        with pytest.raises(Exception):
            simu._get_results_scalars(5)


def test__Simu__iter_visit(simu, inject, subtests):
    inject(simu, 1.0)
    simu.save_iter()
    inject(simu, 2.0)
    now = simu.displacement.copy()
    problem = simu._Simu__get_problem()

    with subtests.test("lets set_iter read a saved iteration inside"):
        with simu._iter_visit():
            simu.set_iter(0)

            assert rel_error(simu.displacement, now / 2) < 1e-14

    with subtests.test("puts the simulation back on exit"):
        assert np.array_equal(simu.displacement, now)
        assert simu._Simu__get_problem() is problem

    with subtests.test("starts with no problem"):
        with simu._iter_visit():
            assert simu._Simu__get_problem() is not problem

    with subtests.test("puts the simulation back when the visit raises"):
        with pytest.raises(RuntimeError, match="visit"):
            with simu._iter_visit():
                simu.set_iter(0)
                raise RuntimeError("visit")

        assert np.array_equal(simu.displacement, now)


def test__Simu__get_component_name(simu, subtests):
    with subtests.test("is the role then the unknown"):
        assert simu._get_component_name(simu.field, "u", "x") == "ux"
        assert simu._get_component_name(simu.field, "v", "y") == "vy"
        assert simu._get_component_name(simu.field, "a", "z") == "az"

    with subtests.test("names the components a result lists"):
        simu.set_solver_hyperbolic_algorithm(0.1)
        results = simu.get_results_available()

        for role in "uva":
            for unknown in simu.get_field_components():
                name = simu._get_component_name(simu.field, role, unknown)
                assert name in results


def test__Simu__get_result(simu, stokes, poisson, subtests):
    rng = np.random.default_rng(0)
    nn = stokes.mesh.num_nodes
    u = rng.standard_normal(2 * nn)
    stokes._set_dofs_values((U, P), np.concatenate([u, 1 + np.arange(9.0)]))

    with subtests.test("is the dof field of a scalar field"):
        n_poisson = poisson.mesh.num_nodes
        poisson._set_dofs_values(poisson.field, np.arange(float(n_poisson)))

        assert np.array_equal(poisson._get_result("u"), np.arange(float(n_poisson)))

    with subtests.test("is the dof field of a vector field, one row per node"):
        assert np.array_equal(stokes._get_result("U"), u)

    with subtests.test("is a component of the field"):
        values = u.reshape(-1, 2)

        assert np.array_equal(stokes._get_result("Ux"), values[:, 0])
        assert np.array_equal(stokes._get_result("Uy"), values[:, 1])

    with subtests.test("is the norm of the field"):
        assert (
            rel_error(
                stokes._get_result("U_norm"), np.linalg.norm(u.reshape(-1, 2), axis=1)
            )
            < 1e-14
        )

    with subtests.test("is the average on each element at the elements"):
        values_e = stokes._get_result("Ux", at_nodes=False)

        expected = stokes._get_results_from_nodes(u.reshape(-1, 2)[:, 0], False)
        assert values_e.shape == (stokes.mesh.num_elements,)
        assert np.array_equal(values_e, expected)

    with subtests.test("is the displacement matrix"):
        matrix = stokes._get_result("displacement_matrix")

        assert np.array_equal(matrix, stokes.get_results_displacement_matrix())
        assert matrix.shape == (nn, 3)

    with subtests.test("refuses a result it does not compute"):
        with pytest.raises(NotImplementedError, match="does not compute"):
            poisson._get_result("nothing")

    with subtests.test("is the one get_result checks and reads"):
        assert np.array_equal(stokes.get_result("Uy"), stokes._get_result("Uy"))


def test__Simu__get_u(simu, stokes, subtests):
    rng = np.random.default_rng(0)
    n = 2 * simu.mesh.num_nodes

    with subtests.test("is zero before any step"):
        assert not simu._get_u(simu.field).any()

    with subtests.test("is the dof values of a field"):
        u, v, a = rng.standard_normal((3, n))
        simu._set_dofs_values(simu.field, u, v, a)

        assert np.array_equal(simu._get_u(simu.field), u)

    with subtests.test("is a copy"):
        simu._get_u(simu.field)[:] = 0.0

        assert np.array_equal(simu._get_u(simu.field), u)

    with subtests.test("is the fields end to end"):
        nu, npress = 2 * stokes.mesh.num_nodes, 9
        values = rng.standard_normal(nu + npress)
        stokes._set_dofs_values((U, P), values)

        assert np.array_equal(stokes._get_u((U, P)), values)
        assert np.array_equal(stokes._get_u(U), values[:nu])
        assert np.array_equal(stokes._get_u(P), values[nu:])


def test__Simu__get_v(simu, stokes, subtests):
    rng = np.random.default_rng(1)
    n = 2 * simu.mesh.num_nodes

    with subtests.test("is zero before any step"):
        assert not simu._get_v(simu.field).any()

    with subtests.test("is the speeds of a field"):
        u, v, a = rng.standard_normal((3, n))
        simu._set_dofs_values(simu.field, u, v, a)

        assert np.array_equal(simu._get_v(simu.field), v)

    with subtests.test("is a copy"):
        simu._get_v(simu.field)[:] = 0.0

        assert np.array_equal(simu._get_v(simu.field), v)

    with subtests.test("is the fields end to end"):
        nu, npress = 2 * stokes.mesh.num_nodes, 9
        u, v = rng.standard_normal((2, nu + npress))
        stokes._set_dofs_values((U, P), u, v)

        assert np.array_equal(stokes._get_v((U, P)), v)
        assert np.array_equal(stokes._get_v(P), v[nu:])


def test__Simu__get_a(simu, stokes, subtests):
    rng = np.random.default_rng(2)
    n = 2 * simu.mesh.num_nodes

    with subtests.test("is zero before any step"):
        assert not simu._get_a(simu.field).any()

    with subtests.test("is the accelerations of a field"):
        u, v, a = rng.standard_normal((3, n))
        simu._set_dofs_values(simu.field, u, v, a)

        assert np.array_equal(simu._get_a(simu.field), a)

    with subtests.test("is a copy"):
        simu._get_a(simu.field)[:] = 0.0

        assert np.array_equal(simu._get_a(simu.field), a)

    with subtests.test("is the fields end to end"):
        nu, npress = 2 * stokes.mesh.num_nodes, 9
        u, a = rng.standard_normal((2, nu + npress))
        stokes._set_dofs_values((U, P), u, a=a)

        assert np.array_equal(stokes._get_a((U, P)), a)
        assert np.array_equal(stokes._get_a(U), a[:nu])


def test__Simu__get_committed_load(simu, stokes, subtests):
    rng = np.random.default_rng(3)
    n = 2 * simu.mesh.num_nodes

    with subtests.test("is unknown before any step"):
        assert simu._get_committed_load(simu.field) is None

    with subtests.test("is the load the values were solved under"):
        u, load = rng.standard_normal((2, n))
        simu._set_dofs_values(simu.field, u, load=load)

        assert np.array_equal(simu._get_committed_load(simu.field), load)

    with subtests.test("is a copy"):
        simu._get_committed_load(simu.field)[:] = 0.0

        assert np.array_equal(simu._get_committed_load(simu.field), load)

    with subtests.test("is unknown again once the values are set without it"):
        simu._set_dofs_values(simu.field, u)

        assert simu._get_committed_load(simu.field) is None

    with subtests.test("is the fields end to end"):
        size = 2 * stokes.mesh.num_nodes + 9
        u, load = rng.standard_normal((2, size))
        stokes._set_dofs_values((U, P), u, load=load)

        assert np.array_equal(stokes._get_committed_load((U, P)), load)
        assert np.array_equal(stokes._get_committed_load(P), load[-9:])


def test__Simu__assemble_ranks(rank_pieces, subtests):
    material = models.mechanics.elastic.Isotropic(E, v)
    simus = [simulations.mechanics.Elastic(piece, material) for piece in rank_pieces(2)]
    for simu in simus:
        space = simu.mesh._get_function_space()
        u = simu.mesh.coord[:, :2].copy()
        # a rank holds the values of the rows it owns
        u[space._dof_owners != space.rank] = np.nan
        simu._set_dofs_values(simu.field, u.ravel())
    pieces = [simu.mesh for simu in simus]
    whole = simus[0]

    whole._assemble_ranks(simus)

    with subtests.test("turns the first simulation whole and serial"):
        assert whole.is_gathered and not whole.mesh.is_partitioned
        assert whole.mesh.num_nodes > max(piece.num_nodes for piece in pieces)

    with subtests.test("places each rank's owned values at the global nodes"):
        u = whole.displacement.reshape(-1, 2)

        assert not np.isnan(u).any()
        assert np.allclose(u, whole.mesh.coord[:, :2])


def test__Simu__update(simu, stokes, subtests):
    simu.assemble()
    assert not simu.needs_update

    with subtests.test("a model event needs an update"):
        simu._update(simu.material, Event.MODEL_MODIFIED)

        assert simu.needs_update

    with subtests.test("a mesh event forgets the problems built on the mesh"):
        problem = simu._Simu__get_problem()

        simu._update(simu.mesh, Event.MESH_MODIFIED)

        assert simu._Simu__get_problem() is not problem

    with subtests.test("raises on an unhandled event"):
        with pytest.raises(NotImplementedError, match="Elastic.*SIMULATION_MODIFIED"):
            simu._update(simu.material, Event.SIMULATION_MODIFIED)

    with subtests.test("is told by the mesh and the model it observes"):
        simu.assemble()
        assert not simu.needs_update

        simu.material.E = 70e3

        assert simu.needs_update


def test__Simu_request_update(simu, phasefield, subtests):
    with subtests.test("stales every problem by default"):
        simu.assemble()
        assert not simu.needs_update

        simu.request_update()

        assert simu.needs_update

    with subtests.test("stales the problems sharing a field with it"):
        pf = phasefield
        U_, D_ = pf.fields
        pf.assemble(U_)
        pf.assemble(D_)
        problems = {pt: pf._Simu__get_problem(pt) for pt in (U_, D_)}
        assert not problems[U_].needs_update and not problems[D_].needs_update

        pf.request_update(D_)

        assert problems[D_].needs_update and not problems[U_].needs_update

    with subtests.test("accepts a tuple of fields"):
        pf.assemble(U_)
        pf.assemble(D_)

        pf.request_update((U_, D_))

        assert problems[D_].needs_update and problems[U_].needs_update

    with subtests.test("makes the next assembly integrate again"):
        simu.assemble()
        problem = simu._Simu__get_problem()
        contributions = problem.get_contributions()

        simu.request_update()

        assert problem.get_contributions() is not contributions


def test__Simu_needs_update(simu, phasefield, subtests):
    with subtests.test("is true before any assembly"):
        assert simu.needs_update

    with subtests.test("is false once assembled"):
        simu.assemble()

        assert not simu.needs_update

    with subtests.test("is true once its material changes"):
        simu.material.E = 70e3

        assert simu.needs_update

    with subtests.test("is true when one problem is stale"):
        phasefield.assemble(phasefield.fields[0])

        assert phasefield.needs_update


def test__Simu__get_list_contribution(stokes, subtests):
    committed = stokes._get_committed_trial_values()

    with subtests.test("integrates each term of the fields"):
        contributions = stokes._get_list_contribution((U, P), committed)

        assert len(contributions) == 3
        assert {c.slot for c in contributions} == {"K"}
        assert {c.block for c in contributions} == {(U, U), (U, P), (P, U)}

    with subtests.test("refuses a block coupling to a field left out"):
        with pytest.raises(ValueError, match=r"couples to P.*assemble \(U, P\)"):
            stokes._get_list_contribution((U,), committed)

    with subtests.test("refuses a field no term fills"):
        with pytest.raises(ValueError, match=r"No term fills P.*assemble \(U, P\)"):
            stokes._get_list_contribution((P,), committed)


def test__Simu__set_solver(simu, stokes, monkeypatch, subtests):
    pt = simu.field

    with subtests.test("sets the solver of one problem"):
        simu._set_solver(SolverType.CG, pt)

        assert simu._Simu__get_solver(pt) == SolverType.CG
        assert simu.solver == SolverType.SCIPY

    with subtests.test("takes the fields of a monolithic problem"):
        stokes._set_solver(SolverType.CG, (U, P))

        assert stokes._Simu__get_solver((U, P)) == SolverType.CG
        assert stokes._Simu__get_solver(U) == stokes._Simu__get_solver((U,))

    with subtests.test("None gives the problem back the simulation's solver"):
        simu._set_solver(None, pt)

        assert simu._Simu__get_solver(pt) == simu.solver

    with subtests.test("frees the kept solver of a problem leaving petsc"):
        problem = simu._Simu__get_problem()
        freed = []
        monkeypatch.setattr(problem, "free", lambda: freed.append(1))

        simu._set_solver(SolverType.PETSC, pt)
        assert freed == []

        simu._set_solver(SolverType.SCIPY, pt)
        assert freed == [1]


def test__Simu__set_solver_time_scheme(simu, hyperelastic, subtests):
    with subtests.test("sets the time scheme"):
        scheme = time_schemes.Parabolic(0.1)

        simu._set_solver_time_scheme(scheme)

        assert simu.time_scheme is scheme

    with subtests.test("refuses what is not a time scheme"):
        with pytest.raises(TypeError, match="not a _TimeScheme"):
            simu._set_solver_time_scheme("newmark")  # type: ignore [arg-type]

        assert simu.time_scheme is scheme

    with subtests.test("refuses a scheme not solving for u when nonlinear"):
        assert hyperelastic.is_nonlinear

        with pytest.raises(AssertionError, match="only for linear"):
            hyperelastic._set_solver_time_scheme(hyperbolic.EulerExplicit(0.1))

        assert hyperelastic.time_scheme == time_schemes.Elliptic()

    with subtests.test("accepts one solving for u when nonlinear"):
        hyperelastic._set_solver_time_scheme(hyperbolic.Newmark(0.1))

        assert hyperelastic.time_scheme == hyperbolic.Newmark(0.1)


def test__Simu__get_committed_trial_values(simu, stokes, subtests):
    rng = np.random.default_rng(4)

    with subtests.test("is the committed u of each field when elliptic"):
        nu = 2 * stokes.mesh.num_nodes
        values = rng.standard_normal(nu + 9)
        stokes._set_dofs_values((U, P), values)

        trial = stokes._get_committed_trial_values()

        assert set(trial) == {U, P}
        assert np.array_equal(trial[U], values[:nu])
        assert np.array_equal(trial[P], values[nu:])

    with subtests.test("is what the time scheme solves for"):
        simu.set_solver_hyperbolic_algorithm(0.1, hyperbolic.EulerExplicit)
        u, v, a = rng.standard_normal((3, 2 * simu.mesh.num_nodes))
        simu._set_dofs_values(simu.field, u, v, a)

        trial = simu._get_committed_trial_values()

        assert list(trial) == [simu.field]
        assert np.array_equal(trial[simu.field], a)


def test__Simu__get_solver_nonlinear_strategy(simu, stokes, recording_newton, subtests):
    with subtests.test("is None when linear"):
        assert simu._get_solver_nonlinear_strategy() is None
        assert simu._get_solver_nonlinear_strategy(simu.field) is None

    with subtests.test("is the strategy of the monolithic problem"):
        stokes.set_solver_nonlinear_strategy(recording_newton)

        assert stokes._get_solver_nonlinear_strategy() is recording_newton
        assert stokes._get_solver_nonlinear_strategy((U, P)) is recording_newton

    with subtests.test("holds one field of a monolithic problem"):
        assert stokes._get_solver_nonlinear_strategy(P) is recording_newton

    with subtests.test("is None again once set so"):
        stokes.set_solver_nonlinear_strategy(None)

        assert stokes._get_solver_nonlinear_strategy() is None

    with subtests.test("refuses a problem the simulation has not"):
        with pytest.raises(ValueError, match="not a field"):
            simu._get_solver_nonlinear_strategy(P)


def test__Simu__state(simu, subtests):
    n = 2 * simu.mesh.num_nodes
    u, v, a = np.random.default_rng(5).standard_normal((3, n))

    with subtests.test("holds the dof values of the simulation"):
        simu._set_dofs_values(simu.field, u, v, a)

        for role, values in zip("uva", (u, v, a)):
            stored = simu._state.get_dofs_values(role, simu.field)
            assert np.array_equal(stored, values)

    with subtests.test("is rebound on a change, never written in place"):
        before = simu._state

        simu._set_dofs_values(simu.field, 2 * u)

        assert simu._state is not before
        assert np.array_equal(before.get_dofs_values("u", simu.field), u)

    with subtests.test("holds the record of the last solve"):
        simu._iter_record(num_newton_iterations=2)

        assert simu._state.dict_iter_record == {"num_newton_iterations": 2}


def test__Simu__external_names(simu, externals, subtests):
    with subtests.test("is none by default"):
        assert simu._external_names == ()

    with subtests.test("is the variables a simulation reads"):
        assert externals._external_names == ("T",)


def test__Simu_external(simu, externals, subtests):
    nn = externals.mesh.num_nodes

    with subtests.test("is empty before anything is set"):
        assert externals.external == {}
        assert simu.external == {}

    with subtests.test("is the nodal variables set for the next solves"):
        externals.set_external(T=np.arange(float(nn)))

        assert list(externals.external) == ["T"]
        assert np.array_equal(externals.external["T"], np.arange(float(nn)))

    with subtests.test("is a copy"):
        externals.external["T"][:] = -1.0

        assert np.array_equal(externals.external["T"], np.arange(float(nn)))


def test__Simu_set_external(simu, externals, subtests):
    nn = externals.mesh.num_nodes

    with subtests.test("spreads a scalar over the nodes"):
        externals.set_external(T=20.0)

        assert np.array_equal(externals.external["T"], np.full(nn, 20.0))

    with subtests.test("copies a nodal field"):
        field = np.linspace(0.0, 1.0, nn)

        externals.set_external(T=field)
        field[:] = 0.0

        assert np.array_equal(externals.external["T"], np.linspace(0.0, 1.0, nn))

    with subtests.test("refuses a variable the simulation does not read"):
        with pytest.raises(AssertionError, match="reads no 'P'"):
            externals.set_external(P=1.0)
        with pytest.raises(AssertionError, match="reads no 'T'"):
            simu.set_external(T=1.0)

    with subtests.test("refuses a field of another size"):
        with pytest.raises(AssertionError, match="scalar or a"):
            externals.set_external(T=np.ones(nn + 1))

    with subtests.test("leaves the solved variables to the next commit"):
        externals._commit_internal_and_external_states()
        externals.set_external(T=5.0)

        solved = externals._state.get_solved_externals(("T",))["T"]

        assert np.array_equal(solved, np.linspace(0.0, 1.0, nn))


def test__Simu__iter_record(simu, subtests):
    with subtests.test("replaces the entries the next iteration stores"):
        simu._iter_record(num_newton_iterations=1, time_iter=0.5)
        simu._iter_record(num_newton_iterations=2)

        assert simu._state.dict_iter_record == {"num_newton_iterations": 2}

    with subtests.test("is saved with the iteration"):
        simu.save_iter()
        simu._iter_record(num_newton_iterations=7)
        simu.save_iter()

        assert simu._get_dict_results(0)["num_newton_iterations"] == 2
        assert simu._get_dict_results(1)["num_newton_iterations"] == 7

    with subtests.test("is restored by set_iter"):
        simu.set_iter(0)

        assert simu._state.dict_iter_record == {"num_newton_iterations": 2}


def test__Simu__compute_trial_internals(simu, poisson, subtests):
    with subtests.test("is none by default"):
        assert poisson._compute_trial_internals() == {}
        assert simu._compute_trial_internals() == {}


def test__Simu__commit_internal_and_external_states(externals, subtests):
    nn = externals.mesh.num_nodes

    with subtests.test("refuses a variable never committed"):
        with pytest.raises(AssertionError, match="set_external"):
            externals._state.get_solved_externals(("T",))

    with subtests.test("makes the external variables set the committed ones"):
        externals.set_external(T=np.arange(float(nn)))

        externals._commit_internal_and_external_states()

        solved = externals._state.get_solved_externals(("T",))["T"]
        assert np.array_equal(solved, np.arange(float(nn)))

    with subtests.test("keeps the committed ones until the next commit"):
        externals.set_external(T=1.0)

        solved = externals._state.get_solved_externals(("T",))["T"]
        assert np.array_equal(solved, np.arange(float(nn)))

        externals._commit_internal_and_external_states()

        solved = externals._state.get_solved_externals(("T",))["T"]
        assert np.array_equal(solved, np.ones(nn))

    with subtests.test("has no internal variable to commit by default"):
        assert externals._state.dict_internals == {}


def test__Simu__solve_field_names(simu, subtests):
    exact = bar_displacement(simu.mesh.coord, L, UD, v, 2).ravel()
    pt = simu.field

    with subtests.test("solves the problem and sets its dof values"):
        u = simu._solve_field_names(pt)

        assert rel_error(u, exact) < 1e-10
        assert np.array_equal(simu._get_u(pt), u)

    with subtests.test("sets the speed and acceleration of the time scheme"):
        scheme = hyperbolic.Newmark(DT)
        simu.set_solver_hyperbolic_algorithm(DT, hyperbolic.Newmark)
        simu._set_dofs_values(pt, np.zeros_like(exact))

        u = simu._solve_field_names(pt)

        _, v_tnp1, a_tnp1 = scheme.evaluate_tnp1(u, 0.0, 0.0, 0.0)
        assert np.array_equal(simu._get_u(pt), u)
        assert rel_error(simu._get_v(pt), v_tnp1) < 1e-12
        assert rel_error(simu._get_a(pt), a_tnp1) < 1e-12


def test__Simu__get_committed_unknown(simu, stokes, subtests):
    rng = np.random.default_rng(6)
    pt = simu.field
    u, v, a = rng.standard_normal((3, 2 * simu.mesh.num_nodes))
    simu._set_dofs_values(pt, u, v, a)

    with subtests.test("is u when elliptic"):
        assert np.array_equal(simu._get_committed_unknown(pt), u)

    with subtests.test("is a copy"):
        simu._get_committed_unknown(pt)[:] = 0.0

        assert np.array_equal(simu._get_committed_unknown(pt), u)

    with subtests.test("is a when the scheme solves for a"):
        simu.set_solver_hyperbolic_algorithm(0.1, hyperbolic.EulerExplicit)

        assert np.array_equal(simu._get_committed_unknown(pt), a)

    with subtests.test("is the fields end to end"):
        nu = 2 * stokes.mesh.num_nodes
        values = rng.standard_normal(nu + 9)
        stokes._set_dofs_values((U, P), values)

        assert np.array_equal(stokes._get_committed_unknown((U, P)), values)
        assert np.array_equal(stokes._get_committed_unknown(P), values[nu:])


def test__Simu__get_solver_load(simu, stokes, subtests):
    n = 2 * simu.mesh.num_nodes

    with subtests.test("is zero of the problem's size without a load"):
        assert simu._get_solver_load().shape == (n,)
        assert not simu._get_solver_load().any()

    with subtests.test("is the Neumann load of the problem"):
        nodes = simu.mesh.get_nodes_where(lambda x, y, z: x == L)
        simu.add_point_load(nodes, [5.0], ["y"])

        load = simu._get_solver_load()

        # 5 over the edge of height H
        assert load[1::2].sum() == pytest.approx(5.0 * H)
        assert not load[0::2].any()
        assert np.array_equal(load, simu._Simu__get_problem().get_load())

    with subtests.test("is of the monolithic problem's size"):
        size = 2 * stokes.mesh.num_nodes + 9

        assert stokes._get_solver_load().shape == (size,)
        assert stokes._get_solver_load((U, P)).shape == (size,)
        assert stokes._get_solver_load(P).shape == (size,)

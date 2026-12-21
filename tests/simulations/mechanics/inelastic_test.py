# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""simulations.mechanics.Inelastic, driven by behaviors written on the contract. Skipped whole when jax is absent."""

import numpy as np
import pytest

from easyfea import ElemType, models, simulations
from easyfea.fem import MatrixType
from easyfea.solvers import Newton
from easyfea.models.mechanics import inelastic
from easyfea.models.mechanics.elastic import Isotropic
from easyfea.utilities import mpi

from tests import _ranks
from tests._checks import nearest_rows, rel_error
from tests.simulations.mechanics._checks import (
    STRAIN_NAMES,
    STRESS_NAMES,
    affine_u,
    assert_same_results,
    component,
    result_e,
)

pytest.importorskip("jax")

E, nu = 210000.0, 0.3
ELASTIC = Isotropic(E=E, v=nu)
G, TAU, DT = [0.3, 0.2], [1.0, 10.0], 0.5
SIGMA_Y, HM = 250.0, 2000.0
PULL = 1 / 120
"""Strain of a pull that takes a bar past the plastic yield strain."""
ALPHA = 1e-5


@pytest.mark.mpi(serial=True)
def test_Inelastic(
    plastic,
    make_inelastic,
    make_elastic,
    linear_behavior,
    commit_step,
    construct_mesh,
    relaxed_plate,
    tmp_path,
    subtests,
):
    if mpi.SIZE > 1:
        with subtests.test("solves over the ranks like the serial run"):
            _ranks.check_solve("inelastic")
            _ranks.check_gather("inelastic")
            _ranks.check_ghost_rows("inelastic")
        return

    plate = construct_mesh(ElemType.QUAD4, num_cells=(4, 1))
    relaxed = relaxed_plate()

    with subtests.test("rejects a model that is not a behavior"):
        with pytest.raises(TypeError, match="_Behavior"):
            make_inelastic(plate, Isotropic())

    with subtests.test("holds the given behavior"):
        behavior = plastic()

        assert make_inelastic(plate, behavior).material is behavior

    with subtests.test("survives save and load_simu"):
        relaxed.save(str(tmp_path))

        loaded = simulations.load_simu(str(tmp_path))
        for simu in (loaded, relaxed):
            commit_step(simu, PULL, save=True)

        for result in ("Sxx", "Sxy"):
            assert np.allclose(
                loaded.get_result(result), relaxed.get_result(result), rtol=1e-12
            )

    for name, mesh in (("a finer mesh", (8, 1)), ("another element type", None)):
        with subtests.test(
            "the internal variables are reset by a mesh change", new=name
        ):
            if mesh is None:
                new_mesh = construct_mesh(ElemType.TRI3, num_cells=(4, 1))
            else:
                new_mesh = construct_mesh(ElemType.QUAD4, num_cells=mesh)
            elastic = Isotropic(E=E, v=nu)
            fresh = make_inelastic(new_mesh, plastic(elastic))
            commit_step(fresh, PULL)
            simu = make_inelastic(plate, plastic(elastic))
            commit_step(simu, PULL)

            simu.mesh = new_mesh
            commit_step(simu, PULL)

            assert np.allclose(
                simu.get_result("p", at_nodes=False),
                fresh.get_result("p", at_nodes=False),
                rtol=1e-12,
            )

    with subtests.test("the internal variables are reset by setting the same mesh"):
        simu = make_inelastic(plate, plastic(Isotropic(E=E, v=nu)))
        commit_step(simu, PULL / 2)
        p = simu.get_result("p", at_nodes=False)

        simu.mesh = simu.mesh

        assert not simu._state.dict_internals
        assert np.all(simu.get_result("p", at_nodes=False) == 0)
        commit_step(simu, PULL / 2)
        assert p.max() > 0
        assert np.allclose(simu.get_result("p", at_nodes=False), p, rtol=1e-12)


def test_Inelastic_dt(
    make_inelastic, plate, block, commit_step, linear_behavior, subtests
):
    with subtests.test("is zero until set and never negative"):
        simu = make_inelastic(plate, linear_behavior(Isotropic(E=E, v=nu)))
        assert simu.dt == 0.0

        simu.dt = DT

        assert simu.dt == DT
        with pytest.raises(AssertionError, match="dt"):
            simu.dt = -1.0

    with subtests.test("relaxes a Maxwell behavior by one scalar"):
        # every branch carries a fraction of the same C, so the field scales by r(n) at held displacement
        nstep = 3
        g, tau = np.array(G), np.array(TAU)

        def r(n):
            return 1 - g.sum() + g @ (1 + DT / tau) ** -n

        behavior = inelastic.Maxwell(
            Isotropic(E=E, v=nu, is_plane_strain=False), G, TAU
        )
        simu = make_inelastic(plate, behavior)
        simu.dt = DT
        for _ in range(nstep):
            commit_step(simu, PULL, save=True)

        sxx = [simu.get_result("Sxx", at_nodes=False, iter=i) for i in range(nstep)]
        for n in range(1, nstep):
            expected = r(n + 1) / r(1) * sxx[0]
            assert np.allclose(sxx[n], expected, rtol=1e-10, atol=1e-8)

    with subtests.test("relaxes a Norton behavior"):
        behavior = inelastic.Norton(
            ELASTIC,
            inelastic.yield_surface.VonMises(SIGMA_Y),
            inelastic.isotropic_hardening.Linear(HM),
            A=1e-2,
            n=1.0,
            sigma_0=SIGMA_Y,
        )
        simu = make_inelastic(block, behavior)
        simu.dt = 1.0
        history = []
        for _ in range(4):
            commit_step(simu, 5 * SIGMA_Y / E / 4, lateral=nu)
            history.append(float(np.mean(simu.get_result("Sxx", at_nodes=False))))

        assert history[-1] < history[0]
        assert np.all(np.diff(history) <= 1e-9)


def test_Inelastic__external_names(
    make_inelastic,
    thermo_behavior,
    plate,
    commit_step,
    construct_mesh,
    tmp_path,
    subtests,
):
    L = 4.0

    def thermo(plane_stress: bool = False, mesh=plate):
        elastic = Isotropic(E=E, v=nu, is_plane_strain=not plane_stress)
        return make_inelastic(mesh, thermo_behavior(elastic))

    with subtests.test("refuse what the behavior does not read"):
        simu = thermo()
        with pytest.raises(AssertionError, match="reads no 'P'"):
            simu.set_external(P=1.0)
        with pytest.raises(AssertionError, match="scalar or a"):
            simu.set_external(T=np.ones(plate.num_nodes + 1))

    with subtests.test("a copy is returned"):
        simu = thermo()
        simu.set_external(T=10.0)

        simu.external["T"][:] = 0.0

        assert np.all(simu.external["T"] == 10.0)

    for plane_stress in (False, True):
        with subtests.test("uniform heating expands freely", plane_stress=plane_stress):
            simu = thermo(plane_stress)
            simu.set_external(T=20.0)

            eps = ALPHA * 20.0 * (1 if plane_stress else 1 + nu)
            commit_step(simu, grad=eps * np.eye(2))

            for result in ("Sxx", "Syy", "Sxy"):
                stress = simu.get_result(result, at_nodes=False)
                assert np.allclose(stress, 0.0, atol=1e-8)
            assert np.allclose(simu.get_result("T"), 20.0)

    with subtests.test("a scalar is a uniform nodal field"):
        scalar, nodal = thermo(), thermo()
        scalar.set_external(T=20.0)
        nodal.set_external(T=np.full(plate.num_nodes, 20.0))

        commit_step(scalar)
        commit_step(nodal)

        assert np.allclose(scalar.displacement, nodal.displacement, rtol=1e-12)

    with subtests.test("is for the next solve, the results for the last"):
        simu = thermo(plane_stress=True)
        simu.set_external(T=10.0)
        commit_step(simu, 0.0)
        sxx = simu.get_result("Sxx", at_nodes=False)

        simu.set_external(T=20.0)

        assert np.allclose(simu.get_result("Sxx", at_nodes=False), sxx, rtol=1e-12)
        assert np.allclose(simu.get_result("T"), 10.0)
        assert np.allclose(simu.external["T"], 20.0)
        simu.save_iter()
        assert np.allclose(simu.set_iter(0)["external/T"], 10.0)

    with subtests.test("save_iter needs them"):
        with pytest.raises(AssertionError, match="with set_external before"):
            thermo().save_iter()

    with subtests.test("are reset by a mesh change"):
        simu = thermo()
        simu.set_external(T=np.full(plate.num_nodes, 20.0))
        commit_step(simu)

        simu.mesh = construct_mesh(ElemType.QUAD4, num_cells=(8, 1))

        assert not simu.external
        with pytest.raises(AssertionError, match="external variables missing"):
            commit_step(simu)
        simu.set_external(T=20.0)
        commit_step(simu)
        assert np.allclose(simu.get_result("T"), 20.0)

    with subtests.test("are saved with each iteration"):
        simu = thermo()
        for T in (10.0, 20.0):
            simu.set_external(T=T)
            commit_step(simu, grad=(1 + nu) * ALPHA * T * np.eye(2), save=True)
        simu.save(str(tmp_path))
        loaded = simulations.load_simu(str(tmp_path))

        for s in (simu, loaded):
            for i, T in enumerate((10.0, 20.0)):
                s.set_iter(i)
                assert np.allclose(s.external["T"], T)
                assert np.isclose(s.get_result("ux").max(), (1 + nu) * ALPHA * T * L)


def test_Inelastic_displacement(
    plastic,
    make_inelastic,
    plate,
    inject_bar,
    subtests,
):
    with subtests.test("is the dof vector"):
        simu = inject_bar(make_inelastic(plate, plastic()), 1e-4)

        ux = simu.displacement.reshape(plate.num_nodes, 2)[:, 0]

        assert rel_error(ux, 1e-4 * plate.coord[:, 0]) < 1e-12
        assert np.array_equal(simu.get_result("ux"), ux)


def test_Inelastic_get_field_components(
    plastic,
    make_inelastic,
    construct_mesh,
    subtests,
):
    with subtests.test("follow the dimension"):
        square = make_inelastic(construct_mesh(ElemType.QUAD4), plastic())
        cube = make_inelastic(construct_mesh(ElemType.HEXA8), plastic())

        assert square.get_field_components() == ["x", "y"]
        assert cube.get_field_components() == ["x", "y", "z"]


def test_Inelastic_get_list_term(
    plastic,
    make_inelastic,
    make_elastic,
    linear_behavior,
    plate,
    block,
    construct_mesh,
    commit_step,
    solve_step,
    inject,
    monkeypatch,
    subtests,
):
    def isotropic(plane_stress: bool):
        return Isotropic(E=E, v=nu, is_plane_strain=not plane_stress)

    group = plate.group_elem
    E_e = np.where(group.coord[group.connect].mean(1)[:, 0] < 2, E / 3, E)
    for name, mesh, elastic in (
        ("2D plane strain", plate, isotropic(False)),
        ("2D plane stress", plate, isotropic(True)),
        ("2D heterogeneous", plate, Isotropic(E=E_e, v=nu, is_plane_strain=False)),
        ("3D", block, ELASTIC),
    ):
        with subtests.test("a linear behavior is the elastic one", case=name):
            simu = inject(make_inelastic(mesh, linear_behavior(elastic)))
            ref = inject(make_elastic(mesh, elastic))

            K, K_ref = simu.assemble()[0], ref.assemble()[0]

            assert rel_error(K.toarray(), K_ref.toarray()) < 1e-12
            if name != "2D plane stress" and name != "2D heterogeneous":
                # plane stress commits eps_zz at the solve: only a solved state has it
                assert rel_error(simu.get_result("Svm"), ref.get_result("Svm")) < 1e-12

    with subtests.test("a second step under the same load relaxes one more dt"):
        # viscous: one more dt of relaxation, as at a material point
        eps_xx = 1e-3
        viscous = make_inelastic(block, inelastic.Maxwell(ELASTIC, 0.5, 1.0))
        viscous.dt = DT
        sxx = []
        for _ in range(2):
            commit_step(viscous, eps_xx)
            sxx.append(viscous.get_result("Sxx", at_nodes=False))
        ref = inelastic.MaterialPoint(inelastic.Maxwell(ELASTIC, 0.5, 1.0)).run(
            strain={"xx": np.full(2, eps_xx), "yy": np.zeros(2), "zz": np.zeros(2)},
            dt=DT,
        )

        assert np.all(sxx[1] < sxx[0])
        for n in range(2):
            assert np.allclose(sxx[n], ref["stress"][n, 0], rtol=1e-9)

    with subtests.test("the plastic bar matches the closed form"):
        # without save_iter too: each solve commits
        eps_target = 5 * SIGMA_Y / E
        expected = E * (SIGMA_Y + HM * eps_target) / (E + HM)
        simu = make_inelastic(block, plastic())
        for step, eps_xx in enumerate(np.linspace(eps_target / 4, eps_target, 4)):
            solve_step(simu, eps_xx, save=step % 2 == 0)

        Sxx = simu.get_result("Sxx", at_nodes=False)
        assert np.allclose(Sxx, expected, rtol=1e-9)
        p = simu.get_result("p", at_nodes=False)
        assert np.all(p > 0)

        # rate-independent: a second solve under the same load is one more step, nothing more flows
        solve_step(simu, eps_target)

        assert np.allclose(simu.get_result("p", at_nodes=False), p, rtol=1e-12)

    with subtests.test("an unconverged solve commits nothing"):
        # on the clamped plate: the uniaxial bar converges in one iteration whatever the load
        simu = make_inelastic(plate, plastic(Isotropic(E=E, v=nu)))
        commit_step(simu, PULL / 2)
        p = simu.get_result("p", at_nodes=False)
        simu.set_solver_nonlinear_strategy(
            Newton(abs_tol=1e-6, rel_tol=1e-10, inc_tol=1e-11, max_iter=2)
        )

        with pytest.raises(AssertionError, match="Newton did not converge"):
            solve_step(simu, 4 * PULL, clamped=True)
        assert p.max() > 0
        assert np.allclose(simu.get_result("p", at_nodes=False), p, rtol=1e-12)

    with subtests.test("every assembly integrates from the last committed state"):
        # the internal state z handed to the behavior is the one the last solve committed, never a Newton iterate's
        behavior = plastic(Isotropic(E=E, v=nu))
        simu = make_inelastic(plate, behavior)
        num_groups = len(plate.get_list_group_elem(2))
        calls: list[tuple[dict, dict]] = []
        integrate_behavior = behavior.integrate

        def spy(kinematics, z, dt=0.0, **external):
            out = integrate_behavior(kinematics, z, dt, **external)
            calls.append(
                (
                    {k: np.array(v) for k, v in z.items()},
                    {k: np.array(v) for k, v in out[2].items()},
                )
            )
            return out

        monkeypatch.setattr(behavior, "integrate", spy)

        # by element count, since the mesh may have several groups
        committed: dict[int, dict] = {}
        for strain in (PULL / 3, 2 * PULL / 3):
            calls.clear()
            solve_step(simu, strain, clamped=True)

            assert len(calls) > num_groups  # assemblies, then the commit
            for z, _ in calls:
                ne = z["p"].shape[0]
                start = committed.get(ne, {k: np.zeros_like(v) for k, v in z.items()})
                assert all(np.array_equal(z[k], start[k]) for k in z)
            committed = {new["p"].shape[0]: new for _, new in calls[-num_groups:]}

        # the steps were not vacuous
        assert max(new["p"].max() for new in committed.values()) > 0

    with subtests.test("on a space is the straight mesh"):
        # the history is committed on the space's groups: solved on 1 element
        U = simulations.mechanics.Inelastic.U

        def past_yield(mesh):
            simu = make_inelastic(mesh, plastic(Isotropic(E, nu)))
            for strain in np.array([1, 4]) * SIGMA_Y / E:
                commit_step(simu, strain, save=True)
            return simu

        mesh = construct_mesh(ElemType.QUAD4)._with_function_space(U, 2)
        simu = past_yield(mesh)
        iso = past_yield(construct_mesh(ElemType.QUAD9))
        coord = mesh._get_function_space(U).get_mesh().coord
        rows = nearest_rows(coord, iso.mesh.coord)

        p, p_iso = (s.get_result("p", at_nodes=False) for s in (simu, iso))
        u, u_iso = (s.displacement.reshape(-1, 2) for s in (simu, iso))

        assert np.max(p_iso) > 0
        assert rel_error(u, u_iso[rows]) < 1e-10
        assert rel_error(p, p_iso) < 1e-10
        Sxx, SxxIso = (s.get_result("Sxx", at_nodes=False) for s in (simu, iso))
        assert rel_error(Sxx, SxxIso) < 1e-10
        assert simu.get_result("ux").shape == (mesh.num_nodes,)


def test_Inelastic__compute_epsilon(
    plastic,
    make_inelastic,
    bar_meshes,
    inject_bar,
    subtests,
):
    for name in ("QUAD4+TRI3", "HEXA8+PRISM6"):
        with subtests.test("is per group and matches the bar", mesh=name):
            mesh = bar_meshes[name]
            simu = inject_bar(
                make_inelastic(
                    mesh, plastic(models.mechanics.elastic.Isotropic(E, nu))
                ),
                1e-4,
                nu / (1 - nu) if mesh.dim == 2 else nu,
            )

            Exx = component(simu._compute_epsilon(), mesh, 0)

            assert rel_error(Exx, 1e-4) < 1e-10


def test_Inelastic__compute_sigma(
    plastic,
    make_inelastic,
    bar_meshes,
    inject_bar,
    subtests,
):
    strain = 1e-4  # below the plastic yield strain
    for name in ("QUAD4+TRI3", "HEXA8+PRISM6"):
        with subtests.test("is per group and uniaxial", mesh=name):
            mesh = bar_meshes[name]
            simu = inject_bar(
                make_inelastic(
                    mesh, plastic(models.mechanics.elastic.Isotropic(E, nu))
                ),
                strain,
                nu / (1 - nu) if mesh.dim == 2 else nu,
            )

            stress = simu._compute_sigma()

            # E·eps, E/(1 - nu²)·eps in plane strain
            Sxx = E * strain / (1 - nu**2 if mesh.dim == 2 else 1)
            assert rel_error(component(stress, mesh, 0), Sxx) < 1e-10
            assert rel_error(component(stress, mesh, 1), 0.0, scale=Sxx) < 1e-10

    with subtests.test("lives at the rigi points"):
        simu = make_inelastic(bar_meshes["QUAD4+TRI3"], plastic(Isotropic(E=E, v=nu)))

        with pytest.raises(AssertionError, match="rigi"):
            simu._compute_sigma(MatrixType.MASS)


def test_Inelastic__compute_trial_internals(
    make_inelastic,
    linear_behavior,
    plate,
    block,
    relaxed_plate,
    inject,
    commit_step,
    subtests,
):
    relaxed = relaxed_plate()

    with subtests.test("the stress is the same before and after save_iter"):
        commit_step(relaxed, PULL)
        trial = relaxed.get_result("Sxx", at_nodes=False)

        relaxed.save_iter()

        assert np.allclose(relaxed.get_result("Sxx", at_nodes=False), trial, rtol=1e-12)
        # asking again does not step the material on
        assert np.allclose(relaxed.get_result("Sxx", at_nodes=False), trial, rtol=1e-12)

    with subtests.test("stepping on from a restored iteration reproduces the history"):
        last = relaxed.get_result("Sxx", at_nodes=False)

        relaxed.set_iter(1)
        commit_step(relaxed, PULL, save=True)

        assert np.allclose(relaxed.get_result("Sxx", at_nodes=False), last, rtol=1e-12)

    for dim, mesh in ((2, plate), (3, block)):
        with subtests.test("reading a result leaves the stress alone", dim=dim):
            # the shear components carry a sqrt(2) that reading them must not strip from the committed stress
            behavior = linear_behavior(Isotropic(E=E, v=nu, is_plane_strain=False))
            simu = inject(make_inelastic(mesh, behavior))
            simu.save_iter()
            first = simu.get_result("Sxy", at_nodes=False)
            simu.get_result("Svm", at_nodes=False)

            assert np.allclose(
                simu.get_result("Sxy", at_nodes=False), first, rtol=1e-12
            )

    with subtests.test("without internal variables saves none"):
        simu = inject(make_inelastic(plate, linear_behavior(Isotropic(E=E, v=nu))))
        simu.save_iter()

        results = simu.set_iter(-1)

        assert results is not None
        assert not any(key.startswith("internal") for key in results)

    with subtests.test("writing into the live state leaves the saved iteration alone"):
        saved = {
            k: np.array(v) for k, v in relaxed._get_dict_results(0).items() if "/" in k
        }
        assert saved

        for restore in (False, True):
            if restore:
                relaxed.set_iter(0)
            for internal in relaxed._state.dict_internals.values():
                for v in internal.values():
                    v[:] = np.nan
            for v in relaxed._state.dict_solved_externals.values():
                v[:] = np.nan

            for key, v in relaxed._get_dict_results(0).items():
                if key in saved:
                    assert np.array_equal(v, saved[key]), (key, restore)


def test_Inelastic_get_results_available(
    plastic,
    make_inelastic,
    thermo_behavior,
    plate,
    subtests,
):
    with subtests.test("list the scalar internals and the externals"):
        simu = make_inelastic(plate, plastic())
        thermo = make_inelastic(plate, thermo_behavior(ELASTIC))

        assert {"p", "Sxx", "Exx", "displacement_matrix"} <= set(
            simu.get_results_available()
        )
        assert "T" in thermo.get_results_available()
        assert "T" not in simu.get_results_available()


def test_Inelastic__stress_results(plastic, make_inelastic, plate, block, subtests):
    with subtests.test("in 2D has its Szz"):
        simu = make_inelastic(plate, plastic())

        assert simu._stress_results == ["Sxx", "Syy", "Szz", "Sxy", "Svm", "stress"]

    with subtests.test("in 3D has the six components"):
        simu = make_inelastic(block, plastic())

        assert simu._stress_results == [
            "Sxx",
            "Syy",
            "Szz",
            "Syz",
            "Sxz",
            "Sxy",
            "Svm",
            "stress",
        ]


def test_Inelastic__strain_results(plastic, make_inelastic, plate, block, subtests):
    with subtests.test("in 2D has its Ezz"):
        simu = make_inelastic(plate, plastic())

        assert simu._strain_results == ["Exx", "Eyy", "Ezz", "Exy", "Evm", "strain"]

    with subtests.test("in 3D has the six components"):
        simu = make_inelastic(block, plastic())

        assert simu._strain_results == [
            "Exx",
            "Eyy",
            "Ezz",
            "Eyz",
            "Exz",
            "Exy",
            "Evm",
            "strain",
        ]


def test_Inelastic__get_result(
    plastic,
    make_inelastic,
    construct_mesh,
    inject,
    subtests,
):
    with subtests.test("computes every available result"):
        mesh = construct_mesh(ElemType.QUAD4, num_cells=(4, 1))
        simu = inject(make_inelastic(mesh, plastic()))
        for result in simu.get_results_available():
            for at_nodes, N in ((True, mesh.num_nodes), (False, mesh.num_elements)):
                values = simu.get_result(result, at_nodes=at_nodes)
                assert np.isfinite(values).all(), result
                assert np.ndim(values) == 0 or np.shape(values)[0] % N == 0

    cells = (2, 2)
    # an elastic biaxial preload, then an isochoric in-plane flow
    preload = 2e-4 * np.eye(2)
    grads = [preload + t * np.diag([1.0, -1.0]) for t in (0, 1e-2, 2e-2)]

    def plastic_simu(mesh, plane_stress: bool):
        elastic = Isotropic(E=E, v=nu, is_plane_strain=not plane_stress)
        return make_inelastic(
            mesh,
            inelastic.Plasticity(
                elastic,
                inelastic.yield_surface.VonMises(200.0),
                inelastic.isotropic_hardening.Perfect(),
            ),
        )

    def step_to(simu, grad, ezz=0.0):
        """One step to the in-plane gradient `grad`, uniform in the plane, and to `ezz` along z in 3D, committed with no solve."""
        coord = simu.mesh.coord
        u = affine_u(coord, simu.mesh.dim, grad).reshape(-1, simu.mesh.dim)
        if simu.mesh.dim == 3:
            u[:, 2] = ezz * coord[:, 2]
        simu._set_dofs_values(simu.field, u.ravel())
        simu._commit_internal_and_external_states()

    for plane_stress, rtol in ((False, 1e-8), (True, 1e-6)):
        with subtests.test(
            "a 2D plastic flow is the 3D one", plane_stress=plane_stress
        ):
            simu_2d = plastic_simu(
                construct_mesh(ElemType.QUAD4, num_cells=cells), plane_stress
            )
            simu_3d = plastic_simu(
                construct_mesh(ElemType.HEXA8, num_cells=(*cells, 1)), plane_stress
            )
            for step, grad in enumerate(grads):
                step_to(simu_2d, grad)
                # the plane stress strain along z is the one the 2D step committed
                step_to(simu_3d, grad, float(result_e(simu_2d, "Ezz")[0]))
                if step == 0 and not plane_stress:
                    trace = result_e(simu_2d, "Sxx") + result_e(simu_2d, "Syy")
                    assert np.allclose(result_e(simu_2d, "Szz"), nu * trace, rtol=1e-10)
                if step == 0 and plane_stress:
                    trace = result_e(simu_2d, "Exx") + result_e(simu_2d, "Eyy")
                    expected = -nu / (1 - nu) * trace
                    assert np.allclose(result_e(simu_2d, "Ezz"), expected, rtol=1e-10)
                assert_same_results(
                    simu_2d, simu_3d, ("stress", *STRESS_NAMES), rtol=rtol
                )
                assert_same_results(
                    simu_2d, simu_3d, ("strain", *STRAIN_NAMES), rtol=rtol
                )

            if plane_stress:
                Szz = np.abs(result_e(simu_2d, "Szz")).max()
                assert Szz < 1e-7 * result_e(simu_2d, "Svm").max()


def test_Inelastic_get_results_displacement_matrix(
    plastic,
    make_inelastic,
    construct_mesh,
    inject,
    subtests,
):
    for dim, elem_type in ((2, ElemType.QUAD4), (3, ElemType.HEXA8)):
        with subtests.test("is one row per node and three columns", dim=dim):
            simu = inject(make_inelastic(construct_mesh(elem_type), plastic()))
            nn = simu.mesh.num_nodes

            matrix = simu.get_results_displacement_matrix()

            assert matrix.shape == (nn, 3)
            assert np.array_equal(matrix[:, :dim], simu.displacement.reshape(nn, dim))
            assert np.all(matrix[:, dim:] == 0)


def test_Inelastic_get_results_at_nodes_and_elements(
    plastic,
    make_inelastic,
    thermo_behavior,
    plate,
    subtests,
):
    for name, behavior in (
        ("plastic", plastic()),
        ("thermal", thermo_behavior(ELASTIC)),
    ):
        simu = make_inelastic(plate, behavior)
        for details in (False, True):
            with subtests.test("are available results", behavior=name, details=details):
                nodes_field, elements_field = simu.get_results_at_nodes_and_elements(
                    details
                )

                assert set(nodes_field + elements_field) <= set(
                    simu.get_results_available()
                )
                assert nodes_field[0] == "displacement"
                assert ("strain" in elements_field) == details

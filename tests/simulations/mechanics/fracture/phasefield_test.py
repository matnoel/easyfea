# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import os
import shutil

import numpy as np
import pytest

from easyfea import ElemType, models, simulations
from easyfea.models.mechanics.fracture import phasefield as pf
from easyfea.simulations._utils import _concatenate
from easyfea.simulations.mechanics.fracture import Irreversibility
from easyfea.solvers import Newton
from easyfea.utilities import mpi

from tests import _ranks
from tests._checks import nearest_rows, rel_error
from tests.simulations.mechanics._checks import (
    STRAIN_NAMES,
    STRESS_NAMES,
    assert_same_results,
    component,
    result_e,
)

regu = pf.regularization

E, v = 210e3, 0.3
GC, L0 = 2.7, 0.1
DAMAGE = 0.3
STRAIN = 0.02  # past the AT1 threshold, so both regularizations damage
UNLOADED = [1, 3, 2]
"""Bar end displacements at its bottom, in units of `L0`: loaded then unloaded, so that the history field outlives psi+."""


def test_Irreversibility(subtests):
    with subtests.test("has the three ways of enforcing it"):
        assert [str(m) for m in Irreversibility] == [
            "HISTORY",
            "HISTORY_DAMAGE",
            "BOUND_CONSTRAIN",
        ]


@pytest.mark.mpi(serial=True)
def test_PhaseField(
    make_phasefield,
    bar_phasefield,
    he_at1_model,
    bar,
    construct_mesh,
    assert_change_flags_reassembly,
    subtests,
):
    if mpi.SIZE > 1:
        return

    with subtests.test("rejects a model that is not a phase field"):
        with pytest.raises(TypeError, match="phase_field_model"):
            make_phasefield(bar, models.mechanics.elastic.Isotropic(), "not a model")

    with subtests.test("rejects an isotropic-only split with an anisotropic law"):
        law = models.mechanics.elastic.TransverselyIsotropic(
            El=11580, Et=500, Gl=450, vl=0.02, vt=0.44
        )
        pfm = pf.PhaseField(GC, L0, split=pf.split.Miehe(), regularization=regu.AT2())

        with pytest.raises(TypeError, match="only implemented"):
            make_phasefield(bar, law, pfm)

    with subtests.test("holds the given material and model"):
        pfm = he_at1_model()
        material = models.mechanics.elastic.Isotropic()

        simu = make_phasefield(construct_mesh(ElemType.QUAD4), material, pfm)

        assert simu.phase_field_model is pfm
        assert simu.material is material
        assert simu.irreversibility is Irreversibility.HISTORY

    changes = {
        "E": lambda simu: setattr(simu.material, "E", 2 * simu.material.E),
        "v": lambda simu: setattr(simu.material, "v", 0.1),
        "split": lambda simu: setattr(
            simu.phase_field_model, "split", pf.split.Miehe()
        ),
        "regularization": lambda simu: setattr(
            simu.phase_field_model, "regularization", regu.AT2()
        ),
        "Gc": lambda simu: setattr(simu.phase_field_model, "Gc", 10),
        "l0": lambda simu: setattr(simu.phase_field_model, "l0", 1),
        "irreversibility": lambda simu: setattr(
            simu, "irreversibility", Irreversibility.BOUND_CONSTRAIN
        ),
        "A": lambda simu: setattr(simu.phase_field_model, "A", np.eye(2) * 3),
    }
    for name, change in changes.items():
        with subtests.test("a model change flags reassembly", change=name):
            simu = make_phasefield(
                bar, models.mechanics.elastic.Isotropic(), he_at1_model()
            )

            assert_change_flags_reassembly(simu, lambda: change(simu))

    with subtests.test("a model swap forgets the old model"):
        old = he_at1_model()
        simu = make_phasefield(bar, models.mechanics.elastic.Isotropic(), old)
        simu.assemble("U")
        simu.assemble("D")
        assert not simu.needs_update

        other = he_at1_model()
        simu.phase_field_model = other
        assert simu.needs_update
        simu.assemble("U")
        simu.assemble("D")

        old.Gc = 2 * old.Gc
        assert not simu.needs_update

        other.Gc = 2 * other.Gc
        assert simu.needs_update

    with subtests.test("needs an update until both problems are assembled"):
        simu = make_phasefield(
            bar, models.mechanics.elastic.Isotropic(), he_at1_model()
        )

        simu.assemble("U")
        assert simu.needs_update
        simu.assemble("D")
        assert not simu.needs_update

    d = 0.3
    psi = E * STRAIN**2 / 2
    r = GC / L0  # AT2's crack density Gc d² / (cw l0) is r d² / 2
    for name, elem_type, order in (
        ("Q2 on QUAD4", ElemType.QUAD4, 2),
        ("Q1 on QUAD9", ElemType.QUAD9, 1),
    ):
        with subtests.test("on spaces of one order matches the bar", spaces=name):
            mesh = construct_mesh(elem_type, num_cells=(4, 1))
            mesh = mesh._with_function_space(
                simulations.mechanics.fracture.PhaseField.U, order
            )._with_function_space(simulations.mechanics.fracture.PhaseField.D, order)
            simu = bar_phasefield(mesh, d=d)
            area = mesh.area

            Sxx = simu.get_result("Sxx", at_nodes=False)
            damage = simu.get_result("damage")

            assert rel_error(Sxx, (1 - d) ** 2 * E * STRAIN) < 1e-9
            assert damage.shape == (mesh.num_nodes,)
            assert rel_error(damage, d) < 1e-12
            assert rel_error(simu._compute_psi_elas(), (1 - d) ** 2 * psi * area) < 1e-9
            assert rel_error(simu._compute_psi_crack(), r * d**2 / 2 * area) < 1e-12
            assert simu.detect_damage(mesh.nodes, threshold=0.2)


def test_PhaseField_irreversibility(bar_phasefield, bar, subtests):
    with subtests.test("rejects a non-member"):
        simu = bar_phasefield(bar)

        with pytest.raises(TypeError, match="irreversibility"):
            simu.irreversibility = "HISTORY"  # type: ignore[assignment]


def test_PhaseField_get_field_components(bar_phasefield, bar, subtests):
    with subtests.test("of each problem"):
        simu = bar_phasefield(bar)

        assert simu.get_field_components(simu.U) == ["x", "y"]
        assert simu.get_field_components(simu.D) == ["d"]
        with pytest.raises(ValueError):
            simu.get_field_components("HEAT")


def test_PhaseField_displacement(bar_phasefield, bar, subtests):
    with subtests.test("is the elastic dof vector"):
        simu = bar_phasefield(bar)

        ux = simu.displacement.reshape(bar.num_nodes, 2)[:, 0]

        assert rel_error(ux, STRAIN * bar.coord[:, 0]) < 1e-12
        assert np.array_equal(simu.get_result("ux"), ux)


def test_PhaseField_damage(bar_phasefield, bar, subtests):
    with subtests.test("is the nodal damage"):
        simu = bar_phasefield(bar, d=0.3)

        assert simu.damage.shape == (bar.num_nodes,)
        assert np.all(simu.damage == 0.3)
        assert np.array_equal(simu.get_result("damage"), simu.damage)


def test_PhaseField_detect_damage(bar_phasefield, bar, subtests):
    with subtests.test("compares the nodes to the threshold"):
        simu = bar_phasefield(bar, d=0.4)
        nodes = simu.mesh.nodes[:3]

        assert simu.detect_damage(nodes, threshold=0.2)
        assert not simu.detect_damage(nodes)
        assert not simu.detect_damage(np.array([], dtype=int), threshold=0.0)


@pytest.mark.mpi(serial=True)
def test_PhaseField_solve(
    make_phasefield,
    bar_phasefield,
    two_groups,
    all_tensile_split,
    pulled_steps,
    pull_bar,
    bar,
    crack_bar,
    subtests,
):
    if mpi.SIZE > 1:
        with subtests.test("over the ranks is the serial solve"):
            _ranks.check_solve("phasefield")
            _ranks.check_gather("phasefield")
            _ranks.check_ghost_rows("phasefield")
        with subtests.test("refuses BOUND_CONSTRAIN over the ranks"):
            simu = bar_phasefield(bar)
            simu.irreversibility = Irreversibility.BOUND_CONSTRAIN
            nodes_clamped = bar.get_nodes_where(lambda x, y, z: x == 0)
            simu.add_dirichlet(nodes_clamped, [0, 0], ["x", "y"])

            with pytest.raises(NotImplementedError, match="BOUND_CONSTRAIN"):
                simu.solve()
        return

    with subtests.test("refuses a nonlinear strategy with a bounded damage"):
        simu = bar_phasefield(bar)
        simu.irreversibility = Irreversibility.BOUND_CONSTRAIN
        simu.set_solver_nonlinear_strategy(Newton())

        with pytest.raises(NotImplementedError, match="bounds"):
            simu.solve()

    with subtests.test("raises when u and d differ in order"):
        mesh = bar._with_function_space(simulations.mechanics.fracture.PhaseField.U, 2)
        simu = bar_phasefield(mesh)

        with pytest.raises(ValueError, match="one order"):
            simu.solve()

    with subtests.test("raises with an isotropic-only split and an anisotropic law"):
        simu = bar_phasefield(bar)
        simu.material = models.mechanics.elastic.TransverselyIsotropic(
            El=11580, Et=500, Gl=450, vl=0.02, vt=0.44
        )
        simu.phase_field_model.split = pf.split.Miehe()

        with pytest.raises(TypeError, match="only implemented"):
            simu.solve()

    def cracked_at_end(regularization, irreversibility):
        """The unloaded crack bar, d = 1 imposed at x = 0, solved once."""
        pfm = pf.PhaseField(
            GC, L0, split=pf.split.Bourdin(), regularization=regularization
        )
        simu = make_phasefield(crack_bar, model=pfm)
        simu.irreversibility = irreversibility
        nodes_end = crack_bar.get_nodes_where(lambda x, y, z: x == 0)
        simu.add_dirichlet(crack_bar.nodes, [0, 0], ["x", "y"])
        simu.add_dirichlet(nodes_end, [1], ["d"], simu.D)
        simu.solve()
        return simu, crack_bar.coord[:, 0], nodes_end

    with subtests.test("BOUND_CONSTRAIN solves with an imposed damage"):
        # the bounds hold every unknown, the system only the free ones
        simu, x, nodes_end = cracked_at_end(regu.AT2(), Irreversibility.BOUND_CONSTRAIN)

        assert np.all(simu.damage[nodes_end] == 1)
        assert np.all((simu.damage >= 0) & (simu.damage <= 1))
        assert rel_error(simu.damage, np.exp(-x / L0), scale=1.0) < 5e-2

    every_step, looked = two_groups(), two_groups()
    pulled_steps(every_step, UNLOADED)
    pulled_steps(looked, UNLOADED, between=lambda simu: simu.get_result("psip"))

    with subtests.test("the history of every group survives unloading and set_iter"):
        history = [
            every_step.get_result("psip", at_nodes=False, iter=i)
            for i in range(len(UNLOADED))
        ]

        assert len(every_step.mesh.get_list_group_elem()) == 2
        assert np.all(history[0] > 0)
        assert np.all(history[1] >= history[0]) and np.any(history[1] > history[0])
        assert np.array_equal(history[2], history[1])

    with subtests.test("a solve leaves its tolerance, limit and convergence option"):
        summary = every_step.get_results_iteration_summary()

        assert "tol_conv = 1.0e-06" in summary and "conv_option = 0" in summary

    with subtests.test("reading psip between steps leaves the next step alone"):
        assert np.array_equal(looked.damage, every_step.damage)

    with subtests.test("solves with a user split that implements only compute"):
        material = models.mechanics.elastic.Isotropic(E, v, is_plane_strain=False)
        pfm = pf.PhaseField(GC, L0, split=all_tensile_split, regularization=regu.AT2())
        user = make_phasefield(bar, material, pfm)
        pull_bar(user, 1e-4)

        _, _, converged = user.solve(1e-6, 50, conv_option=2)

        assert converged

        # the stiffness the solve assembles is the one of the stress the split gives
        bourdin = make_phasefield(
            bar,
            material,
            pf.PhaseField(GC, L0, split=pf.split.Bourdin(), regularization=regu.AT2()),
        )
        bourdin._set_dofs_values(bourdin.U, user.displacement)
        bourdin._set_dofs_values(bourdin.D, user.damage)
        for field_name in (user.U, user.D):
            K_user = user.assemble(field_name)[0]
            K_bourdin = bourdin.assemble(field_name)[0]
            assert rel_error(K_user.toarray(), K_bourdin.toarray()) < 1e-12


def test_PhaseField_get_lb_ub(phasefield, subtests):
    with subtests.test("bounds nothing but a bound-constrained damage"):
        assert [b.size for b in phasefield.get_lb_ub(phasefield.D)] == [0, 0]
        phasefield.irreversibility = Irreversibility.BOUND_CONSTRAIN
        solver = phasefield.solver

        lb, ub = phasefield.get_lb_ub(phasefield.D)

        assert lb.size == ub.size == phasefield.mesh.num_nodes and np.all(ub == 1)
        assert phasefield.solver == solver


def test_PhaseField_get_list_term(
    bar_phasefield, bar, construct_mesh, make_phasefield, subtests
):
    with subtests.test("a uniform history drives a uniform damage"):
        # unsplit, the history is E·eps²/2; d = f / r then balances the damage system, its gradient term vanishing
        psip = E * STRAIN**2 / 2
        for regularization in (regu.AT1(), regu.AT2()):
            simu = bar_phasefield(bar, regularization=regularization)
            Kd, _, _, Fd = simu.assemble(simu.D)
            if str(regularization) == "AT1":
                d = max(2 * psip - 3 * GC / (8 * L0), 0.0) / (2 * psip)
            else:
                d = 2 * psip / (2 * psip + GC / L0)
            residual = Kd @ np.full(bar.num_nodes, d) - Fd

            history = simu.get_result("psip", at_nodes=False)
            assert rel_error(history, psip) < 1e-12
            assert rel_error(residual, 0.0, scale=np.abs(Fd).max()) < 1e-12

    with subtests.test("Q2 on QUAD4 is the straight QUAD9"):
        # u and d varying in space: the damage system matches node by node
        def varying(mesh):
            simu = bar_phasefield(mesh)
            x, y, _ = mesh._get_function_space(simu.U).get_mesh().coord.T
            X, Y = x / x.max(), y / y.max()
            u = STRAIN * np.column_stack([x * (1 + Y), -v * y * X])
            simu._set_dofs_values(simu.U, u.ravel())
            simu._set_dofs_values(simu.D, 0.3 * X)
            return simu

        U, D = (
            simulations.mechanics.fracture.PhaseField.U,
            simulations.mechanics.fracture.PhaseField.D,
        )
        q2 = bar._with_function_space(U, 2)._with_function_space(D, 2)
        simu = varying(q2)
        iso = varying(construct_mesh(ElemType.QUAD9, num_cells=(4, 1)))
        coord = simu.mesh._get_function_space(simu.D).get_mesh().coord
        rows = nearest_rows(coord, iso.mesh.coord)

        Kd, _, _, Fd = simu.assemble(simu.D)
        Kd_iso, _, _, Fd_iso = iso.assemble(iso.D)

        assert rel_error(Kd.toarray(), Kd_iso[rows][:, rows].toarray()) < 1e-12
        assert rel_error(Fd, Fd_iso[rows]) < 1e-12
        assert rel_error(simu._compute_psi_elas(), iso._compute_psi_elas()) < 1e-12
        assert rel_error(simu._compute_psi_crack(), iso._compute_psi_crack()) < 1e-12
        Sxx, Sxx_iso = (s.get_result("Sxx", at_nodes=False) for s in (simu, iso))
        assert rel_error(Sxx, Sxx_iso) < 1e-12

    with subtests.test("rejects an A that does not match the mesh dimension"):
        pfm = pf.PhaseField(
            GC,
            L0,
            split=pf.split.Bourdin(),
            regularization=regu.AT2(),
            A=np.eye(3),
        )
        simu = make_phasefield(bar, models.mechanics.elastic.Isotropic(E, v), pfm)

        with pytest.raises(ValueError, match="A must be"):
            simu.assemble(simu.D)


def test_PhaseField__compute_psi_elas(bar_phasefield, bar, subtests):
    with subtests.test("of an unsplit bar is the degraded energy"):
        d = 0.3
        simu = bar_phasefield(bar, d=d)
        psi = E * STRAIN**2 / 2

        assert rel_error(simu._compute_psi_elas(), (1 - d) ** 2 * psi * bar.area) < 1e-9


def test_PhaseField__compute_psi_crack(bar_phasefield, bar, crack_bar, subtests):
    d = 0.3
    for regularization, w in ((regu.AT1(), d), (regu.AT2(), d**2)):
        name = str(regularization)
        with subtests.test("of a uniform damage is Gc w(d) / (cw l0)", name=name):
            # the bar is pulled: psi+ is elastic energy, never crack energy
            simu = bar_phasefield(bar, regularization=regularization, d=d)
            expected = GC * w / (regularization.cw * L0) * bar.area

            assert rel_error(simu._compute_psi_crack(), expected) < 1e-12

    x = crack_bar.coord[:, 0]
    height = crack_bar.coord[:, 1].max()
    profiles = {
        "AT1": (regu.AT1(), np.clip(1 - x / (2 * L0), 0, None) ** 2),
        "AT2": (regu.AT2(), np.exp(-x / L0)),
    }
    for name, (regularization, profile) in profiles.items():
        with subtests.test(
            "of the optimal profile of an end crack is Gc h / 2", name=name
        ):
            # Wu et al. 2020, Table 1: a crack in the bar costs Gc h, half of its profile half of it
            simu = bar_phasefield(crack_bar, regularization=regularization)
            simu._set_dofs_values(simu.D, profile)

            assert rel_error(simu._compute_psi_crack(), GC * height / 2) < 1e-3


def test_PhaseField__compute_psi_ext(bar_phasefield, bar, subtests):
    with subtests.test("is the work of the given forces"):
        simu = bar_phasefield(bar)
        f = np.linspace(-1, 1, simu.displacement.size)

        assert np.isclose(simu._compute_psi_ext(f), simu.displacement @ f, rtol=1e-14)
        assert simu._compute_psi_ext(np.zeros_like(f)) == 0
        with pytest.raises(AssertionError, match="f_n"):
            simu._compute_psi_ext(f[:-1])


def test_PhaseField__compute_epsilon(bar_phasefield, bar_meshes, subtests):
    with subtests.test("is per group and matches the bar"):
        mesh = bar_meshes["QUAD4+TRI3"]
        simu = bar_phasefield(mesh, pf.split.Amor(), strain=1e-4)

        Exx = component(simu._compute_epsilon(), mesh, 0)

        assert rel_error(Exx, 1e-4) < 1e-10


def test_PhaseField__compute_sigma(
    bar_phasefield, bar_meshes, construct_mesh, subtests
):
    with subtests.test("is per group and uniaxial"):
        mesh = bar_meshes["QUAD4+TRI3"]
        simu = bar_phasefield(mesh, pf.split.Amor(), strain=1e-4)

        stress = simu._compute_sigma()

        assert rel_error(component(stress, mesh, 0), E * 1e-4) < 1e-10
        assert rel_error(component(stress, mesh, 1), 0.0, scale=E * 1e-4) < 1e-10

    with subtests.test("of a uniaxial 3D strain is finite with Miehe"):
        mesh = construct_mesh(ElemType.HEXA8, num_cells=(4, 1, 1))
        simu = bar_phasefield(mesh, pf.split.Miehe(), d=0.3)

        assert np.isfinite(_concatenate(simu._compute_sigma())).all()


def test_PhaseField__compute_trial_internals(bar_phasefield, bar_meshes, subtests):
    mesh = bar_meshes["QUAD4+TRI3"]
    simu = bar_phasefield(mesh)

    with subtests.test("is the history field H of each group with the History rule"):
        trial = simu._compute_trial_internals()

        assert list(trial) == mesh.get_list_group_elem()
        psip = E * STRAIN**2 / 2
        for internals in trial.values():
            assert list(internals) == ["H"]
            assert rel_error(np.asarray(internals["H"]), psip) < 1e-12

    with subtests.test("is empty with another irreversibility"):
        simu.irreversibility = Irreversibility.BOUND_CONSTRAIN

        assert simu._compute_trial_internals() == {}


def test_PhaseField_has_sigma3d(make_phasefield, construct_mesh, subtests):
    mesh = construct_mesh(ElemType.HEXA8)
    for split in (pf.split.Amor(), pf.split.Miehe()):
        for is_plane_strain in (True, False):
            with subtests.test(
                "is true on a 3D mesh whatever the plane flag",
                split=str(split),
                is_plane_strain=is_plane_strain,
            ):
                material = models.mechanics.elastic.Isotropic(
                    E, v, is_plane_strain=is_plane_strain
                )
                pfm = pf.PhaseField(GC, L0, split=split, regularization=regu.AT2())

                assert make_phasefield(mesh, material, pfm).has_sigma3d


def test_PhaseField_has_epsilon3d(make_phasefield, construct_mesh, subtests):
    mesh = construct_mesh(ElemType.HEXA8)
    for split in (pf.split.Amor(), pf.split.Miehe()):
        for is_plane_strain in (True, False):
            with subtests.test(
                "is true on a 3D mesh whatever the plane flag",
                split=str(split),
                is_plane_strain=is_plane_strain,
            ):
                material = models.mechanics.elastic.Isotropic(
                    E, v, is_plane_strain=is_plane_strain
                )
                pfm = pf.PhaseField(GC, L0, split=split, regularization=regu.AT2())

                assert make_phasefield(mesh, material, pfm).has_epsilon3d


def test_PhaseField_get_results_name(
    bar_phasefield, bar, construct_mesh, tmp_path, subtests
):
    simu = bar_phasefield(bar)

    with subtests.test("names the run after its models"):
        assert simu.get_results_name() == "Isotropic_PlaneStress_Bourdin_AT2"
        assert simu.get_results_name({}) == "Isotropic_PlaneStress_Bourdin_AT2"

    with subtests.test("appends the options in a subfolder"):
        name = simu.get_results_name({"tol_conv": 1e-2, "num_l0": 4})

        assert name == "Isotropic_PlaneStress_Bourdin_AT2/tol_conv=0.01_num_l0=4"

    with subtests.test("writes a True flag as its key and leaves a False one out"):
        name = simu.get_results_name({"is_coarse": True, "is_refined": False})

        assert name.endswith("/is_coarse")

    with subtests.test("writes a float in its shortest form"):
        name = simu.get_results_name({"a": 1.0, "b": 1e-5, "c": 2.5e12, "d": 0.25})

        assert name.endswith("/a=1_b=1e-5_c=2.5e12_d=0.25")

    with subtests.test("names the options default when they all drop out"):
        name = simu.get_results_name({"is_refined": False})

        assert name == "Isotropic_PlaneStress_Bourdin_AT2/default"

    with subtests.test("creates no folder"):
        simu.get_results_name({"tol_conv": 1e-2, "num_l0": 4})

        assert list(tmp_path.iterdir()) == []

    with subtests.test("leaves out the default irreversibility"):
        assert simu.irreversibility is Irreversibility.HISTORY
        assert "HISTORY" not in simu.get_results_name()

        simu.irreversibility = Irreversibility.HISTORY_DAMAGE

        assert simu.get_results_name().endswith("_HISTORY_DAMAGE")

    with subtests.test("shows the formulation after the law"):
        simu = bar_phasefield(bar)
        assert simu.get_results_name().startswith("Isotropic_PlaneStress_")

        simu.material.is_plane_strain = True

        assert simu.get_results_name().startswith("Isotropic_PlaneStrain_")

    with subtests.test("shows 3D on a 3D mesh"):
        simu = bar_phasefield(construct_mesh(ElemType.HEXA8, num_cells=(4, 1, 1)))

        assert simu.get_results_name().startswith("Isotropic_3D_")


def test_PhaseField_get_results_available(
    affine_phasefield, all_tensile_split, construct_mesh, subtests
):
    square = construct_mesh(ElemType.QUAD4, num_cells=2)

    with subtests.test("include the displacement matrix"):
        simu = affine_phasefield(square, pf.split.Bourdin())

        assert "displacement_matrix" in simu.get_results_available()

    for plane_strain, missing in ((True, ("Szz", "Svm")), (False, ("Ezz", "Evm"))):
        with subtests.test(
            "a user split offers no zz it does not define", plane_strain=plane_strain
        ):
            simu = affine_phasefield(square, all_tensile_split)
            simu.material.is_plane_strain = plane_strain

            assert set(missing).isdisjoint(simu.get_results_available())
            with pytest.raises(ValueError, match="is not a result"):
                simu.get_result(missing[0])

    cases = {
        (pf.split.Amor(), False): ("Svm", "Szz", "stress"),
        (pf.split.He(), False): ("Svm", "Szz", "stress"),
        (pf.split.SpectralStrain(), False): ("Svm", "Szz", "stress"),
        (pf.split.SpectralStress(), False): ("Svm", "Szz", "stress"),
        (pf.split.Miehe(), True): ("Evm", "Ezz", "strain"),
        (pf.split.MieheStress(), True): ("Evm", "Ezz", "strain"),
    }
    for (split, plane_stress), missing in cases.items():
        with subtests.test(
            "offers zz only where the split defines it",
            split=str(split),
            plane_stress=plane_stress,
        ):
            simu = affine_phasefield(square, split)
            simu.material.is_plane_strain = not plane_stress

            available = simu.get_results_available()

            assert set(missing).isdisjoint(available)
            assert {"Sxx", "Syy", "Sxy", "Exx", "Eyy", "Exy"} <= set(available)
            assert np.isfinite(result_e(simu, "Sxx")).all()
            with pytest.raises(ValueError, match="is not a result"):
                simu.get_result(missing[0])
            element_fields = simu.get_results_at_nodes_and_elements(True)[1]
            assert set(missing).isdisjoint(element_fields)


def test_PhaseField__stress_results(
    affine_phasefield, all_tensile_split, construct_mesh, subtests
):
    square = construct_mesh(ElemType.QUAD4, num_cells=2)

    with subtests.test("in plane strain, of a split defining it, has its Szz"):
        simu = affine_phasefield(square, pf.split.Bourdin())

        assert simu._stress_results == ["Sxx", "Syy", "Szz", "Sxy", "Svm", "stress"]

    with subtests.test("in plane strain, of a split not defining it, has no Szz"):
        simu = affine_phasefield(square, all_tensile_split)

        assert simu._stress_results == ["Sxx", "Syy", "Sxy"]

    with subtests.test("in plane stress always has its Szz"):
        simu = affine_phasefield(square, all_tensile_split)
        simu.material.is_plane_strain = False

        assert simu._stress_results == ["Sxx", "Syy", "Szz", "Sxy", "Svm", "stress"]

    with subtests.test("in 3D has the six components"):
        simu = affine_phasefield(construct_mesh(ElemType.HEXA8), pf.split.Bourdin())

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


def test_PhaseField__strain_results(
    affine_phasefield, all_tensile_split, construct_mesh, subtests
):
    square = construct_mesh(ElemType.QUAD4, num_cells=2)

    with subtests.test("in plane strain always has its Ezz"):
        simu = affine_phasefield(square, all_tensile_split)

        assert simu._strain_results == ["Exx", "Eyy", "Ezz", "Exy", "Evm", "strain"]

    with subtests.test("in plane stress, of a split not defining it, has no Ezz"):
        simu = affine_phasefield(square, all_tensile_split)
        simu.material.is_plane_strain = False

        assert simu._strain_results == ["Exx", "Eyy", "Exy"]

    with subtests.test("in 3D has the six components"):
        simu = affine_phasefield(construct_mesh(ElemType.HEXA8), pf.split.Bourdin())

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


def test_PhaseField__get_result(
    affine_phasefield,
    all_tensile_split,
    bar_phasefield,
    construct_mesh,
    inject,
    subtests,
):
    square = construct_mesh(ElemType.QUAD4, num_cells=2)
    slab = construct_mesh(ElemType.HEXA8, num_cells=(2, 2, 1))

    with subtests.test("computes every available result"):
        simu = inject(bar_phasefield(construct_mesh(ElemType.QUAD4, num_cells=(4, 1))))
        for result in simu.get_results_available():
            for at_nodes, N in (
                (True, simu.mesh.num_nodes),
                (False, simu.mesh.num_elements),
            ):
                values = simu.get_result(result, at_nodes=at_nodes)
                assert np.isfinite(values).all(), result
                assert np.ndim(values) == 0 or np.shape(values)[0] % N == 0

    with subtests.test("uz is the z displacement"):
        mesh = construct_mesh(ElemType.HEXA8, num_cells=(4, 1, 1))
        simu = bar_phasefield(mesh, strain=1e-4)

        uz = simu.get_result("uz")

        assert rel_error(uz, -v * 1e-4 * mesh.coord[:, 2]) < 1e-12

    for split in (
        pf.split.Bourdin(),
        pf.split.Miehe(),
        pf.split.Zhang(),
        pf.split.MieheStress(),
    ):
        with subtests.test("a 2D plane strain state is the 3D one", split=str(split)):
            simu_2d = affine_phasefield(square, split)
            simu_3d = affine_phasefield(slab, split)

            assert_same_results(simu_2d, simu_3d, ("stress", *STRESS_NAMES))
            assert_same_results(simu_2d, simu_3d, ("strain", *STRAIN_NAMES))

    for plane_strain in (True, False):
        with subtests.test(
            "a user split is Bourdin's in plane", plane_strain=plane_strain
        ):
            user = affine_phasefield(square, all_tensile_split)
            bourdin = affine_phasefield(square, pf.split.Bourdin())
            user.material.is_plane_strain = plane_strain
            bourdin.material.is_plane_strain = plane_strain

            assert_same_results(user, bourdin, ("Sxx", "Syy", "Sxy"))
            assert_same_results(user, bourdin, ("Exx", "Eyy", "Exy"))

    with subtests.test("Miehe plane strain Szz degrades the positive trace"):
        simu = affine_phasefield(square, pf.split.Miehe())
        lmbda = simu.material.get_lambda()
        g = (1 - DAMAGE) ** 2

        trace = result_e(simu, "Exx") + result_e(simu, "Eyy")
        expected = lmbda * (g * np.maximum(trace, 0) + np.minimum(trace, 0))

        assert np.allclose(result_e(simu, "Szz"), expected, rtol=1e-12)

    for split in (pf.split.Bourdin(), pf.split.Zhang()):
        with subtests.test(
            "plane stress Ezz is the undamaged Poisson contraction", split=str(split)
        ):
            simu = affine_phasefield(square, split)
            simu.material.is_plane_strain = False

            trace = result_e(simu, "Exx") + result_e(simu, "Eyy")

            assert np.allclose(result_e(simu, "Ezz"), -v / (1 - v) * trace, rtol=1e-12)


def test_PhaseField_get_results_displacement_matrix(
    bar_phasefield, construct_mesh, inject, subtests
):
    for dim, elem_type in ((2, ElemType.QUAD4), (3, ElemType.HEXA8)):
        with subtests.test("is one row per node and three columns", dim=dim):
            simu = inject(bar_phasefield(construct_mesh(elem_type)))
            nn = simu.mesh.num_nodes

            matrix = simu.get_results_displacement_matrix()

            assert matrix.shape == (nn, 3)
            assert np.array_equal(matrix[:, :dim], simu.displacement.reshape(nn, dim))
            assert np.all(matrix[:, dim:] == 0)


def test_PhaseField_get_results_at_nodes_and_elements(
    bar_phasefield, construct_mesh, subtests
):
    for dim, elem_type in ((2, ElemType.QUAD4), (3, ElemType.HEXA8)):
        simu = bar_phasefield(construct_mesh(elem_type))
        for details in (False, True):
            with subtests.test("are available results", dim=dim, details=details):
                nodes_field, elements_field = simu.get_results_at_nodes_and_elements(
                    details
                )

                assert set(nodes_field + elements_field) <= set(
                    simu.get_results_available()
                )


def test_PhaseField_get_results_iter_summary(
    phasefield, bar_phasefield, bar, tmp_path, subtests
):
    num_nodes = phasefield.mesh.num_nodes

    def step(simu, d, num_staggered_iterations=2):
        """A step as a solve leaves it: the damage `d` and the convergence record, saved."""
        simu._set_dofs_values(simu.D, np.full(num_nodes, d))
        simu._iter_record(
            num_staggered_iterations=num_staggered_iterations,
            time_iter=0.1,
            conv_iter=1e-7,
            damage_max=d,
        )
        simu.save_iter()

    step(phasefield, 0.2)

    with subtests.test("follows each iteration"):
        step(phasefield, 0.5)

        iterations, label_values = phasefield.get_results_iter_summary()

        assert iterations == [0, 1]
        assert all(values.shape == (2,) for _, values in label_values)
        damage = dict(label_values)[r"$\phi$"]
        assert damage[1] == phasefield.damage.max()

    with subtests.test("stores the max of the damage it saves"):
        phasefield.set_iter(0)
        phasefield.save_iter()

        damage = [
            phasefield._get_dict_results(i)["damage"]
            for i in range(phasefield.num_iterations)
        ]
        assert damage[1].max() != damage[0].max()
        for i, d in enumerate(damage):
            assert phasefield._get_dict_results(i)["damage_max"] == d.max()

    with subtests.test("of a folder run reads no result file"):
        phasefield.folder = str(tmp_path)
        for d in (0.6, 0.7):
            step(phasefield, d)
        iterations, label_values = phasefield.get_results_iter_summary()

        shutil.rmtree(os.path.join(phasefield.folder, "Results"))

        assert phasefield.get_results_iter_summary()[0] == iterations
        for (label, values), (_, expected) in zip(
            phasefield.get_results_iter_summary()[1], label_values
        ):
            assert np.array_equal(values, expected), label

    with subtests.test("of a save before any solve records no convergence"):
        simu = bar_phasefield(bar, d=0.3)

        simu.save_iter()

        results = simu._get_dict_results(0)
        assert np.all(results["damage"] == 0.3)
        assert (
            results["num_staggered_iterations"],
            results["conv_iter"],
            results["time_iter"],
        ) == (0, 0, 0)


def test_PhaseField_get_results_dict_energy(phasefield, inject, subtests):
    with subtests.test("adds the crack energy"):
        inject(phasefield)

        energies = list(phasefield.get_results_dict_energy().values())

        assert energies[2] == energies[0] + energies[1]


def test_PhaseField_set_results_iteration_summary(phasefield, capsys, subtests):
    with subtests.test("prints and keeps the step"):
        phasefield._set_dofs_values(
            phasefield.D, np.full(phasefield.mesh.num_nodes, 0.2)
        )
        phasefield._iter_record(
            num_staggered_iterations=2, time_iter=0.1, conv_iter=1e-7, damage_max=0.2
        )
        phasefield.save_iter()

        phasefield.set_results_iteration_summary(0, 1.0, "mm", percentage=0.5)

        summary = phasefield.get_results_iteration_summary()
        assert "1: 1.000mm" in summary
        assert "1: 1.000mm" in capsys.readouterr().out


def test_PhaseField_get_results_iteration_summary(phasefield, subtests):
    with subtests.test("is empty before any step"):
        assert phasefield.get_results_iteration_summary() == ""


def test_PhaseField_set_results_bc_summary(phasefield, subtests):
    with subtests.test("is kept"):
        phasefield.set_results_bc_summary("pulled")

        assert phasefield.get_results_bc_summary() == "pulled"


def test_PhaseField_get_results_bc_summary(phasefield, subtests):
    with subtests.test("is empty by default"):
        assert phasefield.get_results_bc_summary() == ""

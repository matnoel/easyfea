# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

from typing import Callable

import numpy as np
import pytest

from easyfea import ElemType, Mesh, models, simulations
from easyfea.fem import FeArray
from easyfea.models.mechanics.fracture import phasefield
from easyfea.simulations.mechanics.fracture import Irreversibility
from easyfea.simulations._utils import _concatenate
from easyfea.solvers import Newton

from tests._numerics import nearest_rows, rel_error
from ..._simus import he_at1_model, measure
from ... import _reference
from ..._fields import (
    STRAIN_NAMES,
    STRESS_NAMES,
    assert_same_results,
    bar_mesh,
    component,
    inject_affine,
    result_e,
    unit_slab,
    unit_square,
)
from ... import _ranks

regu = phasefield.regularization

E, v = 210e3, 0.3
GC, L0 = 2.7, 0.1
DAMAGE = 0.3
"""Uniform damage of the affine states."""
STRAIN = 0.02  # past the AT1 threshold, so both regularizations damage


def _simu(
    mesh: Mesh,
    split: phasefield.split._Split = phasefield.split.Bourdin(),
    regularization: regu._Regularization = regu.AT2(),
    d: float = 0.0,
    strain: float = STRAIN,
) -> simulations.mechanics.fracture.PhaseField:
    """A bar pulled by `strain`, its exact displacement and a uniform damage `d` injected: never solved."""
    material = models.mechanics.elastic.Isotropic(E, v, is_plane_strain=False)
    pfm = phasefield.PhaseField(
        GC,
        L0,
        split=split,
        regularization=regularization,
    )
    simu = simulations.mechanics.fracture.PhaseField(mesh, material, pfm)
    coord = mesh._get_function_space(simu.U).get_mesh().coord
    length = coord[:, 0].max()
    u = _reference.bar_displacement(
        coord,
        length,
        strain * length,
        v,
        mesh.dim,
    )
    simu._set_dofs_values(simu.U, u.ravel())
    simu._set_dofs_values(
        simu.D, np.full(mesh._get_function_space(simu.D).num_nodes, d)
    )
    return simu


def test_phase_field_bounded_damage_refuses_a_nonlinear_strategy(make_mesh_2d):
    mesh = _quad4(make_mesh_2d)
    simu = _simu(mesh)
    simu.irreversibility = Irreversibility.BOUND_CONSTRAIN
    simu.set_solver_nonlinear_strategy(Newton())

    with pytest.raises(NotImplementedError, match="bounds"):
        simu.solve()


@pytest.mark.mpi
def test_phase_field_refuses_bound_constrain_over_the_ranks(make_mesh_2d):
    pytest.importorskip("petsc4py")
    mesh = _quad4(make_mesh_2d)
    simu = _simu(mesh)
    simu.irreversibility = Irreversibility.BOUND_CONSTRAIN
    nodes_clamped = mesh.get_nodes_where(lambda x, y, z: x == 0)
    simu.add_dirichlet(nodes_clamped, [0, 0], ["x", "y"])

    with pytest.raises(NotImplementedError, match="BOUND_CONSTRAIN"):
        simu.solve()


def _quad4(make_mesh_2d) -> Mesh:
    return make_mesh_2d(elem_type=ElemType.QUAD4, is_organised=True)


def test_phase_field_uniform_history_drives_a_uniform_damage(subtests, make_mesh_2d):
    """Unsplit, the history is E·eps²/2; d = f / r then balances the damage system, its gradient term vanishing."""
    mesh = _quad4(make_mesh_2d)
    psip = E * STRAIN**2 / 2
    for regularization in (
        regu.AT1(),
        regu.AT2(),
    ):
        with subtests.test(regularization=str(regularization)):
            simu = _simu(mesh, regularization=regularization)
            Kd, _, _, Fd = simu.assemble(simu.D)

            d = _reference.homogeneous_damage(psip, GC, L0, str(regularization))
            residual = Kd @ np.full(mesh.num_nodes, d) - Fd

            history = simu.get_result("psip", at_nodes=False)
            assert rel_error(history, psip) < 1e-12
            assert rel_error(residual, 0.0, scale=np.abs(Fd).max()) < 1e-12


def test_phase_field_rejects_a_model_that_is_not_a_phase_field(make_mesh_2d):
    with pytest.raises(TypeError, match="phase_field_model"):
        simulations.mechanics.fracture.PhaseField(
            make_mesh_2d(), models.mechanics.elastic.Isotropic(), "not a model"
        )


def test_phase_field_rejects_an_isotropic_only_split_with_an_anisotropic_law(
    make_mesh_2d,
):
    mesh = _quad4(make_mesh_2d)
    law = models.mechanics.elastic.TransverselyIsotropic(
        El=11580, Et=500, Gl=450, vl=0.02, vt=0.44
    )
    pfm = phasefield.PhaseField(
        GC,
        L0,
        split=phasefield.split.Miehe(),
        regularization=regu.AT2(),
    )
    with pytest.raises(TypeError, match="only implemented"):
        simulations.mechanics.fracture.PhaseField(mesh, law, pfm)

    simu = _simu(mesh)
    simu.material = law
    simu.phase_field_model.split = phasefield.split.Miehe()
    with pytest.raises(TypeError, match="only implemented"):
        simu.solve()


def test_phase_field_3d_mesh_defines_zz_whatever_the_plane_flag(subtests, make_mesh_3d):
    mesh = make_mesh_3d(elem_type=ElemType.HEXA8, is_organised=True)
    for split in (phasefield.split.Amor(), phasefield.split.Miehe()):
        for is_plane_strain in (True, False):
            with subtests.test(split=str(split), is_plane_strain=is_plane_strain):
                material = models.mechanics.elastic.Isotropic(
                    E, v, is_plane_strain=is_plane_strain
                )
                pfm = phasefield.PhaseField(
                    GC, L0, split=split, regularization=regu.AT2()
                )
                simu = simulations.mechanics.fracture.PhaseField(mesh, material, pfm)
                assert simu.has_sigma3d
                assert simu.has_epsilon3d


def test_phase_field_uz_is_the_z_displacement(make_mesh_3d):
    mesh = make_mesh_3d(elem_type=ElemType.HEXA8, is_organised=True)
    simu = _simu(mesh, strain=1e-4)

    uz = simu.get_result("uz")

    assert rel_error(uz, -v * 1e-4 * mesh.coord[:, 2]) < 1e-12


def test_phase_field_displacement_is_the_elastic_dof_vector(make_mesh_2d):
    mesh = _quad4(make_mesh_2d)
    simu = _simu(mesh)

    ux = simu.displacement.reshape(mesh.num_nodes, 2)[:, 0]

    assert rel_error(ux, STRAIN * mesh.coord[:, 0]) < 1e-12
    assert np.array_equal(simu.get_result("ux"), ux)


def test_phase_field_damage_is_the_nodal_damage(make_mesh_2d):
    simu = _simu(_quad4(make_mesh_2d), d=0.3)

    assert simu.damage.shape == (simu.mesh.num_nodes,)
    assert np.all(simu.damage == 0.3)
    assert np.array_equal(simu.get_result("damage"), simu.damage)


def test_phase_field_save_iter_before_any_solve_saves_no_convergence(make_mesh_2d):
    simu = _simu(_quad4(make_mesh_2d), d=0.3)

    simu.save_iter()

    results = simu._get_dict_results(0)
    assert np.all(results["damage"] == 0.3)
    assert (
        results["num_staggered_iterations"],
        results["conv_iter"],
        results["time_iter"],
    ) == (0, 0, 0)


def test_phase_field_holds_the_given_material_and_model(make_mesh_2d):
    pfm = he_at1_model()
    material = models.mechanics.elastic.Isotropic()
    simu = simulations.mechanics.fracture.PhaseField(make_mesh_2d(), material, pfm)

    assert simu.phase_field_model is pfm
    assert simu.material is material
    assert simu.irreversibility is Irreversibility.HISTORY


CHANGES = {
    "E": lambda simu: setattr(simu.material, "E", 2 * simu.material.E),
    "v": lambda simu: setattr(simu.material, "v", 0.1),
    "split": lambda simu: setattr(
        simu.phase_field_model, "split", phasefield.split.Miehe()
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


def test_phase_field_model_change_flags_reassembly(
    subtests, make_mesh_2d, assert_change_flags_reassembly
):
    mesh = make_mesh_2d()
    for name, change in CHANGES.items():
        with subtests.test(change=name):
            simu = simulations.mechanics.fracture.PhaseField(
                mesh, models.mechanics.elastic.Isotropic(), he_at1_model()
            )

            assert_change_flags_reassembly(simu, lambda: change(simu))


def test_phase_field_model_swap_forgets_the_old_model(make_mesh_2d):
    old = he_at1_model()
    simu = simulations.mechanics.fracture.PhaseField(
        make_mesh_2d(), models.mechanics.elastic.Isotropic(), old
    )
    simu.assemble("displacement")
    simu.assemble("damage")
    assert not simu.needs_update

    other = he_at1_model()
    simu.phase_field_model = other
    assert simu.needs_update
    simu.assemble("displacement")
    simu.assemble("damage")

    old.Gc = 2 * old.Gc
    assert not simu.needs_update

    other.Gc = 2 * other.Gc
    assert simu.needs_update


def test_phase_field_needs_update_until_both_problems_are_assembled(make_mesh_2d):
    simu = simulations.mechanics.fracture.PhaseField(
        make_mesh_2d(), models.mechanics.elastic.Isotropic(), he_at1_model()
    )

    simu.assemble("displacement")
    assert simu.needs_update
    simu.assemble("damage")
    assert not simu.needs_update


def test_phase_field_detect_damage_compares_the_nodes_to_the_threshold(make_mesh_2d):
    simu = _simu(_quad4(make_mesh_2d), d=0.4)
    nodes = simu.mesh.nodes[:3]

    assert simu.detect_damage(nodes, threshold=0.2)
    assert not simu.detect_damage(nodes)
    assert not simu.detect_damage(np.array([], dtype=int), threshold=0.0)


def test_phase_field__compute_psi_elas_of_an_unsplit_bar_is_the_degraded_energy(
    make_mesh_2d,
):
    mesh = _quad4(make_mesh_2d)
    d = 0.3
    simu = _simu(mesh, d=d)
    psi = E * STRAIN**2 / 2

    assert (
        rel_error(simu._compute_psi_elas(), (1 - d) ** 2 * psi * measure(mesh)) < 1e-9
    )


def test_phase_field__compute_psi_crack_of_a_uniform_damage_has_no_gradient_term(
    make_mesh_2d,
):
    """1/2 dᵀ Kd d, whose reaction is Gc/l0 + 2 psi+ for AT2."""
    mesh = _quad4(make_mesh_2d)
    d = 0.3
    simu = _simu(mesh, d=d)
    r = GC / L0 + E * STRAIN**2

    assert rel_error(simu._compute_psi_crack(), r * d**2 / 2 * measure(mesh)) < 1e-12


def _one_order(mesh: Mesh, order: int) -> Mesh:
    """u and d at `order` on `mesh`."""
    U, D = (
        simulations.mechanics.fracture.PhaseField.U,
        simulations.mechanics.fracture.PhaseField.D,
    )
    return mesh._with_function_space(U, order)._with_function_space(D, order)


def test_phase_field_on_spaces_of_one_order_matches_the_bar(subtests, make_mesh_2d):
    d = 0.3
    psi = E * STRAIN**2 / 2
    r = GC / L0 + E * STRAIN**2
    for name, elem_type, order in (
        ("Q2 on QUAD4", ElemType.QUAD4, 2),
        ("Q1 on QUAD9", ElemType.QUAD9, 1),
    ):
        with subtests.test(name):
            mesh = make_mesh_2d(elem_type=elem_type, is_organised=True)
            mesh = _one_order(mesh, order)
            simu = _simu(mesh, d=d)
            area = measure(mesh)

            Sxx = simu.get_result("Sxx", at_nodes=False)
            damage = simu.get_result("damage")

            assert rel_error(Sxx, (1 - d) ** 2 * E * STRAIN) < 1e-9
            assert damage.shape == (mesh.num_nodes,)
            assert rel_error(damage, d) < 1e-12
            assert rel_error(simu._compute_psi_elas(), (1 - d) ** 2 * psi * area) < 1e-9
            assert rel_error(simu._compute_psi_crack(), r * d**2 / 2 * area) < 1e-12
            assert simu.detect_damage(mesh.nodes, threshold=0.2)


def test_phase_field_q2_on_quad4_is_the_straight_quad9(make_mesh_2d):
    """u and d varying in space: the damage system matches node by node."""

    def varying(mesh: Mesh) -> simulations.mechanics.fracture.PhaseField:
        simu = _simu(mesh)
        x, y, _ = mesh._get_function_space(simu.U).get_mesh().coord.T
        X, Y = x / x.max(), y / y.max()
        u = STRAIN * np.column_stack([x * (1 + Y), -v * y * X])
        simu._set_dofs_values(simu.U, u.ravel())
        simu._set_dofs_values(simu.D, 0.3 * X)
        return simu

    simu = varying(_one_order(_quad4(make_mesh_2d), 2))
    iso = varying(make_mesh_2d(elem_type=ElemType.QUAD9, is_organised=True))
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


def test_phase_field_solve_raises_when_u_and_d_differ_in_order(make_mesh_2d):
    mesh = _quad4(make_mesh_2d)._with_function_space(
        simulations.mechanics.fracture.PhaseField.U, 2
    )
    simu = _simu(mesh)

    with pytest.raises(ValueError, match="one order"):
        simu.solve()


def test_phase_field__compute_psi_ext_is_the_work_of_the_given_forces(make_mesh_2d):
    simu = _simu(_quad4(make_mesh_2d))
    f = np.linspace(-1, 1, simu.displacement.size)

    assert np.isclose(simu._compute_psi_ext(f), simu.displacement @ f, rtol=1e-14)
    assert simu._compute_psi_ext(np.zeros_like(f)) == 0
    with pytest.raises(AssertionError, match="f_n"):
        simu._compute_psi_ext(f[:-1])


def test_phase_field__compute_epsilon_is_per_group_and_matches_the_bar():
    mesh = bar_mesh("QUAD4+TRI3")
    simu = _simu(mesh, phasefield.split.Amor(), strain=1e-4)

    Exx = component(simu._compute_epsilon(), mesh, 0)

    assert rel_error(Exx, 1e-4) < 1e-10


def test_phase_field__compute_sigma_is_per_group_and_uniaxial():
    mesh = bar_mesh("QUAD4+TRI3")
    simu = _simu(mesh, phasefield.split.Amor(), strain=1e-4)

    stress = simu._compute_sigma()

    assert rel_error(component(stress, mesh, 0), E * 1e-4) < 1e-10
    assert rel_error(component(stress, mesh, 1), 0.0, scale=E * 1e-4) < 1e-10


def test_phase_field__compute_sigma_of_a_uniaxial_3d_strain_is_finite_with_miehe(
    make_mesh_3d,
):
    mesh = make_mesh_3d(elem_type=ElemType.HEXA8, is_organised=True)
    simu = _simu(mesh, phasefield.split.Miehe(), d=0.3)

    assert np.isfinite(_concatenate(simu._compute_sigma())).all()


def test_phase_field_results_name_names_the_run_after_its_models(make_mesh_2d):
    simu = _simu(_quad4(make_mesh_2d))

    assert simu.get_results_name() == "Isotropic_Bourdin_AT2_PlaneStress"
    assert simu.get_results_name({}) == "Isotropic_Bourdin_AT2_PlaneStress"


def test_phase_field_results_name_appends_the_options_in_a_subfolder(make_mesh_2d):
    simu = _simu(_quad4(make_mesh_2d))

    name = simu.get_results_name({"tol_conv": 1e-2, "num_l0": 4})

    assert name == "Isotropic_Bourdin_AT2_PlaneStress/tol_conv=0.01_num_l0=4"


def test_phase_field_results_name_leaves_out_the_default_irreversibility(make_mesh_2d):
    simu = _simu(_quad4(make_mesh_2d))
    assert simu.irreversibility is Irreversibility.HISTORY
    assert "HISTORY" not in simu.get_results_name()

    simu.irreversibility = Irreversibility.HISTORY_DAMAGE

    assert simu.get_results_name().endswith("_HISTORY_DAMAGE")


def test_phase_field_results_name_shows_the_formulation(make_mesh_2d):
    simu = _simu(_quad4(make_mesh_2d))
    assert simu.get_results_name().endswith("_PlaneStress")

    simu.material.is_plane_strain = True

    assert simu.get_results_name().endswith("_PlaneStrain")


def test_phase_field_results_name_creates_no_folder(make_mesh_2d, tmp_path):
    simu = _simu(_quad4(make_mesh_2d))

    simu.get_results_name({"tol_conv": 1e-2, "num_l0": 4})

    assert list(tmp_path.iterdir()) == []


UNLOADED = [1, 3, 2, 1]
"""Bar end displacements at its bottom, in units of `L0`: loaded then unloaded, so that the history field outlives psi+."""


def _pulled_steps(
    simu: simulations.mechanics.fracture.PhaseField,
    loads: list[float],
    save: Callable[[int], bool] = lambda step: True,
    between: Callable[
        [simulations.mechanics.fracture.PhaseField], object
    ] = lambda simu: None,
) -> None:
    """Pulls the bar end to each of `loads`, twice as far at its top, converged on d alone; calls `between` after each solve and saves the steps `save` picks."""
    mesh = simu.mesh
    length, height = mesh.coord[:, :2].max(0)
    nodes_pulled = mesh.get_nodes_where(lambda x, y, z: x == length)
    for step, ud in enumerate(loads):
        simu.reset_bc()
        _reference.add_bar_supports(simu)
        simu.add_dirichlet(
            nodes_pulled, [lambda x, y, z: ud * L0 * (1 + y / height)], ["x"]
        )
        simu.solve(tol_conv=1e-6, conv_option=0)
        between(simu)
        if save(step):
            simu.save_iter()


def _two_groups() -> simulations.mechanics.fracture.PhaseField:
    material = models.mechanics.elastic.Isotropic(E, v, is_plane_strain=False)
    pfm = phasefield.PhaseField(
        GC,
        L0,
        split=phasefield.split.Bourdin(),
        regularization=regu.AT2(),
    )
    return simulations.mechanics.fracture.PhaseField(
        bar_mesh("QUAD4+TRI3"), material, pfm
    )


def test_phase_field_history_of_every_group_survives_unloading_and_set_iter():
    simu = _two_groups()
    _pulled_steps(simu, UNLOADED)
    history = [simu.get_result("psip", at_nodes=False, iter=i) for i in range(4)]

    assert len(simu.mesh.get_list_group_elem()) == 2
    assert np.all(history[0] > 0)
    assert np.all(history[1] >= history[0]) and np.any(history[1] > history[0])
    assert np.array_equal(history[2], history[1])
    assert np.array_equal(history[3], history[1])


def test_phase_field_saving_every_step_or_once_gives_the_same_damage():
    every_step, once = _two_groups(), _two_groups()

    _pulled_steps(every_step, UNLOADED)
    _pulled_steps(once, UNLOADED, save=lambda step: step == len(UNLOADED) - 1)

    assert np.array_equal(once.damage, every_step.damage)


def test_phase_field_result_psip_between_steps_leaves_the_next_step_alone():
    looked, unlooked = _two_groups(), _two_groups()

    _pulled_steps(looked, UNLOADED, between=lambda simu: simu.get_result("psip"))
    _pulled_steps(unlooked, UNLOADED)

    assert np.array_equal(looked.damage, unlooked.damage)


def test_phase_field_solves_with_a_user_split_that_implements_only_compute(
    make_mesh_2d,
):
    class MySplit(phasefield.split._Split):
        def compute(self, law, epsilon):
            C = self._get_stiffness(law, epsilon)
            return C, FeArray.zeros(*C.shape)

    material = models.mechanics.elastic.Isotropic(E, v, is_plane_strain=False)
    pfm = phasefield.PhaseField(GC, L0, split=MySplit(), regularization=regu.AT2())
    simu = simulations.mechanics.fracture.PhaseField(
        _quad4(make_mesh_2d), material, pfm
    )
    _reference.pull_bar(simu, 1e-4)

    _, _, converged = simu.solve(1e-6, 50, conv_option=0)

    assert converged


def test_phase_field_rejects_an_a_that_does_not_match_the_mesh_dimension(make_mesh_2d):
    pfm = phasefield.PhaseField(
        GC,
        L0,
        split=phasefield.split.Bourdin(),
        regularization=regu.AT2(),
        A=np.eye(3),
    )
    simu = simulations.mechanics.fracture.PhaseField(
        _quad4(make_mesh_2d), models.mechanics.elastic.Isotropic(E, v), pfm
    )

    with pytest.raises(ValueError, match="A must be"):
        simu.assemble(simu.D)


def test_phase_field_irreversibility_rejects_a_non_member(make_mesh_2d):
    simu = _simu(_quad4(make_mesh_2d))

    with pytest.raises(TypeError, match="irreversibility"):
        simu.irreversibility = "HISTORY"  # type: ignore[assignment]


# ----------------------------------------------
# 2D results: zz, vm and whole tensors from the 6-component state
# ----------------------------------------------


def _affine_phasefield(
    mesh: Mesh, split: phasefield.split._Split, d: float = DAMAGE
) -> simulations.mechanics.fracture.PhaseField:
    material = models.mechanics.elastic.Isotropic(E, v)
    pfm = phasefield.PhaseField(
        GC,
        L0,
        split=split,
        regularization=regu.AT2(),
    )
    simu = simulations.mechanics.fracture.PhaseField(mesh, material, pfm)
    inject_affine(simu, simu.U)
    simu._set_dofs_values(
        simu.D, np.full(mesh._get_function_space(simu.D).num_nodes, d)
    )
    return simu


def test_phase_field_2d_plane_strain_results_are_the_3d_ones(subtests):
    for split in (
        phasefield.split.Bourdin(),
        phasefield.split.Miehe(),
        phasefield.split.Zhang(),
        phasefield.split.MieheStress(),
    ):
        with subtests.test(split=str(split)):
            simu_2d = _affine_phasefield(unit_square(), split)
            simu_3d = _affine_phasefield(unit_slab(), split)

            assert_same_results(simu_2d, simu_3d, ("stress", *STRESS_NAMES))
            assert_same_results(simu_2d, simu_3d, ("strain", *STRAIN_NAMES))


class _AllTensile(phasefield.split._Split):
    """A user split: all of C is tensile, Bourdin's stiffnesses without its zz rules."""

    def compute(self, law, epsilon):
        C = self._get_stiffness(law, epsilon)
        return C, FeArray.zeros(*C.shape)


IN_PLANE_STRESS = ("Sxx", "Syy", "Sxy")
IN_PLANE_STRAIN = ("Exx", "Eyy", "Exy")


def test_phase_field_2d_results_of_an_all_tensile_user_split_are_bourdin_ones(
    subtests,
):
    for plane_strain in (True, False):
        with subtests.test(plane_strain=plane_strain):
            user = _affine_phasefield(unit_square(), _AllTensile())
            bourdin = _affine_phasefield(unit_square(), phasefield.split.Bourdin())
            user.material.is_plane_strain = plane_strain
            bourdin.material.is_plane_strain = plane_strain

            assert_same_results(user, bourdin, IN_PLANE_STRESS)
            assert_same_results(user, bourdin, IN_PLANE_STRAIN)


def test_phase_field_user_split_offers_no_zz_it_does_not_define(subtests):
    for plane_strain, missing in (
        (True, ("Szz", "Svm")),
        (False, ("Ezz", "Evm")),
    ):
        with subtests.test(plane_strain=plane_strain):
            simu = _affine_phasefield(unit_square(), _AllTensile())
            simu.material.is_plane_strain = plane_strain

            assert set(missing).isdisjoint(simu.get_results_available())
            with pytest.raises(ValueError, match="is not a result"):
                simu.get_result(missing[0])


def test_phase_field_plane_stress_user_split_solves_to_bourdin_displacement(
    make_mesh_2d,
):
    """The stiffness the solve assembles is the one of the stress the split gives."""

    def solved(split: phasefield.split._Split) -> np.ndarray:
        material = models.mechanics.elastic.Isotropic(E, v, is_plane_strain=False)
        pfm = phasefield.PhaseField(GC, L0, split=split, regularization=regu.AT2())
        simu = simulations.mechanics.fracture.PhaseField(
            _quad4(make_mesh_2d), material, pfm
        )
        _reference.pull_bar(simu, 1e-4)
        simu.solve(1e-6, 50, conv_option=0)
        return simu.displacement

    u_user = solved(_AllTensile())
    u_bourdin = solved(phasefield.split.Bourdin())

    assert rel_error(u_user, u_bourdin) < 1e-12


def test_phase_field_miehe_plane_strain_szz_degrades_the_positive_trace():
    simu = _affine_phasefield(unit_square(), phasefield.split.Miehe())
    lmbda = simu.material.get_lambda()
    g = (1 - DAMAGE) ** 2

    trace = result_e(simu, "Exx") + result_e(simu, "Eyy")
    expected = lmbda * (g * np.maximum(trace, 0) + np.minimum(trace, 0))

    assert np.allclose(result_e(simu, "Szz"), expected, rtol=1e-12)


def test_phase_field_plane_stress_ezz_is_the_undamaged_poisson_contraction(subtests):
    for split in (phasefield.split.Bourdin(), phasefield.split.Zhang()):
        with subtests.test(split=str(split)):
            simu = _affine_phasefield(unit_square(), split)
            simu.material.is_plane_strain = False

            trace = result_e(simu, "Exx") + result_e(simu, "Eyy")

            assert np.allclose(result_e(simu, "Ezz"), -v / (1 - v) * trace, rtol=1e-12)


def test_phase_field_offers_zz_only_where_the_split_defines_it(subtests):
    cases = {
        (phasefield.split.Amor(), False): ("Svm", "Szz", "stress"),
        (phasefield.split.He(), False): ("Svm", "Szz", "stress"),
        (phasefield.split.SpectralStrain(), False): ("Svm", "Szz", "stress"),
        (phasefield.split.SpectralStress(), False): ("Svm", "Szz", "stress"),
        (phasefield.split.Miehe(), True): ("Evm", "Ezz", "strain"),
        (phasefield.split.MieheStress(), True): ("Evm", "Ezz", "strain"),
    }
    for (split, plane_stress), missing in cases.items():
        with subtests.test(split=str(split), plane_stress=plane_stress):
            simu = _affine_phasefield(unit_square(), split)
            simu.material.is_plane_strain = not plane_stress

            available = simu.get_results_available()

            assert set(missing).isdisjoint(available)
            assert {"Sxx", "Syy", "Sxy", "Exx", "Eyy", "Exy"} <= set(available)
            assert np.isfinite(result_e(simu, "Sxx")).all()
            with pytest.raises(ValueError, match="is not a result"):
                simu.get_result(missing[0])
            element_fields = simu.get_results_node_fields_element_fields(True)[1]
            assert set(missing).isdisjoint(element_fields)


# ----------------------------------------------
# Over the ranks (`mpi` marker)
# ----------------------------------------------


@pytest.mark.mpi
@pytest.mark.usefixtures("petsc")
def test_phase_field_solve_over_the_ranks_matches_the_serial_solve():
    _ranks.check_solve("phasefield")
    _ranks.check_gather("phasefield")


@pytest.mark.mpi
@pytest.mark.usefixtures("petsc")
def test_phase_field_solve_over_the_ranks_leaves_the_ghost_rows_equal_to_their_owners():
    _ranks.check_ghost_rows("phasefield")

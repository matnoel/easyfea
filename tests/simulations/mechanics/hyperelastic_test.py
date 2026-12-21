# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import numpy as np

import pytest

from easyfea import ElemType, models, simulations
from easyfea.fem import FeArray, Kinematics, MatrixType, operators
from easyfea.simulations import integrate_terms, time_schemes
from easyfea.simulations._utils import _concatenate
from easyfea.utilities import mpi

from tests import _ranks
from tests._checks import rel_error
from tests.simulations.mechanics._checks import (
    GRAD,
    green_lagrange_xx,
    STRAIN_NAMES,
    STRESS_NAMES,
    assert_same_results,
    component,
    result_e,
)

LMBDA, MU = 1e5, 8e4
STRAIN = 1e-4
HYPERELASTIC = simulations.mechanics.Hyperelastic.U


@pytest.mark.mpi(serial=True)
def test_Hyperelastic(make_hyperelastic, construct_mesh, solve_step, subtests):
    if mpi.SIZE > 1:
        with subtests.test("solves over the ranks like the serial run"):
            _ranks.check_solve("newton")
            _ranks.check_gather("newton")
        return

    with subtests.test("holds the given material"):
        material = models.mechanics.hyperelastic.NeoHookean(K=1e3)

        simu = make_hyperelastic(construct_mesh(ElemType.QUAD4), material)

        assert simu.material is material

    with subtests.test(
        "its default Newton stops at the same accuracy whatever the units"
    ):
        NeoHookean = models.mechanics.hyperelastic.NeoHookean
        soft = make_hyperelastic(
            construct_mesh(ElemType.HEXA8, num_cells=(4, 1, 1)), NeoHookean(1e-7)
        )
        unit = make_hyperelastic(
            construct_mesh(ElemType.HEXA8, num_cells=(4, 1, 1)), NeoHookean(1.0)
        )
        solve_step(soft, strain=0.25, clamped=True)
        solve_step(unit, strain=0.25, clamped=True)

        assert rel_error(soft.displacement, unit.displacement) < 1e-10


def test_Hyperelastic_get_field_components(make_hyperelastic, construct_mesh, subtests):
    with subtests.test("follow the dimension"):
        assert make_hyperelastic(
            construct_mesh(ElemType.QUAD4)
        ).get_field_components() == [
            "x",
            "y",
        ]
        assert make_hyperelastic(
            construct_mesh(ElemType.HEXA8)
        ).get_field_components() == [
            "x",
            "y",
            "z",
        ]


def test_Hyperelastic_matrix_type(svk_bar, construct_mesh, subtests):
    with subtests.test("sets the rule the results are sampled at"):
        simu = svk_bar(construct_mesh(ElemType.TRI3, num_cells=(4, 1)))
        simu.assemble()
        assert not simu.needs_update
        assert simu.matrix_type == MatrixType.RIGI

        simu.matrix_type = MatrixType.MASS

        assert simu.needs_update
        Exx = component(simu._compute_green_lagrange(), simu.mesh, 0, MatrixType.MASS)
        assert rel_error(Exx, green_lagrange_xx(STRAIN)) < 1e-10


def test_Hyperelastic_displacement(make_hyperelastic, construct_mesh, subtests):
    with subtests.test("is the dof vector"):
        mesh = construct_mesh(ElemType.QUAD4, num_cells=(4, 1))
        simu = make_hyperelastic(mesh)
        u = np.linspace(0, 1, mesh.num_nodes * 2)
        simu._set_dofs_values(simu.field, u, 2 * u, 3 * u)

        assert np.array_equal(simu.displacement, u)


def test_Hyperelastic_velocity(make_hyperelastic, construct_mesh, subtests):
    with subtests.test("is the velocity dof vector"):
        mesh = construct_mesh(ElemType.QUAD4, num_cells=(4, 1))
        simu = make_hyperelastic(mesh)
        simu.set_solver_hyperbolic_algorithm(0.1)
        u = np.linspace(0, 1, mesh.num_nodes * 2)
        simu._set_dofs_values(simu.field, u, 2 * u, 3 * u)

        assert np.array_equal(simu.velocity, 2 * u)


def test_Hyperelastic_accel(make_hyperelastic, construct_mesh, subtests):
    with subtests.test("is the acceleration dof vector"):
        mesh = construct_mesh(ElemType.QUAD4, num_cells=(4, 1))
        simu = make_hyperelastic(mesh)
        simu.set_solver_hyperbolic_algorithm(0.1)
        u = np.linspace(0, 1, mesh.num_nodes * 2)
        simu._set_dofs_values(simu.field, u, 2 * u, 3 * u)

        assert np.array_equal(simu.accel, 3 * u)


def test_Hyperelastic_get_list_term(
    make_hyperelastic,
    construct_mesh,
    dofs_of_iso,
    inject_uneven_stretch,
    subtests,
):
    bar = construct_mesh(ElemType.QUAD4, num_cells=(4, 1))

    def tangent(simu) -> np.ndarray:
        """Tangent matrix and residual at the injected displacement."""
        K, b = simu._assemble_solver_system(x={simu.field: simu.displacement})
        return K.toarray(), b

    def deformed(thickness: float = 1.0):
        simu = make_hyperelastic(bar, thickness=thickness)
        simu._set_dofs_values(simu.field, 0.05 * np.sin(bar.coord[:, :2]).ravel())
        return simu

    with subtests.test("the thickness scales the assembly, not the displacement"):
        (K_thin, _), (K_thick, _) = tangent(deformed()), tangent(deformed(3.0))

        assert rel_error(K_thick, 3 * K_thin) < 1e-8
        assert abs(K_thin).max() > 0

    with subtests.test("a thickness write is used by the next assembly"):
        simu = deformed()
        K, _ = tangent(simu)
        simu.assemble()
        assert not simu.needs_update

        simu.thickness = 4.0

        assert simu.needs_update
        assert rel_error(tangent(simu)[0], 4 * K) < 1e-8

    with subtests.test("an autodiff law assembles like the shipped one"):
        jax = pytest.importorskip("jax")
        jax.config.update("jax_enable_x64", True)
        jnp = jax.numpy
        K, K1, K2 = 200.0, 30.0, 8.0

        def ciarlet_geymonat(C):
            I1, I3 = jnp.trace(C), jnp.linalg.det(C)
            I2 = (I1**2 - jnp.trace(C @ C)) / 2
            J1, J2, J = I1 * I3 ** (-1 / 3), I2 * I3 ** (-2 / 3), jnp.sqrt(I3)
            return K1 * (J1 - 3) + K2 * (J2 - 3) + K * (J - 1 - jnp.log(J))

        mesh = construct_mesh(ElemType.HEXA8, num_cells=2)
        u = 0.05 * np.sin(mesh.coord).ravel()

        def assembled(material) -> tuple[np.ndarray, np.ndarray]:
            simu = make_hyperelastic(mesh, material)
            K, b = simu._assemble_solver_system(x={simu.field: u})
            return K.toarray(), b

        K_autodiff, F_autodiff = assembled(
            models.mechanics.hyperelastic.AutoDiff(ciarlet_geymonat)
        )
        K_shipped, F_shipped = assembled(
            models.mechanics.hyperelastic.CiarletGeymonat(K1=K1, K2=K2, K=K)
        )

        assert rel_error(K_autodiff, K_shipped) < 1e-10
        assert rel_error(F_autodiff, F_shipped) < 1e-10

    with subtests.test("the viscosity enters the residual once"):
        eta = 100.0
        rng = np.random.default_rng(4)
        mesh = construct_mesh(ElemType.QUAD4, num_cells=(6, 1))
        material = models.mechanics.hyperelastic.NeoHookean(K=5.0e4)
        material.eta = eta
        simu = make_hyperelastic(mesh, material)
        simu.set_solver_hyperbolic_algorithm(0.05, time_schemes.hyperbolic.Midpoint)

        # any configuration with a non-zero velocity will do; equilibrium is not needed
        field_name = simu.field
        n = mesh.num_nodes * 2
        simu._set_dofs_values(
            field_name,
            rng.standard_normal(n) * 0.05,
            rng.standard_normal(n) * 0.5,
            rng.standard_normal(n) * 0.5,
        )
        x = {field_name: rng.standard_normal(n) * 0.05}
        group_elem = mesh.group_elem

        def f_e() -> np.ndarray:
            list_contribution = integrate_terms(
                simu, simu.get_list_term(x, field_name), field_name
            )
            return sum(
                contribution.get_scaled()
                for contribution in list_contribution
                if contribution.slot in "FR" and contribution.group is group_elem
            )

        F_visco = f_e()
        material.eta = 0.0
        F_plain = f_e()
        material.eta = eta

        u_t, v_t, _ = simu._get_trial_fields_at_t(field_name, x)
        kinematics = Kinematics(group_elem, u_t, MatrixType.RIGI)
        _, R_e, _ = operators.nonlinear.kelvin_voigt_damping(material, kinematics, v_t)

        assert np.abs(R_e).max() > 0
        assert rel_error(F_plain - F_visco, R_e) < 1e-10

    def stretched_box(elem_type: ElemType, order: int | None = None):
        """NeoHookean unit box of 2 × 2 × 2 cells stretched unevenly along x, injected: never solved, P`order` u if given."""
        mesh = construct_mesh(elem_type, num_cells=2)
        if order is not None:
            mesh = mesh._with_function_space(HYPERELASTIC, order)
        simu = make_hyperelastic(mesh, models.mechanics.hyperelastic.NeoHookean(K=1.0))
        inject_uneven_stretch(simu, 0.05)
        return simu

    with subtests.test("P2 on TETRA4 is the straight TETRA10"):
        simu = stretched_box(ElemType.TETRA4, 2)
        iso = stretched_box(ElemType.TETRA10)
        dofs = dofs_of_iso(simu, iso)

        K, K_iso = simu.assemble()[0], iso.assemble()[0][dofs][:, dofs]

        assert rel_error(K.toarray(), K_iso.toarray()) < 1e-12
        svm = simu.get_result("Svm", at_nodes=False)
        assert rel_error(svm, iso.get_result("Svm", at_nodes=False)) < 1e-12
        energy, energy_iso = (s.get_result("strain_energy") for s in (simu, iso))
        assert rel_error(energy, energy_iso) < 1e-12

    with subtests.test("K per element reaches the assembly"):
        mesh = construct_mesh(ElemType.QUAD4, num_cells=(2, 1))
        u = 0.1 * mesh.coord[:, :2].ravel() ** 2

        def tangent_of(K: float | np.ndarray) -> np.ndarray:
            simu = make_hyperelastic(mesh, models.mechanics.hyperelastic.NeoHookean(K))
            return simu._assemble_solver_system(x={simu.field: u})[0].toarray()

        assert np.array_equal(tangent_of(np.array([3.0, 3.0])), tangent_of(3.0))
        expected = 3.0 * tangent_of(np.array([1.0, 0.0]))
        expected += 5.0 * tangent_of(np.array([0.0, 1.0]))
        assert rel_error(tangent_of(np.array([3.0, 5.0])), expected) < 1e-14
        assert rel_error(tangent_of(np.array([3.0, 5.0])), tangent_of(3.0)) > 0.1


def test_Hyperelastic_get_results_available(
    block,
    make_hyperelastic,
    construct_mesh,
    subtests,
):
    def block(available, names):
        """Whether `names` come in a row in `available`."""
        start = available.index(names[0])
        return available[start : start + len(names)] == names

    with subtests.test("include the displacement matrix"):
        simu = make_hyperelastic(construct_mesh(ElemType.QUAD4))

        assert "displacement_matrix" in simu.get_results_available()

    for elem_type in (ElemType.QUAD4, ElemType.HEXA8):
        with subtests.test("list stress, pk2, pk1 then strain", elem_type=elem_type):
            simu = make_hyperelastic(construct_mesh(elem_type))

            assert block(
                simu.get_results_available(),
                [
                    *simu._stress_results,
                    *simu._pk2_results,
                    *simu._pk1_results,
                    *simu._strain_results,
                ],
            )


def test_Hyperelastic__stress_results(make_hyperelastic, construct_mesh, subtests):
    with subtests.test("in 2D has its Szz"):
        simu = make_hyperelastic(construct_mesh(ElemType.QUAD4))

        assert simu._stress_results == ["Sxx", "Syy", "Szz", "Sxy", "Svm", "stress"]

    with subtests.test("in 3D has the six components"):
        simu = make_hyperelastic(construct_mesh(ElemType.HEXA8))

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


def test_Hyperelastic__strain_results(make_hyperelastic, construct_mesh, subtests):
    with subtests.test("in 2D has its Ezz and names the Green-Lagrange tensor"):
        simu = make_hyperelastic(construct_mesh(ElemType.QUAD4))

        assert simu._strain_results == [
            "Exx",
            "Eyy",
            "Ezz",
            "Exy",
            "Evm",
            "green_lagrange",
        ]

    with subtests.test("in 3D has the six components"):
        simu = make_hyperelastic(construct_mesh(ElemType.HEXA8))

        assert simu._strain_results == [
            "Exx",
            "Eyy",
            "Ezz",
            "Eyz",
            "Exz",
            "Exy",
            "Evm",
            "green_lagrange",
        ]


def test_Hyperelastic__pk2_results(make_hyperelastic, construct_mesh, subtests):
    with subtests.test("in 2D has its zz, no von Mises"):
        simu = make_hyperelastic(construct_mesh(ElemType.QUAD4))

        assert simu._pk2_results == ["pk2xx", "pk2yy", "pk2zz", "pk2xy", "pk2"]

    with subtests.test("in 3D has the six components"):
        simu = make_hyperelastic(construct_mesh(ElemType.HEXA8))

        assert simu._pk2_results == [
            "pk2xx",
            "pk2yy",
            "pk2zz",
            "pk2yz",
            "pk2xz",
            "pk2xy",
            "pk2",
        ]


def test_Hyperelastic__pk1_results(make_hyperelastic, construct_mesh, subtests):
    with subtests.test("in 2D is row by row with its zz, no von Mises"):
        simu = make_hyperelastic(construct_mesh(ElemType.QUAD4))

        assert simu._pk1_results == ["pk1xx", "pk1xy", "pk1yx", "pk1yy", "pk1zz", "pk1"]

    with subtests.test("in 3D has the nine components, row by row"):
        simu = make_hyperelastic(construct_mesh(ElemType.HEXA8))

        assert simu._pk1_results == [
            *(f"pk1{i}{j}" for i in "xyz" for j in "xyz"),
            "pk1",
        ]


def test_Hyperelastic__get_result(
    make_hyperelastic,
    construct_mesh,
    inject,
    inject_affine,
    svk_bar,
    bar_meshes,
    subtests,
):
    with subtests.test("computes every available result"):
        mesh = construct_mesh(ElemType.QUAD4, num_cells=(4, 1))
        simu = inject(make_hyperelastic(mesh))
        for result in simu.get_results_available():
            for at_nodes, N in ((True, mesh.num_nodes), (False, mesh.num_elements)):
                values = simu.get_result(result, at_nodes=at_nodes)
                assert np.isfinite(values).all(), result
                assert np.ndim(values) == 0 or np.shape(values)[0] % N == 0

    laws = {
        "SaintVenantKirchhoff": lambda: (
            models.mechanics.hyperelastic.SaintVenantKirchhoff(1.2, 0.8)
        ),
        "NeoHookean": lambda: models.mechanics.hyperelastic.NeoHookean(0.8),
    }
    for name, law in laws.items():
        with subtests.test("a 2D plane strain state is the 3D one", law=name):
            simu_2d = make_hyperelastic(
                construct_mesh(ElemType.QUAD4, num_cells=2), law()
            )
            simu_3d = make_hyperelastic(
                construct_mesh(ElemType.HEXA8, num_cells=(2, 2, 1)), law()
            )
            for simu in (simu_2d, simu_3d):
                inject_affine(simu, simu.field, 10 * GRAD)

            assert np.abs(result_e(simu_2d, "Szz")).max() > 0
            assert_same_results(
                simu_2d,
                simu_3d,
                ("stress", "pk2", *STRESS_NAMES),
            )
            assert_same_results(simu_2d, simu_3d, ("green_lagrange", *STRAIN_NAMES))

    columns = {f"pk2{c}": i for i, c in enumerate(("xx", "yy", "zz", "yz", "xz", "xy"))}
    columns |= {
        f"pk1{i}{j}": 3 * a + b
        for a, i in enumerate("xyz")
        for b, j in enumerate("xyz")
    }
    for name, mesh in bar_meshes.items():
        with subtests.test(
            "reads a pk component as its column of the tensor", mesh=name
        ):
            simu = svk_bar(mesh, 0.3)
            for tensor, components in (
                ("pk2", simu._pk2_results[:-1]),
                ("pk1", simu._pk1_results[:-1]),
            ):
                whole = simu.get_result(tensor, at_nodes=False)
                for component in components:
                    values = simu.get_result(component, at_nodes=False)
                    assert np.allclose(
                        values,
                        whole[:, columns[component]],
                        rtol=1e-12,
                        atol=1e-12 * np.abs(whole).max(),
                    )

    with subtests.test("rejects a name that is not a component"):
        simu = svk_bar(bar_meshes["TRI3"])
        for wrong in ("pk1vm", "pk2vm", "pk1xz", "pk2yz", "Sxz2"):
            with pytest.raises(ValueError, match="is not a result"):
                simu.get_result(wrong)


def test_Hyperelastic__compute_strain_energy(svk_bar, bar_meshes, subtests):
    """W, written in the invariants of C, cancels O(lmbda) terms down to lmbda·eps²: stretched 1 % for a 1e-10 floor."""
    strain = 1e-2
    for name in ("TRI3", "HEXA8+PRISM6"):
        with subtests.test("of an SVK stretch is half (lmbda + 2mu) Exx² V", mesh=name):
            mesh = bar_meshes[name]
            simu = svk_bar(mesh, strain)
            volume = mesh.area if mesh.dim == 2 else mesh.volume
            expected = (LMBDA + 2 * MU) * green_lagrange_xx(strain) ** 2 / 2 * volume

            W_e = _concatenate(simu._compute_strain_energy())

            assert rel_error(simu.get_result("strain_energy"), expected) < 1e-10
            assert W_e.shape == (mesh.num_elements,)
            assert rel_error(W_e.sum(), expected) < 1e-10


def test_Hyperelastic__compute_jacobian(
    svk_bar, make_hyperelastic, bar_meshes, subtests
):
    strain = 1e-2
    for name in ("TRI3", "HEXA8+PRISM6"):
        with subtests.test("of a stretch is the volume ratio", mesh=name):
            mesh = bar_meshes[name]
            simu = svk_bar(mesh, strain)

            J_e = _concatenate(simu._compute_jacobian())

            assert J_e.shape == (mesh.num_elements,)
            assert np.abs(J_e - (1 + strain)).max() < 1e-12
            J_mass = _concatenate(simu._compute_jacobian(MatrixType.MASS))
            assert np.abs(J_mass - J_e).max() < 1e-12
    with subtests.test("of a stretch on P2 u is the volume ratio"):
        mesh = bar_meshes["TRI3"]._with_function_space(HYPERELASTIC, 2)
        material = models.mechanics.hyperelastic.SaintVenantKirchhoff(LMBDA, MU)
        simu = make_hyperelastic(mesh, material)
        coord = simu._get_function_space().coord
        u = np.zeros((coord.shape[0], 2))
        u[:, 0] = strain * coord[:, 0]
        simu._set_dofs_values(simu.field, u.ravel())

        J_e = _concatenate(simu._compute_jacobian())

        assert np.abs(J_e - (1 + strain)).max() < 1e-12


def test_Hyperelastic__compute_green_lagrange(svk_bar, bar_meshes, subtests):
    for name, mesh in bar_meshes.items():
        with subtests.test("of an SVK stretch is per group", mesh=name):
            simu = svk_bar(mesh)

            Exx = component(simu._compute_green_lagrange(), mesh, 0)

            assert rel_error(Exx, green_lagrange_xx(STRAIN)) < 1e-10


def test_Hyperelastic__compute_second_piola_kirchhoff(
    svk_bar, make_hyperelastic, bar_meshes, subtests
):
    Exx = green_lagrange_xx(STRAIN)
    for name, mesh in bar_meshes.items():
        with subtests.test("of an SVK stretch is lmbda tr(E) + 2mu E", mesh=name):
            simu = svk_bar(mesh)

            stress = simu._compute_second_piola_kirchhoff()

            Sxx = component(stress, mesh, 0)
            Syy = component(stress, mesh, 1)
            assert rel_error(Sxx, (LMBDA + 2 * MU) * Exx) < 1e-10
            assert rel_error(Syy, LMBDA * Exx) < 1e-10

    with subtests.test("adds the active stress"):
        # at rest only the active stress tau·T⊗T remains, along the fiber x
        tau = 3.0
        mesh = bar_meshes["TRI3"]
        material = models.mechanics.hyperelastic.SaintVenantKirchhoff(LMBDA, MU)
        nq = mesh.group_elem.get_quadrature(MatrixType.RIGI).num_quadrature_points
        fibers = np.zeros((mesh.num_elements, nq, 3))
        fibers[..., 0] = 1.0
        material.set_active_stress_vec(FeArray.asfearray(fibers))
        material.active_stress = tau
        simu = make_hyperelastic(mesh, material)

        stress = simu._compute_second_piola_kirchhoff()

        assert rel_error(component(stress, mesh, 0), tau) < 1e-14
        assert np.abs(component(stress, mesh, 1)).max() == 0


def test_Hyperelastic__compute_cauchy(svk_bar, bar_meshes, subtests):
    strain = 0.3
    for name, mesh in bar_meshes.items():
        with subtests.test("of a stretch is J⁻¹ F S Fᵀ", mesh=name):
            simu = svk_bar(mesh, strain)

            S = simu._compute_second_piola_kirchhoff()
            sigma = simu._compute_cauchy()

            # F = diag(1 + e, 1, 1), J = 1 + e
            assert (
                rel_error(
                    component(sigma, mesh, 0), (1 + strain) * component(S, mesh, 0)
                )
                < 1e-12
            )
            assert (
                rel_error(
                    component(sigma, mesh, 1), component(S, mesh, 1) / (1 + strain)
                )
                < 1e-12
            )

    with subtests.test("names the Cauchy and the Piola-Kirchhoff stress"):
        mesh = bar_meshes["TRI3"]
        simu = svk_bar(mesh, strain)

        assert (
            rel_error(
                simu.get_result("Sxx", at_nodes=False),
                component(simu._compute_cauchy(), mesh, 0)
                .reshape(mesh.num_elements, -1)
                .mean(1),
            )
            < 1e-12
        )
        assert (
            rel_error(
                simu.get_result("pk2", at_nodes=False)[:, 0],
                component(simu._compute_second_piola_kirchhoff(), mesh, 0)
                .reshape(mesh.num_elements, -1)
                .mean(1),
            )
            < 1e-12
        )


def test_Hyperelastic__compute_first_piola_kirchhoff(svk_bar, bar_meshes, subtests):
    strain = 0.3
    for name, mesh in bar_meshes.items():
        with subtests.test("of a stretch is F S", mesh=name):
            simu = svk_bar(mesh, strain)

            S = simu._compute_second_piola_kirchhoff()
            P = simu._compute_first_piola_kirchhoff()

            # F = diag(1 + e, 1, 1): Pxx = (1 + e) Sxx, Pyy = Syy
            for field in P.values():
                assert field.shape[2:] == (9,)
            Pxx = np.concatenate([np.ravel(f[..., 0]) for f in P.values()])
            Pyy = np.concatenate([np.ravel(f[..., 4]) for f in P.values()])
            assert rel_error(Pxx, (1 + strain) * component(S, mesh, 0)) < 1e-12
            assert rel_error(Pyy, component(S, mesh, 1)) < 1e-12

    with subtests.test("names the whole tensor, row by row"):
        mesh = bar_meshes["TRI3"]
        simu = svk_bar(mesh, strain)

        pk1 = simu.get_result("pk1", at_nodes=False)

        assert pk1.shape == (mesh.num_elements, 9)
        # Pxx = (1 + e) Sxx, and the other rows are zero but Pyy = Syy
        assert (
            rel_error(
                pk1[:, 0], (1 + strain) * simu.get_result("pk2", at_nodes=False)[:, 0]
            )
            < 1e-12
        )
        assert (
            rel_error(pk1[:, 4], simu.get_result("pk2", at_nodes=False)[:, 1]) < 1e-12
        )
        assert np.abs(pk1[:, [1, 2, 3, 5, 6, 7]]).max() < 1e-12


def test_Hyperelastic_get_results_displacement_matrix(
    make_hyperelastic, construct_mesh, inject, subtests
):
    for dim, elem_type in ((2, ElemType.QUAD4), (3, ElemType.HEXA8)):
        with subtests.test("is one row per node and three columns", dim=dim):
            simu = inject(make_hyperelastic(construct_mesh(elem_type)))
            nn = simu.mesh.num_nodes

            matrix = simu.get_results_displacement_matrix()

            assert matrix.shape == (nn, 3)
            assert np.array_equal(matrix[:, :dim], simu.displacement.reshape(nn, dim))
            assert np.all(matrix[:, dim:] == 0)


def test_Hyperelastic_get_results_at_nodes_and_elements(
    make_hyperelastic, construct_mesh, subtests
):
    for dim, elem_type in ((2, ElemType.QUAD4), (3, ElemType.HEXA8)):
        simu = make_hyperelastic(construct_mesh(elem_type))
        for details in (False, True):
            with subtests.test("are available results", dim=dim, details=details):
                nodes_field, elements_field = simu.get_results_at_nodes_and_elements(
                    details
                )

                assert set(nodes_field + elements_field) <= set(
                    simu.get_results_available()
                )

    with subtests.test("add the velocity and the acceleration when dynamic"):
        simu = make_hyperelastic(construct_mesh(ElemType.QUAD4))

        simu.set_solver_hyperbolic_algorithm(0.1)

        nodes_field, _ = simu.get_results_at_nodes_and_elements()
        assert {"velocity", "accel"} <= set(nodes_field)

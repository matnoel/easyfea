# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import numpy as np
import pytest

from easyfea import ElemType, models, simulations
from easyfea.simulations import time_schemes
from easyfea.utilities import mpi

from tests import _ranks
from tests._checks import mandel, rel_error
from tests.simulations.mechanics._checks import (
    GRAD,
    STRAIN_NAMES,
    STRESS_NAMES,
    assert_same_results,
    bar_stress,
    component,
    result_e,
)

E, v = 210e3, 0.3
UD = 1e-3
ELASTIC = simulations.mechanics.Elastic.U
G = np.array([[1e-3, 2e-3, 0.0], [0.0, -1e-3, 3e-3], [1e-3, 0.0, 2e-3]])
"""An affine displacement u = G x for the patch tests."""


@pytest.mark.mpi(serial=True)
def test_Elastic(
    make_elastic, construct_mesh, assert_change_flags_reassembly, subtests
):
    if mpi.SIZE > 1:
        with subtests.test("solves over the ranks like the serial run"):
            for case in ("elastic", "newmark"):
                _ranks.check_solve(case)
                _ranks.check_gather(case)
            _ranks.check_ghost_rows("newmark")
        return

    mesh = construct_mesh(ElemType.QUAD4, num_cells=(4, 1))

    with subtests.test("rejects a model that is not elastic"):
        with pytest.raises(TypeError, match="_Elastic"):
            make_elastic(mesh, models.scalar.Heat(1.0))

    with subtests.test("holds the given material"):
        material = models.mechanics.elastic.Isotropic()

        assert make_elastic(mesh, material).material is material

    def isotropic():
        return models.mechanics.elastic.Isotropic()

    def transversely_isotropic():
        return models.mechanics.elastic.TransverselyIsotropic(
            El=10, Et=10, Gl=10, vl=0.1, vt=0.1
        )

    def anisotropic():
        P = models.mechanics.get_pmat(np.array([0.0, 1.0]), np.array([-1.0, 0.0]))
        C = models.mechanics.apply_pmat(P, transversely_isotropic().get_stiffness(2))
        return models.mechanics.elastic.Anisotropic(C, False)

    def toggle_plane_hypothesis(material) -> None:
        material.is_plane_strain = not material.is_plane_strain

    changes = {
        "isotropic E": (isotropic, lambda m: setattr(m, "E", 2 * m.E)),
        "isotropic v": (isotropic, lambda m: setattr(m, "v", 0.2)),
        "isotropic is_plane_strain": (isotropic, toggle_plane_hypothesis),
        "transversely isotropic El": (
            transversely_isotropic,
            lambda m: setattr(m, "El", 2 * m.El),
        ),
        "transversely isotropic Et": (
            transversely_isotropic,
            lambda m: setattr(m, "Et", 2 * m.Et),
        ),
        "transversely isotropic Gl": (
            transversely_isotropic,
            lambda m: setattr(m, "Gl", 2 * m.Gl),
        ),
        "transversely isotropic vl": (
            transversely_isotropic,
            lambda m: setattr(m, "vl", 0.2),
        ),
        "transversely isotropic vt": (
            transversely_isotropic,
            lambda m: setattr(m, "vt", 0.4),
        ),
        "transversely isotropic is_plane_strain": (
            transversely_isotropic,
            toggle_plane_hypothesis,
        ),
        "anisotropic C": (
            anisotropic,
            lambda m: m.set_stiffness(isotropic().get_stiffness(2), False),
        ),
    }
    for name, (build, change) in changes.items():
        with subtests.test("a material change flags reassembly", change=name):
            material = build()
            simu = make_elastic(mesh, material)

            assert_change_flags_reassembly(simu, lambda: change(material))

    invalid = {
        "negative E": ("E", -10),
        "v above 0.5": ("v", 10),
        "is_plane_strain not a bool": ("is_plane_strain", 10),
    }
    for case, (name, value) in invalid.items():
        with subtests.test("a rejected material change flags nothing", change=case):
            material = isotropic()
            simu = make_elastic(mesh, material)
            simu.assemble()
            assert not simu.needs_update

            with pytest.raises((AssertionError, TypeError)):
                setattr(material, name, value)

            assert not simu.needs_update


def test_Elastic_get_field_components(make_elastic, construct_mesh, subtests):
    with subtests.test("follow the dimension"):
        square = make_elastic(construct_mesh(ElemType.QUAD4))
        cube = make_elastic(construct_mesh(ElemType.HEXA8))

        assert square.get_field_components() == ["x", "y"]
        assert cube.get_field_components() == ["x", "y", "z"]


def test_Elastic_get_list_term(
    make_elastic,
    construct_mesh,
    pulled_bar,
    dofs_of_iso,
    inject_uneven_stretch,
    cylinder,
    subtests,
):
    mesh = construct_mesh(ElemType.QUAD4, num_cells=(4, 1))

    with subtests.test("the stiffness holds the rigid motions"):
        simu = make_elastic(mesh)
        x, y = mesh.coord[:, 0], mesh.coord[:, 1]
        rigid = {
            "x": np.column_stack([np.ones_like(x), 0 * x]),
            "y": np.column_stack([0 * x, np.ones_like(x)]),
            "rotation": np.column_stack([-y, x]),
        }

        K = simu.assemble()[0]

        scale = abs(K).max() * np.abs(mesh.coord).max()
        for u in rigid.values():
            assert rel_error(K @ u.ravel(), 0.0, scale=scale) < 1e-12

    with subtests.test("the stiffness stores half E eps² V in a pulled bar"):
        simu = pulled_bar(mesh)
        K = simu.assemble()[0]

        energy = simu.displacement @ K @ simu.displacement / 2

        expected = E * (UD / 4) ** 2 / 2 * mesh.area
        assert rel_error(energy, expected) < 1e-12

    with subtests.test("the thickness scales the stiffness, not the strain"):
        thin = make_elastic(mesh)
        thick = make_elastic(mesh, thickness=3.0)

        assert (
            rel_error(thick.assemble()[0].toarray(), 3 * thin.assemble()[0].toarray())
            < 1e-12
        )

    with subtests.test("a thickness write is used by the next assembly"):
        simu = make_elastic(mesh)
        K = simu.assemble()[0].toarray()
        assert not simu.needs_update

        simu.thickness = 4.0

        assert simu.needs_update
        assert rel_error(simu.assemble()[0].toarray(), 4 * K) < 1e-12

    with subtests.test("a plane hypothesis swap is used by the next assembly"):
        simu = make_elastic(
            mesh, models.mechanics.elastic.Isotropic(E, v, is_plane_strain=False)
        )
        swapped = make_elastic(
            mesh, models.mechanics.elastic.Isotropic(E, v, is_plane_strain=True)
        )
        K = simu.assemble()[0].toarray()

        simu.material.is_plane_strain = True

        assert simu.needs_update
        K_swapped = simu.assemble()[0].toarray()
        assert rel_error(K_swapped, swapped.assemble()[0].toarray()) < 1e-12
        assert rel_error(K_swapped, K) > 1e-3

    def stretched(mesh):
        simu = make_elastic(mesh, models.mechanics.elastic.Isotropic(E=1.0, v=0.3))
        inject_uneven_stretch(simu, 0.02)
        return simu

    with subtests.test("P2 on TETRA4 is the straight TETRA10"):
        tetra4 = construct_mesh(ElemType.TETRA4, num_cells=2)
        simu = stretched(tetra4._with_function_space(ELASTIC, 2))
        iso = stretched(construct_mesh(ElemType.TETRA10, num_cells=2))
        dofs = dofs_of_iso(simu, iso)

        K, K_iso = simu.assemble()[0], iso.assemble()[0][dofs][:, dofs]

        assert rel_error(K.toarray(), K_iso.toarray()) < 1e-12
        svm = simu.get_result("Svm", at_nodes=False)
        assert rel_error(svm, iso.get_result("Svm", at_nodes=False)) < 1e-12

    with subtests.test("P1 on a straight TETRA10 is the TETRA4"):
        tetra10 = construct_mesh(ElemType.TETRA10, num_cells=2)
        simu = stretched(tetra10._with_function_space(ELASTIC, 1))
        iso = stretched(construct_mesh(ElemType.TETRA4, num_cells=2))
        dofs = dofs_of_iso(simu, iso)

        K, K_iso = simu.assemble()[0], iso.assemble()[0][dofs][:, dofs]

        # the TETRA4 space group integrates as the TETRA4 mesh does
        assert np.array_equal(K.toarray(), K_iso.toarray())

    def on_box(x, y, z):
        return (x == 0) | (x == 2) | (y == 0) | (y == 2) | (z == 0) | (z == 2)

    def on_cylinder(x, y, z):
        return np.isclose(np.hypot(x, y), 1.0, atol=1e-8) | (z == 0) | (z == 0.5)

    def patch_error(mesh, is_boundary) -> float:
        """Relative residual of u = G x on the DOFs off the nodes `is_boundary` selects."""
        simu = make_elastic(mesh, models.mechanics.elastic.Isotropic(E=1.0, v=0.3))
        space = mesh._get_function_space(ELASTIC)
        nodes_boundary = mesh.get_nodes_where(is_boundary, field=ELASTIC)
        dofs_boundary = simu.get_nodes_dofs(nodes_boundary, ["x", "y", "z"], ELASTIC)
        u = (space.get_mesh().coord @ G.T).ravel()
        K = simu.assemble()[0]
        free = np.setdiff1d(np.arange(u.size), dofs_boundary)
        assert free.size > 0
        return np.abs(K[free] @ u).max() / (np.abs(K).max() * np.abs(u).max())

    for name, build, is_boundary in (
        ("TETRA4", lambda: construct_mesh(ElemType.TETRA4, num_cells=2), on_box),
        (
            "P2 on TETRA4",
            lambda: construct_mesh(ElemType.TETRA4, num_cells=2)._with_function_space(
                ELASTIC, 2
            ),
            on_box,
        ),
        ("curved TETRA10", lambda: cylinder(ElemType.TETRA10), on_cylinder),
    ):
        with subtests.test("the patch test holds", mesh=name):
            assert patch_error(build(), is_boundary) < 1e-10


def test_Elastic_displacement(make_elastic, construct_mesh, subtests):
    mesh = construct_mesh(ElemType.QUAD4, num_cells=(4, 1))

    with subtests.test("is the dof vector"):
        simu = make_elastic(mesh)
        u = np.linspace(0, 1, mesh.num_nodes * 2)
        simu._set_dofs_values(simu.field, u)

        assert np.array_equal(simu.displacement, u)


def test_Elastic_velocity(make_elastic, construct_mesh, subtests):
    with subtests.test("is the velocity dof vector"):
        mesh = construct_mesh(ElemType.QUAD4, num_cells=(4, 1))
        simu = make_elastic(mesh)
        simu.set_solver_hyperbolic_algorithm(0.1)
        u = np.linspace(0, 1, mesh.num_nodes * 2)
        simu._set_dofs_values(simu.field, u, 2 * u, 3 * u)

        assert np.array_equal(simu.velocity, 2 * u)


def test_Elastic_accel(make_elastic, construct_mesh, subtests):
    with subtests.test("is the acceleration dof vector"):
        mesh = construct_mesh(ElemType.QUAD4, num_cells=(4, 1))
        simu = make_elastic(mesh)
        simu.set_solver_hyperbolic_algorithm(0.1)
        u = np.linspace(0, 1, mesh.num_nodes * 2)
        simu._set_dofs_values(simu.field, u, 2 * u, 3 * u)

        assert np.array_equal(simu.accel, 3 * u)


def test_Elastic_set_rayleigh_damping_coefs(make_elastic, construct_mesh, subtests):
    with subtests.test("builds C from K and M"):
        simu = make_elastic(construct_mesh(ElemType.QUAD4))
        simu.rho = 7.8
        K, C, M, _ = simu.assemble()
        assert not C.data.any()

        simu.set_rayleigh_damping_coefs(coef_m=0.3, coef_k=2e-3)
        K, C, M, _ = simu.assemble()

        expected = 2e-3 * K + 0.3 * M
        assert rel_error(C.toarray(), expected.toarray()) < 1e-14


def test_Elastic__compute_strain_energy(pulled_bar, construct_mesh, subtests):
    with subtests.test("of a pulled bar is half E eps² V"):
        mesh = construct_mesh(ElemType.QUAD4, num_cells=(4, 1))
        simu = pulled_bar(mesh)
        expected = E * (UD / 4) ** 2 / 2 * mesh.area

        W_e = simu.get_result("strain_energy_e", at_nodes=False)

        assert rel_error(simu.get_result("strain_energy"), expected) < 1e-10
        assert W_e.shape == (mesh.num_elements,)
        assert rel_error(W_e.sum(), expected) < 1e-10


def test_Elastic__compute_epsilon(pulled_bar, bar_meshes, subtests):
    for name, mesh in bar_meshes.items():
        with subtests.test("is per group and uniaxial", mesh=name):
            L = mesh.coord[:, 0].max()
            simu = pulled_bar(mesh)

            strain = simu._compute_epsilon()

            assert rel_error(component(strain, mesh, 0), UD / L) < 1e-10
            assert rel_error(component(strain, mesh, 1), -v * UD / L) < 1e-10
            assert rel_error(component(strain, mesh, -1), 0.0, scale=UD / L) < 1e-10


def test_Elastic__compute_sigma(pulled_bar, bar_meshes, subtests):
    for name, mesh in bar_meshes.items():
        with subtests.test("is per group and uniaxial", mesh=name):
            L = mesh.coord[:, 0].max()
            simu = pulled_bar(mesh)

            stress = simu._compute_sigma()

            Sxx = E * UD / L
            assert rel_error(component(stress, mesh, 0), Sxx) < 1e-10
            assert rel_error(component(stress, mesh, 1), 0.0, scale=Sxx) < 1e-10


def test_Elastic_get_results_iteration_summary(pulled_bar, construct_mesh, subtests):
    with subtests.test("reports the energy and the extremes"):
        simu = pulled_bar(construct_mesh(ElemType.HEXA8, num_cells=(4, 1, 1)))

        summary = simu.get_results_iteration_summary()

        assert f"W def = {simu.get_result('strain_energy'):.2f}" in summary
        assert f"Ux max = {UD:.2e}" in summary
        assert "Uz max" in summary


def test_Elastic_get_results_at_nodes_and_elements(
    make_elastic, construct_mesh, subtests
):
    for dim, elem_type in ((2, ElemType.QUAD4), (3, ElemType.HEXA8)):
        simu = make_elastic(construct_mesh(elem_type))
        for details in (False, True):
            with subtests.test("are available results", dim=dim, details=details):
                nodes_field, elements_field = simu.get_results_at_nodes_and_elements(
                    details
                )

                assert set(nodes_field + elements_field) <= set(
                    simu.get_results_available()
                )

    with subtests.test("add the velocity and the acceleration when dynamic"):
        simu = make_elastic(construct_mesh(ElemType.QUAD4))
        static = simu.get_results_at_nodes_and_elements(details=True)

        simu.set_solver_hyperbolic_algorithm(0.1, time_schemes.hyperbolic.Midpoint)

        assert static == (["displacement"], ["Svm", "stress", "strain"])
        assert simu.get_results_at_nodes_and_elements()[0] == [
            "displacement",
            "velocity",
            "accel",
        ]


def test_Elastic_get_results_available(
    block,
    make_elastic,
    construct_mesh,
    subtests,
):
    def block(available, names):
        """Whether `names` come in a row in `available`."""
        start = available.index(names[0])
        return available[start : start + len(names)] == names

    square = construct_mesh(ElemType.QUAD4)

    with subtests.test("include the displacement matrix"):
        assert "displacement_matrix" in make_elastic(square).get_results_available()

    for name, mesh in (("2D", square), ("3D", construct_mesh(ElemType.HEXA8))):
        with subtests.test("list the stresses, then the strains", dim=name):
            simu = make_elastic(mesh)

            available = simu.get_results_available()

            assert block(available, [*simu._stress_results, *simu._strain_results])


def test_Elastic__stress_results(make_elastic, construct_mesh, subtests):
    square = construct_mesh(ElemType.QUAD4)

    with subtests.test("of a 2D model with an out-of-plane stress has its Szz"):
        assert make_elastic(square)._stress_results == [
            "Sxx",
            "Syy",
            "Szz",
            "Sxy",
            "Svm",
            "stress",
        ]

    with subtests.test("of a 2D model without an out-of-plane stress has no Szz"):
        C = models.mechanics.elastic.Isotropic(E, v).get_stiffness(2)
        flat = make_elastic(square, models.mechanics.elastic.Anisotropic(C, False))

        assert flat._stress_results == ["Sxx", "Syy", "Sxy"]

    with subtests.test("of a 3D model has the six components"):
        assert make_elastic(construct_mesh(ElemType.HEXA8))._stress_results == [
            "Sxx",
            "Syy",
            "Szz",
            "Syz",
            "Sxz",
            "Sxy",
            "Svm",
            "stress",
        ]


def test_Elastic__strain_results(make_elastic, construct_mesh, subtests):
    square = construct_mesh(ElemType.QUAD4)
    strain_2d = ["Exx", "Eyy", "Ezz", "Exy", "Evm", "strain"]

    with subtests.test("of a 2D model has its Ezz"):
        assert make_elastic(square)._strain_results == strain_2d

    with subtests.test("of a 2D model without an out-of-plane stress keeps its Ezz"):
        C = models.mechanics.elastic.Isotropic(E, v).get_stiffness(2)
        flat = make_elastic(square, models.mechanics.elastic.Anisotropic(C, False))

        assert flat._strain_results == strain_2d

    with subtests.test("of a 3D model has the six components"):
        assert make_elastic(construct_mesh(ElemType.HEXA8))._strain_results == [
            "Exx",
            "Eyy",
            "Ezz",
            "Eyz",
            "Exz",
            "Exy",
            "Evm",
            "strain",
        ]


def test_Elastic__get_result(
    rotated_transversely_isotropic,
    make_elastic,
    construct_mesh,
    pulled_bar,
    inject,
    inject_affine,
    subtests,
):
    mesh = construct_mesh(ElemType.QUAD4, num_cells=(4, 1))

    with subtests.test("computes every available result"):
        simu = inject(make_elastic(mesh))
        for result in simu.get_results_available():
            for at_nodes, N in ((True, mesh.num_nodes), (False, mesh.num_elements)):
                values = simu.get_result(result, at_nodes=at_nodes)
                assert np.isfinite(values).all(), result
                assert np.ndim(values) == 0 or np.shape(values)[0] % N == 0

    with subtests.test("the displacement of a pulled bar gives its exact stress"):
        simu = pulled_bar(mesh)

        Sxx = simu.get_result("Sxx", at_nodes=False)
        Syy = simu.get_result("Syy", at_nodes=False)

        ux = simu.displacement.reshape(mesh.num_nodes, 2)[:, 0]
        assert np.array_equal(ux, UD / 4 * mesh.coord[:, 0])
        assert rel_error(Sxx, bar_stress(E, 4, UD)) < 1e-12
        assert rel_error(Syy, 0.0, scale=E * UD) < 1e-12

    def affine_elastic(mesh, material):
        simu = make_elastic(mesh, material)
        inject_affine(simu, simu.field)
        return simu

    cells = (2, 2)
    square, slab = (
        construct_mesh(ElemType.QUAD4, num_cells=cells),
        construct_mesh(ElemType.HEXA8, num_cells=(*cells, 1)),
    )

    for name, material in {
        "Isotropic": lambda: models.mechanics.elastic.Isotropic(E, v),
        "rotated TransverselyIsotropic": rotated_transversely_isotropic,
    }.items():
        with subtests.test("a 2D plane strain state is the 3D one", material=name):
            simu_2d = affine_elastic(square, material())
            simu_3d = affine_elastic(slab, material())

            assert_same_results(simu_2d, simu_3d, ("stress", *STRESS_NAMES))
            assert_same_results(simu_2d, simu_3d, ("strain", *STRAIN_NAMES))

    with subtests.test("isotropic plane strain Szz is v times the in-plane trace"):
        simu = affine_elastic(square, models.mechanics.elastic.Isotropic(E, v))

        expected = v * (result_e(simu, "Sxx") + result_e(simu, "Syy"))

        assert np.allclose(result_e(simu, "Szz"), expected, rtol=1e-12)
        assert np.abs(result_e(simu, "Ezz")).max() == 0

    with subtests.test("isotropic plane stress Ezz is the Poisson contraction"):
        simu = affine_elastic(
            square, models.mechanics.elastic.Isotropic(E, v, is_plane_strain=False)
        )
        Exx, Eyy, Ezz, Exy = (
            result_e(simu, name) for name in ("Exx", "Eyy", "Ezz", "Exy")
        )

        assert np.allclose(Ezz, -v / (1 - v) * (Exx + Eyy), rtol=1e-12)
        assert np.abs(result_e(simu, "Szz")).max() == 0
        evm = np.sqrt(
            0.5 * ((Exx - Eyy) ** 2 + (Eyy - Ezz) ** 2 + (Ezz - Exx) ** 2 + 6 * Exy**2)
        )
        assert np.allclose(result_e(simu, "Evm"), evm, rtol=1e-12)

    with subtests.test("a rotated orthotropic plane stress has no out-of-plane stress"):
        simu = affine_elastic(square, rotated_transversely_isotropic(True))

        stress = result_e(simu, "stress").reshape(square.num_elements, 6)

        assert np.abs(stress[:, 2:5]).max() <= 1e-12 * np.abs(stress).max()

    with subtests.test("a 2D-only C offers no out-of-plane stress"):
        C = rotated_transversely_isotropic().get_stiffness(2)
        simu = affine_elastic(square, models.mechanics.elastic.Anisotropic(C, False))

        available = simu.get_results_available()
        summary = simu.get_results_iteration_summary()

        assert {"Svm", "Szz", "stress"}.isdisjoint(available)
        assert {"Sxx", "Syy", "Sxy", "Ezz", "Evm", "strain"} <= set(available)
        with pytest.raises(ValueError, match="'Svm' is not a result"):
            simu.get_result("Svm")
        assert np.allclose(result_e(simu, "Sxx"), C[0] @ mandel(GRAD))
        assert simu.get_results_at_nodes_and_elements(True)[1] == ["strain"]
        assert "Svm" not in summary and "Evm max" in summary


def test_Elastic_get_results_displacement_matrix(
    make_elastic, construct_mesh, inject, subtests
):
    for dim, elem_type in ((2, ElemType.QUAD4), (3, ElemType.HEXA8)):
        with subtests.test("is one row per node and three columns", dim=dim):
            simu = inject(make_elastic(construct_mesh(elem_type)))
            nn = simu.mesh.num_nodes

            matrix = simu.get_results_displacement_matrix()

            assert matrix.shape == (nn, 3)
            assert np.array_equal(matrix[:, :dim], simu.displacement.reshape(nn, dim))
            assert np.all(matrix[:, dim:] == 0)


def test_Elastic_get_results_dict_energy(pulled_bar, construct_mesh, subtests):
    with subtests.test("is the strain energy"):
        simu = pulled_bar(construct_mesh(ElemType.QUAD4, num_cells=(4, 1)))

        assert simu.get_results_dict_energy() == {
            r"$\Psi_{elas}$": simu.get_result("strain_energy")
        }

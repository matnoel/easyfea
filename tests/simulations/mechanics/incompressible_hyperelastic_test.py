# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import numpy as np

import pytest

from easyfea import ElemType, Mesh, models, simulations
from easyfea.fem import GroupElemFactory, Kinematics, MatrixType, operators
from easyfea.simulations._utils import _concatenate
from easyfea.utilities import mpi

from tests import _ranks
from tests._checks import owned_nodes, rel_error
from tests.simulations.mechanics._checks import inf_sup_beta, scatter, uniaxial_stretch

U = simulations.mechanics.Hyperelastic.U
PRESSURE = simulations.mechanics.IncompressibleHyperelastic.P
K_LAW = 1.0
STRETCH = 1.1


@pytest.mark.mpi(serial=True)
def test_IncompressibleHyperelastic(
    holzapfel_ogden,
    make_incompressible,
    construct_mesh,
    pair_meshes,
    kuhn_cube,
    subtests,
):
    if mpi.SIZE > 1:
        with subtests.test("solves over the ranks like the serial run"):
            for case in ("monolithic", "pinned"):
                _ranks.check_solve(case)
                _ranks.check_gather(case)
        return

    def square(elem_type, layers=2) -> Mesh:
        return construct_mesh(elem_type, num_cells=layers)

    def cube(elem_type, layers=1) -> Mesh:
        return construct_mesh(elem_type, num_cells=layers)

    for name, mesh, pressure_elem in (
        ("TRI6", square(ElemType.TRI6), ElemType.TRI3),
        ("QUAD9", square(ElemType.QUAD9), ElemType.QUAD4),
        ("TETRA10", cube(ElemType.TETRA10), ElemType.TETRA4),
        ("HEXA27", cube(ElemType.HEXA27), ElemType.HEXA8),
        ("PRISM18", cube(ElemType.PRISM18), ElemType.PRISM6),
        (
            "P2 on TETRA4",
            cube(ElemType.TETRA4)._with_function_space(U, 2),
            ElemType.TETRA4,
        ),
    ):
        with subtests.test("puts p on the vertices of the u elements", pair=name):
            simu = make_incompressible(mesh)
            space = simu._get_function_space(PRESSURE)
            group_elem = simu.mesh.get_list_group_elem(simu.mesh.dim)[0]
            vertices = group_elem.connect[:, : group_elem.num_vertices]

            assert (
                space.get_list_group_elem(simu.mesh.dim)[0].elem_type == pressure_elem
            )
            assert simu.pressure.shape == (np.unique(vertices).size,)

    with subtests.test("leaves the given mesh on its spaces"):
        mesh = square(ElemType.TRI6)

        simu = make_incompressible(mesh)

        assert simu.mesh is not mesh
        assert mesh._get_function_space(PRESSURE).num_nodes == mesh.num_nodes
        assert simu._get_function_space(PRESSURE).num_nodes < mesh.num_nodes

    for elem_type, dim in (
        (ElemType.TRI3, 2),
        (ElemType.QUAD4, 2),
        (ElemType.TETRA4, 3),
        (ElemType.HEXA8, 3),
        (ElemType.PRISM6, 3),
        (ElemType.QUAD8, 2),
        (ElemType.HEXA20, 3),
        (ElemType.PRISM15, 3),
    ):
        with subtests.test("refuses a u without a stable pressure space", u=elem_type):
            mesh = square(elem_type) if dim == 2 else cube(elem_type)

            with pytest.raises(
                ValueError, match=f"pressure space for u on {elem_type};"
            ):
                make_incompressible(mesh)

    with subtests.test("refuses a 1D mesh"):
        coord = np.array([[0.0, 0, 0], [1, 0, 0], [0.5, 0, 0]])
        group_elem = GroupElemFactory.create(
            ElemType.SEG3, np.array([[0, 1, 2]]), coord
        )

        with pytest.raises(ValueError, match="1D"):
            make_incompressible(Mesh([group_elem]))

    mesh_p2 = square(ElemType.TRI3)._with_function_space(U, 2)
    for name, mesh in (
        ("P2 p on TRI3", mesh_p2._with_function_space(PRESSURE, 2)),
        ("P3 p on TRI6", square(ElemType.TRI6)._with_function_space(PRESSURE, 3)),
    ):
        with subtests.test("refuses a mesh carrying another p space", mesh=name):
            with pytest.raises(ValueError, match="another pressure space"):
                make_incompressible(mesh)

    with subtests.test("accepts a mesh already carrying the pair"):
        mesh = square(ElemType.TRI6)._with_function_space(PRESSURE, 1)

        simu = make_incompressible(mesh)

        assert simu.pressure.size == mesh._get_function_space(PRESSURE).num_nodes

    with subtests.test("holds the given law"):
        material = models.mechanics.hyperelastic.NeoHookean(K_LAW)

        assert make_incompressible(square(ElemType.TRI6), material).material is material

    hexa = cube(ElemType.HEXA27)
    for name, material in (
        ("MooneyRivlin", models.mechanics.hyperelastic.MooneyRivlin(1.0, 1.0, K=2.0)),
        (
            "CiarletGeymonat",
            models.mechanics.hyperelastic.CiarletGeymonat(1.0, 1.0, K=2.0),
        ),
        (
            "SaintVenantKirchhoff",
            models.mechanics.hyperelastic.SaintVenantKirchhoff(1.0, 1.0, K=2.0),
        ),
        ("HolzapfelOgden", holzapfel_ogden(2.0)),
        (
            "one entry of an array",
            models.mechanics.hyperelastic.MooneyRivlin(
                1.0, 1.0, K=np.array([0, 0, 2.0])
            ),
        ),
    ):
        with subtests.test("refuses a law with a bulk term", law=name):
            with pytest.raises(ValueError, match="bulk term"):
                make_incompressible(hexa, material)

    for name, material in (
        ("NeoHookean, K = μ/2", models.mechanics.hyperelastic.NeoHookean(2.0)),
        ("MooneyRivlin", models.mechanics.hyperelastic.MooneyRivlin(1.0, 1.0)),
        ("CiarletGeymonat", models.mechanics.hyperelastic.CiarletGeymonat(1.0, 1.0)),
        (
            "SaintVenantKirchhoff",
            models.mechanics.hyperelastic.SaintVenantKirchhoff(1.0, 1.0),
        ),
        ("HolzapfelOgden", holzapfel_ogden(0.0)),
        (
            "array of zeros",
            models.mechanics.hyperelastic.MooneyRivlin(1.0, 1.0, K=np.zeros(1)),
        ),
        (
            "NeoHookean per element",
            models.mechanics.hyperelastic.NeoHookean(np.array([2.0])),
        ),
    ):
        with subtests.test("accepts a law without a bulk term", law=name):
            assert make_incompressible(hexa, material).material is material

    with subtests.test("leaves an autodiff law unchecked"):
        jax = pytest.importorskip("jax")

        def w_with_bulk_term(C: jax.Array) -> jax.Array:
            return 1e3 * (jax.numpy.sqrt(jax.numpy.linalg.det(C)) - 1) ** 2

        material = models.mechanics.hyperelastic.AutoDiff(w_with_bulk_term)

        assert make_incompressible(hexa, material).material is material

    for name in ("TRI6+QUAD9", "HEXA27+PRISM18", "P2 on TETRA4+PRISM6"):
        with subtests.test("mixed pairs hold two conforming groups", pair=name):
            mesh = pair_meshes[name]()
            groups = mesh.get_list_group_elem(mesh.dim)
            assert len(groups) == 2
            assert np.intersect1d(groups[0].nodes, groups[1].nodes).size > 0


def test_IncompressibleHyperelastic_mesh(make_incompressible, construct_mesh, subtests):
    with subtests.test("setter derives p on the new mesh"):
        simu = make_incompressible(construct_mesh(ElemType.TRI6, num_cells=2))

        simu.mesh = construct_mesh(ElemType.TRI6, num_cells=4)

        assert simu.pressure.size == 25
        with pytest.raises(ValueError, match="pressure space for u on TRI3;"):
            simu.mesh = construct_mesh(ElemType.TRI3, num_cells=2)


def test_IncompressibleHyperelastic__get_monolithic_problems(
    make_incompressible, construct_mesh, subtests
):
    with subtests.test("is u with p"):
        simu = make_incompressible(construct_mesh(ElemType.QUAD9, num_cells=2))

        assert simu._get_monolithic_problems() == [(U, PRESSURE)]


def test_IncompressibleHyperelastic_get_field_components(
    make_incompressible, construct_mesh, subtests
):
    with subtests.test("are the displacement's, and p"):
        square = make_incompressible(construct_mesh(ElemType.QUAD9, num_cells=2))
        cube = make_incompressible(construct_mesh(ElemType.HEXA27))

        assert square.get_field_components() == ["x", "y"]
        assert cube.get_field_components(U) == ["x", "y", "z"]
        assert cube.get_field_components(PRESSURE) == ["p"]


def test_IncompressibleHyperelastic_matrix_type(
    make_incompressible, construct_mesh, subtests
):
    with subtests.test("defaults to the mass rule and asks for an update"):
        simu = make_incompressible(construct_mesh(ElemType.TRI6, num_cells=2))
        assert simu.matrix_type == MatrixType.MASS

        simu.assemble()
        assert not simu.needs_update
        simu.matrix_type = MatrixType.RIGI

        assert simu.matrix_type == MatrixType.RIGI
        assert simu.needs_update


def test_IncompressibleHyperelastic_displacement(
    stretch_u,
    at_exact_stretch,
    subtests,
):
    with subtests.test("is on the u space"):
        simu = at_exact_stretch("P2 on TETRA4")

        assert simu.displacement.size == 3 * simu._get_function_space(U).coord.shape[0]
        assert np.array_equal(simu.displacement, stretch_u(simu))


def test_IncompressibleHyperelastic_pressure(
    stretch_u,
    at_exact_stretch,
    make_incompressible,
    pair_meshes,
    uniaxial_bcs,
    construct_mesh,
    tmp_path,
    subtests,
):
    for name, vertices in (("TRI6", 9), ("QUAD9", 9), ("HEXA27", 27)):
        with subtests.test("is one per vertex", pair=name):
            simu = at_exact_stretch(name)

            assert simu.pressure.size == vertices
            assert np.all(
                simu.pressure == uniaxial_stretch(simu.mesh.dim, STRETCH, K_LAW)[1]
            )

    for folder in ("", str(tmp_path)):
        with subtests.test("save_iter stores p by name", folder=folder):
            simu = make_incompressible(construct_mesh(ElemType.TRI6, num_cells=2))
            simu.folder = folder
            simu._set_dofs_values(U, np.full(simu.displacement.size, 0.1))
            simu._set_dofs_values(PRESSURE, np.full(simu.pressure.size, 2.0))
            simu.save_iter()
            first_u, first_p = simu.displacement, simu.pressure

            simu._set_dofs_values(PRESSURE, first_p + 1.0)
            simu.save_iter()

            simu.set_iter(0)
            assert np.array_equal(simu.displacement, first_u)
            assert np.array_equal(simu.pressure, first_p)
            read = simu.get_result("pressure", iter=1)
            assert np.abs(read - (first_p[0] + 1.0)).max() < 1e-10
            assert np.array_equal(simu.pressure, first_p)

    # the class's one solve: the others of the pairs are the injected exact state
    with subtests.test("a solve recovers the uniaxial stretch exactly", pair="QUAD9"):
        simu = make_incompressible(
            pair_meshes["QUAD9"](), models.mechanics.hyperelastic.NeoHookean(K_LAW)
        )
        uniaxial_bcs(simu)

        u = simu.solve()

        _, p, Sxx = uniaxial_stretch(simu.mesh.dim, STRETCH, K_LAW)
        assert np.array_equal(u, simu.displacement)
        assert np.abs(u - stretch_u(simu)).max() < 1e-10
        assert np.abs(simu.pressure - p).max() < 1e-10
        assert np.abs(simu.get_result("pressure") - p).max() < 1e-10
        assert np.abs(simu.get_result("pk2", at_nodes=False)[:, 0] - Sxx).max() < 1e-10
        assert np.abs(simu.get_result("pk2", at_nodes=False)[:, 1]).max() < 1e-10

    with subtests.test("reads the uniaxial stretch off its state", pair="P2 on TETRA4"):
        simu = at_exact_stretch("P2 on TETRA4")

        _, p, Sxx = uniaxial_stretch(simu.mesh.dim, STRETCH, K_LAW)
        assert np.abs(simu.get_result("pressure") - p).max() < 1e-10
        assert np.abs(simu.get_result("pk2", at_nodes=False)[:, 0] - Sxx).max() < 1e-10
        assert np.abs(simu.get_result("pk2", at_nodes=False)[:, 1]).max() < 1e-10


def test_IncompressibleHyperelastic_add_dirichlet(
    make_incompressible, construct_mesh, subtests
):
    simu = make_incompressible(construct_mesh(ElemType.TRI6, num_cells=2))
    nodes = simu.mesh.get_nodes_where(lambda x, y, z: x == 0)

    with subtests.test("on p raises by unknown"):
        with pytest.raises(ValueError, match="p is computed"):
            simu.add_dirichlet(nodes, [0.0], ["p"])
    with subtests.test("on p raises by field"):
        with pytest.raises(ValueError, match="p is computed"):
            simu.add_dirichlet(nodes, [0.0], ["p"], PRESSURE)
    with subtests.test("on p raises mixed with u"):
        with pytest.raises(ValueError, match="p is computed"):
            simu.add_dirichlet(nodes, [0.0, 0.0], ["x", "p"])


def test_IncompressibleHyperelastic_get_list_term(
    block,
    make_incompressible,
    construct_mesh,
    pair_meshes,
    kuhn_cube,
    inf_sup,
    smooth_map,
    assembled_system,
    dofs_of_iso,
    subtests,
):
    def whole_boundary(coord: np.ndarray) -> np.ndarray:
        xyz = coord[:, :2] if np.allclose(coord[:, 2], 0) else coord
        return np.any((np.abs(xyz) < 1e-9) | (np.abs(xyz - xyz.max(0)) < 1e-9), axis=1)

    def left_face(coord: np.ndarray) -> np.ndarray:
        return np.abs(coord[:, 0]) < 1e-9

    kuhn_p2 = kuhn_cube._with_function_space(U, 2)
    kuhn_tetra10 = kuhn_p2._get_function_space(U).get_mesh()

    for name, build in pair_meshes.items():
        simu = make_incompressible(build())
        nu, np_ = simu.displacement.size, simu.pressure.size
        rng = np.random.default_rng(0)
        x = np.concatenate([rng.standard_normal(nu) * 0.02, rng.standard_normal(np_)])
        du = np.concatenate([rng.standard_normal(nu), np.zeros(np_)])
        dp = np.concatenate([np.zeros(nu), rng.standard_normal(np_)])

        def fd(dx: np.ndarray, eps: float = 1e-6) -> np.ndarray:
            """∂(internal force)/∂x · dx by central differences: F is the negated internal force."""
            Fp = assembled_system(simu, x + eps * dx)[1]
            Fm = assembled_system(simu, x - eps * dx)[1]
            return -(Fp - Fm) / (2 * eps)

        K, _ = assembled_system(simu, x)
        fd_u, fd_p = fd(du), fd(dp)
        Kdu, Kdp = K @ du, K @ dp

        for block, tangent, expected in (
            ("K_uu", Kdu[:nu], fd_u[:nu]),
            ("K_pu", Kdu[nu:], fd_u[nu:]),
            ("K_up", Kdp[:nu], fd_p[:nu]),
            ("whole", Kdu + Kdp, fd(du + dp)),
        ):
            with subtests.test(
                "the tangent matches finite differences", pair=name, block=block
            ):
                assert rel_error(tangent, expected) < 1e-7
        with subtests.test("K_pp is zero", pair=name):
            assert np.abs(fd_p[nu:]).max() < 1e-7
            assert np.abs(K[nu:, nu:]).max() == 0.0
        with subtests.test("K_pu is the transpose of K_up", pair=name):
            K_up, K_pu = K[:nu, nu:], K[nu:, :nu]
            assert abs(K_up.T - K_pu).max() <= 1e-14 * abs(K_pu).max()

    for load_name, load in (
        ("surface", lambda simu, nodes: simu.add_surface_load(nodes, [0.05], ["y"])),
        ("pressure", lambda simu, nodes: simu.add_pressure_load(nodes, 0.05)),
    ):
        with subtests.test(
            "P2 on TETRA4 is the straight TETRA10 under loads", load=load_name
        ):

            def loaded(mesh: Mesh):
                simu = make_incompressible(mesh)
                nodes_fixed = simu.mesh.get_nodes_where(lambda x, y, z: x == 0, field=U)
                nodes_loaded = simu.mesh.get_nodes_where(
                    lambda x, y, z: y == 0, field=U
                )
                simu.add_dirichlet(nodes_fixed, [0, 0, 0], ["x", "y", "z"])
                load(simu, nodes_loaded)
                return simu

            simu = loaded(
                construct_mesh(ElemType.TETRA4, num_cells=2)._with_function_space(U, 2)
            )
            iso = loaded(construct_mesh(ElemType.TETRA10, num_cells=2))
            dofs = dofs_of_iso(simu, iso)
            x = np.zeros(simu.displacement.size + simu.pressure.size)
            x_iso = np.zeros(iso.displacement.size + iso.pressure.size)

            K, F = assembled_system(simu, x)
            K_iso, F_iso = assembled_system(iso, x_iso)

            nu = simu.displacement.size
            assert np.abs(F[:nu]).max() > 0
            assert rel_error(F[:nu], F_iso[dofs]) < 1e-10
            assert (
                rel_error(K[:nu, :nu].toarray(), K_iso[dofs][:, dofs].toarray()) < 1e-10
            )

    # u = 0 on the whole boundary: only the constant p is a zero mode
    for name, mesh, expected in (
        ("TRI6", construct_mesh(ElemType.TRI6, num_cells=4), 0.368),
        ("QUAD9", construct_mesh(ElemType.QUAD9, num_cells=4), 0.475),
        ("HEXA27", construct_mesh(ElemType.HEXA27, num_cells=2), 0.309),
        ("PRISM18", construct_mesh(ElemType.PRISM18, num_cells=2), 0.208),
        ("TETRA10", kuhn_tetra10, 0.173),
        ("P2 on TETRA4", kuhn_p2, 0.173),
        ("HEXA27|PRISM18", pair_meshes["HEXA27+PRISM18"](), 0.208),
    ):
        with subtests.test("the pairs are inf-sup stable", pair=name):
            beta, zeros = inf_sup(mesh, whole_boundary)
            assert zeros == 1
            assert abs(beta / expected - 1) < 0.03

    # β depends on which way the map shears a triangle's diagonal: looser where the mesh has them
    for name, mesh, expected, tol in (
        ("QUAD9", construct_mesh(ElemType.QUAD9, num_cells=4), 0.461, 0.03),
        ("HEXA27", construct_mesh(ElemType.HEXA27, num_cells=2), 0.304, 0.03),
        ("TETRA10", kuhn_tetra10, 0.179, 0.03),
        ("TRI6", construct_mesh(ElemType.TRI6, num_cells=4), 0.354, 0.10),
        ("PRISM18", construct_mesh(ElemType.PRISM18, num_cells=2), 0.214, 0.10),
        ("HEXA27|PRISM18", pair_meshes["HEXA27+PRISM18"](), 0.214, 0.10),
    ):
        with subtests.test("the pairs stay stable on distorted cells", pair=name):
            beta, zeros = inf_sup(mesh, whole_boundary, is_distorted=True)
            assert zeros == 1
            assert abs(beta / expected - 1) < tol

    # an organised cube has a tet with no interior vertex, a second zero mode when the whole boundary is clamped; one clamped face has none (the tets block holds the clamped face, the prisms block follows along x)
    for name, mesh, expected in (
        (
            "TETRA10|PRISM18",
            construct_mesh(ElemType.TETRA10, ElemType.PRISM18, num_cells=(2, 2, 1)),
            0.612,
        ),
        ("P2 on TETRA4|PRISM6", pair_meshes["P2 on TETRA4+PRISM6"](), 0.612),
    ):
        with subtests.test(
            "tets beside prisms are stable under one clamped face", pair=name
        ):
            beta, zeros = inf_sup(mesh, left_face)
            assert zeros == 0
            assert abs(beta / expected - 1) < 0.06

    with subtests.test("equal-order QUAD4 is the inf-sup negative control"):
        mesh = construct_mesh(ElemType.QUAD4, num_cells=4)
        group_elem = mesh.group_elem
        assembly_u = group_elem.get_assembly(2)
        connect = group_elem.connect
        u = np.zeros(mesh.num_nodes * 2)
        kinematics = Kinematics(group_elem, u, MatrixType.order(4))
        K_pu_e = operators.nonlinear.mixed_incompressibility(
            kinematics, group_elem, np.zeros(mesh.num_nodes)
        )[3]
        H1_e = operators.bilinear.grad_u_grad_v(group_elem, num_dofs_per_node=2)
        M_e = operators.bilinear.uv(group_elem)
        shape_u = (mesh.num_nodes * 2, mesh.num_nodes * 2)
        shape_p = (mesh.num_nodes, mesh.num_nodes)

        beta, zeros = inf_sup_beta(
            scatter(K_pu_e, connect, assembly_u, (mesh.num_nodes, mesh.num_nodes * 2)),
            scatter(H1_e, assembly_u, assembly_u, shape_u),
            scatter(M_e, connect, connect, shape_p),
            np.flatnonzero(~np.repeat(whole_boundary(mesh.coord), 2)),
        )

        assert zeros == 8
        assert abs(beta / 0.192 - 1) < 0.03

    with subtests.test("the constant p mode survives curved tets"):
        # a clamped body keeps its volume whatever p: the coupling must integrate exactly, ∫ div v dΩ = 0
        simu = make_incompressible(kuhn_tetra10)
        simu.mesh.coord = smooth_map(simu.mesh.coord)
        nu, np_ = simu.displacement.size, simu.pressure.size

        K = assembled_system(simu, np.zeros(nu + np_))[0]

        is_clamped = whole_boundary(simu._get_function_space(U).coord)
        free = np.flatnonzero(~np.repeat(is_clamped, 3))
        K_up = K[free][:, nu:]
        assert np.abs(K_up @ np.ones(np_)).max() <= 1e-13 * abs(K_up).max()


def test_IncompressibleHyperelastic_get_results_available(
    make_incompressible, construct_mesh, subtests
):
    with subtests.test("list the pressure, not p"):
        simu = make_incompressible(construct_mesh(ElemType.TRI6, num_cells=2))

        assert "pressure" in simu.get_results_available()
        assert "p" not in simu.get_results_available()

    with subtests.test("list stress, pk2, pk1 then strain"):
        simu = make_incompressible(construct_mesh(ElemType.TRI6, num_cells=2))
        names = [
            *simu._stress_results,
            *simu._pk2_results,
            *simu._pk1_results,
            *simu._strain_results,
        ]

        available = simu.get_results_available()

        start = available.index(names[0])
        assert available[start : start + len(names)] == names


def test_IncompressibleHyperelastic__stress_results(
    make_incompressible, construct_mesh, subtests
):
    with subtests.test("in 2D has its Szz"):
        simu = make_incompressible(construct_mesh(ElemType.TRI6, num_cells=2))

        assert simu._stress_results == ["Sxx", "Syy", "Szz", "Sxy", "Svm", "stress"]

    with subtests.test("in 3D has the six components"):
        simu = make_incompressible(construct_mesh(ElemType.HEXA27, num_cells=1))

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


def test_IncompressibleHyperelastic__strain_results(
    make_incompressible, construct_mesh, subtests
):
    with subtests.test("in 2D has its Ezz and names the Green-Lagrange tensor"):
        simu = make_incompressible(construct_mesh(ElemType.TRI6, num_cells=2))

        assert simu._strain_results == [
            "Exx",
            "Eyy",
            "Ezz",
            "Exy",
            "Evm",
            "green_lagrange",
        ]

    with subtests.test("in 3D has the six components"):
        simu = make_incompressible(construct_mesh(ElemType.HEXA27, num_cells=1))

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


def test_IncompressibleHyperelastic__pk2_results(
    make_incompressible, construct_mesh, subtests
):
    with subtests.test("in 2D has its zz, no von Mises"):
        simu = make_incompressible(construct_mesh(ElemType.TRI6, num_cells=2))

        assert simu._pk2_results == ["pk2xx", "pk2yy", "pk2zz", "pk2xy", "pk2"]

    with subtests.test("in 3D has the six components"):
        simu = make_incompressible(construct_mesh(ElemType.HEXA27, num_cells=1))

        assert simu._pk2_results == [
            "pk2xx",
            "pk2yy",
            "pk2zz",
            "pk2yz",
            "pk2xz",
            "pk2xy",
            "pk2",
        ]


def test_IncompressibleHyperelastic__pk1_results(
    make_incompressible, construct_mesh, subtests
):
    with subtests.test("in 2D is row by row with its zz, no von Mises"):
        simu = make_incompressible(construct_mesh(ElemType.TRI6, num_cells=2))

        assert simu._pk1_results == ["pk1xx", "pk1xy", "pk1yx", "pk1yy", "pk1zz", "pk1"]

    with subtests.test("in 3D has the nine components, row by row"):
        simu = make_incompressible(construct_mesh(ElemType.HEXA27, num_cells=1))

        assert simu._pk1_results == [
            *(f"pk1{i}{j}" for i in "xyz" for j in "xyz"),
            "pk1",
        ]


def test_IncompressibleHyperelastic__get_result(
    make_incompressible, pair_meshes, at_exact_stretch, construct_mesh, subtests
):
    # p linear in x, y, z: P1 ⊂ P2, so the lift is the same linear field at every node
    a = np.array([0.5, -2.0, 0.25])
    for name, build in pair_meshes.items():
        simu = make_incompressible(build())
        space = simu._get_function_space(PRESSURE)
        simu._set_dofs_values(PRESSURE, 1 + space.coord[owned_nodes(space)] @ a)
        linear = 1 + simu.mesh.coord @ a

        with subtests.test("lifts p exactly to the nodes", pair=name):
            values = simu.get_result("pressure")

            assert values.shape == (simu.mesh.num_nodes,)
            assert np.abs(values - linear).max() < 1e-14

        with subtests.test("takes the vertex mean of p on the elements", pair=name):
            values = simu.get_result("pressure", at_nodes=False)

            expected = [
                np.mean(
                    linear[group_elem.connect[:, : group_elem.num_vertices]], axis=1
                )
                for group_elem in simu.mesh.get_list_group_elem(simu.mesh.dim)
            ]
            assert np.abs(values - np.concatenate(expected)).max() < 1e-14

    # u = 0: S = −p I
    p = 7.0
    for name, elem_type, num_cells in (
        ("TRI6", ElemType.TRI6, 2),
        ("HEXA27", ElemType.HEXA27, 2),
    ):
        with subtests.test("the stress is total", pair=name):
            simu = make_incompressible(construct_mesh(elem_type, num_cells=num_cells))
            simu._set_dofs_values(PRESSURE, np.full(simu.pressure.size, p))

            Sxx = simu.get_result("Sxx", at_nodes=False)

            assert np.abs(Sxx + p).max() < 1e-12
            if name == "HEXA27":
                assert np.abs(simu.get_result("Svm", at_nodes=False)).max() < 1e-12


def test_IncompressibleHyperelastic__compute_strain_energy(at_exact_stretch, subtests):
    for name in ("QUAD9", "TRI6+QUAD9", "P2 on TETRA4"):
        with subtests.test("of the stretch is K (I1 - 3) V", pair=name):
            simu = at_exact_stretch(name)
            t = uniaxial_stretch(simu.mesh.dim, STRETCH, K_LAW)[0]
            I1 = STRETCH**2 + t**2 + (1 if simu.mesh.dim == 2 else t**2)
            volume = simu.mesh.area if simu.mesh.dim == 2 else simu.mesh.volume
            expected = K_LAW * (I1 - 3) * volume

            W_e = _concatenate(simu._compute_strain_energy())

            assert rel_error(simu.get_result("strain_energy"), expected) < 1e-10
            assert W_e.shape == (simu.mesh.num_elements,)
            assert rel_error(W_e.sum(), expected) < 1e-10


def test_IncompressibleHyperelastic__compute_jacobian(at_exact_stretch, subtests):
    for name in ("QUAD9", "TRI6+QUAD9", "P2 on TETRA4"):
        with subtests.test("of the stretch is one", pair=name):
            simu = at_exact_stretch(name)

            J_e = _concatenate(simu._compute_jacobian())

            assert J_e.shape == (simu.mesh.num_elements,)
            assert np.abs(J_e - 1).max() < 1e-10
            J_rigi = _concatenate(simu._compute_jacobian(MatrixType.RIGI))
            assert np.abs(J_rigi - 1).max() < 1e-10


def test_IncompressibleHyperelastic__compute_green_lagrange(at_exact_stretch, subtests):
    t = uniaxial_stretch(2, STRETCH, K_LAW)[0]
    Exx, Eyy = (STRETCH**2 - 1) / 2, (t**2 - 1) / 2
    for name, num_groups in (("QUAD9", 1), ("TRI6+QUAD9", 2)):
        with subtests.test("of the stretch", pair=name):
            simu = at_exact_stretch(name)

            field = simu._compute_green_lagrange()

            assert len(field) == num_groups
            for E_e_q in field.values():
                assert np.abs(E_e_q[..., 0] - Exx).max() < 1e-10
                assert np.abs(E_e_q[..., 1] - Eyy).max() < 1e-10
                assert np.abs(E_e_q[..., 2]).max() < 1e-10
    with subtests.test("is sampled at the given rule"):
        simu = at_exact_stretch("TRI6")
        for matrix_type in (MatrixType.RIGI, MatrixType.MASS):
            nq = simu.mesh.group_elem.get_quadrature(matrix_type).num_quadrature_points
            field = simu._compute_green_lagrange(matrix_type)
            assert all(v.shape[1] == nq for v in field.values())


def test_IncompressibleHyperelastic__compute_second_piola_kirchhoff(
    at_exact_stretch, subtests
):
    t, p, Sxx = uniaxial_stretch(2, STRETCH, K_LAW)
    # plane strain, C_zz = 1
    Szz = 2 * K_LAW * (1 - (STRETCH**2 + t**2 + 1) / 3) - p
    for name, num_groups in (("QUAD9", 1), ("TRI6+QUAD9", 2)):
        with subtests.test("of the stretch", pair=name):
            simu = at_exact_stretch(name)

            field = simu._compute_second_piola_kirchhoff()

            assert len(field) == num_groups
            for S_e_q in field.values():
                assert S_e_q.shape[-1] == 6
                assert np.abs(S_e_q[..., 0] - Sxx).max() < 1e-10
                assert np.abs(S_e_q[..., 1]).max() < 1e-10
                assert np.abs(S_e_q[..., 2] - Szz).max() < 1e-10
                assert np.abs(S_e_q[..., 3:]).max() < 1e-10
    with subtests.test("is sampled at the given rule"):
        simu = at_exact_stretch("TRI6")
        for matrix_type in (MatrixType.RIGI, MatrixType.MASS):
            nq = simu.mesh.group_elem.get_quadrature(matrix_type).num_quadrature_points
            field = simu._compute_second_piola_kirchhoff(matrix_type)
            assert all(v.shape[1] == nq for v in field.values())


def test_IncompressibleHyperelastic__compute_first_piola_kirchhoff(
    at_exact_stretch, subtests
):
    t, p, Sxx = uniaxial_stretch(2, STRETCH, K_LAW)
    # F = diag(λ, t, 1), J = 1: P = F S is diagonal, P_xx = λ S_xx, P_zz = S_zz
    Szz = 2 * K_LAW * (1 - (STRETCH**2 + t**2 + 1) / 3) - p
    for name, num_groups in (("QUAD9", 1), ("TRI6+QUAD9", 2)):
        with subtests.test("of the stretch, row by row", pair=name):
            simu = at_exact_stretch(name)

            field = simu._compute_first_piola_kirchhoff()

            assert len(field) == num_groups
            for P_e_q in field.values():
                assert P_e_q.shape[-1] == 9
                assert np.abs(P_e_q[..., 0] - STRETCH * Sxx).max() < 1e-10
                assert np.abs(P_e_q[..., 4]).max() < 1e-10
                assert np.abs(P_e_q[..., 8] - Szz).max() < 1e-10
                assert np.abs(P_e_q[..., [1, 2, 3, 5, 6, 7]]).max() < 1e-10
    with subtests.test("is sampled at the given rule"):
        simu = at_exact_stretch("TRI6")
        for matrix_type in (MatrixType.RIGI, MatrixType.MASS):
            nq = simu.mesh.group_elem.get_quadrature(matrix_type).num_quadrature_points
            field = simu._compute_first_piola_kirchhoff(matrix_type)
            assert all(v.shape[1] == nq for v in field.values())


def test_IncompressibleHyperelastic__compute_cauchy(at_exact_stretch, subtests):
    t, p, Sxx = uniaxial_stretch(2, STRETCH, K_LAW)
    # F = diag(λ, t, 1), J = 1: σ = F S Fᵀ, σ_xx = λ² S_xx, σ_zz = S_zz
    Szz = 2 * K_LAW * (1 - (STRETCH**2 + t**2 + 1) / 3) - p
    for name, num_groups in (("QUAD9", 1), ("TRI6+QUAD9", 2)):
        with subtests.test("of the stretch", pair=name):
            simu = at_exact_stretch(name)

            field = simu._compute_cauchy()

            assert len(field) == num_groups
            for sigma_e_q in field.values():
                assert sigma_e_q.shape[-1] == 6
                assert np.abs(sigma_e_q[..., 0] - STRETCH**2 * Sxx).max() < 1e-10
                assert np.abs(sigma_e_q[..., 1]).max() < 1e-10
                assert np.abs(sigma_e_q[..., 2] - Szz).max() < 1e-10
                assert np.abs(sigma_e_q[..., 3:]).max() < 1e-10
    with subtests.test("is sampled at the given rule"):
        simu = at_exact_stretch("TRI6")
        for matrix_type in (MatrixType.RIGI, MatrixType.MASS):
            nq = simu.mesh.group_elem.get_quadrature(matrix_type).num_quadrature_points
            field = simu._compute_cauchy(matrix_type)
            assert all(v.shape[1] == nq for v in field.values())


def test_IncompressibleHyperelastic_get_results_displacement_matrix(
    at_exact_stretch, subtests
):
    for name in ("QUAD9", "HEXA27"):
        with subtests.test("is one row per node and three columns", pair=name):
            simu = at_exact_stretch(name)
            dim = simu.mesh.dim
            nn = simu.mesh.num_nodes

            matrix = simu.get_results_displacement_matrix()

            assert matrix.shape == (nn, 3)
            assert np.all(matrix[:, dim:] == 0)
            assert np.array_equal(
                matrix[:, :dim].ravel(), simu.displacement[: nn * dim]
            )


def test_IncompressibleHyperelastic_get_results_at_nodes_and_elements(
    at_exact_stretch, subtests
):
    simu = at_exact_stretch("QUAD9")
    for details in (False, True):
        with subtests.test("are available results, with the pressure", details=details):
            nodes_field, elements_field = simu.get_results_at_nodes_and_elements(
                details
            )

            assert "pressure" in nodes_field
            assert set(nodes_field + elements_field) <= set(
                simu.get_results_available()
            )

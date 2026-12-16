# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""`Custom`: its members, against a closed form or the dedicated simulation."""

import numpy as np
import pytest

from easyfea import ElemType, SolverType
from easyfea.fem import Field, operators, sym_grad, trace
from easyfea.simulations import ProblemType, Term, integrate_terms
from easyfea.solvers import Newton
from easyfea.utilities import mpi

from tests import _ranks
from tests._checks import rel_error

U = ProblemType("u")
P = ProblemType("p")
W = ProblemType("w")


def test_custom(custom, construct_mesh, subtests):
    mesh = construct_mesh(ElemType.QUAD4, num_cells=(4, 1))

    for list_field, match in (
        ([], "at least one"),
        ([Field(U, 1), Field(U, 1)], "twice"),
        ([Field(ProblemType("ux"), 1), Field(U, 2)], "collides"),
    ):
        with subtests.test("rejects bad fields", match=match):
            with pytest.raises(ValueError, match=match):
                custom(mesh, list_field, [])

    with subtests.test(
        "names its problem types after its fields, the first by default"
    ):
        simu = custom(mesh, [Field(U, 1), Field(W, 2)], [])

        assert simu.problem_types == (U, W)
        assert simu.problem_type == U

    with subtests.test("puts a field of an order on a copy of the mesh"):
        triangles = construct_mesh(ElemType.TRI3, num_cells=4)

        simu = custom(triangles, [Field(U, 1, order=2)], [])

        assert simu.mesh is not triangles
        assert simu._get_function_space(U).order == 2


def test_custom_get_field(custom, construct_mesh, subtests):
    with subtests.test("is the field given at construction for a problem type"):
        mesh = construct_mesh(ElemType.TRI6, num_cells=2)
        u, p = Field(U, 2), Field(P, 1, order=1)

        simu = custom(mesh, [u, p], [])

        assert simu.get_field() == u
        assert simu.get_field(P) == p


def test_custom_get_unknowns(custom, construct_mesh, subtests):
    mesh = construct_mesh(ElemType.QUAD4, num_cells=(4, 1))
    box = construct_mesh(ElemType.HEXA8, num_cells=(2, 1, 1))

    with subtests.test("of a scalar field is its problem type"):
        assert custom(mesh, [Field(U, 1)], []).get_unknowns() == ["u"]

    with subtests.test("of a vector field is x, y, z"):
        assert custom(mesh, [Field(U, 2)], []).get_unknowns() == ["x", "y"]
        assert custom(box, [Field(U, 3)], []).get_unknowns() == ["x", "y", "z"]

    with subtests.test("of a field with more than three dofs raises"):
        with pytest.raises(ValueError, match="dpn"):
            custom(mesh, [Field(U, 4)], []).get_unknowns()


def test_custom_get_list_term(custom, construct_mesh, subtests):
    @operators.bilinear.form
    def laplacian(u, v):
        return u.grad.dot(v.grad)

    @operators.linear.form
    def unit(v):
        return 1.0 * v

    with subtests.test("is the given list"):
        mesh = construct_mesh(ElemType.QUAD4, num_cells=(4, 1))
        terms = [Term("K", laplacian)]
        simu = custom(mesh, [Field(U, 1)], terms)

        assert simu.get_list_term(None) is terms
        assert simu.get_list_term(None, U) is terms

    with subtests.test("holds a group_elem term that integrates one group"):
        mixed = construct_mesh(ElemType.QUAD4, ElemType.TRI3)
        tri = mixed.dict_group_elem[ElemType.TRI3]
        term = Term("F", unit, group_elem=tri)
        simu = custom(mixed, [Field(U, 1)], [term])

        contributions = integrate_terms(simu, [term], U)

        assert {c.group.elem_type for c in contributions} == {ElemType.TRI3}


def test_custom_thickness(custom, construct_mesh, subtests):
    @operators.bilinear.form
    def laplacian(u, v):
        return u.grad.dot(v.grad)

    tri = construct_mesh(ElemType.TRI3, num_cells=(4, 1))
    tet = construct_mesh(ElemType.TETRA4, num_cells=(4, 1, 1))

    def clamped(mesh):
        simu = custom(mesh, [Field(U, 1)], [Term("K", laplacian)])
        simu.solver = SolverType.SCIPY
        simu.add_dirichlet(mesh.get_nodes_where(lambda x, y, z: x == 0), [0], ["u"])
        simu.add_dirichlet(mesh.get_nodes_where(lambda x, y, z: x == 4), [1], ["u"])
        return simu

    def reaction_sum(simu, thickness):
        simu.thickness = thickness
        simu.solve()
        nodes = simu.mesh.get_nodes_where(lambda x, y, z: x == 0)
        dofs = simu.get_nodes_dofs(nodes, simu.get_unknowns())
        return float(np.abs(simu.compute_reaction(dofs)).sum())

    with subtests.test("scales the reactions on a 2D mesh"):
        simu = clamped(tri)

        assert rel_error(reaction_sum(simu, 2.0), 2 * reaction_sum(simu, 1.0)) < 1e-10

    with subtests.test("is ignored on a 3D mesh"):
        simu = clamped(tet)

        assert rel_error(reaction_sum(simu, 2.0), reaction_sum(simu, 1.0)) < 1e-12

    with subtests.test("a change needs an update"):
        simu = clamped(tri)
        simu.assemble()

        simu.thickness = 5.0

        assert simu.needs_update

    with subtests.test("each instance has its own default"):
        first = custom(tri, [Field(U, 1)], [])
        second = custom(tri, [Field(U, 1)], [])

        first.thickness = 3.0

        assert second.thickness == 1.0


@pytest.mark.mpi(serial=True)
def test_custom_solve(custom, simu, stokes, construct_mesh, subtests):
    if mpi.SIZE > 1:
        with subtests.test("over the ranks is the serial solve"):
            _ranks.check_solve("custom")
            _ranks.check_gather("custom")
        return

    @operators.bilinear.form
    def laplacian(u, v):
        return u.grad.dot(v.grad)

    @operators.linear.form
    def unit(v):
        return 1.0 * v

    @operators.linear.form
    def sin_source(v, *, n):
        x, y, _ = v.get_coords()
        return np.sin(np.pi * x / n) * np.sin(np.pi * y / n) * v

    def poisson(mesh, source: Term):
        """-Δu = f on the square, u = 0 on its edges."""
        poisson_simu = custom(mesh, [Field(U, 1)], [Term("K", laplacian), source])
        poisson_simu.solver = SolverType.SCIPY
        edges = mesh.get_nodes_tags(["L0", "L1", "L2", "L3"])
        poisson_simu.add_dirichlet(edges, [0], ["u"])
        poisson_simu.solve()
        return poisson_simu

    def poisson_error(elem_type, n):
        """Nodal error against sin(πx/n) sin(πy/n) (n/π)² / 2."""
        mesh = construct_mesh(elem_type, num_cells=n)
        poisson_simu = poisson(mesh, Term("F", sin_source, n=n))
        x, y, _ = mesh.coord.T
        exact = np.sin(np.pi * x / n) * np.sin(np.pi * y / n) * (n / np.pi) ** 2 / 2
        return rel_error(poisson_simu.get_result("u"), exact)

    def elastic_forms(rho=0.0, damping=0.0):
        """The linear elastic K, and with `rho` the mass M and Rayleigh C = damping·(K + M)."""
        material = simu.material
        # the plane stress λ*, the reduced stiffness' C[0, 1]
        lmbda, mu = material.get_stiffness(2)[0, 1], material.get_mu()

        @operators.bilinear.form
        def compute_k(u, v):
            eps = sym_grad(u)
            return (2 * mu * eps + lmbda * trace(eps) * np.eye(2)).ddot(sym_grad(v))

        @operators.bilinear.form
        def compute_m(u, v, *, rho):
            return rho * u.dot(v)

        @operators.bilinear.form
        def compute_c(u, v, *, damping, rho):
            return damping * (compute_k(u, v) + compute_m(u, v, rho=rho))

        terms = [Term("K", compute_k)]
        if rho != 0.0:
            terms += [
                Term("M", compute_m, rho=rho),
                Term("C", compute_c, damping=damping, rho=rho),
            ]
        return terms

    mesh = simu.mesh
    nodes_x0 = mesh.get_nodes_where(lambda x, y, z: x == 0)
    nodes_xl = mesh.get_nodes_where(lambda x, y, z: x == 4)

    def bend(s):
        s.solver = SolverType.SCIPY
        s.add_dirichlet(nodes_x0, [0, 0], s.get_unknowns())
        s.add_surface_load(nodes_xl, [-800.0], ["y"])

    simu.reset_bc()

    for elem_type, order in ((ElemType.TRI3, 1), (ElemType.TRI6, 2)):
        with subtests.test(
            "poisson converges at the element order", elem_type=str(elem_type)
        ):
            coarse, fine = poisson_error(elem_type, 4), poisson_error(elem_type, 8)

            assert np.log2(coarse / fine) > order + 1 - 0.1

    with subtests.test("a P2 field on a linear mesh is the quadratic mesh"):
        square = construct_mesh(ElemType.TRI3, num_cells=4)
        source = Term("F", sin_source, n=4)
        p2 = custom(
            square,
            [Field(U, 1, order=2)],
            [Term("K", laplacian), source],
        )
        quadratic = custom(
            square._with_function_space(U, 2),
            [Field(U, 1)],
            [Term("K", laplacian), source],
        )
        for s in (p2, quadratic):
            s.solver = SolverType.SCIPY
            s.add_dirichlet(square.get_nodes_tags(["L0", "L1", "L2", "L3"]), [0], ["u"])
            s.solve()

        values = p2._evaluate(lambda u: u(), return_mean_values=False)
        expected = quadratic._evaluate(lambda u: u(), return_mean_values=False)

        assert rel_error(values, expected) < 1e-12

    with subtests.test("linear elasticity is Elastic"):
        twin = custom(mesh, [Field(U, 2)], elastic_forms())
        for s in (twin, simu):
            bend(s)
            s.solve()

        assert rel_error(twin.get_result("u"), simu.displacement) < 1e-10

    with subtests.test("linear elasticity is Elastic in dynamics"):
        rho, damping, dt = 1.0, 1e-3, 0.01
        twin = custom(mesh, [Field(U, 2)], elastic_forms(rho, damping))
        simu.rho = rho
        simu.set_rayleigh_damping_coefs(coef_m=damping, coef_k=damping)
        for s in (twin, simu):
            s.reset_bc()
            bend(s)
            s.solve()
            s.reset_bc()
            s.set_solver_hyperbolic_algorithm(dt)
            s.add_dirichlet(nodes_x0, [0, 0], ["x", "y"])
            s.solve()
            s.solve()

        assert rel_error(twin.get_result("u"), simu.displacement) < 1e-10
        assert rel_error(twin.get_result("du_dt"), simu.velocity) < 1e-8
        assert rel_error(twin.get_result("d2u_dt2"), simu.accel) < 1e-8

    with subtests.test("a nonlinear solve of a linear form is the linear solve"):
        simu.reset_bc()
        simu.set_solver_elliptic_algorithm()
        linear = custom(mesh, [Field(U, 2)], elastic_forms())
        nonlinear = custom(mesh, [Field(U, 2)], elastic_forms())
        nonlinear.set_solver_nonlinear_strategy(Newton(abs_tol=1e-8))
        for s in (linear, nonlinear):
            bend(s)
            s.solve()

        assert nonlinear.is_nonlinear
        assert rel_error(nonlinear.get_result("u"), linear.get_result("u")) < 1e-10

    with subtests.test("a mixed mesh is solved on both groups"):
        mixed = construct_mesh(ElemType.QUAD4, ElemType.TRI3)
        simu_mixed = custom(
            mixed, [Field(U, 1)], [Term("K", laplacian), Term("F", unit)]
        )
        simu_mixed.solver = SolverType.SCIPY
        simu_mixed.add_dirichlet(
            mixed.get_nodes_where(lambda x, y, z: x == 0), [1], ["u"]
        )

        simu_mixed.solve()

        values = simu_mixed.get_result("u")
        for group_elem in mixed.get_list_group_elem(2):
            assert np.abs(values[group_elem.connect]).max() > 0

    with subtests.test("a two-field block is Stokes Poiseuille"):
        # a channel 0 ≤ y ≤ H driven by a body force G: u_x = G/(2μ) y (H − y), p = 0
        G, mu, height = 1.0, 2.0, 2.0
        stokes_mesh = stokes.mesh
        for y in (0.0, height):
            nodes = stokes_mesh.get_nodes_where(lambda x, yy, z, y=y: yy == y)
            stokes.add_dirichlet(nodes, [0, 0], ["x", "y"], problem_type=U)
        stokes.add_dirichlet([0], [0], ["p"], problem_type=P)
        stokes.add_volume_load(stokes_mesh.nodes, [G], ["x"], problem_type=U)

        stokes.solve()

        y = stokes_mesh.coord[:, 1]
        exact = G / (2 * mu) * y * (height - y)
        assert rel_error(stokes.get_result("ux"), exact) < 1e-10
        assert np.abs(stokes.get_result("p")).max() < 1e-10

    with subtests.test("a constant form term is reused across steps"):
        calls = []

        def counted(u, v):
            calls.append(1)
            return u.dot(v)

        field = Field(U, 2)
        constant = custom(
            mesh,
            [field],
            [
                Term(
                    "K",
                    operators.bilinear.form(counted),
                    u=field,
                    v=field,
                    is_constant=True,
                )
            ],
        )
        constant.solver = SolverType.SCIPY
        constant.add_dirichlet(nodes_x0, [0, 0], ["x", "y"])

        constant.solve()
        first = len(calls)
        constant.solve()

        assert first > 0
        assert len(calls) == first


def test_custom__get_component_name(custom, construct_mesh, subtests):
    @operators.bilinear.form
    def laplacian_vector(u, v):
        return u.grad.ddot(v.grad)

    @operators.bilinear.form
    def uv_vector(u, v):
        return u.dot(v)

    mesh = construct_mesh(ElemType.QUAD4, num_cells=(4, 1))
    nodes_x0 = mesh.get_nodes_where(lambda x, y, z: x == 0)
    nodes_xl = mesh.get_nodes_where(lambda x, y, z: x == 4)

    with subtests.test("components split their field"):
        field = Field(U, 2)
        simu = custom(mesh, [field], [Term("K", laplacian_vector, u=field, v=field)])
        simu.solver = SolverType.SCIPY
        simu.add_dirichlet(nodes_x0, [0, 0], ["x", "y"])
        simu.add_surface_load(nodes_xl, [-1.0], ["y"])
        simu.solve()
        simu.set_solver_hyperbolic_algorithm(0.1)
        u = simu._get_u(U)
        simu._set_dofs_values(U, u, 2 * u, 3 * u)

        for name, components in (
            ("u", ("ux", "uy")),
            ("du_dt", ("dux_dt", "duy_dt")),
            ("d2u_dt2", ("d2ux_dt2", "d2uy_dt2")),
        ):
            values = simu.get_result(name).reshape(-1, 2)
            for component, column in zip(components, (0, 1)):
                assert np.array_equal(simu.get_result(component), values[:, column])

    with subtests.test("two vector fields name their own components"):
        fields = [Field(U, 2), Field(W, 2)]
        terms = [
            Term(slot, operator, u=field, v=field)
            for field in fields
            for slot, operator in (("K", laplacian_vector), ("M", uv_vector))
        ]
        simu = custom(mesh, fields, terms)
        simu.solver = SolverType.SCIPY
        for problem_type in (U, W):
            simu.add_dirichlet(nodes_x0, [0, 0], ["x", "y"], problem_type=problem_type)
        simu.add_surface_load(nodes_xl, [-800.0], ["y"], problem_type=U)
        simu.solve()

        for problem_type in (U, W):
            values = simu._get_u(problem_type).reshape(-1, 2)
            assert np.array_equal(simu.get_result(f"{problem_type}x"), values[:, 0])
            assert np.array_equal(simu.get_result(f"{problem_type}y"), values[:, 1])


def test_custom_get_results_displacement_matrix(custom, construct_mesh, subtests):
    mesh = construct_mesh(ElemType.QUAD4, num_cells=(4, 1))

    with subtests.test("is zero for scalar fields"):
        scalar = custom(mesh, [Field(U, 1)], [])

        assert not scalar.get_results_displacement_matrix().any()

    with subtests.test("is the first vector field"):
        vector = custom(mesh, [Field(U, 1), Field(W, 2)], [])
        vector._set_dofs_values(W, np.arange(2 * mesh.num_nodes, dtype=float))

        matrix = vector.get_results_displacement_matrix()

        assert matrix.shape == (mesh.num_nodes, 3)
        assert matrix[:, :2].any() and not matrix[:, 2].any()

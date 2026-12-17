# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""`Custom`: its members, against a closed form or the dedicated simulation."""

import numpy as np
import pytest

from easyfea import ElemType
from easyfea.fem import Field, operators, sym_grad, trace
from easyfea.simulations import Term, integrate_terms
from easyfea.solvers import Newton

from tests._checks import rel_error


def test_Custom(custom, simu, stokes, construct_mesh, subtests):
    mesh = construct_mesh(ElemType.QUAD4, num_cells=(4, 1))

    for list_field, match in (
        ([], "at least one"),
        ([Field("U", 1), Field("U", 1)], "twice"),
        ([Field("Ux", 1), Field("U", 2)], "collides"),
    ):
        with subtests.test("rejects bad fields", match=match):
            with pytest.raises(ValueError, match=match):
                custom(mesh, list_field, [])

    with subtests.test(
        "names its problem types after its fields, the first by default"
    ):
        built = custom(mesh, [Field("U", 1), Field("W", 2)], [])

        assert built.fields == ("U", "W")
        assert built.field == "U"

    with subtests.test("puts a field of an order on a copy of the mesh"):
        triangles = construct_mesh(ElemType.TRI3, num_cells=4)

        built = custom(triangles, [Field("U", 1, order=2)], [])

        assert built.mesh is not triangles
        assert built._get_function_space("U").order == 2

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

    bar = simu.mesh

    with subtests.test("linear elasticity assembles to Elastic's K"):
        twin = custom(bar, [Field("U", 2)], elastic_forms())

        K, C, M, _ = twin.assemble()

        K_elastic = simu.assemble()[0]
        assert rel_error(K.toarray(), K_elastic.toarray()) < 1e-12
        assert abs(C).max() == 0 and abs(M).max() == 0

    with subtests.test("linear elasticity assembles to Elastic's K, C and M"):
        rho, damping = 1.0, 1e-3
        twin = custom(bar, [Field("U", 2)], elastic_forms(rho, damping))
        simu.rho = rho
        simu.set_rayleigh_damping_coefs(coef_m=damping, coef_k=damping)

        assembled, expected = twin.assemble(), simu.assemble()

        for name, matrix, reference in zip("KCM", assembled, expected):
            assert abs(reference).max() > 0, name
            assert rel_error(matrix.toarray(), reference.toarray()) < 1e-12, name

    with subtests.test("a nonlinear strategy's tangent is the linear K"):
        linear = custom(bar, [Field("U", 2)], elastic_forms())
        nonlinear = custom(bar, [Field("U", 2)], elastic_forms())
        nonlinear.set_solver_nonlinear_strategy(Newton(abs_tol=1e-8))

        assert nonlinear.is_nonlinear
        assert (
            rel_error(nonlinear.assemble()[0].toarray(), linear.assemble()[0].toarray())
            < 1e-12
        )

    with subtests.test("a P2 field on a linear mesh assembles like the quadratic mesh"):
        square = construct_mesh(ElemType.TRI3, num_cells=4)
        source = Term("F", sin_source, n=4)
        p2 = custom(
            square,
            [Field("U", 1, order=2)],
            [Term("K", laplacian), source],
        )
        quadratic = custom(
            square._with_function_space("U", 2),
            [Field("U", 1)],
            [Term("K", laplacian), source],
        )

        K, _, _, F = p2.assemble()
        K_quadratic, _, _, F_quadratic = quadratic.assemble()

        assert F.any()
        assert rel_error(K.toarray(), K_quadratic.toarray()) < 1e-12
        assert rel_error(F, F_quadratic) < 1e-12

    with subtests.test("a mixed mesh assembles on both groups"):
        mixed = construct_mesh(ElemType.QUAD4, ElemType.TRI3)
        both = custom(mixed, [Field("U", 1)], [Term("K", laplacian), Term("F", unit)])

        K, _, _, F = both.assemble()

        assert rel_error(K @ np.ones(mixed.num_nodes), 0.0, scale=abs(K).max()) < 1e-12
        for group_elem in mixed.get_list_group_elem(2):
            assert (F[np.unique(group_elem.connect)] > 0).all()
        assert abs(F.sum() - 2.0) < 1e-12  # the two unit squares

    with subtests.test("a constant form term is reused"):
        calls = []

        def counted(u, v):
            calls.append(1)
            return u.dot(v)

        field = Field("U", 2)
        constant = custom(
            bar,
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

        constant.assemble()
        first = len(calls)
        constant.assemble()

        assert first > 0
        assert len(calls) == first

    with subtests.test("a two-field block is Stokes Poiseuille"):
        # a channel 0 ≤ y ≤ H driven by a body force G: u_x = G/(2μ) y (H − y), p = 0
        G, mu, height = 1.0, 2.0, 2.0
        stokes_mesh = stokes.mesh
        for y in (0.0, height):
            nodes = stokes_mesh.get_nodes_where(lambda x, yy, z, y=y: yy == y)
            stokes.add_dirichlet(nodes, [0, 0], ["x", "y"], field="U")
        stokes.add_dirichlet([0], [0], ["P"], field="P")
        stokes.add_volume_load(stokes_mesh.nodes, [G], ["x"], field="U")

        stokes.solve()

        y = stokes_mesh.coord[:, 1]
        exact = G / (2 * mu) * y * (height - y)
        assert rel_error(stokes.get_result("Ux"), exact) < 1e-10
        assert np.abs(stokes.get_result("P")).max() < 1e-10


def test_Custom_fields(custom, construct_mesh, subtests):
    with subtests.test("are the names of its fields, in order"):
        mesh = construct_mesh(ElemType.QUAD4, num_cells=(4, 1))
        built = custom(mesh, [Field("U", 1), Field("W", 2)], [])

        assert built.fields == ("U", "W")
        assert "fields" not in vars(built)


def test_Custom_dict_dofs_values_names(custom, construct_mesh, subtests):
    with subtests.test("names each field's values after it"):
        mesh = construct_mesh(ElemType.QUAD4, num_cells=(4, 1))
        built = custom(mesh, [Field("U", 1), Field("W", 2)], [])

        assert built.dict_dofs_values_names == {
            "U": ("U", "dU_dt", "d2U_dt2"),
            "W": ("W", "dW_dt", "d2W_dt2"),
        }


def test_Custom_get_field(custom, construct_mesh, subtests):
    with subtests.test("is the field given at construction for a problem type"):
        mesh = construct_mesh(ElemType.TRI6, num_cells=2)
        u, p = Field("U", 2), Field("P", 1, order=1)

        simu = custom(mesh, [u, p], [])

        assert simu.get_field() == u
        assert simu.get_field("P") == p


def test_Custom_get_field_components(custom, construct_mesh, subtests):
    mesh = construct_mesh(ElemType.QUAD4, num_cells=(4, 1))
    box = construct_mesh(ElemType.HEXA8, num_cells=(2, 1, 1))

    with subtests.test("of a scalar field is its problem type"):
        assert custom(mesh, [Field("U", 1)], []).get_field_components() == ["U"]

    with subtests.test("of a vector field is x, y, z"):
        assert custom(mesh, [Field("U", 2)], []).get_field_components() == ["x", "y"]
        assert custom(box, [Field("U", 3)], []).get_field_components() == [
            "x",
            "y",
            "z",
        ]

    with subtests.test("of a field with more than three dofs raises"):
        with pytest.raises(ValueError, match="dpn"):
            custom(mesh, [Field("U", 4)], []).get_field_components()


def test_Custom__get_monolithic_problems(custom, construct_mesh, subtests):
    mesh = construct_mesh(ElemType.QUAD4, num_cells=(4, 1))

    with subtests.test("is one problem for a field alone"):
        assert custom(mesh, [Field("U", 1)], [])._get_monolithic_problems() == [("U",)]

    with subtests.test("is one problem holding every field, in order"):
        simu = custom(mesh, [Field("U", 2), Field("P", 1), Field("W", 1)], [])

        assert simu._get_monolithic_problems() == [("U", "P", "W")]

    with subtests.test("is the problem the solver assembles"):
        simu = custom(mesh, [Field("U", 2), Field("P", 1)], [])

        assert simu._Simu__get_problem().field_names == ("U", "P")


def test_Custom_get_results_at_nodes_and_elements(custom, construct_mesh, subtests):
    mesh = construct_mesh(ElemType.QUAD4, num_cells=(4, 1))
    simu = custom(mesh, [Field("U", 2), Field("W", 1)], [])

    with subtests.test("give every field's displacement, no element field"):
        assert simu.get_results_at_nodes_and_elements() == (["U", "W"], [])

    with subtests.test("add the rates the time scheme integrates"):
        simu.set_solver_parabolic_algorithm(0.1)

        assert simu.get_results_at_nodes_and_elements()[0] == [
            "U",
            "dU_dt",
            "W",
            "dW_dt",
        ]

        simu.set_solver_hyperbolic_algorithm(0.1)

        assert simu.get_results_at_nodes_and_elements()[0] == [
            "U",
            "dU_dt",
            "d2U_dt2",
            "W",
            "dW_dt",
            "d2W_dt2",
        ]

    with subtests.test("are the same with details"):
        assert simu.get_results_at_nodes_and_elements(details=True) == (
            simu.get_results_at_nodes_and_elements()
        )


def test_Custom_get_list_term(custom, construct_mesh, subtests):
    @operators.bilinear.form
    def laplacian(u, v):
        return u.grad.dot(v.grad)

    @operators.linear.form
    def unit(v):
        return 1.0 * v

    with subtests.test("is the given list"):
        mesh = construct_mesh(ElemType.QUAD4, num_cells=(4, 1))
        terms = [Term("K", laplacian)]
        simu = custom(mesh, [Field("U", 1)], terms)

        assert simu.get_list_term(None) is terms
        assert simu.get_list_term(None, "U") is terms

    with subtests.test("holds a group_elem term that integrates one group"):
        mixed = construct_mesh(ElemType.QUAD4, ElemType.TRI3)
        tri = mixed.dict_group_elem[ElemType.TRI3]
        term = Term("F", unit, group_elem=tri)
        simu = custom(mixed, [Field("U", 1)], [term])

        contributions = integrate_terms(simu, [term], "U")

        assert {c.group.elem_type for c in contributions} == {ElemType.TRI3}


def test_Custom__get_component_name(custom, construct_mesh, subtests):
    @operators.bilinear.form
    def laplacian_vector(u, v):
        return u.grad.ddot(v.grad)

    @operators.bilinear.form
    def uv_vector(u, v):
        return u.dot(v)

    mesh = construct_mesh(ElemType.QUAD4, num_cells=(4, 1))

    with subtests.test("components split their field"):
        field = Field("U", 2)
        simu = custom(mesh, [field], [Term("K", laplacian_vector, u=field, v=field)])
        simu.set_solver_hyperbolic_algorithm(0.1)
        u = np.random.default_rng(0).standard_normal(2 * mesh.num_nodes)
        simu._set_dofs_values("U", u, 2 * u, 3 * u)

        for name, components in (
            ("U", ("Ux", "Uy")),
            ("dU_dt", ("dUx_dt", "dUy_dt")),
            ("d2U_dt2", ("d2Ux_dt2", "d2Uy_dt2")),
        ):
            values = simu.get_result(name).reshape(-1, 2)
            for component, column in zip(components, (0, 1)):
                assert np.array_equal(simu.get_result(component), values[:, column])

    with subtests.test("two vector fields name their own components"):
        fields = [Field("U", 2), Field("W", 2)]
        terms = [
            Term(slot, operator, u=field, v=field)
            for field in fields
            for slot, operator in (("K", laplacian_vector), ("M", uv_vector))
        ]
        simu = custom(mesh, fields, terms)
        rng = np.random.default_rng(1)
        simu._set_dofs_values(("U", "W"), rng.standard_normal(4 * mesh.num_nodes))

        for field_name in ("U", "W"):
            values = simu._get_u(field_name).reshape(-1, 2)
            assert np.array_equal(simu.get_result(f"{field_name}x"), values[:, 0])
            assert np.array_equal(simu.get_result(f"{field_name}y"), values[:, 1])


def test_Custom_get_results_displacement_matrix(custom, construct_mesh, subtests):
    mesh = construct_mesh(ElemType.QUAD4, num_cells=(4, 1))

    with subtests.test("is zero for scalar fields"):
        scalar = custom(mesh, [Field("U", 1)], [])

        assert not scalar.get_results_displacement_matrix().any()

    with subtests.test("is the first vector field"):
        vector = custom(mesh, [Field("U", 1), Field("W", 2)], [])
        vector._set_dofs_values("W", np.arange(2 * mesh.num_nodes, dtype=float))

        matrix = vector.get_results_displacement_matrix()

        assert matrix.shape == (mesh.num_nodes, 3)
        assert matrix[:, :2].any() and not matrix[:, 2].any()

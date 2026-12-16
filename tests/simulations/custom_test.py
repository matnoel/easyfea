# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""`Custom` end to end: against a closed form or the dedicated simulation."""

import numpy as np
import pytest

from easyfea import ElemType, Mesh, models, simulations, SolverType
from easyfea.fem import Field, operators, sym_grad, trace
from easyfea.geoms import Domain
from easyfea.simulations import ProblemType, Term, integrate_terms
from easyfea.solvers import Newton

from tests._builders import quads_beside_tris
from tests._numerics import rel_error
from . import _ranks

L, H = 120.0, 13.0
E, v = 210000.0, 0.3

U = ProblemType("u")
P = ProblemType("p")
W = ProblemType("w")


@operators.bilinear.form
def _laplacian(u, v):
    return u.grad.dot(v.grad)


@operators.linear.form
def _unit(v):
    return 1.0 * v


@operators.bilinear.form
def _laplacian_vector(u, v):
    return u.grad.ddot(v.grad)


@operators.bilinear.form
def _uv_vector(u, v):
    return u.dot(v)


@operators.linear.form
def _sin_source(v):
    x, y, _ = v.get_coords()
    return np.sin(np.pi * x) * np.sin(np.pi * y) * v


def _poisson(
    mesh: Mesh, source=_unit, field: Field | None = None
) -> simulations.Custom:
    """-Δu = f on the square, u = 0 on its edges."""
    field = Field(U, 1) if field is None else field
    simu = simulations.Custom(
        mesh,
        [field],
        [
            Term("K", _laplacian),
            Term("F", source),
        ],
    )
    simu.solver = SolverType.SCIPY
    nodes_edges = mesh.get_nodes_tags(["L0", "L1", "L2", "L3"])
    simu.add_dirichlet(nodes_edges, [0], ["u"])
    simu.solve()
    return simu


def test_custom_poisson1_is_heat_under_a_unit_source(unit_square):
    mesh = unit_square(1 / 8, ElemType.TRI3)
    simu = _poisson(mesh)

    heat = simulations.scalar.Heat(mesh, models.scalar.Heat(k=1.0))
    heat.solver = SolverType.SCIPY
    nodes_edges = mesh.get_nodes_tags(["L0", "L1", "L2", "L3"])
    heat.add_dirichlet(nodes_edges, [0], ["t"])
    heat.add_volume_load(mesh.nodes, [1.0], ["t"])
    heat.solve()

    assert np.abs(simu.get_result("u")).max() > 0
    assert rel_error(simu.get_result("u"), heat.heat) < 1e-12


def _poisson2_error(mesh: Mesh) -> float:
    """Nodal error against sin πx sin πy / 2π²."""
    simu = _poisson(mesh, _sin_source)
    x, y, _ = mesh.coord.T
    exact = np.sin(np.pi * x) * np.sin(np.pi * y) / (2 * np.pi**2)
    return rel_error(simu.get_result("u"), exact)


def test_custom_poisson2_converges_at_the_element_order(subtests, unit_square):
    """Nodal values converge at least as h^(order + 1)."""
    for elem_type, order in ((ElemType.TRI3, 1), (ElemType.TRI6, 2)):
        with subtests.test(elem_type=str(elem_type)):
            coarse = _poisson2_error(unit_square(1 / 4, elem_type))
            fine = _poisson2_error(unit_square(1 / 8, elem_type))

            assert np.log2(coarse / fine) > order + 1 - 0.1


# ----------------------------------------------
# Elasticity against Elastic
# ----------------------------------------------


def _elastic_forms(rho: float = 0.0, damping: float = 0.0):
    """The linear elastic K, and with `rho` the mass M and Rayleigh C = damping·(K + M)."""
    material = models.mechanics.elastic.Isotropic(E, v, is_plane_strain=False)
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
    return terms, material


def _cantilever_mesh(elem_type: ElemType) -> Mesh:
    domain = Domain((0, 0), (L, H), H / 3)
    return domain.create_mesh_2d([], elem_type, is_organised=True)


def _bend(simu: simulations._Simu, mesh: Mesh) -> None:
    simu.solver = SolverType.SCIPY
    nodes_x0 = mesh.get_nodes_where(lambda x, y, z: x == 0)
    nodes_xl = mesh.get_nodes_where(lambda x, y, z: x == L)
    simu.add_dirichlet(nodes_x0, [0, 0], simu.get_unknowns())
    simu.add_surface_load(nodes_xl, [-800 / H], ["y"])


def test_custom_linear_elasticity1_is_elastic():
    mesh = _cantilever_mesh(ElemType.QUAD9)
    terms, material = _elastic_forms()
    simu = simulations.Custom(mesh, [Field(U, 2)], terms)
    elastic = simulations.mechanics.Elastic(mesh, material)

    for s in (simu, elastic):
        _bend(s, mesh)
        s.solve()

    assert rel_error(simu.get_result("u"), elastic.displacement) < 1e-10


def _dynamic_pair() -> tuple[simulations.Custom, simulations.mechanics.Elastic]:
    """`linear_elasticity2` and its Elastic twin, bent statically then released under Newmark."""
    rho, damping, dt = 8.1e-6, 1e-3, 0.01
    mesh = _cantilever_mesh(ElemType.QUAD4)
    terms, material = _elastic_forms(rho, damping)
    simu = simulations.Custom(mesh, [Field(U, 2)], terms)
    elastic = simulations.mechanics.Elastic(mesh, material)
    elastic.rho = rho
    elastic.set_rayleigh_damping_coefs(coef_m=damping, coef_k=damping)
    nodes_x0 = mesh.get_nodes_where(lambda x, y, z: x == 0)
    for s in (simu, elastic):
        _bend(s, mesh)
        s.solve()
        s.reset_bc()
        s.set_solver_hyperbolic_algorithm(dt)
        s.add_dirichlet(nodes_x0, [0, 0], ["x", "y"])
        s.solve()
        s.solve()
    return simu, elastic


def test_custom_linear_elasticity2_is_elastic_in_dynamics():
    simu, elastic = _dynamic_pair()

    assert rel_error(simu.get_result("u"), elastic.displacement) < 1e-10
    assert rel_error(simu.get_result("du_dt"), elastic.velocity) < 1e-8
    assert rel_error(simu.get_result("d2u_dt2"), elastic.accel) < 1e-8


def test_custom_components_split_their_field():
    simu, _ = _dynamic_pair()

    for name, components in (
        ("u", ("ux", "uy")),
        ("du_dt", ("dux_dt", "duy_dt")),
        ("d2u_dt2", ("d2ux_dt2", "d2uy_dt2")),
    ):
        values = simu.get_result(name).reshape(-1, 2)
        for component, column in zip(components, (0, 1)):
            assert np.array_equal(simu.get_result(component), values[:, column])


def test_custom_nonlinear_solve_of_a_linear_form_is_the_linear_solve():
    mesh = _cantilever_mesh(ElemType.QUAD4)
    terms, _ = _elastic_forms()
    linear = simulations.Custom(mesh, [Field(U, 2)], terms)
    nonlinear = simulations.Custom(mesh, [Field(U, 2)], terms)
    nonlinear.set_solver_nonlinear_strategy(Newton(abs_tol=1e-8))

    for s in (linear, nonlinear):
        _bend(s, mesh)
        s.solve()

    assert nonlinear.is_nonlinear
    assert rel_error(nonlinear.get_result("u"), linear.get_result("u")) < 1e-10


# ----------------------------------------------
# Fields and spaces
# ----------------------------------------------


def test_custom_p2_field_on_a_linear_mesh_is_the_quadratic_mesh(unit_square):
    mesh = unit_square(1 / 4, ElemType.TRI3)
    p2 = _poisson(mesh, field=Field(U, 1, order=2))
    quadratic = _poisson(mesh._with_function_space(U, 2))

    values = p2._evaluate(lambda u: u(), return_mean_values=False)
    expected = quadratic._evaluate(lambda u: u(), return_mean_values=False)

    assert rel_error(values, expected) < 1e-12


def test_custom_solves_a_mixed_mesh_on_both_groups():
    mesh = quads_beside_tris(ElemType.QUAD4, ElemType.TRI3)
    simu = simulations.Custom(
        mesh, [Field(U, 1)], [Term("K", _laplacian), Term("F", _unit)]
    )
    simu.solver = SolverType.SCIPY
    nodes_left = mesh.get_nodes_where(lambda x, y, z: x == 0)
    simu.add_dirichlet(nodes_left, [1], ["u"])

    simu.solve()

    values = simu.get_result("u")
    for group_elem in mesh.get_list_group_elem(2):
        assert np.abs(values[group_elem.connect]).max() > 0


def test_custom_group_elem_term_integrates_one_group():
    mesh = quads_beside_tris(ElemType.QUAD4, ElemType.TRI3)
    tri = mesh.dict_group_elem[ElemType.TRI3]
    term = Term("F", _unit, group_elem=tri)
    simu = simulations.Custom(mesh, [Field(U, 1)], [term])

    contributions = integrate_terms(simu, [term], U)

    assert {c.group.elem_type for c in contributions} == {ElemType.TRI3}


# ----------------------------------------------
# Two fields: Stokes Poiseuille
# ----------------------------------------------


@operators.bilinear.form
def _viscous(u, v, *, mu):
    return mu * u.grad.ddot(v.grad)


@operators.bilinear.form
def _pressure(p, v):
    return -(p * v.div)


@operators.bilinear.form
def _mass_balance(u, q):
    return q * u.div


@operators.linear.form
def _body_force(v, *, f):
    return v.dot(f)


def test_custom_two_field_block_is_stokes_poiseuille():
    """A channel 0 ≤ y ≤ H driven by a body force G: u_x = G/(2μ) y (H − y), p = 0."""
    G, mu = 1.0, 2.0
    mesh = Domain((0, 0), (L, H), H / 4).create_mesh_2d([], ElemType.TRI6)
    u, p = Field(U, 2), Field(P, 1, order=1)
    terms = [
        Term("K", _viscous, u=u, v=u, mu=mu),
        Term("K", _pressure, p=p, v=u),
        Term("K", _mass_balance, u=u, q=p),
        Term("F", _body_force, v=u, f=np.array([G, 0.0])),
    ]
    simu = simulations.Custom(mesh, [u, p], terms)
    simu.solver = SolverType.SCIPY
    for y in (0.0, H):
        nodes = mesh.get_nodes_where(lambda x, yy, z, y=y: yy == y)
        simu.add_dirichlet(nodes, [0, 0], ["x", "y"], problem_type=U)
    simu.add_dirichlet([0], [0], ["p"], problem_type=P)

    simu.solve()

    y = mesh.coord[:, 1]
    exact = G / (2 * mu) * y * (H - y)
    assert rel_error(simu.get_result("ux"), exact) < 1e-10
    assert np.abs(simu.get_result("p")).max() < 1e-10


# ----------------------------------------------
# Thickness, defaults and errors
# ----------------------------------------------


def _reaction_sum(simu: simulations.Custom, thickness: float) -> float:
    simu.thickness = thickness
    simu.solve()
    nodes = simu.mesh.get_nodes_where(lambda x, y, z: x == 0)
    dofs = simu.get_nodes_dofs(nodes, simu.get_unknowns())
    return float(np.abs(simu.compute_reaction(dofs)).sum())


def _clamped_poisson(dim: int = 2) -> simulations.Custom:
    if dim == 2:
        mesh = Domain((0, 0), (L, H), H / 2).create_mesh_2d([], ElemType.TRI3)
    else:
        mesh = Domain((0, 0), (L, H), H / 2).create_mesh_extrusion(
            [],
            (0, 0, H),
            [2],
            ElemType.TETRA4,
        )
    simu = simulations.Custom(mesh, [Field(U, 1)], [Term("K", _laplacian)])
    simu.solver = SolverType.SCIPY
    nodes_x0 = mesh.get_nodes_where(lambda x, y, z: x == 0)
    nodes_xl = mesh.get_nodes_where(lambda x, y, z: x == L)
    simu.add_dirichlet(nodes_x0, [0], ["u"])
    simu.add_dirichlet(nodes_xl, [1], ["u"])
    return simu


def test_custom_reactions_scale_with_thickness_on_a_2d_mesh():
    simu = _clamped_poisson(2)

    once = _reaction_sum(simu, 1.0)
    twice = _reaction_sum(simu, 2.0)

    assert rel_error(twice, 2 * once) < 1e-10


def test_custom_thickness_is_ignored_on_a_3d_mesh():
    simu = _clamped_poisson(3)

    once = _reaction_sum(simu, 1.0)
    twice = _reaction_sum(simu, 2.0)

    assert rel_error(twice, once) < 1e-12


def test_custom_thickness_change_needs_an_update():
    simu = _clamped_poisson(2)
    simu.assemble()

    simu.thickness = 5.0

    assert simu.needs_update


def test_custom_each_instance_has_its_own_default_thickness():
    mesh = Domain((0, 0), (1, 1)).create_mesh_2d()
    first = simulations.Custom(mesh, [Field(U, 1)], [])
    second = simulations.Custom(mesh, [Field(U, 1)], [])

    first.thickness = 3.0

    assert second.thickness == 1.0


def test_custom_get_list_term_is_the_given_list():
    mesh = Domain((0, 0), (1, 1)).create_mesh_2d()
    terms = [Term("K", _laplacian)]
    simu = simulations.Custom(mesh, [Field(U, 1)], terms)

    assert simu.get_list_term(None) is terms
    assert simu.get_list_term(None, U) is terms


@pytest.mark.parametrize(
    ("list_field", "match"),
    [
        ([], "at least one"),
        ([Field(U, 1), Field(U, 1)], "twice"),
        ([Field(ProblemType("ux"), 1), Field(U, 2)], "collides"),
    ],
)
def test_custom_rejects_bad_fields(list_field, match):
    mesh = Domain((0, 0), (1, 1)).create_mesh_2d()

    with pytest.raises(ValueError, match=match):
        simulations.Custom(mesh, list_field, [])


def test_custom_two_vector_fields_name_their_own_components():
    mesh = _cantilever_mesh(ElemType.QUAD4)
    fields = [Field(U, 2), Field(W, 2)]
    terms = [
        Term(slot, operator, u=field, v=field)
        for field in fields
        for slot, operator in (("K", _laplacian_vector), ("M", _uv_vector))
    ]
    simu = simulations.Custom(mesh, fields, terms)
    simu.solver = SolverType.SCIPY
    nodes_x0 = mesh.get_nodes_where(lambda x, y, z: x == 0)
    nodes_xl = mesh.get_nodes_where(lambda x, y, z: x == L)
    for problem_type in (U, W):
        simu.add_dirichlet(nodes_x0, [0, 0], ["x", "y"], problem_type=problem_type)
    simu.add_surface_load(nodes_xl, [-800 / H], ["y"], problem_type=U)
    simu.solve()

    for problem_type in (U, W):
        values = simu._get_u(problem_type).reshape(-1, 2)
        assert np.array_equal(simu.get_result(f"{problem_type}x"), values[:, 0])
        assert np.array_equal(simu.get_result(f"{problem_type}y"), values[:, 1])


def test_custom_constant_form_term_is_reused_across_steps():
    class Counted:
        def __init__(self):
            self.calls = 0

        def __call__(self, u, v):
            self.calls += 1
            return u.dot(v)

    mesh = _cantilever_mesh(ElemType.QUAD4)
    counted = Counted()
    field = Field(U, 2)
    simu = simulations.Custom(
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
    simu.solver = SolverType.SCIPY
    nodes_x0 = mesh.get_nodes_where(lambda x, y, z: x == 0)
    simu.add_dirichlet(nodes_x0, [0, 0], ["x", "y"])

    simu.solve()
    calls = counted.calls
    simu.solve()

    assert calls > 0
    assert counted.calls == calls


# ----------------------------------------------
# Over the ranks (`mpi` marker)
# ----------------------------------------------


@pytest.mark.mpi
@pytest.mark.usefixtures("petsc")
def test_custom_solves_over_the_ranks_like_the_serial_solve():
    _ranks.check_solve("custom")
    _ranks.check_gather("custom")

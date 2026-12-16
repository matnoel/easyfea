# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import pickle

import numpy as np
import pytest

from easyfea import ElemType, Mesher, models, simulations
from easyfea.fem import FeArray, MatrixType
from easyfea.geoms import Line
from easyfea.models.mechanics.structural.beam import EulerBernoulli, Timoshenko
from easyfea.utilities import mpi

from tests._checks import (
    axial_bar,
    cantilever_tip,
    fixed_fixed,
    rect_iz,
    rel_error,
    timoshenko,
)

# Floor is round-off in high-degree shape functions: SEG2 ~1e-13 ... SEG5 ~3e-9.
TOL = 1e-7

E, v = 210000.0, 0.3
B = H = 13.0
F, Q = -800.0, -10.0  # point and distributed loads in y, downward
EI = E * rect_iz(B, H)
IY = rect_iz(H, B)
KAPPA = 5 / 6
KGA = KAPPA * E / (2 * (1 + v)) * B * H
L_EB = 120.0
L_TIMOSHENKO = 20.0
A_JOINT = L_EB / 2
STRAINS = {2: ["ux'", "rz'", "gy"], 3: ["ux'", "rx'", "ry'", "rz'", "gy", "gz"]}

# Stocky (L/h ≈ 1.5): shear is ~33 % of the deflection. Exact once the degree reaches uy's.
TOLS_TIP = {"SEG2": 2e-3, "SEG3": 1e-11, "SEG4": 1e-11, "SEG5": 1e-11}
TOLS_DISTRIBUTED = {"SEG2": 2e-2, "SEG3": 1e-5, "SEG4": 1e-6, "SEG5": 1e-11}


def _x_nodes_and_centers(mesh) -> tuple[np.ndarray, np.ndarray]:
    x_n = mesh.coord[:, 0]
    return x_n, x_n[mesh.connect].mean(1)


@pytest.fixture
def two_beams(beam_of, clamp):
    """`two_beams(beam_dim, formulations=(EulerBernoulli, EulerBernoulli))`: two collinear beams meeting at x = a = `A_JOINT`, clamped at x = 0 and x = 2a, and the joint's nodes."""

    def make(beam_dim: int, formulations=None):
        a = A_JOINT
        if formulations is None:
            formulations = (EulerBernoulli(), EulerBernoulli())
        simu = beam_of(
            [((0, 0), (a, 0)), ((a, 0), (2 * a, 0))],
            beam_dim,
            ElemType.SEG3,
            list(formulations),
            kappa=KAPPA,
        )
        clamp(simu, 0.0)
        clamp(simu, 2 * a)
        return simu, simu.mesh.get_nodes_point((a, 0))

    return make


@pytest.fixture
def load_the_joint():
    """`load_the_joint(simu, nodes_joint)`: solves under F at the joint."""

    def load(simu, nodes_joint) -> None:
        assert nodes_joint.size == 2
        simu.add_neumann(nodes_joint, [F], ["y"])
        simu.solve()

    return load


@pytest.fixture
def tip_loaded(beam_of, clamp):
    """`tip_loaded(beam_dim, unknowns=("y",), elem_type=SEG3)`: a cantilever of length L_EB under the tip load F on `unknowns` ("all": every one), solved."""

    def make(beam_dim: int, unknowns=("y",), elem_type=ElemType.SEG3):
        simu = beam_of([((0, 0), (L_EB, 0))], beam_dim, elem_type, kappa=KAPPA)
        clamp(simu, 0.0)
        if unknowns == "all":
            unknowns = simu.get_unknowns()
        nodes_tip = simu.mesh.get_nodes_point((L_EB, 0))
        simu.add_neumann(nodes_tip, [F] * len(unknowns), list(unknowns))
        simu.solve()
        return simu

    return make


@pytest.mark.mpi(serial=True)
def test_beam(
    beam_of, section_mesh, assert_change_flags_reassembly, monkeypatch, subtests
):
    if mpi.SIZE > 1:
        with subtests.test("refuses to run over the ranks"):
            with pytest.raises(NotImplementedError, match="serial-only"):
                beam_of([((0, 0), (L_EB, 0))], 2, ElemType.SEG3)
        return

    with subtests.test("is serial-only"):
        monkeypatch.setattr("easyfea.utilities.mpi.SIZE", 2)

        with pytest.raises(NotImplementedError, match="serial-only"):
            beam_of([((0, 0), (L_EB, 0))])

        monkeypatch.undo()

    with subtests.test("accepts a beam or a list of beams"):
        line = Line((0, 0), (L_EB, 0), L_EB / 10)
        beam = models.mechanics.structural.beam.Isotropic(
            line, section_mesh(), E, v, space_dim=2
        )
        list_beam = [beam]
        mesh = Mesher().create_mesh_beams(list_beam)

        for given in (beam, list_beam):
            simu = simulations.mechanics.structural.Beam(mesh, given)

            assert simu.list_beam == list_beam

    with subtests.test("rejects a non-isoparametric space"):
        mesh = Mesher().create_mesh_beams(list_beam, ElemType.SEG2)
        mesh_p2 = mesh._with_function_space(simulations.mechanics.structural.Beam.U, 2)

        with pytest.raises(ValueError, match="isoparametric"):
            simulations.mechanics.structural.Beam(mesh_p2, beam)

    with subtests.test("pickles with instantiated formulations"):
        simu = beam_of([((0, 0), (L_EB, 0))], 2, ElemType.SEG3, Timoshenko())
        simu._set_dofs_values(
            simu.problem_type, np.linspace(0, 1, simu.displacement.size)
        )

        loaded = pickle.loads(pickle.dumps(simu))

        assert isinstance(loaded.list_beam[0].formulation, Timoshenko)
        assert np.allclose(loaded.displacement, simu.displacement)

    section = section_mesh(0.01, 0.01)
    rotated = section.copy()
    rotated.rotate(30, rotated.center)
    changes = {
        "E": lambda beam: setattr(beam, "E", 2 * beam.E),
        "v": lambda beam: setattr(beam, "v", 0.4),
        "section": lambda beam: setattr(beam, "section", rotated),
        "formulation": lambda beam: setattr(beam, "formulation", Timoshenko()),
    }
    for name, change in changes.items():
        for which in (0, 1):
            with subtests.test(
                "a beam change flags reassembly", change=name, beam=which
            ):
                simu = beam_of(
                    [((0, 0), (5, 0)), ((5, 0), (10, 0))],
                    2,
                    ElemType.SEG3,
                    section=section,
                    E=210e9,
                    mesh_size=1.0,
                )

                assert_change_flags_reassembly(
                    simu, lambda: change(simu.list_beam[which])
                )


def test_beam_list_beam(beam_of, subtests):
    with subtests.test("has the beams it was given"):
        simu = beam_of([((0, 0), (L_EB, 0))], 2, ElemType.SEG2)

        assert len(simu.list_beam) == 1
        assert simu.get_num_dofs_per_node() == simu.list_beam[0].num_dofs_per_node == 3


def test_beam_in_dim(beam_of, subtests):
    for beam_dim, in_dim in ((1, 2), (2, 2), (3, 3)):
        with subtests.test("is the dimension the beams live in", beam_dim=beam_dim):
            simu = beam_of([((0, 0), (L_EB, 0))], beam_dim, ElemType.SEG2)

            assert simu.in_dim == in_dim


def test_beam_get_unknowns(beam_of, subtests):
    expected = {
        1: ["x"],
        2: ["x", "y", "rz"],
        3: ["x", "y", "z", "rx", "ry", "rz"],
    }
    for beam_dim, unknowns in expected.items():
        with subtests.test("follow the beam dimension", beam_dim=beam_dim):
            simu = beam_of([((0, 0), (L_EB, 0))], beam_dim, ElemType.SEG2)

            assert simu.get_unknowns() == unknowns


def test_beam_displacement(beam_of, subtests):
    for beam_dim in (1, 2, 3):
        with subtests.test("holds every dof of every node", beam_dim=beam_dim):
            simu = beam_of([((0, 0), (L_EB, 0))], beam_dim, ElemType.SEG2)
            u = np.linspace(0, 1, simu.mesh.num_nodes * simu.get_num_dofs_per_node())
            simu._set_dofs_values(simu.problem_type, u)

            displacement = simu.displacement.reshape(simu.mesh.num_nodes, -1)

            assert displacement.shape[1] == simu.get_num_dofs_per_node()
            assert np.array_equal(displacement[:, 0], simu.get_result("ux"))


def test_beam_add_line_load(beam_of, subtests):
    cases = [
        (1, "x", EulerBernoulli()),
        (2, "y", EulerBernoulli()),
        (3, "z", EulerBernoulli()),
        (2, "y", Timoshenko()),
        (3, "z", Timoshenko()),
    ]
    for beam_dim, unknown, formulation in cases:
        with subtests.test(
            "sums to the load times the length",
            beam_dim=beam_dim,
            formulation=formulation,
        ):
            simu = beam_of([((0, 0), (L_EB, 0))], beam_dim, ElemType.SEG3, formulation)

            simu.add_line_load(simu.mesh.nodes, [Q], [unknown])

            index = simu.get_unknowns().index(unknown)
            total = simu.get_bc_vector_neumann()[
                index :: simu.get_num_dofs_per_node()
            ].sum()
            assert rel_error(total, Q * L_EB) < 1e-12

    # at 30° from x, loaded along y by a constant, a function or nodal values
    angle = np.radians(30)
    end = (L_EB * np.cos(angle), L_EB * np.sin(angle))
    for formulation in (EulerBernoulli(), Timoshenko()):
        simu = beam_of([((0, 0), end)], 2, ElemType.SEG3, formulation)
        nodes_line = simu.mesh.nodes
        loads = {
            "constant": Q,
            "function": lambda x, y, z: Q + 0 * x,
            "nodal values": np.full(nodes_line.size, Q),
        }
        for name, load in loads.items():
            with subtests.test(
                "on an inclined beam sums to the load times the length",
                formulation=formulation,
                load=name,
            ):
                simu.reset_bc()

                simu.add_line_load(nodes_line, [load], ["y"])

                force_n = simu.get_bc_vector_neumann().reshape(
                    -1, simu.get_num_dofs_per_node()
                )
                assert rel_error(force_n[:, 1].sum(), Q * L_EB) < 1e-12
                assert abs(force_n[:, 0].sum()) < 1e-12 * abs(Q * L_EB)


def test_beam_add_surface_load(beam_of, subtests):
    with subtests.test("is rejected"):
        simu = beam_of([((0, 0), (L_EB, 0))], 2, ElemType.SEG2)

        simu.add_surface_load(simu.mesh.nodes, [1.0], ["y"])

        assert simu.list_bc_neumann == []


def test_beam_add_volume_load(beam_of, subtests):
    with subtests.test("is rejected"):
        simu = beam_of([((0, 0), (L_EB, 0))], 2, ElemType.SEG2)

        simu.add_volume_load(simu.mesh.nodes, [1.0], ["y"])

        assert simu.list_bc_neumann == []


def test_beam_add_connection_fixed(two_beams, load_the_joint, beam_of, clamp, subtests):
    with subtests.test("welds two collinear beams"):
        simu, nodes_joint = two_beams(2)

        simu.add_connection_fixed(nodes_joint)
        load_the_joint(simu, nodes_joint)

        welded = fixed_fixed(2 * A_JOINT, A_JOINT, F, EI)
        assert rel_error(simu.get_result("uy")[nodes_joint], welded.uy(A_JOINT)) < 1e-9
        assert rel_error(simu.get_result("urz")[nodes_joint], 0.0, scale=1e-3) < 1e-9

    # clamped at the origin, welded at (L, 0), pushed in +x at (L, L): the vertical leg bends on a base rotated by the horizontal one
    length, b, h = 10.0, 0.5, 0.5
    E_steel, force = 210e9, 1000.0
    A, EI_frame = b * h, E_steel * rect_iz(b, h)
    kGA = KAPPA * E_steel / (2 * (1 + v)) * A
    for elem_type in ElemType.get_list_elem_type(1):
        for formulation in (EulerBernoulli(), Timoshenko()):
            with subtests.test(
                "welds an L frame", elem_type=str(elem_type), formulation=formulation
            ):
                simu = beam_of(
                    [((0, 0), (length, 0)), ((length, 0), (length, length))],
                    2,
                    elem_type,
                    formulation,
                    b=b,
                    h=h,
                    E=E_steel,
                    kappa=KAPPA,
                )
                mesh = simu.mesh
                nodes_clamped = mesh.get_nodes_point((0, 0))
                nodes_corner = mesh.get_nodes_point((length, 0))
                nodes_tip = mesh.get_nodes_point((length, length))
                simu.add_dirichlet(nodes_clamped, [0, 0, 0], ["x", "y", "rz"])
                simu.add_connection_fixed(nodes_corner)
                simu.add_neumann(nodes_tip, [force], ["x"])
                simu.solve()

                shear = (
                    force * length / kGA if isinstance(formulation, Timoshenko) else 0.0
                )
                ux = force * length / (E_steel * A) + 4 * force * length**3 / (
                    3 * EI_frame
                )
                uy = force * length**3 / (2 * EI_frame)
                # SEG2's linear deflection converges in O(h²); SEG3+ are exact
                tol = 1e-3 if elem_type == "SEG2" else 1e-8
                assert rel_error(simu.get_result("ux")[nodes_tip], ux + shear) < tol
                assert rel_error(np.abs(simu.get_result("uy")[nodes_tip]), uy) < tol


def test_beam_add_connection_hinged(two_beams, load_the_joint, subtests):
    half = cantilever_tip(A_JOINT, F / 2, EI)
    for beam_dim, free in ((2, [""]), (3, ["rz"])):
        with subtests.test("lets the joint rotate", beam_dim=beam_dim):
            # each half is a cantilever under F/2, so the two sides turn opposite ways
            simu, nodes_joint = two_beams(beam_dim)

            simu.add_connection_hinged(nodes_joint, free)
            load_the_joint(simu, nodes_joint)

            assert (
                rel_error(simu.get_result("uy")[nodes_joint], half.uy(A_JOINT)) < 1e-9
            )
            rz = simu.get_result("urz")[nodes_joint]
            assert rel_error(rz, half.rz(A_JOINT) * np.array([1, -1])) < 1e-9

    with subtests.test("in 3D shares the rotations not freed"):
        simu, nodes_joint = two_beams(3)

        simu.add_connection_hinged(nodes_joint)
        load_the_joint(simu, nodes_joint)

        welded = fixed_fixed(2 * A_JOINT, A_JOINT, F, EI)
        assert rel_error(simu.get_result("uy")[nodes_joint], welded.uy(A_JOINT)) < 1e-9

    with subtests.test("in 1D adds nothing"):
        simu, nodes_joint = two_beams(1)

        simu.add_connection_hinged(nodes_joint)

        assert simu.list_bc_lagrange == []


def test_beam_add_connection(two_beams, load_the_joint, beam_of, subtests):
    with subtests.test("ties only the given unknowns"):
        # tied in y alone, the joint shares its deflection but not its rotation, as a hinge
        simu, nodes_joint = two_beams(2)

        simu.add_connection(nodes_joint, ["x", "y"], "tied")
        load_the_joint(simu, nodes_joint)

        assert len(simu.list_bc_lagrange) == 2
        assert simu.list_bc_display[-1].description == "tied"
        half = cantilever_tip(A_JOINT, F / 2, EI)
        assert rel_error(simu.get_result("uy")[nodes_joint], half.uy(A_JOINT)) < 1e-9

    with subtests.test("on one node holds it"):
        simu = beam_of([((0, 0), (L_EB, 0))], 2, ElemType.SEG2)
        nodes_tip = simu.mesh.get_nodes_point((L_EB, 0))

        simu.add_connection(nodes_tip, ["y"], "held")

        assert simu.list_bc_lagrange == []
        assert np.array_equal(
            simu.get_bc_dofs_dirichlet(), simu.get_nodes_dofs(nodes_tip, ["y"])
        )


def test_beam_get_list_term(
    beam_of,
    beam_cases,
    solve_beam,
    two_beams,
    load_the_joint,
    clamp,
    section_mesh,
    subtests,
):
    eb_cases = beam_cases(L_EB)
    for name, case in eb_cases.items():
        for elem_type in ElemType.get_list_elem_type(1):
            for beam_dim in (2, 3):
                with subtests.test(
                    "Euler-Bernoulli matches its closed form",
                    case=name,
                    elem_type=str(elem_type),
                    beam_dim=beam_dim,
                ):
                    # nodal uy and rz are exact; so are the element shear forces and, under a point load, the piecewise-linear moment
                    simu = solve_beam(case, elem_type, beam_dim, L_EB)
                    x_n, x_e = _x_nodes_and_centers(simu.mesh)
                    exact = case.fields

                    assert rel_error(simu.get_result("uy"), exact.uy(x_n)) < TOL
                    assert rel_error(simu.get_result("urz"), exact.rz(x_n)) < TOL
                    Ty = simu.get_result("Ty", at_nodes=False)
                    assert rel_error(Ty, exact.Ty(x_e)) < TOL
                    if case.load_point is not None:
                        Mz = simu.get_result("Mz", at_nodes=False)
                        assert rel_error(Mz, exact.Mz(x_e)) < TOL

    timoshenko_cases = beam_cases(L_TIMOSHENKO)
    for name in (
        "cantilever tip",
        "cantilever distributed",
        "simply supported distributed",
    ):
        case = timoshenko_cases[name]
        exact = timoshenko(case.fields, KGA)
        tols = TOLS_TIP if case.load_point is not None else TOLS_DISTRIBUTED
        for elem_type in ElemType.get_list_elem_type(1):
            tol = tols[str(elem_type)]
            for beam_dim in (2, 3):
                with subtests.test(
                    "Timoshenko adds the shear deflection",
                    case=name,
                    elem_type=str(elem_type),
                    beam_dim=beam_dim,
                ):
                    simu = solve_beam(
                        case, elem_type, beam_dim, L_TIMOSHENKO, Timoshenko()
                    )
                    x_n, x_e = _x_nodes_and_centers(simu.mesh)

                    assert rel_error(simu.get_result("uy"), exact.uy(x_n)) < tol
                    assert rel_error(simu.get_result("urz"), exact.rz(x_n)) < tol
                    Ty = simu.get_result("Ty", at_nodes=False)
                    assert rel_error(Ty, exact.Ty(x_e)) < tol
                    if case.load_point is not None:
                        Mz = simu.get_result("Mz", at_nodes=False)
                        assert rel_error(Mz, exact.Mz(x_e)) < TOL

    with subtests.test("a slender Timoshenko cantilever on a TRI6 section"):
        # as `examples/mechanics/structural/beam/beam2.py`: shear correction computed from the TRI6 section, SEG3 exact for the cubic deflection
        simu = beam_of(
            [((0, 0), (L_EB, 0))],
            2,
            ElemType.SEG3,
            Timoshenko(),
            section=section_mesh(elem_type=ElemType.TRI6),
        )
        kGA = KAPPA * 0 + simu.list_beam[0].ky * E / (2 * (1 + v)) * B * H
        clamp(simu, 0.0)
        nodes_tip = simu.mesh.get_nodes_point((L_EB, 0))
        simu.add_neumann(nodes_tip, [F], ["y"])
        simu.solve()

        x_n, x_e = _x_nodes_and_centers(simu.mesh)
        exact = timoshenko(cantilever_tip(L_EB, F, EI), kGA)
        assert rel_error(simu.get_result("uy"), exact.uy(x_n)) < 1e-9
        assert rel_error(simu.get_result("urz"), exact.rz(x_n)) < 1e-9
        assert rel_error(simu.get_result("Mz", at_nodes=False), exact.Mz(x_e)) < TOL
        assert rel_error(simu.get_result("Ty", at_nodes=False), exact.Ty(x_e)) < TOL

    with subtests.test("an axial bar under a tip force and its own weight"):
        length, b, h = 10.0, 0.1, 0.1
        E_steel, rho, g = 200e9, 7800.0, 10.0
        P = 5000.0
        q = rho * g * b * h
        exact = axial_bar(length, P, q, E_steel * b * h)
        for elem_type in ElemType.get_list_elem_type(1):
            for beam_dim in (1, 2, 3):
                simu = beam_of(
                    [((0, 0), (length, 0))],
                    beam_dim,
                    elem_type,
                    b=b,
                    h=h,
                    E=E_steel,
                )
                simu.rho = rho
                clamp(simu, 0.0)
                nodes_line = simu.mesh.get_nodes_line(simu.list_beam[0].line)
                nodes_tip = simu.mesh.get_nodes_point((length, 0))
                simu.add_line_load(nodes_line, [q], ["x"])
                simu.add_neumann(nodes_tip, [P], ["x"])
                simu.solve()

                x_n, x_e = _x_nodes_and_centers(simu.mesh)
                assert simu.mass is None
                assert rel_error(simu.get_result("ux"), exact.ux(x_n)) < TOL
                N = simu.get_result("N", at_nodes=False)
                assert rel_error(N, exact.N(x_e)) < TOL

    with subtests.test("a formulation switch regroups the beams"):
        # beams sharing a formulation share its terms: switching one splits them, switching it back merges them, as a fresh simulation would assemble
        for beam_dim in (2, 3):
            simu, _ = two_beams(beam_dim)
            K0, _, M0, _ = simu.assemble()
            beam = simu.list_beam[1]

            beam.formulation = Timoshenko()
            K1, _, M1, _ = simu.assemble()
            fresh = simulations.mechanics.structural.Beam(simu.mesh, simu.list_beam)
            fresh_k, _, fresh_m, _ = fresh.assemble()

            assert (K1 != K0).nnz > 0
            assert (K1 != fresh_k).nnz == 0 and (M1 != fresh_m).nnz == 0

            beam.formulation = EulerBernoulli()
            K2, _, M2, _ = simu.assemble()

            assert (K2 != K0).nnz == 0 and (M2 != M0).nnz == 0


def test_beam_get_results_available(beam_of, subtests):
    for beam_dim in (1, 2, 3):
        with subtests.test("include the displacement matrix", beam_dim=beam_dim):
            simu = beam_of([((0, 0), (L_EB, 0))], beam_dim, ElemType.SEG2)

            assert "displacement_matrix" in simu.get_results_available()


def test_beam__get_result(
    beam_of,
    tip_loaded,
    two_beams,
    load_the_joint,
    inject,
    solve_beam,
    beam_cases,
    subtests,
):
    for name, beam_dim, formulation in (
        ("Beam 1D", 1, None),
        ("Beam 2D", 2, None),
        ("Beam 3D", 3, None),
        ("Beam 3D Timoshenko", 3, Timoshenko()),
    ):
        with subtests.test("computes every available result", simulation=name):
            simu = inject(
                beam_of([((0, 0), (L_EB, 0))], beam_dim, ElemType.SEG3, formulation)
            )
            for result in simu.get_results_available():
                for at_nodes, N in (
                    (True, simu.mesh.num_nodes),
                    (False, simu.mesh.num_elements),
                ):
                    values = simu.get_result(result, at_nodes=at_nodes)
                    assert np.isfinite(values).all(), result
                    assert np.ndim(values) == 0 or np.shape(values)[0] % N == 0

    with subtests.test("the nodal forces are the load and the reaction"):
        simu = solve_beam(beam_cases(L_EB)["cantilever tip"], ElemType.SEG3, 2, L_EB)
        nodes_clamped = simu.mesh.get_nodes_point((0, 0))
        nodes_tip = simu.mesh.get_nodes_point((L_EB, 0))

        fy = simu.get_result("fy")

        assert rel_error(fy[nodes_tip], F) < 1e-9
        assert rel_error(fy[nodes_clamped], -F) < 1e-9
        assert rel_error(simu.get_result("cz")[nodes_clamped], -F * L_EB) < 1e-9

    for elem_type in ElemType.get_list_elem_type(1):
        for beam_dim in (2, 3):
            with subtests.test(
                "the Timoshenko shear strain is the shear force over kGA",
                elem_type=str(elem_type),
                beam_dim=beam_dim,
            ):
                # under a line load, so that γ varies along the elements
                simu = beam_of(
                    [((0, 0), (L_TIMOSHENKO, 0))],
                    beam_dim,
                    elem_type,
                    Timoshenko(),
                    kappa=KAPPA,
                )
                nodes_clamped = simu.mesh.get_nodes_point((0, 0))
                simu.add_dirichlet(
                    nodes_clamped,
                    [0] * simu.get_num_dofs_per_node(),
                    simu.get_unknowns(),
                )
                simu.add_line_load(simu.mesh.nodes, [Q], ["y"])
                simu.solve()

                strain_e = simu.get_result("strain", at_nodes=False)
                gy = {2: 2, 3: 4}[beam_dim]
                expected = simu.get_result("Ty", at_nodes=False) / KGA
                assert rel_error(strain_e[:, gy], expected) < TOL

    for formulation in (Timoshenko(), EulerBernoulli()):
        with subtests.test(
            "gy and gz are the shear forces over kGA", formulation=formulation
        ):
            # Euler-Bernoulli has no shear strain
            simu = beam_of(
                [((0, 0), (L_TIMOSHENKO, 0))],
                3,
                ElemType.SEG3,
                formulation,
                kappa=KAPPA,
            )
            nodes_clamped = simu.mesh.get_nodes_point((0, 0))
            simu.add_dirichlet(
                nodes_clamped, [0] * simu.get_num_dofs_per_node(), simu.get_unknowns()
            )
            simu.add_line_load(simu.mesh.nodes, [Q, 2 * Q], ["y", "z"])
            simu.solve()

            for strain, force in (("gy", "Ty"), ("gz", "Tz")):
                gamma = simu.get_result(strain, at_nodes=False)
                if isinstance(formulation, Timoshenko):
                    expected = simu.get_result(force, at_nodes=False) / KGA
                    assert rel_error(gamma, expected) < TOL
                else:
                    assert np.abs(gamma).max() == 0

    mixes = [
        (EulerBernoulli(), EulerBernoulli()),
        (Timoshenko(), Timoshenko()),
        (EulerBernoulli(), Timoshenko()),
    ]
    for beam_dim, strains in STRAINS.items():
        for mix in mixes:
            with subtests.test(
                "the strain has every generalized strain whatever the formulations",
                beam_dim=beam_dim,
                mix=mix,
            ):
                simu, nodes_joint = two_beams(beam_dim, mix)
                simu.add_connection_fixed(nodes_joint)
                load_the_joint(simu, nodes_joint)

                strain_e = simu.get_result("strain", at_nodes=False)

                assert strain_e.shape == (simu.mesh.num_elements, len(strains))
                for s, strain in enumerate(strains):
                    values = simu.get_result(strain, at_nodes=False)
                    assert np.array_equal(strain_e[:, s], values)


def test_beam__compute_internal_forces(tip_loaded, subtests):
    with subtests.test("of a tip-loaded cantilever are its shear and moment"):
        simu = tip_loaded(2, elem_type=ElemType.SEG2)
        x_e = _x_nodes_and_centers(simu.mesh)[1]

        forces = np.asarray(simu._compute_internal_forces()).mean(1)

        exact = cantilever_tip(L_EB, F, EI)
        assert rel_error(forces[:, 1], exact.Mz(x_e)) < TOL
        assert rel_error(forces[:, 2], exact.Ty(x_e)) < TOL


def test_beam__compute_epsilon(tip_loaded, subtests):
    strain_force_stiffness = [
        (1, "ux'", "N", E * B * H),
        (2, "ux'", "N", E * B * H),
        (2, "rz'", "Mz", EI),
        (3, "ux'", "N", E * B * H),
        (3, "rx'", "Mx", E / (2 * (1 + v)) * (rect_iz(B, H) + IY)),
        (3, "ry'", "My", E * IY),
        (3, "rz'", "Mz", EI),
    ]
    solved = {beam_dim: tip_loaded(beam_dim, "all") for beam_dim in (1, 2, 3)}
    for beam_dim, strain, force, stiffness in strain_force_stiffness:
        with subtests.test(
            "is the internal force over the stiffness", beam_dim=beam_dim, strain=strain
        ):
            simu = solved[beam_dim]

            expected = simu.get_result(force, at_nodes=False) / stiffness

            assert np.abs(expected).max() > 0
            assert rel_error(simu.get_result(strain, at_nodes=False), expected) < TOL

    with subtests.test("the curvature is the moment over EI"):
        simu = tip_loaded(2, elem_type=ElemType.SEG2)
        Mz = cantilever_tip(L_EB, F, EI).Mz(_x_nodes_and_centers(simu.mesh)[1])
        field = simu._compute_epsilon()
        assert isinstance(field, FeArray)
        nq = simu.mesh.group_elem.get_quadrature(MatrixType.BEAM).num_quadrature_points
        assert field.shape[:2] == (simu.mesh.num_elements, nq)

        curvature = np.asarray(field[..., 1]).mean(1)

        assert rel_error(curvature, Mz / EI) < 1e-10


def test_beam__compute_sigma(tip_loaded, subtests):
    with subtests.test("the bending stress follows the moment"):
        # Euler-Bernoulli: Sxx proportional to Mz, Sxy = 0
        simu = tip_loaded(2, elem_type=ElemType.SEG2)
        Mz = cantilever_tip(L_EB, F, EI).Mz(_x_nodes_and_centers(simu.mesh)[1])
        sigma = simu._compute_sigma()

        Sxx = np.asarray(sigma[..., 0]).mean(1)

        assert rel_error(Sxx / Mz, (Sxx / Mz).mean()) < 1e-10
        assert np.abs(np.asarray(sigma[..., 1:])).max() == 0


def test_beam__get_index_result(beam_of, subtests):
    indices = {
        1: {"ux": 0, "fx": 0},
        2: {"ux": 0, "uy": 1, "rz": 2, "fy": 1, "cz": 2},
        3: {"ux": 0, "uy": 1, "uz": 2, "rx": 3, "ry": 4, "rz": 5},
    }
    for beam_dim, expected in indices.items():
        with subtests.test("gives the column of a result", beam_dim=beam_dim):
            simu = beam_of([((0, 0), (L_EB, 0))], beam_dim, ElemType.SEG2)

            columns = {result: simu._get_index_result(result) for result in expected}

            assert columns == expected
            with pytest.raises(ValueError):
                simu._get_index_result("Ty")


def test_beam_get_results_displacement_matrix(beam_of, inject, subtests):
    for beam_dim, columns in ((1, 1), (2, 2), (3, 3)):
        with subtests.test("is one row per node and three columns", beam_dim=beam_dim):
            simu = inject(beam_of([((0, 0), (L_EB, 0))], beam_dim, ElemType.SEG3))
            nn = simu.mesh.num_nodes

            matrix = simu.get_results_displacement_matrix()

            assert matrix.shape == (nn, 3)
            translations = simu.displacement.reshape(nn, -1)[:, :columns]
            assert np.array_equal(matrix[:, :columns], translations)
            assert np.all(matrix[:, columns:] == 0)


def test_beam_get_results_node_fields_element_fields(beam_of, subtests):
    for beam_dim in (1, 2, 3):
        simu = beam_of([((0, 0), (L_EB, 0))], beam_dim, ElemType.SEG2)
        for details in (False, True):
            with subtests.test(
                "are available results", beam_dim=beam_dim, details=details
            ):
                nodes_field, elements_field = (
                    simu.get_results_node_fields_element_fields(details)
                )

                assert set(nodes_field + elements_field) <= set(
                    simu.get_results_available()
                )


def test_beam_get_results_iteration_summary(beam_of, subtests):
    for beam_dim in (1, 2, 3):
        with subtests.test("reports the extremes", beam_dim=beam_dim):
            simu = beam_of([((0, 0), (L_EB, 0))], beam_dim, ElemType.SEG2)
            dpn = simu.get_num_dofs_per_node()
            # the exact axial displacement of a tip load F along x
            u = np.zeros((simu.mesh.num_nodes, dpn))
            u[:, 0] = F * simu.mesh.coord[:, 0] / (E * B * H)
            simu._set_dofs_values(simu.problem_type, u.ravel())

            summary = simu.get_results_iteration_summary()

            assert f"Ux min = {F * L_EB / (E * B * H):.2e}" in summary
            assert ("Uy max" in summary) == (beam_dim > 1)
            assert ("Uz max" in summary) == (beam_dim == 3)

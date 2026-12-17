# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Each guard catches a failure that is otherwise silent: an unknown slot letter would surface deep inside the integration, a ``tag`` on an operator that takes no ``elements`` would assemble the whole group, and a slot count that does not match what the operator returns would drop an array or fabricate one."""

import functools
from dataclasses import dataclass

import numpy as np
import pytest
from scipy import sparse

from easyfea import ElemType, models, simulations
from easyfea.fem import Field, MatrixType, operators
from easyfea.simulations import integrate_terms, Term

U = simulations.mechanics.fracture.PhaseField.U
D = simulations.mechanics.fracture.PhaseField.D
P = simulations.mechanics.IncompressibleHyperelastic.P


def test_Term(
    stand_in_operator,
    operator_without_elements,
    plate_with_inclusion,
    heat,
    laplacian_form,
    mixed_elastic,
    make_elastic,
    construct_mesh,
    subtests,
):
    group_elem = plate_with_inclusion.group_elem
    mesh = construct_mesh(ElemType.QUAD4, ElemType.TRI3)
    quad, tri = mesh.get_list_group_elem(2)

    with subtests.test("rejects unknown slot letters"):
        for slots in ("KG", "k", "", "KRX"):
            with subtests.test(slots=slots):
                with pytest.raises(ValueError, match="KCMFR"):
                    Term(slots, stand_in_operator)

    with subtests.test("rejects a tag the operator cannot honour"):
        with pytest.raises(ValueError, match="elements"):
            Term("K", operator_without_elements, tag="epi")

    with subtests.test("rejects a tag on an operator integrating its whole group"):
        with pytest.raises(ValueError, match="elements"):
            Term("K", operators.bilinear.grad_u_a_grad_v, tag="epi")

    with subtests.test("rejects a dim contradicting its group"):
        with pytest.raises(ValueError, match="contradicts"):
            Term("K", stand_in_operator, dim=1, group_elem=group_elem)

    with subtests.test("repr names the operator, its tag and its group"):
        term = Term("KF", stand_in_operator, tag="S1", group_elem=group_elem)

        assert repr(term) == "Term('KF', stand_in_operator, tag='S1', group_elem=TRI3)"

    with subtests.test("rejects a constant bound method"):
        with pytest.raises(TypeError, match="bound method"):
            Term("K", heat.get_field_components, is_constant=True)

    with subtests.test("rejects a constant operator it cannot key"):

        @dataclass
        class Unhashable:
            def __call__(self, group_elem):
                return None

        def nested(group_elem):
            return None

        keyless = {
            "lambda": lambda group_elem: None,
            "nested": nested,
            "partial": functools.partial(stand_in_operator, elements=None),
            "unhashable": Unhashable(),
        }
        for name, operator in keyless.items():
            with subtests.test(operator=name):
                with pytest.raises(TypeError, match="constant=True"):
                    Term("K", operator, is_constant=True)

    with subtests.test("rejects a constant argument it cannot compare"):

        @dataclass
        class Holder:
            array: np.ndarray

        refused = (
            [1.0],
            {"k": 1.0},
            object(),
            Holder,
            Holder(np.ones(2)),
            np.array([object()]),
            sparse.eye(2),
            (object(),),
        )
        for value in refused:
            with subtests.test(value=type(value).__name__):
                with pytest.raises(TypeError, match="constant=True"):
                    Term("K", stand_in_operator, is_constant=True, value=value)

    with subtests.test("accepts a constant argument of data only"):
        accepted = (
            None,
            "S1",
            1,
            1.0,
            np.float64(1.0),
            ElemType.TRI3,
            np.ones((2, 2)),
            ("a", 1, None),
        )
        for value in accepted:
            with subtests.test(value=type(value).__name__):
                Term("K", stand_in_operator, is_constant=True, value=value)

    with subtests.test("rejects problem types not one per slot"):
        with pytest.raises(ValueError, match="one per slot"):
            Term("KR", stand_in_operator, problem_types=((D, U),))

    with subtests.test("rejects a pair on a vector slot"):
        with pytest.raises(ValueError, match="takes a vector"):
            Term("R", stand_in_operator, problem_types=((D, U),))

    with subtests.test("rejects a field on a non-form operator"):
        with pytest.raises(TypeError, match="form"):
            Term("K", operators.bilinear.grad_u_grad_v, u=heat.get_field())

    with subtests.test("a form rejects problem types"):
        with pytest.raises(ValueError, match="problem_types"):
            Term("K", laplacian_form, problem_types=(U, U))

    with subtests.test("a form rejects a positional name that is not a field"):
        with pytest.raises(TypeError, match="names a field"):
            Term("K", laplacian_form, u=1.0)

    with subtests.test("one term per group with one model equals one term"):
        material = models.mechanics.elastic.Isotropic(
            E=210000.0, v=0.3, is_plane_strain=False
        )

        K_groups = mixed_elastic(mesh, {quad: material, tri: material}).assemble()[0]
        K_whole = make_elastic(mesh, material).assemble()[0]

        np.testing.assert_allclose(
            K_groups.toarray(), K_whole.toarray(), rtol=1e-12, atol=1e-9
        )

    with subtests.test("a term per group gives each group its own model"):

        def material(E: float):
            return models.mechanics.elastic.Isotropic(E=E, v=0.3, is_plane_strain=False)

        K = mixed_elastic(mesh, {quad: material(210000.0), tri: material(2e5)})
        K_tri = mixed_elastic(mesh, {tri: material(1.0)})
        K_quad = mixed_elastic(mesh, {quad: material(210000.0)})

        # linear in E: the TRI3 part alone is what changes with its modulus
        np.testing.assert_allclose(
            K.assemble()[0].toarray(),
            K_quad.assemble()[0].toarray() + 2e5 * K_tri.assemble()[0].toarray(),
            rtol=1e-10,
            atol=1e-6,
        )


def test_Term_slots(stand_in_operator):
    for slots in ("K", "C", "M", "F", "KR", "KRC", "KF"):
        assert Term(slots, stand_in_operator).slots == tuple(slots)


def test_Term_is_constant(stand_in_operator, heated, stiffened, subtests):
    with subtests.test("is the declared flag"):
        for constant in (False, True):
            term = Term("K", stand_in_operator, is_constant=constant)

            assert term.is_constant is constant

    with subtests.test("a term reads its arguments at every assembly"):
        once = heated.assemble()[3]

        heated.source = 2.0
        twice = heated.assemble()[3]

        # linear in the source: doubling it doubles the load
        assert np.abs(once).max() > 0
        np.testing.assert_allclose(twice, 2 * once, rtol=1e-12)

    with subtests.test("a constant term integrates once while its arguments hold"):
        for source in (1.0, 2.0, 3.0):
            stiffened.source = source  # re-assembles; only the cache spares K
            stiffened.assemble()

        assert stiffened.operator.calls == 1

    with subtests.test("a constant term integrates again when an argument changes"):
        K_once = stiffened.assemble()[0]

        stiffened.stiffness = 2.0
        K_twice = stiffened.assemble()[0]

        assert stiffened.operator.calls == 2
        # one more unit of the term: `stiffened` over conduction alone is one unit
        unit = (K_once - heated.assemble()[0]).toarray()
        np.testing.assert_allclose((K_twice - K_once).toarray(), unit, atol=1e-14)


def test_Term_scale(stand_in_operator):
    term = Term("K", stand_in_operator)

    assert term.scale == 1.0
    assert term.with_scale(2.0).with_scale(3.0).scale == 6.0


def test_Term_with_scale(
    stand_in_operator, coupled_phasefield, coupling, sprung, stiffened, heated, subtests
):
    with subtests.test("routes a copy to other slots"):
        term = Term("K", stand_in_operator)

        damping = term.with_scale(0.5, "C")

        assert damping.slots == ("C",)
        assert term.slots == ("K",) and term.scale == 1.0

    with subtests.test("keeps its blocks"):
        simu = coupled_phasefield()
        term = Term("K", coupling, problem_types=((D, U),)).with_scale(2.0)

        (c,) = integrate_terms(simu, [term], D)

        assert c.coef == 2.0 * simu.thickness
        assert np.array_equal(c.array, coupling(simu.mesh.group_elem))

    with subtests.test("copies of a constant term share one integration"):
        K, C = sprung.assemble()[:2]

        assert sprung.operator.calls == 1
        K_conduction, C_capacity = heated.assemble()[:2]
        unit = (stiffened.assemble()[0] - K_conduction).toarray()
        np.testing.assert_allclose((K - K_conduction).toarray(), 2.0 * unit, atol=1e-14)
        np.testing.assert_allclose((C - C_capacity).toarray(), 3.0 * unit, atol=1e-14)

    with subtests.test("the scale reaches the matrix without integrating again"):
        sprung.alpha = 5.0
        sprung.request_update()
        K = sprung.assemble()[0]

        assert sprung.operator.calls == 1
        unit = (stiffened.assemble()[0] - heated.assemble()[0]).toarray()
        K_conduction = heated.assemble()[0]
        np.testing.assert_allclose((K - K_conduction).toarray(), 5.0 * unit, atol=1e-14)


def test_Term__get_cached(heat, counted, new_recorded, mutating, subtests):
    group_elem = heat.mesh.group_elem

    def get(term):
        return term._get_cached(heat, group_elem, [group_elem])

    with subtests.test("integrates once while the arguments are unchanged"):
        first = get(Term("K", counted, coef=1.0, is_constant=True))
        again = get(Term("K", counted, coef=1.0, is_constant=True))
        changed = get(Term("K", counted, coef=2.0, is_constant=True))

        assert again is first
        assert counted.calls == 2
        assert np.allclose(changed, 2 * first)

    with subtests.test("keeps terms of other slots apart"):
        counted.calls = 0
        stiffness = Term("K", counted, coef=3.0, is_constant=True)
        damping = Term("C", counted, coef=4.0, is_constant=True)

        for _ in range(2):
            get(stiffness)
            get(damping)

        assert counted.calls == 2

    with subtests.test("compares arguments by type and value"):
        pairs = (
            (1, True),
            (("a", 1), ("a", "1")),
            (np.ones(2), np.ones(2, dtype=int)),
        )
        for first, second in pairs:
            operator = new_recorded()

            get(Term("K", operator, value=first, is_constant=True))
            get(Term("K", operator, value=second, is_constant=True))

            assert len(operator.calls) == 2, (first, second)

    with subtests.test("hits on an argument holding nan"):
        for value in (np.array([1.0, np.nan]), float("nan"), (np.nan, 1.0)):
            operator = new_recorded()

            for _ in range(2):
                get(Term("K", operator, value=value, is_constant=True))

            assert len(operator.calls) == 1, value

    with subtests.test("saves the arguments before the call"):
        value = np.zeros(1)
        for _ in range(2):
            get(Term("K", mutating, value=value, is_constant=True))

        assert len(mutating.calls) == 2


def test_Term__get_problem_types_groups(
    plate_with_inclusion, heat_of, incompressible, stand_in_operator, subtests
):
    simu = heat_of(plate_with_inclusion)
    mesh = simu.mesh
    group_elem = mesh.group_elem

    with subtests.test("restricts to the term group and tag"):

        def groups(term: Term) -> list:
            return [group for (group,) in term._get_problem_types_groups(simu, ())]

        assert groups(Term("K", stand_in_operator)) == [group_elem]
        assert groups(Term("K", stand_in_operator, dim=1)) == mesh.get_list_group_elem(
            1
        )
        assert groups(Term("K", stand_in_operator, tag="S1")) == [group_elem]
        assert groups(Term("K", stand_in_operator, tag="missing")) == []

    with subtests.test("rejects a group of another mesh"):
        term = Term("K", stand_in_operator, group_elem=mesh.copy().group_elem)

        with pytest.raises(ValueError, match="not a group"):
            term._get_problem_types_groups(simu, ())

    with subtests.test("follows each group with those of its problem types"):
        group_elem = incompressible.mesh.group_elem

        [(group, p_group)] = Term("K", stand_in_operator)._get_problem_types_groups(
            incompressible, (P,)
        )
        assert group is group_elem and p_group.elem_type == ElemType.QUAD4

        [(group, p_group)] = Term(
            "K", stand_in_operator, dim=1
        )._get_problem_types_groups(incompressible, (P,))
        assert group.elem_type == ElemType.SEG3 and p_group.elem_type == ElemType.SEG2

        assert Term("K", stand_in_operator)._get_problem_types_groups(
            incompressible, ()
        ) == [(group_elem,)]
        assert (
            Term("K", stand_in_operator, tag="missing")._get_problem_types_groups(
                incompressible, (P,)
            )
            == []
        )


def test_Term__get_problem_type_blocks(
    stand_in_operator,
    two_arrays,
    one_vector,
    incompressible,
    heat,
    divergence_form,
    laplacian_form,
    subtests,
):
    with subtests.test("resolves a free slot to the integrated problem"):
        assert Term("KR", two_arrays)._get_problem_type_blocks(U) == ((U, U), (U, U))

        term = Term("KR", two_arrays, problem_types=((U, D), None))
        assert term._get_problem_type_blocks(D) == ((U, D), (D, D))

        term = Term("R", one_vector, problem_types=(D,))
        assert term._get_problem_type_blocks(U) == ((D, D),)

    with subtests.test("a form reads its block from its fields"):
        U_, P_ = incompressible.U, incompressible.P
        term = Term(
            "K",
            divergence_form,
            u=incompressible.get_field(U_),
            q=incompressible.get_field(P_),
        )

        assert term._get_problem_type_blocks(U_) == ((P_, U_),)

    with subtests.test("a form without fields sits on the diagonal"):
        T = heat.problem_type

        term = Term("K", laplacian_form)

        assert term._get_problem_type_blocks(T) == ((T, T),)


def test_Term__evaluate(plate_with_inclusion):
    group_elem = plate_with_inclusion.group_elem
    u = np.arange(group_elem.num_nodes, dtype=float)

    def echo(group_elem, u=None, elements=None, coef=1.0):
        return u, elements, coef

    bare = Term("K", echo)._evaluate(group_elem, [group_elem])
    untagged = Term("K", echo, u=u, coef=2.0)._evaluate(group_elem, [group_elem])
    tagged = Term("K", echo, tag="S1", u=u)._evaluate(group_elem, [group_elem])

    assert bare == (None, None, 1.0)
    assert untagged[0] is u and untagged[1] is None and untagged[2] == 2.0
    assert tagged[0] is u
    assert np.array_equal(tagged[1], group_elem.get_elements_tag("S1"))


def test_integrate_terms(
    heat,
    heat_of,
    plate_with_inclusion,
    construct_mesh,
    coupled_phasefield,
    coupling,
    contribution_array,
    one_array,
    one_vector,
    two_arrays,
    laplacian_form,
    divergence_form,
    unit_form,
    counted_form,
    incompressible,
    elastic_with_form,
    subtests,
):
    def integrate(slots: str, fn) -> list:
        return integrate_terms(heat, [Term(slots, fn)])

    pt = heat.problem_type

    with subtests.test("rejects more slots than arrays"):
        with pytest.raises(ValueError, match="2 slot"):
            integrate("KC", one_array)

    with subtests.test("rejects fewer slots than arrays"):
        with pytest.raises(ValueError, match="1 slot"):
            integrate("K", two_arrays)

    with subtests.test("accepts one slot per array"):
        assert integrate("K", one_array)
        assert integrate("KF", two_arrays)

    with subtests.test("rejects a matrix in a vector slot"):
        with pytest.raises(ValueError, match="takes a vector"):
            integrate("R", one_array)

    with subtests.test("rejects a vector in a matrix slot"):
        with pytest.raises(ValueError, match="takes a matrix"):
            integrate("K", one_vector)

    with subtests.test("rejects the reversed order"):
        # "RK" instead of "KR": both letters are valid, only the order is wrong
        with pytest.raises(ValueError, match="positional"):
            integrate("RK", two_arrays)

    with subtests.test("sums tagged masses to the whole one"):
        mesh = plate_with_inclusion
        simu = heat_of(mesh)

        def mass(*tags: str) -> float:
            terms = [Term("M", operators.bilinear.uv, tag=tag) for tag in tags]
            return sum(
                contribution.array.sum()
                for contribution in integrate_terms(simu, terms)
                if contribution.slot == "M"
            )

        assert np.isclose(mass("S0", "S1"), mass(None))
        assert np.isclose(mass(None), mesh.area)

    with subtests.test("keeps each array unsummed, by reference"):
        arrays = {}

        def force(group_elem):
            arrays["K"], arrays["R"] = one_array(group_elem), one_vector(group_elem) + 1
            return arrays["K"], arrays["R"]

        list_contribution = integrate_terms(heat, [Term("KR", force)])

        assert [
            (contribution.slot, contribution.block, contribution.group)
            for contribution in list_contribution
        ] == [
            ("K", (pt, pt), heat.mesh.group_elem),
            ("R", (pt, pt), heat.mesh.group_elem),
        ]
        assert all(
            contribution.array is arrays[contribution.slot]
            for contribution in list_contribution
        )
        assert all(
            contribution.coef == heat.thickness for contribution in list_contribution
        )

    with subtests.test("keeps the cached array of a constant term"):
        term = Term("M", operators.bilinear.uv, is_constant=True)

        first, again = (
            contribution_array(integrate_terms(heat, [term]), "M") for _ in range(2)
        )

        assert again is first

    with subtests.test("hands operators the group of the field space"):
        mesh_p2 = construct_mesh(ElemType.TRI3)._with_function_space(pt, 2)
        simu = heat_of(mesh_p2)

        K_e = contribution_array(integrate_terms(simu, [Term("K", one_array)]), "K")

        assert K_e.shape == (mesh_p2.group_elem.num_elements, 6, 6)

    with subtests.test("keys a diagonal contribution by its problem type"):
        list_contribution = integrate_terms(heat, [Term("K", one_array)])

        assert [contribution.block for contribution in list_contribution] == [(pt, pt)]

    with subtests.test("routes each array to its block"):
        simu = coupled_phasefield()
        group_elem = simu.mesh.group_elem

        def spanning(group_elem, u_group):
            return (
                one_array(group_elem),
                one_vector(group_elem) + 1,
                coupling(group_elem),
            )

        term = Term("KRK", spanning, problem_types=((D, D), D, (D, U)))
        list_contribution = integrate_terms(simu, [term], D)

        assert [
            (contribution.slot, contribution.block)
            for contribution in list_contribution
        ] == [("K", (D, D)), ("R", (D, D)), ("K", (D, U))]
        assert all(
            contribution.group is group_elem for contribution in list_contribution
        )
        assert np.all(contribution_array(list_contribution, "K", (D, D)) == 0.0)
        assert np.all(contribution_array(list_contribution, "R") == 1.0)
        assert np.array_equal(
            contribution_array(list_contribution, "K", (D, U)), coupling(group_elem)
        )

    with subtests.test("places a term in the rows it declares"):
        term = Term("K", coupling, problem_types=((D, U),))
        simu = coupled_phasefield()

        list_contribution = integrate_terms(simu, [term], U)

        assert np.array_equal(
            contribution_array(list_contribution, "K", (D, U)),
            coupling(simu.mesh.group_elem),
        )
        assert {contribution.block[0] for contribution in list_contribution} == {D}

    with subtests.test("rejects a swapped block"):
        simu = coupled_phasefield()

        def swapped(group_elem, u_group):
            return np.swapaxes(coupling(group_elem), 1, 2)

        with pytest.raises(ValueError, match="rows"):
            integrate_terms(simu, [Term("K", swapped, problem_types=((D, U),))], D)

    with subtests.test("hands a spanning term one group per field"):
        mesh_p2 = construct_mesh(ElemType.TRI3)._with_function_space(D, 2)
        simu = coupled_phasefield(mesh=mesh_p2)
        seen = {}

        def spy(d_group, u_group):
            seen["groups"] = d_group, u_group
            # P2 damage rows, P1 displacement columns
            return np.zeros((d_group.num_elements, 6, 6))

        integrate_terms(simu, [Term("K", spy, problem_types=((D, U),))], D)

        space_groups = mesh_p2._get_function_space(D).get_list_group_elem()
        assert seen["groups"][0] is space_groups[0]
        assert seen["groups"][1] is mesh_p2.group_elem

    with subtests.test("a linear form tests its field"):
        contributions = integrate_terms(heat, [Term("F", unit_form)], pt)

        assert [contribution.block for contribution in contributions] == [(pt, pt)]

    with subtests.test("a form sits on its fields' block"):
        U_, P_ = incompressible.U, incompressible.P
        term = Term(
            "K",
            divergence_form,
            u=incompressible.get_field(U_),
            q=incompressible.get_field(P_),
        )

        contributions = integrate_terms(incompressible, [term], U_)

        assert {contribution.block for contribution in contributions} == {(P_, U_)}

    with subtests.test("a form refuses a field that disagrees with the simulation"):
        for field in (Field("heat", 2), Field("heat", 1, order=2)):
            term = Term("K", laplacian_form, u=field, v=field)

            with pytest.raises(ValueError, match="does not match"):
                integrate_terms(heat, [term])

    with subtests.test("a constant form integrates once while its fields hold"):
        term = Term(
            "K",
            operators.bilinear.form(counted_form),
            u=heat.get_field(),
            v=heat.get_field(),
            is_constant=True,
        )

        integrate_terms(heat, [term])
        calls = counted_form.calls
        integrate_terms(heat, [term])

        assert calls > 0
        assert counted_form.calls == calls

    with subtests.test("a form added in an Elastic subclass equals the built-in term"):
        for matrix_type in (MatrixType.MASS, MatrixType.RIGI):

            @operators.bilinear.form(matrix_type=matrix_type)
            def laplacian(u, v):
                grad = u.grad * v.grad
                return grad.sum(axis=tuple(range(2, grad.ndim)))

            simu = elastic_with_form(laplacian)
            x = simu._get_committed_unknown_values()
            form_term = simu.get_list_term(x)[-1]
            builtin = Term(
                "K",
                operators.bilinear.grad_u_grad_v,
                num_dofs_per_node=simu.get_num_dofs_per_node(),
                matrix_type=matrix_type,
            )

            form_arrays = [c.array for c in integrate_terms(simu, [form_term])]
            builtin_arrays = [c.array for c in integrate_terms(simu, [builtin])]

            assert len(form_arrays) == len(builtin_arrays)
            for form_array, builtin_array in zip(form_arrays, builtin_arrays):
                np.testing.assert_allclose(form_array, builtin_array, atol=1e-12)

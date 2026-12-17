# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import functools
from typing import Callable

import numpy as np
import pytest

from easyfea import ElemType, Mesh, models, simulations
from easyfea.fem import operators
from easyfea.geoms import Circle, Rectangle
from easyfea.simulations import ProblemType, Term, UnknownValues
from tests import _ranks

PhaseField = simulations.mechanics.fracture.PhaseField
U, D = PhaseField.U, PhaseField.D


def _he_at1() -> models.mechanics.fracture.phasefield.PhaseField:
    """2D He split, AT1, Gc = 1, l0 = 0.01."""
    phasefield = models.mechanics.fracture.phasefield
    return phasefield.PhaseField(
        1,
        0.01,
        split=phasefield.split.He(),
        regularization=phasefield.regularization.AT1(),
    )


# ----------------------------------------------
# Meshes
# ----------------------------------------------


@functools.cache
def _inclusion_mesh() -> Mesh:
    """Rectangle tagged S0 around a filled circle tagged S1."""
    domain = Rectangle((0, 0), (2, 1), 0.5)
    circle = Circle((1, 0.5), 0.4, 0.2, is_filled=True)
    return domain.create_mesh_2d([circle], ElemType.TRI3)


@pytest.fixture
def plate_with_inclusion() -> Mesh:
    """2 × 1 rectangle tagged S0 around a filled circle tagged S1, TRI3, coarse."""
    return _inclusion_mesh().copy()


# ----------------------------------------------
# Simulations
# ----------------------------------------------


@pytest.fixture
def elastic(construct_mesh) -> simulations.mechanics.Elastic:
    """Elastic on 2 × 2 QUAD4, clamped at x = 0, no load."""
    simu = simulations.mechanics.Elastic(
        construct_mesh(ElemType.QUAD4, num_cells=2),
        models.mechanics.elastic.Isotropic(),
    )
    nodes = simu.mesh.get_nodes_where(lambda x, y, z: x == 0)
    simu.add_dirichlet(nodes, [0, 0], ["x", "y"])
    return simu


@pytest.fixture
def phasefield(construct_mesh) -> PhaseField:
    """PhaseField (U and D, coupled) on 2 × 2 QUAD4, no bc."""
    return PhaseField(
        construct_mesh(ElemType.QUAD4, num_cells=2),
        models.mechanics.elastic.Isotropic(),
        _he_at1(),
    )


@pytest.fixture
def partitioned_phasefield() -> PhaseField:
    """PhaseField on the cracked plate: under ranks, each rank's piece."""
    return PhaseField(
        _ranks._cracked_plate(ElemType.TRI3),
        models.mechanics.elastic.Isotropic(),
        _he_at1(),
    )


@pytest.fixture
def incompressible(construct_mesh) -> simulations.mechanics.IncompressibleHyperelastic:
    """NeoHookean u/p simulation of a 2 × 2 QUAD9 square (pressure on QUAD4), no bc."""
    return simulations.mechanics.IncompressibleHyperelastic(
        construct_mesh(ElemType.QUAD9, num_cells=2),
        models.mechanics.hyperelastic.NeoHookean(1.0),
    )


@pytest.fixture
def pinned_pressure(incompressible) -> simulations.mechanics.IncompressibleHyperelastic:
    """`incompressible` with u prescribed on the whole boundary: the pressure is free up to a constant."""
    boundary = incompressible.mesh.get_nodes_where(
        lambda x, y, z: (x == 0) | (x == 2) | (y == 0) | (y == 2)
    )
    incompressible.add_dirichlet(boundary, [0.01, 0.0], ["x", "y"])
    return incompressible


@pytest.fixture
def heat_of() -> Callable[[Mesh], simulations.scalar.Heat]:
    """`heat_of(mesh)`: Heat on `mesh`, k = 1, rho c = 1."""
    return lambda mesh: simulations.scalar.Heat(mesh, models.scalar.Heat(1, 1))


@pytest.fixture
def heat(heat_of, construct_mesh) -> simulations.scalar.Heat:
    """Heat on one unit square of two TRI3."""
    return heat_of(construct_mesh(ElemType.TRI3))


# ----------------------------------------------
# User simulations, extended by their terms
# ----------------------------------------------


class _Counted:
    """`operators.bilinear.uv`, counting its calls: an object, not a bound method, so a constant term accepts it."""

    def __init__(self):
        self.calls = 0

    def __call__(self, group_elem, coef=1.0, elements=None):
        self.calls += 1
        return operators.bilinear.uv(group_elem, coef=coef, elements=elements)


class _Recorded:
    """An operator recording the `value` of each call: an object, so a constant term accepts it."""

    def __init__(self):
        self.calls = []

    def __call__(self, group_elem, value):
        self.calls.append(value)


class _Mutating(_Recorded):
    """`_Recorded`, writing into its argument as it reads it."""

    def __call__(self, group_elem, value):
        super().__call__(group_elem, value)
        value[0] += 1.0


class _Heated(simulations.scalar.Heat):
    """Heat extended by subclassing: a uniform heat source that changes between assemblies."""

    def __init__(self, mesh):
        super().__init__(mesh, models.scalar.Heat(1, 1))
        self.source = 1.0

    @property
    def source(self) -> float:
        return self._source

    @source.setter
    def source(self, value: float) -> None:
        self._source = value
        self.request_update()

    def get_list_term(
        self, x: UnknownValues, problem_type: ProblemType | None = None
    ) -> list[Term]:
        return super().get_list_term(x, problem_type) + [
            Term("F", operators.linear.v, f=self.source)
        ]


class _Stiffened(_Heated):
    """`_Heated` plus a constant `K` term integrated by a `_Counted` operator."""

    def __init__(self, mesh):
        self.operator = _Counted()
        super().__init__(mesh)
        self.stiffness = 1.0

    @property
    def stiffness(self) -> float:
        return self._stiffness

    @stiffness.setter
    def stiffness(self, value: float) -> None:
        self._stiffness = value
        self.request_update()

    def get_list_term(
        self, x: UnknownValues, problem_type: ProblemType | None = None
    ) -> list[Term]:
        return super().get_list_term(x, problem_type) + [
            Term("K", self.operator, coef=self.stiffness, is_constant=True)
        ]


class _Sprung(_Heated):
    """`_Heated` plus one constant term scaled into `K` by `alpha` and into `C` by `beta`, as a Robin spring."""

    def __init__(self, mesh):
        self.operator = _Counted()
        self.alpha = 2.0
        self.beta = 3.0
        super().__init__(mesh)

    def get_list_term(
        self, x: UnknownValues, problem_type: ProblemType | None = None
    ) -> list[Term]:
        spring = Term("K", self.operator, is_constant=True)
        return super().get_list_term(x, problem_type) + [
            spring.with_scale(self.alpha),
            spring.with_scale(self.beta, "C"),
        ]


class _MixedElastic(simulations.mechanics.Elastic):
    """Elastic with one model per element group, one stiffness term each."""

    def __init__(self, mesh, materials):
        super().__init__(mesh, next(iter(materials.values())))
        self.materials = materials

    def get_list_term(
        self, x: UnknownValues, problem_type: ProblemType | None = None
    ) -> list[Term]:
        return [
            Term(
                "K",
                operators.bilinear.linearized_elasticity,
                group_elem=group_elem,
                C=material.get_stiffness(2),
                is_constant=True,
            )
            for group_elem, material in self.materials.items()
        ]


@pytest.fixture
def heated(construct_mesh) -> _Heated:
    """Heat plus a uniform source `source`, changed between assemblies."""
    return _Heated(construct_mesh(ElemType.TRI3))


@pytest.fixture
def stiffened(construct_mesh) -> _Stiffened:
    """`heated` plus a constant K term, `stiffness`, counting the integrations in `operator.calls`."""
    return _Stiffened(construct_mesh(ElemType.TRI3))


@pytest.fixture
def sprung(construct_mesh) -> _Sprung:
    """`heated` plus one constant term scaled into K by `alpha` and into C by `beta`."""
    return _Sprung(construct_mesh(ElemType.TRI3))


@pytest.fixture
def elastic_with_orphans(construct_mesh) -> _MixedElastic:
    """Elastic on a QUAD4 square beside a TRI3 one whose only stiffness term is the QUAD4's: the 2 nodes of the triangles' far side (x = 2) are in no element of a term, so 4 orphan dofs."""
    mesh = construct_mesh(ElemType.QUAD4, ElemType.TRI3)
    material = models.mechanics.elastic.Isotropic(E=210000.0, v=0.3)
    return _MixedElastic(mesh, {mesh.dict_group_elem[ElemType.QUAD4]: material})


@pytest.fixture
def make_elastic() -> Callable[..., simulations.mechanics.Elastic]:
    """`make_elastic(mesh, material)`: a plain `Elastic` of `mesh` and `material`."""

    def make(mesh: Mesh, material) -> simulations.mechanics.Elastic:
        return simulations.mechanics.Elastic(mesh, material)

    return make


@pytest.fixture
def mixed_elastic() -> Callable[..., simulations.mechanics.Elastic]:
    """`mixed_elastic(mesh, {group_elem: material})`: Elastic with one stiffness term per group."""
    return _MixedElastic


@pytest.fixture
def elastic_with_form(construct_mesh) -> Callable[..., simulations.mechanics.Elastic]:
    """`elastic_with_form(form)`: Elastic on a 1 × 1 QUAD4 whose K gets one more term, `form` on its field."""

    def build(form):
        class ElasticWithForm(simulations.mechanics.Elastic):
            def get_list_term(self, x, problem_type=None):
                return super().get_list_term(x, problem_type) + [
                    Term("K", form, u=self.get_field(), v=self.get_field())
                ]

        return ElasticWithForm(
            construct_mesh(ElemType.QUAD4),
            models.mechanics.elastic.Isotropic(E=210000.0, v=0.3),
        )

    return build


@pytest.fixture
def coupled_phasefield(construct_mesh) -> Callable[..., PhaseField]:
    """`coupled_phasefield(*damage_terms, mesh=None)`: a PhaseField whose damage equation also integrates `damage_terms`: two fields of different dpn, so a block between them is rectangular."""

    def build(*damage_terms: Term, mesh: Mesh | None = None) -> PhaseField:
        class Coupled(PhaseField):
            def get_list_term(self, x, problem_type=None):
                terms = super().get_list_term(x, problem_type)
                if problem_type == self.D:
                    terms = terms + list(damage_terms)
                return terms

        if mesh is None:
            mesh = construct_mesh(ElemType.TRI3)
        return Coupled(mesh, models.mechanics.elastic.Isotropic(), _he_at1())

    return build


# ----------------------------------------------
# Operators and forms, as `Term`s take them
# ----------------------------------------------


def stand_in_operator(group_elem, elements=None):
    """Stand-in operator with the shape the integration calls."""
    return None


def operator_without_elements(group_elem):
    """Stand-in operator that cannot be restricted to a subset of its group."""
    return None


def one_array(group_elem) -> np.ndarray:
    """A matrix, as a single-slot operator returns it (dpn = 1, as in Heat)."""
    return np.zeros(
        (
            group_elem.num_elements,
            group_elem.num_nodes_per_element,
            group_elem.num_nodes_per_element,
        )
    )


def one_vector(group_elem) -> np.ndarray:
    """A load vector, as an F/R slot expects it."""
    return np.zeros((group_elem.num_elements, group_elem.num_nodes_per_element))


def two_arrays(group_elem):
    """A matrix and a vector, as a two-slot operator returns them."""
    return one_array(group_elem), one_vector(group_elem)


def coupling(group_elem, *field_groups) -> np.ndarray:
    """A (damage, elastic) block on an isoparametric 2D group: npe rows, 2·npe columns, each entry distinct."""
    ne, npe = group_elem.num_elements, group_elem.num_nodes_per_element
    return np.arange(ne * npe * 2 * npe, dtype=float).reshape(ne, npe, 2 * npe)


# module-level functions: a constant `Term` accepts them, and refuses a nested one


@pytest.fixture(name="stand_in_operator")
def _stand_in_operator_fixture() -> Callable:
    return stand_in_operator


@pytest.fixture(name="operator_without_elements")
def _operator_without_elements_fixture() -> Callable:
    return operator_without_elements


@pytest.fixture(name="one_array")
def _one_array_fixture() -> Callable:
    return one_array


@pytest.fixture(name="one_vector")
def _one_vector_fixture() -> Callable:
    return one_vector


@pytest.fixture(name="two_arrays")
def _two_arrays_fixture() -> Callable:
    return two_arrays


@pytest.fixture(name="coupling")
def _coupling_fixture() -> Callable:
    return coupling


@pytest.fixture
def contribution_array() -> Callable[..., np.ndarray]:
    """`contribution_array(list_contribution, slot, block=None)`: the one array of `list_contribution` in `slot` (and `block`)."""

    def contribution_array(list_contribution, slot, block=None):
        (array,) = [
            contribution.array
            for contribution in list_contribution
            if contribution.slot == slot and block in (None, contribution.block)
        ]
        return array

    return contribution_array


@pytest.fixture
def counted() -> _Counted:
    """`operators.bilinear.uv` counting its calls in `calls`."""
    return _Counted()


@pytest.fixture
def new_recorded() -> Callable[[], _Recorded]:
    """`new_recorded()`: an operator recording the `value` of each call in `calls`."""
    return _Recorded


@pytest.fixture
def mutating() -> _Mutating:
    """An operator recording the `value` of each call, and writing into it."""
    return _Mutating()


class _CountedForm:
    """A form function counting its calls, so a constant term's reuse is visible."""

    def __init__(self):
        self.calls = 0

    def __call__(self, u, v):
        self.calls += 1
        return u.dot(v)


@pytest.fixture
def counted_form() -> _CountedForm:
    return _CountedForm()


@pytest.fixture
def laplacian_form() -> Callable:
    """Bilinear form ∇u·∇v."""

    @operators.bilinear.form
    def laplacian(u, v):
        grad = u.grad * v.grad
        return grad.sum(axis=tuple(range(2, grad.ndim)))

    return laplacian


@pytest.fixture
def divergence_form() -> Callable:
    """Bilinear form -q div u."""

    @operators.bilinear.form
    def divergence(u, q):
        return -(q * u.div)

    return divergence


@pytest.fixture
def unit_form() -> Callable:
    """Linear form 1·v."""

    @operators.linear.form
    def unit(v):
        return 1.0 * v

    return unit

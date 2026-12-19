# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Checks the fem tests share: reference elements and quadrature, mesh comparisons, owned and held rows, FeArray and kinematics helpers. Builds no mesh and no simulation."""

from itertools import product
from math import factorial
from typing import Callable, NamedTuple

import gmsh
import numpy as np
from scipy.spatial import cKDTree

from easyfea.fem import FeArray, MatrixType, Mesh, Quadrature, _GroupElem
from easyfea.utilities import mpi

from tests._checks import mandel, owned_nodes, rel_error, unmandel


G3 = np.array([[0.1, 0.2, -0.05], [0.03, -0.1, 0.07], [0.02, 0.05, 0.15]])
"""A full, non-symmetric displacement gradient: no strain component vanishes."""


H3 = np.array([[0.3, -0.1, 0.2], [0.4, 0.1, -0.2], [-0.1, 0.25, 0.05]])
"""A second one, for virtual displacements and velocities."""


def active_shape_function(field) -> np.ndarray:
    """N of the active node of a `_FieldOnGroupElem` at the quadrature points, (ne, nq)."""
    group_elem = field.group_elem
    N_q = group_elem.get_shape_functions(field.matrix_type)[
        :, 0, field._get_current_active_node()
    ]
    return np.broadcast_to(N_q, (group_elem.num_elements, N_q.size))


def owned_elements(group_elem) -> np.ndarray:
    """Rows of the elements this rank owns."""
    return np.arange(group_elem.num_elements)[
        mpi._get_owned(group_elem._element_owners, group_elem.rank)
    ]


def held_nodes(space) -> np.ndarray:
    """Node ids of this rank's main-dimension elements, ghosts included."""
    return np.unique(
        np.concatenate([group_elem.nodes for group_elem in space.get_list_group_elem()])
    )


class Partition(NamedTuple):
    """Global ids of a piece's main group."""

    elements: np.ndarray
    """owned elements"""
    ghosts: np.ndarray
    """ghost elements"""
    nodes: np.ndarray
    """owned nodes"""


def partition_of(mesh: Mesh) -> Partition:
    """The owned and ghost elements and the owned nodes of a piece, in global ids."""
    group_elem = mesh.group_elem
    owned = np.zeros(group_elem.num_elements, dtype=bool)
    owned[owned_elements(group_elem)] = True
    elements = group_elem._global_elements
    nodes = mesh.global_nodes[owned_nodes(mesh._get_function_space())]
    return Partition(elements[owned], elements[~owned], nodes)


def gmsh_mass(dim: int, tags) -> float:
    """Length, area or volume of the gmsh entities `tags` of dimension `dim` in the current model."""
    gmsh.model.occ.synchronize()
    return sum(gmsh.model.occ.getMass(dim, tag) for tag in tags)


def nodes_at(mesh: Mesh, xyz) -> np.ndarray:
    """Nodes of `mesh` at the point `xyz`."""
    return np.flatnonzero(np.linalg.norm(mesh.coord - np.asarray(xyz), axis=1) < 1e-9)


REFERENCE_MEASURES = {
    "SEG": 2.0,
    "TRI": 1 / 2,
    "QUAD": 4.0,
    "TETRA": 1 / 6,
    "HEXA": 8.0,
    "PRISM": 1.0,
}
"""Length, area or volume of each reference element"""


AFFINE_MAPS = {
    1: np.array([[2.0], [0], [0]]),
    2: np.array([[2.0, 1], [0.5, 3], [0, 0]]),
    3: np.array([[2.0, 1, 0], [0.5, 3, 0], [0, 1, -4]]),
}
"""A (3, dim) matrix `A` of an affine element x = A ξ + b, by dimension"""


def face_normal(local: np.ndarray, face) -> np.ndarray:
    """Normal of the face through its first three nodes, its vertices."""
    a, b, c = local[list(face[:3])]
    return np.cross(b - a, c - a)


def polygon_normal(local: np.ndarray, contour) -> np.ndarray:
    """Newell normal of the closed polygon through `contour`, whatever its edge nodes."""
    points = local[list(contour)]
    return np.cross(points, np.roll(points, -1, axis=0)).sum(0) / 2


def enclosed_measure(mesh: Mesh, displacement: np.ndarray | None = None) -> float:
    """Measure enclosed by the in_dim - 1 groups, from the divergence theorem: ∫ x·n dΓ / in_dim."""
    measure = 0.0
    for group_elem in mesh.get_list_group_elem(mesh.in_dim - 1):
        x_e_q = group_elem.get_quadrature_coordinates(
            MatrixType.MASS, displacement_matrix=displacement
        )
        normal_e_q = group_elem.get_normals(
            MatrixType.MASS, displacement, normalize=False
        )
        weight_e_q = FeArray.from_quadrature_values(
            group_elem.get_quadrature_weights(MatrixType.MASS), group_elem.num_elements
        )
        measure += float((x_e_q.dot(normal_e_q) * weight_e_q).integrate().sum())
    return measure / mesh.in_dim


def assert_second_derivative_of_x2(group_elem: _GroupElem) -> None:
    """∂²(x²)/∂x² = 2 at every point, 0 in the other second derivatives."""
    x_n = group_elem.coord[:, 0]

    values = group_elem.get_shape_derivatives(MatrixType.MASS, 2) @ x_n**2

    expected = np.zeros(group_elem.dim)
    expected[0] = 2
    expected = np.broadcast_to(expected, values.shape)
    assert rel_error(values, expected, scale=2.0) < 1e-10


def quadrature_points(mesh: Mesh) -> tuple[_GroupElem, np.ndarray, np.ndarray]:
    """The main group of `mesh`, its interior points (n, 3) and their reference coordinates: the mass rule of each element, or 8 points for prisms, whose 6-point rule sits on the edges."""
    group_elem = mesh.group_elem
    matrix_type = (
        MatrixType.order(3) if group_elem.topology == "PRISM" else MatrixType.MASS
    )
    xi_q = Quadrature(group_elem.elem_type, matrix_type).coord  # type: ignore [arg-type]
    N_q = _GroupElem._eval_functions(group_elem._get_shape_functions(), xi_q)[:, 0]
    x_e_q = np.einsum("qn,end->eqd", N_q, mesh.coord[group_elem.connect])
    return group_elem, x_e_q.reshape(-1, 3), xi_q


def segment_integral(a: int) -> float:
    """∫ x^a over [-1, 1]"""
    return 0.0 if a % 2 else 2 / (a + 1)


def simplex_integral(*powers: int) -> float:
    """∫ x^a y^b (z^c) over the unit simplex"""
    num = np.prod([factorial(p) for p in powers])
    return num / factorial(sum(powers) + len(powers))


def assert_rule_exact(points, weights, exact: Callable, order: int) -> None:
    """The rule (`points` is one coordinate array per direction) integrates every monomial of total degree ≤ `order` as `exact(*powers)` says."""
    dim = len(points)
    coords = np.asarray(points).reshape(dim, -1)
    for powers in product(range(order + 1), repeat=dim):
        if sum(powers) > order:
            continue
        monomial = np.prod([c**p for c, p in zip(coords, powers)], axis=0)
        assert abs(np.dot(weights, monomial) - exact(*powers)) < 1e-12, powers


def same_measures(mesh: Mesh, other: Mesh) -> None:
    """`other` has the dimension, the counts and the length, area and volume of `mesh`."""
    assert (mesh.dim, mesh.num_nodes, mesh.num_elements) == (
        other.dim,
        other.num_nodes,
        other.num_elements,
    )
    for name in ["length", "area", "volume"]:
        value = getattr(mesh, name)
        if value is None:
            assert getattr(other, name) is None
        else:
            assert rel_error(getattr(other, name), value) < 1e-12


def moved(mesh: Mesh) -> Mesh:
    """A copy of `mesh` rotated twice and translated, its measures untouched."""
    copy = mesh.copy()
    copy.rotate(45, axis=(1, 0, 0))
    copy.rotate(45, axis=(0, 1, 0))
    copy.translate(-1, 2, 3)
    return copy


def has_no_duplicate_coords(mesh: Mesh, atol: float = 1e-12) -> bool:
    """Whether no two nodes of `mesh` share a position."""
    return len(cKDTree(mesh.coord).query_pairs(atol)) == 0


def tagged_elements(group_elem) -> dict[str, set[tuple]]:
    """Each element tag's elements of `group_elem`, as sets of sorted node tuples."""
    return {
        tag: {
            tuple(sorted(e))
            for e in group_elem.connect[group_elem.get_elements_tag(tag)]
        }
        for tag in group_elem.element_tags
    }


def assert_same_numbering(mesh: Mesh, other: Mesh, field_name) -> None:
    """The spaces of `field_name` of both meshes number their nodes alike, group by group."""
    space = mesh._get_function_space(field_name)
    other_space = other._get_function_space(field_name)
    assert space.num_nodes == other_space.num_nodes
    for group_elem in mesh._list_group_elem:
        elem_type = group_elem.elem_type
        other_group = other.get_group_elem(elem_type)
        assert np.array_equal(
            space.get_connect(group_elem), other_space.get_connect(other_group)
        )


def on_radius(radius: float) -> Callable:
    """A node condition: the nodes at `radius` from the z axis."""
    return lambda x, y, z: np.isclose(np.hypot(x, y), radius, atol=1e-8)


def nodes_of_elements_on(mesh: Mesh, field_name, condition: Callable) -> set[int]:
    """Every node, in the space of `field_name`, of the elements one dimension below the mesh whose vertices all meet `condition`."""
    space = mesh._get_function_space(field_name)
    nodes: set[int] = set()
    for space_group in space.get_list_group_elem(mesh.dim - 1):
        vertices = space.coord[space_group.connect[:, : space_group.num_vertices]]
        is_on = condition(*vertices.transpose(2, 0, 1)).all(axis=1)
        nodes.update(space_group.connect[is_on].ravel().tolist())
    return nodes


def assert_all_ranks_hold(
    mesh: Mesh, space, nodes: np.ndarray, expected: np.ndarray
) -> None:
    """Every rank holds, among `nodes`, exactly the `expected` coordinates; agreed across ranks first, so that one rank failing does not leave the others waiting."""
    held = nodes[np.isin(nodes, held_nodes(space))]
    held_rows = {tuple(row) for row in np.round(space.coord[held], 9).tolist()}
    gap = held_rows ^ {tuple(row) for row in np.round(expected, 9).tolist()}
    assert max(mpi.allgather(len(gap), mesh.comm)) == 0


TENSOR_SHAPES = {"scalar": (), "vector": (3,), "matrix": (3, 3), "tensor": (3,) * 4}
"""The tensor shape of each rank the FeArray tests walk."""


COLLIDING = 6
"""`ne`, `nq` and the tensor width of `colliding_fields`: every shape coincidence is exercised, not avoided."""


def colliding_fields() -> tuple[FeArray, FeArray, FeArray]:
    """Scalar, vector and matrix fields on a (6, 6) mesh whose tensors are also 6 wide."""
    rng = np.random.default_rng(0)
    return tuple(  # type: ignore [return-value]
        FeArray.asfearray(rng.random(shape))
        for shape in [(COLLIDING,) * 2, (COLLIDING,) * 3, (COLLIDING,) * 4]
    )


_RNG = np.random.default_rng(0)


def random_field(rank: str, ne: int = 5, nq: int = 4) -> FeArray:
    """A random `rank` field (a key of `TENSOR_SHAPES`) on `ne` elements and `nq` points, new at each call."""
    return FeArray.asfearray(_RNG.random((ne, nq, *TENSOR_SHAPES[rank])) + 0.5)


def random_plain(rank: str) -> np.ndarray:
    """A random plain `rank` tensor, a constant to a FeArray, new at each call."""
    return _RNG.random(TENSOR_SHAPES[rank]) + 0.5


def padded(value, rank: int) -> np.ndarray:
    """`value` with a field's tensor rank padded to `rank`, tensor axes right-aligned; plain arrays are left as is."""
    if not isinstance(value, FeArray):
        return np.asarray(value)
    return np.asarray(value)[
        (slice(None), slice(None)) + (None,) * (rank - value._ndim)
    ]


def shape_of(spec: str, ne: int, nq: int, n: int) -> tuple:
    """The shape a spec such as "Ne, Nq, n" names at these sizes; "" is ()."""
    return eval(f"({spec},)", {}, dict(Ne=ne, Nq=nq, n=n)) if spec else ()


def pad(A: np.ndarray, dim: int, diagonal: float = 0.0) -> np.ndarray:
    """`A[:dim, :dim]` in a 3 × 3 whose other diagonal entries are `diagonal`."""
    padded = diagonal * np.eye(3)
    padded[:dim, :dim] = A[:dim, :dim]
    return padded


def mandel_matrix(dim: int, func: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """Matrix of the linear map `func` on symmetric 3 × 3 tensors, in Kelvin–Mandel components."""
    n = {1: 1, 2: 3, 3: 6}[dim]
    basis = []
    for i in range(n):
        e = np.zeros(n)
        e[i] = 1
        basis.append(unmandel(e))
    return np.array([mandel(func(B), dim) for B in basis]).T


def cofactor(C: np.ndarray) -> np.ndarray:
    return np.linalg.det(C) * np.linalg.inv(C).T


def in_dim(T: np.ndarray, dim: int) -> np.ndarray:
    """`T` with its components above `dim` zeroed."""
    T = T.copy()
    T[dim:] = 0
    return T

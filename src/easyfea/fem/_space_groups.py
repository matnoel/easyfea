# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Space groups module.\n
Builds the groups a function space puts on a mesh's groups, numbered the same on every rank."""

from typing import TYPE_CHECKING

import numpy as np

from ..utilities import _types
from ..utilities import mpi

from ._function_space import _FunctionSpace
from ._group_elem import GroupElemFactory
from ._utils import ElemType

if TYPE_CHECKING:
    from ._group_elem import _GroupElem
    from ._mesh import Mesh


def create_space_groups(
    mesh: "Mesh", order: int
) -> dict["_GroupElem", "_GroupElem"] | None:
    """Group of the space on each mesh group, the complete Lagrange element of ``order`` on its cells (TETRA4, 2 → TETRA10; QUAD8, 2 → QUAD9), numbered the same on every rank; None when every group is its own (iso). Collective on a partitioned mesh."""
    # numbered in global ids, the serial ones at any rank count: mesh nodes keep theirs, the added nodes take `nn + k` (nn of the whole mesh); then in local ids, the mesh nodes' then the added nodes' this rank holds
    # a node off the geometry nodes is keyed by its linear vertex function values per global vertex id ({1: 2/3, 2: 1/3} on edge 1-2 at P3), the same in every element holding it
    if order < 1:
        raise ValueError(f"No Lagrange element of order {order}.")
    nn = mesh.num_nodes
    # these values are multiples of 1/order per direction, so integers once multiplied by `scale`
    scale = order**3
    comm = mesh.comm
    # global id of each mesh node (nn,), and the whole mesh's node count
    global_nodes = mesh.global_nodes
    nn_global = int(mpi.reduce_max(int(global_nodes.max(initial=-1)), comm)) + 1

    # owner rank of each mesh node (nn,), from the partition
    first = mesh._list_group_elem[0]
    rank = first.rank
    owner = first._node_owners
    if owner is None:
        owner = np.full(nn, rank, dtype=np.int64)
    # rows of step 4 are bucketed on their lowest vertex, below this bound
    bound = nn_global * (scale + 1)
    # mesh group -> its space group, returned
    space_groups: dict["_GroupElem", "_GroupElem"] = {}
    # mesh group -> (space elem_type, space connect (ne, npe), filled in step 5)
    dict_connect: dict["_GroupElem", tuple[ElemType, _types.IntArray]] = {}
    # support size -> one tuple per group: (its space connect, the space columns of that size (nCol,), their rows (ne*nCol, size), whether this rank owns them (ne, nCol))
    by_size: dict[int, list[tuple]] = {}

    for group_elem in mesh._list_group_elem:
        if group_elem.dim == 0:
            space_groups[group_elem] = group_elem
            continue
        # 1. the space reference element (complete Lagrange of `order`, most nodes: QUAD9 not QUAD8) and the linear one, whose vertex functions give the keys
        topology = group_elem.elem_type.topology
        # reference elements of the group's topology, every order
        refs = [
            GroupElemFactory._get_reference_element(elem_type)
            for elem_type in ElemType
            if elem_type.topology == topology
        ]
        complete = [ref for ref in refs if ref.order == order]
        if not complete:
            raise ValueError(f"No {topology} element of order {order} in EasyFEA.")
        reference = max(complete, key=lambda ref: ref.num_nodes_per_element)
        linear = min(refs, key=lambda ref: ref.num_nodes_per_element)
        # geometry node global ids (ne, npe geometry), space local coordinates (npe, dim) and the elements this rank owns (ne,)
        nodes = global_nodes[group_elem.connect].astype(np.int64)
        xi = reference.get_local_coords()
        element_owners = group_elem._element_owners
        if element_owners is None:
            element_owners = np.full(group_elem.num_elements, rank, dtype=np.int64)

        # 2. the space connect (ne, npe) in global ids: the geometry node where a space node sits on one (vertices, QUAD8 mid nodes), -1 elsewhere until step 5
        connect = np.full(
            (group_elem.num_elements, reference.num_nodes_per_element),
            -1,
            dtype=np.int64,
        )
        # (npe, npe geometry): True where space node j sits on geometry node i
        at_node = np.abs(xi[:, None] - group_elem.get_local_coords()).max(2) < 1e-12
        j, i = np.nonzero(at_node)
        connect[:, j] = nodes[:, i]
        dict_connect[group_elem] = (reference.elem_type, connect)

        # 3. for the space nodes off the vertices: integer weights, the same for every element
        # space columns off the vertices (nOff,) and the linear vertex functions there (nOff, num_vertices)
        off_vertex = np.arange(reference.num_vertices, reference.num_nodes_per_element)
        N = linear._eval_functions(linear._get_shape_functions(), xi[off_vertex])[:, 0]
        weights = np.rint(N * scale).astype(np.int64)
        assert np.allclose(N * scale, weights), "Space nodes not equispaced."
        # 4. one row per (element, node), its (vertex, weight) pairs packed one integer each and sorted, grouped by support size (2 edge, 3 TRI face, 4 QUAD face or TETRA cell, ...) since rows must have equal length; weights counted down, so that ids grow away from the lower vertex
        # support size of each node off the vertices (nOff,)
        sizes = np.count_nonzero(weights, axis=1)
        for size in np.unique(sizes):
            # its nodes, as positions in off_vertex (nCol,), their element vertices (nCol, size) and global vertices (ne, nCol, size)
            columns = np.flatnonzero(sizes == size)
            support = np.nonzero(weights[columns])[1].reshape(columns.size, size)
            vertices = nodes[:, support]
            # vertex * (scale + 1) + scale - weight (ne, nCol, size), then one row per (element, node)
            rows = vertices * (scale + 1) + scale
            rows -= np.take_along_axis(weights[columns], support, 1)
            rows = np.sort(rows, axis=2).reshape(-1, size)
            # a cell node is owned by its element's owner, any other (added or a QUAD8 mid node) by the lowest owner of the support vertices, which holds every element containing the node, as a ghost at least (ne, nCol)
            if group_elem.dim == mesh.dim and size == reference.num_vertices:
                owners = np.repeat(element_owners[:, None], columns.size, axis=1)
            else:
                owners = owner[group_elem.connect[:, support]].min(axis=2)
            by_size.setdefault(size, []).append(
                (connect, off_vertex[columns], rows, owners)
            )

    # 5. the global ids, one support size at a time over all groups and ranks: equal rows are one node, the geometry node holding it or else nn + k in the serial row order
    nn_space = nn_global
    # the support sizes of every rank, so that all run the same collectives
    sizes = sorted(set().union(*mpi.allgather(set(by_size), comm)))
    for size in sizes:
        items = by_size.get(size, [])
        table = np.vstack(
            [np.empty((0, size), np.int64)] + [rows for _, _, rows, _ in items]
        )
        # the geometry node each row's connect entry already holds, -1 if none (nRows,)
        held = np.concatenate(
            [np.empty(0, np.int64)]
            + [c[:, columns].ravel() for c, columns, _, _ in items]
        )
        ids, added = __number_rows(table, held, nn_space, bound, comm)
        nn_space += added
        # each group's rows are the slice [start, end) of the table
        start = 0
        for connect, columns, rows, _ in items:
            end = start + rows.shape[0]
            connect[:, columns] = ids[start:end].reshape(-1, columns.size)
            start = end

    # 6. the space's nodes this rank holds in global ids: the mesh nodes, then the others sorted (a mesh node only another rank holds, beside its element, then the added nodes); the space connects in their local ids
    connects = [connect for _, connect in dict_connect.values()]
    others = np.setdiff1d(
        np.concatenate([np.empty(0, np.int64), *map(np.ravel, connects)]),
        global_nodes,
    )
    space_nodes = np.concatenate([global_nodes, others])
    for connect in connects:
        connect[:] = _FunctionSpace._get_local(space_nodes, connect)
    num_coords = space_nodes.size
    # the owner of each (num_coords,): the mesh nodes by their owner, then the nodes of step 4
    space_owner = np.full(num_coords, -1, dtype=np.int64)
    space_owner[:nn] = owner
    for items in by_size.values():
        for connect, columns, _, owners in items:
            space_owner[connect[:, columns]] = owners
    # 7. the space groups, or the group itself when it already is its own; their coordinates are set by `_update_coord`
    for group_elem, (elem_type, connect) in dict_connect.items():
        if elem_type == group_elem.elem_type:
            space_groups[group_elem] = group_elem
        else:
            space_groups[group_elem] = GroupElemFactory.create(
                elem_type, connect, np.zeros((num_coords, 3))
            )
    if all(
        space_group is group_elem for group_elem, space_group in space_groups.items()
    ):
        return None
    # the new space groups share the space's node partition and take their group's elements
    if first._node_owners is not None:
        for group_elem, space_group in space_groups.items():
            if space_group is group_elem:
                continue
            space_group._set_partition(
                group_elem._global_elements,
                group_elem._element_owners,
                space_nodes,
                space_owner,
                rank,
            )
            space_group.is_partitioned = group_elem.is_partitioned
    return space_groups


def __number_rows(
    rows: _types.IntArray,
    held: _types.IntArray,
    start: int,
    bound: int,
    comm,
) -> tuple[_types.IntArray, int]:
    """Id of each row (nRows, size), equal rows over the ranks being one node: the geometry node holding it on any rank (`held`, -1 if none), else `start + k` in the rows' order over the ranks, the serial ids at any rank count; and how many ids were added. Rows sorted on a rank bucketed by their first column, below `bound`, so that the duplicates of a node meet."""
    unique, inverse = np.unique(rows, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    held_unique = np.full(unique.shape[0], -1, dtype=np.int64)
    np.maximum.at(held_unique, inverse, held)
    if comm is None:
        return __number_bucket(unique, held_unique, start)[inverse], int(
            np.count_nonzero(held_unique < 0)
        )

    size = comm.Get_size()
    bucket = unique[:, 0] * size // bound
    order = np.argsort(bucket, kind="stable")
    splits = np.cumsum(np.bincount(bucket, minlength=size))[:-1]
    received = mpi.alltoall(np.split(unique[order], splits), comm)
    received_held = mpi.alltoall(np.split(held_unique[order], splits), comm)
    mine = np.vstack([np.empty((0, rows.shape[1]), np.int64), *received])
    mine_held = np.concatenate([np.empty(0, np.int64), *received_held])
    # this bucket's rows, deduplicated over the ranks; held by any rank
    bucket_rows, bucket_inverse = np.unique(mine, axis=0, return_inverse=True)
    bucket_inverse = bucket_inverse.ravel()
    bucket_held = np.full(bucket_rows.shape[0], -1, dtype=np.int64)
    np.maximum.at(bucket_held, bucket_inverse, mine_held)
    # buckets in rank order are in row order: the lower buckets' added ids first
    added = int(np.count_nonzero(bucket_held < 0))
    offset = mpi.exscan_sum(added, comm)
    ids = __number_bucket(bucket_rows, bucket_held, start + offset)
    sent = np.cumsum([array.shape[0] for array in received])[:-1]
    back = mpi.alltoall(np.split(ids[bucket_inverse], sent), comm)
    ids_unique = np.empty(unique.shape[0], dtype=np.int64)
    ids_unique[order] = np.concatenate([np.empty(0, np.int64), *back])
    return ids_unique[inverse], mpi.reduce_sum(added, comm)


def __number_bucket(
    rows: _types.IntArray, held: _types.IntArray, start: int
) -> _types.IntArray:
    """Id of each distinct sorted row: its held geometry node, else `start + k` in row order."""
    ids = held.copy()
    is_added = held < 0
    ids[is_added] = start + np.arange(np.count_nonzero(is_added))
    return ids

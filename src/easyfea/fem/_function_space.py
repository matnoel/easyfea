# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Function space module.\n
The nodes a scalar field lives on, and their DOFs ``node * dpn + d``."""

from typing import TYPE_CHECKING, Iterable

import numpy as np

from ..utilities import _types
from ..utilities import mpi

from ._utils import ElemType, MatrixType, _Order

if TYPE_CHECKING:
    from ._group_elem import _GroupElem
    from ._mesh import Mesh


class _FunctionSpace:
    """Scalar function space over a mesh's groups: numbers its nodes and expands them to DOFs node-major, the only place ``node * dpn + d`` is computed."""

    def __init__(
        self,
        nodes: _types.IntArray,
        dict_space_group: dict["_GroupElem", "_GroupElem"],
    ):
        """Over ``nodes``, the sorted ids carrying a DOF, on the group mapped to each mesh group (whose connect holds the node ids), the group itself when isoparametric."""
        self.__dict_space_group = dict_space_group
        self.__num_nodes = nodes.size
        self.__rows: _types.IntArray | None = None
        self.__exchange: mpi.Exchange | None = None
        # super-parametric: the nodes no group reaches carry no DOF
        if nodes.size > 0 and nodes[-1] >= nodes.size:
            rows = np.full(nodes[-1] + 1, -1, dtype=int)
            rows[nodes] = np.arange(nodes.size)
            rows.flags.writeable = False
            self.__rows = rows

    def __getstate__(self) -> dict:
        # communicators do not pickle: a copy rebuilds its exchange
        return {**self.__dict__, "_FunctionSpace__exchange": None}

    @property
    def num_nodes(self) -> int:
        """number of nodes carrying a DOF (the mesh nodes when isoparametric)"""
        return self.__num_nodes

    @property
    def num_coords(self) -> int:
        """number of node ids, the mesh nodes then the nodes this space adds; above ``nn`` when some carry no DOF"""
        return max(group.num_nodes for group in self.__dict_space_group.values())

    @property
    def _dof_nodes(self) -> _types.IntArray:
        """Node id of each DOF row (nn,)."""
        return self.get_dof_nodes(np.arange(self.num_coords))

    @property
    def _dof_owners(self) -> _types.IntArray | None:
        """Owner rank of each DOF row (nn,), -1 for none, None when never partitioned: a vertex by its mesh node's owner, a cell node by its element's rank, any other (added, or a geometry mid node) by the lowest owner of its support vertices."""
        owners = self.__get_partition_group()._node_owners
        return None if owners is None else owners[self._dof_nodes]

    @property
    def rank(self) -> int:
        """rank of the partition the space belongs to, 0 in serial"""
        return self.__get_partition_group().rank

    def _get_exchange(self) -> mpi.Exchange | None:
        """mpi.Exchange of the DOF rows (nn,), None unless partitioned; the node exchange of the groups when every node carries a DOF. Collective on a partitioned mesh."""
        group = self.__get_partition_group()
        if not _FunctionSpace.__is_partitioned(self.__dict_space_group):
            return None
        if self.__rows is None and self.num_nodes == self.num_coords:
            return group._get_node_exchange()
        if self.__exchange is None:
            nodes = self._dof_nodes
            owners = group._node_owners
            assert owners is not None
            self.__exchange = mpi._build_exchange(
                self.global_nodes[nodes], owners[nodes], mpi.COMM
            )
        return self.__exchange

    @property
    def global_nodes(self) -> _types.IntArray:
        """Global id of each node id (num_coords,), read-only, the serial ids at any rank count: the mesh nodes', then the others' (each block sorted); `arange(num_coords)` when the mesh was never partitioned."""
        global_nodes = self.__get_partition_group()._global_nodes
        if global_nodes is None:
            global_nodes = np.arange(self.num_coords)
            global_nodes.flags.writeable = False
        return global_nodes

    def __get_partition_group(self) -> "_GroupElem":
        """A group holding the space's node partition: a space group's, else the geometry's (iso)."""
        groups = self.__dict_space_group
        return next(
            (
                space_group
                for group_elem, space_group in groups.items()
                if space_group is not group_elem
            ),
            next(iter(groups)),
        )

    def __gather_held(self, nodes: _types.IntArray) -> _types.IntArray:
        """The node ids this rank holds among every rank's ``nodes``, sorted; exchanged in global ids. Collective."""
        global_nodes = self.global_nodes
        exchanged = mpi._concatenate_array(global_nodes[nodes])
        held = exchanged[np.isin(exchanged, global_nodes)]
        return np.sort(_FunctionSpace._get_local(global_nodes, held))

    @staticmethod
    def _get_local(
        global_nodes: _types.IntArray, ids: _types.IntArray
    ) -> _types.IntArray:
        """Node id of each global id of ``ids``, all held: its position in ``global_nodes`` (unique, sorted by block)."""
        order = np.argsort(global_nodes, kind="stable")
        return order[np.searchsorted(global_nodes[order], ids)]

    @property
    def order(self) -> int:
        """highest order of the groups the field lives on, from which `Mesh._with_function_space` rebuilds it"""
        return max(group.order for group in self.__dict_space_group.values())

    @property
    def coord(self) -> _types.FloatArray:
        """node coordinates (nn + added nodes, 3), indexed by node id: the mesh nodes, then the added nodes"""
        groups = self.__dict_space_group
        coord = np.zeros((self.num_coords, 3))
        for group_elem in [*groups, *groups.values()]:
            coord[group_elem.nodes] = group_elem.coord
        return coord

    def _update_coord(self) -> None:
        """Moves the added nodes with the geometry, from each group's own mapping (curved for TRI6 → 3); the numbering stays."""
        groups = self.__dict_space_group
        # this rank's mesh nodes (num_coords, 3), and which rows they fill (num_coords,)
        coord = np.zeros((self.num_coords, 3))
        known = np.zeros(coord.shape[0], dtype=bool)
        for group_elem in groups:
            coord[group_elem.nodes] = group_elem.coord
            known[group_elem.nodes] = True
        # every other node of a space group, at its local coordinates through the group's shape functions (ne, nOff, 3); main-dimension groups last, so that they win on shared nodes
        for group_elem, space_group in sorted(groups.items(), key=lambda gp: gp[0].dim):
            if space_group is group_elem:
                continue
            xi = space_group.get_local_coords()[space_group.num_vertices :]
            N = group_elem._eval_functions(group_elem._get_shape_functions(), xi)[:, 0]
            ids = space_group.connect[:, space_group.num_vertices :]
            # a rank holding a node but not the mesh node it sits on (TRI3 beside a QUAD9 of another rank) takes it from its own element
            is_off = ~known[ids]
            coord[ids[is_off]] = (N @ coord[group_elem.connect])[is_off]
        for group_elem, space_group in groups.items():
            if space_group is not group_elem:
                space_group.coord = coord

    def get_list_group_elem(self, dim: int | None = None) -> list["_GroupElem"]:
        """Groups this space puts on the mesh's groups of dimension ``dim`` (the main one by default), in storage order, as `Mesh.get_list_group_elem`: the group itself when isoparametric, whose nodes are node ids."""
        groups = self.__dict_space_group
        if dim is None:
            dim = max(group_elem.dim for group_elem in groups)
        return [
            space_group
            for group_elem, space_group in groups.items()
            if group_elem.dim == dim
        ]

    @staticmethod
    def get_rule(group_elem: "_GroupElem", matrix_type: MatrixType) -> _Order:
        """Integration rule of ``matrix_type`` on ``group_elem``, a group of a space (rigi, P2 on TETRA4: TETRA10's 4 nodes, not TETRA4's 1), as an explicit order, so that data sampled on the geometry at it lands where the field's terms integrate."""
        # local: `_group_elem` imports this module at its top
        from ._group_elem import GroupElemFactory

        reference_element = GroupElemFactory._get_reference_element(
            group_elem.elem_type
        )
        return MatrixType.order(reference_element._get_order(matrix_type))

    def get_connect(self, group_elem: "_GroupElem") -> _types.IntArray:
        """Node ids of each element (ne, npe), in the layout of the group's element in this space."""
        return self.__dict_space_group[group_elem].connect

    def get_dof_nodes(self, ids: _types.IntArray) -> _types.IntArray:
        """The ``ids`` carrying a DOF, in their order (TETRA10 mid nodes under P1 skipped)."""
        ids = np.asarray(ids).ravel()
        if self.__rows is None:
            return ids[ids < self.__num_nodes]
        has_dof = ids < self.__rows.size
        has_dof[has_dof] = self.__rows[ids[has_dof]] >= 0
        return ids[has_dof]

    def _close_selection(self, nodes: _types.IntArray) -> _types.IntArray:
        """``nodes``, then the nodes of every lower-dimension element whose vertices the selection of all ranks holds (the chord midpoint a test on a curved face misses); collective on a partitioned mesh."""
        groups = self.__dict_space_group
        main_dim = max(group_elem.dim for group_elem in groups)
        partitioned = _FunctionSpace.__is_partitioned(groups)
        nodes = nodes.astype(np.int64)
        selected = np.zeros(self.num_coords, bool)
        selected[self.__gather_held(nodes) if partitioned else nodes] = True
        closure = [np.empty(0, np.int64)]
        for group_elem, space_group in groups.items():
            if 0 < group_elem.dim < main_dim:
                closed = selected[
                    space_group.connect[:, : space_group.num_vertices]
                ].all(axis=1)
                closure.append(
                    space_group.connect[closed, space_group.num_vertices :].ravel()
                )
        added = np.unique(np.concatenate(closure, dtype=np.int64))
        # a rank can hold a node without the face it sits on
        if partitioned:
            added = self.__gather_held(added)
            # the nodes of this rank's main-dimension elements
            held = [
                space_group.nodes
                for group_elem, space_group in groups.items()
                if group_elem.dim == main_dim
            ]
            added = added[np.isin(added, np.concatenate(held))]
        return np.concatenate([nodes, added[~selected[added]]])

    def _update_tags(self) -> None:
        """Tags each space group like its group: the tagged nodes and every node of the tagged elements it holds, gathered since a rank can hold a node through a cell without the face it sits on; collective on a partitioned mesh."""
        groups = {
            group_elem: space_group
            for group_elem, space_group in self.__dict_space_group.items()
            if group_elem.dim > 0
        }
        # this rank's nodes of each tag
        dict_nodes: dict[str, list[_types.IntArray]] = {}
        for group_elem, space_group in groups.items():
            elements = group_elem._dict_elements_tags
            for tag, nodes in group_elem._dict_nodes_tags.items():
                dict_nodes.setdefault(tag, []).append(nodes)
                if tag in elements:
                    dict_nodes[tag].append(space_group.connect[elements[tag]].ravel())
        partitioned = _FunctionSpace.__is_partitioned(groups)
        tags = list(dict_nodes)
        if partitioned:
            tags = sorted(
                set().union(*mpi.allgather(tags, mpi.COMM if partitioned else None))
            )
        for tag in tags:
            nodes = np.concatenate(
                [np.empty(0, np.int64), *dict_nodes.get(tag, [])], dtype=np.int64
            )
            nodes = np.unique(self.__gather_held(nodes) if partitioned else nodes)
            for group_elem, space_group in groups.items():
                if space_group is not group_elem:
                    space_group.set_tag(
                        nodes[np.isin(nodes, space_group.nodes)],
                        tag,
                        group_elem._dict_elements_tags.get(tag, np.empty(0, int)),
                    )

    @staticmethod
    def __is_partitioned(groups: Iterable["_GroupElem"]) -> bool:
        """Whether the ranks share the mesh of these groups."""
        return all(group_elem.is_partitioned for group_elem in groups)

    def get_mesh_values(
        self, dofs_values: _types.FloatArray, dpn: int
    ) -> _types.FloatArray:
        """Values (mesh.num_nodes, dpn) at the mesh nodes of the DOF vector ``dofs_values`` (nn*dpn,): the reshape when isoparametric, else per group the values at its nodes or, super-parametric, lifted by the space's shape functions; zero rows at the nodes no main-dimension element covers."""
        groups = self.__dict_space_group
        # the values of each node (nn, dpn)
        values = np.asarray(dofs_values).reshape(-1, dpn)
        if all(space_group is group_elem for group_elem, space_group in groups.items()):
            return values
        # the node values (nn, dpn), filled by the main-dimension groups
        dim = max(group_elem.dim for group_elem in groups)
        node_values = np.zeros(
            (max(group_elem.num_nodes for group_elem in groups), dpn)
        )
        for group_elem, space_group in groups.items():
            if group_elem.dim != dim:
                continue
            if space_group.num_nodes_per_element >= group_elem.num_nodes_per_element:
                # iso or sub-parametric: every geometry node carries a DOF (ne, npe, dpn)
                rows = self.__get_rows(group_elem.connect)
                node_values[group_elem.connect] = values[rows]
            else:
                # super-parametric: the space's functions at the geometry's local coordinates (npe, npe space) times the element values (ne, npe space, dpn); P1 on TETRA10 gives the edge means
                xi = group_elem.get_local_coords()
                N = space_group._eval_functions(space_group._get_shape_functions(), xi)[
                    :, 0
                ]
                rows = self.__get_rows(space_group.connect)
                node_values[group_elem.connect] = N @ values[rows]
        return node_values

    def get_node_values(
        self, dofs_values: _types.FloatArray, dpn: int
    ) -> _types.FloatArray:
        """DOF vector ``dofs_values`` indexed by node id, the layout `Kinematics` reads through a space group's connect: itself when every node carries a DOF, else the nodes without one hold 0."""
        if dofs_values.size == self.num_coords * dpn:
            return dofs_values
        values = np.zeros(self.num_coords * dpn)
        nodes = (
            np.arange(self.__num_nodes)
            if self.__rows is None
            else np.flatnonzero(self.__rows >= 0)
        )
        values[_FunctionSpace._get_dofs(nodes, dpn)] = dofs_values
        return values

    def get_mesh(self) -> "Mesh":
        """Space mesh: the space groups over the nodes, numbered as the DOF rows, so that a DOF vector reshaped (nn, dpn) is its node field (TETRA4, 2 → TETRA10 cells; TETRA10, 1 → TETRA4); built on each call, so it follows the geometry; under MPI this rank's elements, ghosts included."""
        # local: `_mesh` and `_group_elem` import this module at their top
        from ._group_elem import GroupElemFactory
        from ._mesh import Mesh

        # the node coordinates in row order (nn, 3), the nodes no group reaches left out (super-parametric)
        coord = self.coord
        if self.__rows is None:
            coord = coord[: self.__num_nodes]
        else:
            coord = coord[np.flatnonzero(self.__rows >= 0)]
        # the space groups' connects in rows, by element type (ne, npe)
        connects: dict[ElemType, list[_types.IntArray]] = {}
        for space_group in self.__dict_space_group.values():
            rows = self.__get_rows(space_group.connect)
            connects.setdefault(space_group.elem_type, []).append(rows)
        # one group per type: those of one type joined (SEG3 of a QUAD9 and SEG2 -> SEG3 of a TRI3), a cell both hold kept once, in order
        groups = {}
        for elem_type, list_connect in connects.items():
            connect = np.concatenate(list_connect)
            _, first = np.unique(np.sort(connect, axis=1), axis=0, return_index=True)
            groups[elem_type] = GroupElemFactory.create(
                elem_type, connect[np.sort(first)], coord
            )
        return Mesh(list(groups.values()))

    def __get_rows(self, nodes: _types.IntArray) -> _types.IntArray:
        """Position of each node id in the node list."""
        if self.__rows is None:
            return nodes
        rows = self.__rows[nodes]
        assert (rows >= 0).all(), "Some nodes carry no DOF in this space."
        return rows

    def get_assembly(self, group_elem: "_GroupElem", dpn: int) -> _types.IntArray:
        """DOFs of each element (ne, npe*dpn), node-major."""
        return _FunctionSpace._get_dofs(
            self.__get_rows(self.get_connect(group_elem)), dpn
        )

    def get_dofs(
        self,
        nodes: _types.IntArray,
        dpn: int,
        component_indices: list[int] | None = None,
    ) -> _types.IntArray:
        """DOFs of ``nodes`` for ``component_indices`` (all by default), node-major and flat."""
        rows = self.__get_rows(np.asarray(nodes).ravel())
        return _FunctionSpace._get_dofs(rows, dpn, component_indices)

    @staticmethod
    def _get_dof_nodes(
        space_groups: dict["_GroupElem", "_GroupElem"], nn: int
    ) -> _types.IntArray:
        """The nodes carrying a DOF: all but the mesh nodes no space group reaches (TETRA10, 1 → the mid nodes)."""
        num_coords = max(group.num_nodes for group in space_groups.values())
        reached = np.unique(
            np.concatenate([group_elem.nodes for group_elem in space_groups.values()])
        )
        return np.concatenate([reached[reached < nn], np.arange(nn, num_coords)])

    @staticmethod
    def _get_partition(group_elem: "_GroupElem") -> dict:
        """Partition of ``group_elem`` as `_set_partition` takes it, never `is_partitioned`: a loaded group is detached."""
        return {
            "global_elements": (
                None
                if group_elem._element_owners is None
                else group_elem._global_elements
            ),
            "element_owners": group_elem._element_owners,
            "global_nodes": group_elem._global_nodes,
            "node_owners": group_elem._node_owners,
            "rank": group_elem.rank,
        }

    def _get_data(self) -> tuple[int, dict[ElemType, tuple | None]]:
        """What `_from_data` needs to restore the space: ``num_coords``, and per mesh group's elem_type its space group's (elem_type, connect, partition, node tags, element tags), None when the group is its own."""
        return self.num_coords, {
            group_elem.elem_type: (
                None
                if space_group is group_elem
                else (
                    space_group.elem_type,
                    space_group.connect,
                    _FunctionSpace._get_partition(space_group),
                    space_group._dict_nodes_tags,
                    space_group._dict_elements_tags,
                )
            )
            for group_elem, space_group in self.__dict_space_group.items()
        }

    @staticmethod
    def _from_data(
        mesh: "Mesh", data: tuple[int, dict[ElemType, tuple | None]]
    ) -> "_FunctionSpace":
        """Space of ``mesh`` restored from `_get_data`, numbered as it was saved (the serial ids at any rank count); not collective, the mesh may be a rank's piece loaded detached."""
        # local: `_group_elem` imports this module at its top
        from ._group_elem import GroupElemFactory

        num_coords, dict_data = data
        space_groups: dict["_GroupElem", "_GroupElem"] = {}
        for group_elem in mesh._list_group_elem:
            elem_type = group_elem.elem_type
            space_group_data = dict_data[elem_type]
            if space_group_data is None:
                space_groups[group_elem] = group_elem
                continue
            space_elem_type, connect, partition, nodes_tags, elements_tags = (
                space_group_data
            )
            space_group = GroupElemFactory.create(
                space_elem_type, connect, np.zeros((num_coords, 3))
            )
            space_group._set_partition(**partition)
            for tag, nodes in nodes_tags.items():
                space_group.set_tag(nodes, tag, elements_tags.get(tag))
            space_groups[group_elem] = space_group
        dof_nodes = _FunctionSpace._get_dof_nodes(space_groups, mesh.num_nodes)
        space = _FunctionSpace(dof_nodes, space_groups)
        space._update_coord()
        return space

    @staticmethod
    def _get_dofs(
        nodes: _types.IntArray,
        dpn: int,
        component_indices: list[int] | None = None,
    ) -> _types.IntArray:
        """DOFs ``node * dpn + d`` of each node, side by side (d = index in `get_field_components()`, x = 0, y = 1): nodes [7, 9] at dpn = 2 give [14, 15, 18, 19]; a (ne, npe) connect gives (ne, npe*len(component_indices))."""
        nodes = np.asarray(nodes, dtype=np.int64)
        d = (
            np.arange(dpn)
            if component_indices is None
            else np.asarray(component_indices)
        )
        dofs = nodes[..., None] * dpn + d.astype(np.int64)
        # explicit width: an empty (0, npe) connect must keep its columns
        return dofs.reshape(*nodes.shape[:-1], nodes.shape[-1] * d.size)

    @staticmethod
    def _get_rows(
        assembly_e: _types.IntArray, ncols: int | None = None
    ) -> _types.IntArray:
        """Row of each local matrix entry from the row DOFs (ne, nrows), `ncols` columns wide (square by default)."""
        ne, nrows = assembly_e.shape
        ncols = nrows if ncols is None else ncols
        return np.repeat(assembly_e, ncols).reshape((ne, nrows * ncols))

    @staticmethod
    def _get_columns(
        assembly_e: _types.IntArray, nrows: int | None = None
    ) -> _types.IntArray:
        """Column of each local matrix entry from the column DOFs (ne, ncols), `nrows` rows tall (square by default)."""
        ne, ncols = assembly_e.shape
        nrows = ncols if nrows is None else nrows
        return np.repeat(assembly_e, nrows, axis=0).reshape((ne, nrows * ncols))

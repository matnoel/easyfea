# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Where the dofs of problem types sit end to end in one system, and which rank owns each."""

from typing import TYPE_CHECKING, Callable

import numpy as np

from ...fem._function_space import _FunctionSpace
from ...utilities import _types
from ...utilities import mpi

if TYPE_CHECKING:
    from ...fem import _GroupElem
    from .._simu import _Simu


def _get_field_size(simu: "_Simu", field_name: str) -> int:
    """Number of dofs of one problem type."""
    return simu._get_function_space(field_name).num_nodes * simu.get_num_dofs_per_node(
        field_name
    )


class DofLayout:
    """The dofs of `field_names` end to end: sizes, slices, element dofs, owners and global ids."""

    def __init__(self, simu: "_Simu", field_names: tuple[str, ...]) -> None:
        self.field_names = field_names
        self.blocks: dict[str, tuple[_FunctionSpace, int, int]] = {}
        """`{field_name: (space, dpn, offset)}`"""
        self.slices: dict[str, slice] = {}
        offset = 0
        for field_name in field_names:
            space = simu._get_function_space(field_name)
            dpn = simu.get_num_dofs_per_node(field_name)
            self.blocks[field_name] = (space, dpn, offset)
            self.slices[field_name] = slice(offset, offset + space.num_nodes * dpn)
            offset += space.num_nodes * dpn
        self.num_dofs = offset
        """number of dofs"""

    def get_dofs(self, field_name: str, group: "_GroupElem") -> _types.IntArray:
        """`field_name`'s dofs on each element of `group`, in the system's vector."""
        space, dpn, offset = self.blocks[field_name]
        return space.get_assembly(group, dpn) + offset

    def concatenate(self, get: Callable[[str], np.ndarray]) -> np.ndarray:
        """`get(field_name)` of each problem type end to end; `get(field_name)` itself for one alone."""
        if len(self.field_names) == 1:
            return get(self.field_names[0])
        return np.concatenate([np.asarray(get(pt)) for pt in self.field_names])

    def concatenate_dofs(self, get: Callable[[str], np.ndarray]) -> np.ndarray:
        """`get(field_name)`'s dof ids of each problem type end to end, shifted to its offset in the system."""
        if len(self.field_names) == 1:
            return get(self.field_names[0])
        return np.concatenate(
            [
                np.asarray(get(pt)).astype(int) + self.blocks[pt][2]
                for pt in self.field_names
            ]
        )

    def get_owners(self) -> tuple[_types.IntArray | None, int]:
        """Owner rank of each dof, None when never partitioned, and this rank."""
        rank = next(iter(self.blocks.values()))[0].rank
        owners = []
        for space, dpn, _ in self.blocks.values():
            dof_owners = space._dof_owners
            if dof_owners is None:
                return None, rank
            owners.append(np.repeat(dof_owners, dpn))
        return np.concatenate(owners), rank

    def get_owned_mask(self) -> _types.BoolArray:
        """Whether this rank owns each dof."""
        owners, rank = self.get_owners()
        is_owned = np.zeros(self.num_dofs, dtype=bool)
        is_owned[mpi._get_owned(owners, rank)] = True
        return is_owned

    def get_global_ids(self) -> _types.IntArray:
        """Global id of each dof, unique over the ranks."""
        global_ids = []
        for f, (space, dpn, _) in enumerate(self.blocks.values()):
            nodes = space.global_nodes[space._dof_nodes].astype(np.int64)
            dofs = nodes[:, None] * dpn + np.arange(dpn)
            global_ids.append((dofs * len(self.field_names) + f).ravel())
        return np.concatenate(global_ids)

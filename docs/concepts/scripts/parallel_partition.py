"""The 3x3-node QUAD4 mesh split over two ranks, one panel per rank.

The pieces are built with ``Mesher._get_meshes(2)`` in one process: the same
gmsh partition that an ``mpirun`` run scatters to its ranks.
"""

import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Polygon

from easyfea import ElemType
from easyfea.fem import Mesher
from easyfea.geoms import Rectangle

mesher = Mesher()
elem_type = ElemType.QUAD4
mesher._create_surfaces(Rectangle((0, 0), (1, 1), 0.5))
mesher._organize_all_surfaces(elem_type, True, 0.5)
mesher._set_physical_groups()
mesher._generate_mesh(2, elem_type)
pieces = mesher._get_meshes(2)

rank_colors = ["#1f77b4", "#ff7f0e"]

# The whole mesh, by global id, from the pieces.
coord_of = {}
elements = {}
for piece in pieces:
    group = piece.get_group_elem(elem_type)
    for global_node, coord in zip(piece.global_nodes, piece.coord):
        coord_of[int(global_node)] = coord[:2]
    connect_global = group._global_nodes[group.connect]
    for global_element, owner, connect in zip(
        group._global_elements, group._element_owners, connect_global
    ):
        elements[int(global_element)] = (int(owner), [int(n) for n in connect])

fig, list_ax = plt.subplots(1, 2, figsize=(8, 3.8), sharex=True, sharey=True)
for rank, (piece, ax) in enumerate(zip(pieces, list_ax)):
    group = piece.get_group_elem(elem_type)
    held_elements = {
        int(global_element): int(owner)
        for global_element, owner in zip(group._global_elements, group._element_owners)
    }
    held_nodes = {
        int(global_node): int(owner)
        for global_node, owner in zip(group._global_nodes, group._node_owners)
    }

    for global_element, (owner, connect) in sorted(elements.items()):
        polygon = Polygon(
            [coord_of[node] for node in connect],
            closed=True,
            facecolor=(
                rank_colors[owner]
                if held_elements.get(global_element) == rank
                else "#cccccc"
                if global_element in held_elements
                else "none"
            ),
            alpha=0.55 if global_element in held_elements else 1.0,
            edgecolor="#333333" if global_element in held_elements else "#999999",
            linewidth=1.2,
            hatch="///"
            if held_elements.get(global_element, rank) != rank
            and global_element in held_elements
            else None,
        )
        ax.add_patch(polygon)
        if global_element in held_elements:
            centroid = sum(coord_of[node] for node in connect) / len(connect)
            ax.text(
                *centroid, str(global_element), ha="center", va="center", fontsize=11
            )

    for global_node, coord in sorted(coord_of.items()):
        if global_node not in held_nodes:
            ax.plot(*coord, "o", color="#bbbbbb", markersize=4, zorder=2)
            continue
        owner = held_nodes[global_node]
        owned = owner == rank
        ax.plot(
            *coord,
            "o",
            color=rank_colors[owner] if owned else "white",
            markeredgecolor=rank_colors[owner] if owned else "#666666",
            markeredgewidth=1.6,
            markersize=11,
            zorder=3,
        )
        ax.annotate(
            str(global_node),
            coord,
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=11,
            zorder=4,
        )

    ax.set_title(f"rank {rank}")
    ax.set_xlim(-0.25, 1.25)
    ax.set_ylim(-0.25, 1.35)
    ax.set_aspect("equal")
    ax.axis("off")

handles = [
    Patch(
        facecolor=rank_colors[0],
        alpha=0.55,
        edgecolor="#333333",
        label="owned by rank 0",
    ),
    Patch(
        facecolor=rank_colors[1],
        alpha=0.55,
        edgecolor="#333333",
        label="owned by rank 1",
    ),
    Patch(
        facecolor="#cccccc",
        alpha=0.55,
        edgecolor="#333333",
        hatch="///",
        label="ghost element",
    ),
]
fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False)
fig.tight_layout(rect=(0, 0.08, 1, 1))
plt.show()

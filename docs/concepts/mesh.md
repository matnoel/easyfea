(concepts-mesh)=

# Mesh

A mesh in {py:class}`~easyfea.fem.Mesh` is a list of
{py:class}`~easyfea.fem._GroupElem`, one per element type (it refuses two groups of
one type), and stores only that.

```{seealso}
- {ref}`howto-create-mesh`
- {ref}`howto-import-mesh`
- {ref}`howto-use-function-spaces`
```

Below, one {py:attr}`~easyfea.fem.ElemType.PRISM18` mesh is drawn as the element
groups it is made of.

```{eval-rst}
.. jupyter-execute:: scripts/mesh_groups.py
   :hide-code:
```

## Element groups

The mesh holds a list of {py:class}`~easyfea.fem._GroupElem`, one per element type. A
mesh can mix element types, for example triangles and quadrangles in 2D, or tetrahedra,
hexahedra and prisms in 3D. Each type is its own group.

One group holds the coordinates of its own nodes, its connectivity, its node tags, its
element tags and its partition data. Partition data is present only on a mesh split
between ranks: the global id and owner rank of each element and each node, and the
rank of the group.

The mesh stores nothing itself. It reaches the data of its groups through its own
properties and methods. {py:attr}`mesh.coord <easyfea.fem.Mesh.coord>` gives the node
coordinates, and {py:attr}`mesh.connect <easyfea.fem.Mesh.connect>` the connectivity of
the main group. {py:attr}`mesh.nodes <easyfea.fem.Mesh.nodes>`,
{py:attr}`mesh.num_nodes <easyfea.fem.Mesh.num_nodes>` and
{py:attr}`mesh.num_elements <easyfea.fem.Mesh.num_elements>` give the mesh nodes and
their counts. {py:meth}`mesh.get_list_group_elem <easyfea.fem.Mesh.get_list_group_elem>`
gives the groups of one dimension, and
{py:meth}`mesh.get_group_elem <easyfea.fem.Mesh.get_group_elem>` the group of one element type.
{py:meth}`mesh.get_nodes_where <easyfea.fem.Mesh.get_nodes_where>` selects nodes by a
condition on their coordinates. {py:meth}`mesh.get_nodes_tags <easyfea.fem.Mesh.get_nodes_tags>`
and {py:meth}`mesh.get_elements_tags <easyfea.fem.Mesh.get_elements_tags>` select nodes and
elements by tag.

## Where the groups come from

Gmsh gives only the coordinates and the connectivity of each group. EasyFEA builds the
groups from that, and sets their tags. The readers in `easyfea.io` do the same from
data read from a file: the groups are built from the coordinates and connectivity in
the file.

## Function spaces

Elements are isoparametric by default: the same shape functions describe the geometry
and the fields. A field can also live on a space of another order than the mesh.
{py:meth}`~easyfea.fem.Mesh._with_function_space` returns a new mesh on which that
field uses the complete Lagrange elements of the chosen order, while the geometry
stays on the mesh groups.

## Element types

{py:class}`~easyfea.fem.ElemType` lists POINT, SEG2, SEG3, SEG4, SEG5, TRI3, TRI6,
TRI10, TRI15, QUAD4, QUAD8, QUAD9, TETRA4, TETRA10, HEXA8, HEXA20, HEXA27, PRISM6,
PRISM15 and PRISM18.

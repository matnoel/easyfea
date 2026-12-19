(concepts-mesh)=

# Mesh

A mesh in {py:class}`~easyfea.fem.Mesh` is a `{ElemType: _GroupElem}` dict and stores
only that.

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

The dict holds one {py:class}`~easyfea.fem._GroupElem` per element type, in every
dimension: a 3D mesh also carries its faces, its edges and its points. A mesh can mix
element types, for example triangles and quadrangles in 2D, or tetrahedra, hexahedra
and prisms in 3D. Each type is its own group.

One group holds the coordinates of its own nodes, its connectivity, its node tags, its
element tags and its partition data. Partition data is present only on a mesh split
between ranks: the global id and owner rank of each element and each node, and the
rank of the group.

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

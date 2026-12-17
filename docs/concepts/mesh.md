(concepts-mesh)=

# The mesh

A {py:class}`~easyfea.fem.Mesh` is the domain cut into elements, and nothing more: it
knows no physics. Below, one {py:attr}`~easyfea.fem.ElemType.PRISM18` mesh is drawn as the groups it is made of.

```{eval-rst}
.. jupyter-execute:: scripts/mesh_groups.py
   :hide-code:
```

## A mesh is its element groups

A {py:class}`~easyfea.fem.Mesh` holds one {py:class}`~easyfea.fem._GroupElem` per
element type, in every dimension: a 3D mesh also carries its faces, its edges and its
points.

A mesh can mix element types: triangles and quadrangles in 2D; tetrahedra, hexahedra
and prisms in 3D. Each type is its own group, so a dimension can have several groups:
the faces of the {py:attr}`~easyfea.fem.ElemType.PRISM18` mesh above are both {py:attr}`~easyfea.fem.ElemType.TRI6` triangles and {py:attr}`~easyfea.fem.ElemType.QUAD9` quadrangles.
Pyramids are not supported, so tetrahedra and hexahedra never share a face: a layer of
prisms joins them.

Each group holds its connectivity, its node coordinates, its tags, its shape functions
and its Jacobians. The mesh itself stores nothing: it only gathers its groups.

## Element types

The {py:class}`~easyfea.fem.ElemType` families are:

- Lagrange: {py:attr}`~easyfea.fem.ElemType.SEG2`, {py:attr}`~easyfea.fem.ElemType.SEG3`, {py:attr}`~easyfea.fem.ElemType.SEG4`, {py:attr}`~easyfea.fem.ElemType.SEG5`, {py:attr}`~easyfea.fem.ElemType.TRI3`, {py:attr}`~easyfea.fem.ElemType.TRI6`, {py:attr}`~easyfea.fem.ElemType.TRI10`, {py:attr}`~easyfea.fem.ElemType.TRI15`, {py:attr}`~easyfea.fem.ElemType.QUAD4`, {py:attr}`~easyfea.fem.ElemType.QUAD9`, {py:attr}`~easyfea.fem.ElemType.TETRA4`, {py:attr}`~easyfea.fem.ElemType.TETRA10`, {py:attr}`~easyfea.fem.ElemType.HEXA8`, {py:attr}`~easyfea.fem.ElemType.HEXA27`, {py:attr}`~easyfea.fem.ElemType.PRISM6` and {py:attr}`~easyfea.fem.ElemType.PRISM18`.
- Serendipity: {py:attr}`~easyfea.fem.ElemType.QUAD8`, {py:attr}`~easyfea.fem.ElemType.HEXA20` and {py:attr}`~easyfea.fem.ElemType.PRISM15`.

Elements are isoparametric by default: the same shape functions describe the geometry
and the fields. A field can also use another order than the mesh.

## Groups say *where*

Boundary conditions, loads and results are applied to nodes or elements selected on
these groups. A load lands on the right groups on its own: in 3D,
{py:meth}`~easyfea.simulations._Simu.add_surface_load` integrates over every face group
that holds the selected nodes, the {py:attr}`~easyfea.fem.ElemType.TRI6` and the {py:attr}`~easyfea.fem.ElemType.QUAD9` faces alike.

```{seealso}
- {ref}`howto-create-mesh` and {ref}`howto-import-mesh`
- {ref}`howto-select-nodes-and-elements` and {ref}`howto-tag-mesh`
- {ref}`howto-use-function-spaces`
```

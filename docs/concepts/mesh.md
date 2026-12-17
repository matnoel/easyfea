(concepts-mesh)=

# The mesh

A {py:class}`~easyfea.fem.Mesh` is the domain cut into elements, and nothing more: it
knows no physics. Below, one PRISM18 mesh is drawn as the groups it is made of.

```{eval-rst}
.. pyvista-plot:: concepts/scripts/mesh_groups.py
   :include-source: false
   :force_static:
```

````{dropdown} Source of the figure
```{literalinclude} scripts/mesh_groups.py
:language: python
```
````

## A mesh is its element groups

A {py:class}`~easyfea.fem.Mesh` holds one {py:class}`~easyfea.fem._GroupElem` per
element type, in every dimension: a 3D mesh also carries its faces, its edges and its
points.

A mesh can mix element types: triangles and quadrangles in 2D; tetrahedra, hexahedra
and prisms in 3D. Each type is its own group, so a dimension can have several groups:
the faces of the PRISM18 mesh above are both TRI6 triangles and QUAD9 quadrangles.
Pyramids are not supported, so tetrahedra and hexahedra never share a face: a layer of
prisms joins them.

Each group holds its connectivity, its node coordinates, its tags, its shape functions
and its Jacobians. The mesh itself stores nothing: it only gathers its groups.

## Element types

The {py:class}`~easyfea.fem.ElemType` families are:

- Lagrange: `SEG2` to `SEG5`, `TRI3` to `TRI15`, `QUAD4` and `QUAD9`, `TETRA4` and
  `TETRA10`, `HEXA8` and `HEXA27`, `PRISM6` and `PRISM18`.
- Serendipity: `QUAD8`, `HEXA20` and `PRISM15`.

Elements are isoparametric by default: the same shape functions describe the geometry
and the fields. A field can also use another order than the mesh.

## Groups say *where*

Boundary conditions, loads and results are applied to nodes or elements selected on
these groups. A load lands on the right groups on its own: in 3D,
{py:meth}`~easyfea.simulations._Simu.add_surface_load` integrates over every face group
that holds the selected nodes, the TRI6 and the QUAD9 faces alike.

```{seealso}
- {ref}`howto-create-mesh` and {ref}`howto-import-mesh`
- {ref}`howto-select-nodes-and-elements` and {ref}`howto-tag-mesh`
- {ref}`howto-use-function-spaces`
```

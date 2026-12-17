(concepts-mesh)=

# The mesh in EasyFEA

What a {py:class}`~easyfea.fem.Mesh` holds and how to get one: the first step of every EasyFEA script (see {ref}`concepts`).

## What is a mesh in EasyFEA?

A {py:class}`~easyfea.fem.Mesh` object in EasyFEA represents a collection of elements
used to define the geometry and structure for finite element analysis. It contains
multiple {py:class}`~easyfea.fem._GroupElem` instances, which are groups of
{py:class}`~easyfea.fem.ElemType` that collectively define the spatial discretization of
the domain for numerical simulations.

For example, a {py:class}`~easyfea.fem.elems.HEXA8` mesh includes the following element
types:

- {py:class}`~easyfea.fem.elems.POINT` (0D element)
- {py:class}`~easyfea.fem.elems.SEG2` (1D element)
- {py:class}`~easyfea.fem.elems.QUAD4` (2D element)
- {py:class}`~easyfea.fem.elems.HEXA8` (3D element)

All implemented element types, along with their corresponding shape functions and
derivatives, are defined in the {py:mod}`easyfea.fem.elems` module and were defined in
{ref}`examples-meshes-shape-functions`. The quadrature point quadratures are implemented
in the {py:class}`~easyfea.fem.Quadrature` class.

______________________________________________________________________

## Creating or importing a Mesh

To construct a {py:class}`~easyfea.fem.Mesh` using the {py:class}`~easyfea.fem.Mesher`,
you must first create {py:class}`~easyfea.geoms._Geom` objects (see {ref}`the geometries <concepts-geoms>` for
some examples). The {py:class}`~easyfea.fem.Mesher` class serves as an interface to
[Gmsh](https://gmsh.info/), a powerful meshing tool, and includes the following primary
functions for mesh generation:

- {py:meth}`~easyfea.fem.Mesher.create_mesh_2d`: Generates a 2D mesh.
- {py:meth}`~easyfea.fem.Mesher.create_mesh_extrusion`: Creates a mesh by extruding a 2D
  shape.
- {py:meth}`~easyfea.fem.Mesher.create_mesh_revolution`: Generates a mesh by revolving a
  2D shape around an axis.
- {py:meth}`~easyfea.fem.Mesher.create_mesh_from_part`: Imports a CAD part (e.g., .stp)
  to create a mesh.
- {py:meth}`~easyfea.fem.Mesher.create_mesh_from_file`: Imports an existing Gmsh mesh.

Other formats are read by {py:mod}`easyfea.io` (see {ref}`what io is <concepts-io>`).

```{seealso}
- {ref}`howto-create-geom`
- {ref}`howto-create-mesh`
- {ref}`howto-import-mesh`
- {ref}`easyfea-examples-meshes` examples
```

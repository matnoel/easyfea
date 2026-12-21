(howto-import-mesh)=

# Import a mesh

Import a mesh to load a {py:class}`~easyfea.fem.Mesh` from a file or a PyVista grid
instead of creating one with {py:class}`~easyfea.fem.Mesher`. The loaders live in
{py:class}`~easyfea.fem.Mesher` and in {py:mod}`easyfea.io`, one module per format.

```{seealso}
- {ref}`Create a mesh <howto-create-mesh>`
- {ref}`Export a mesh <howto-export-mesh>`
- {ref}`Tag a mesh <howto-tag-mesh>` to name the nodes and elements of an imported mesh
```

Each imported mesh is an ordinary {py:class}`~easyfea.fem.Mesh`, so it works in any
simulation ({py:class}`~easyfea.simulations._Simu`).

```python
from easyfea import io

mesh = io.gmsh.load_mesh("path/to/mesh.msh")
```

______________________________________________________________________

## From a CAD file

{py:meth}`~easyfea.fem.Mesher.create_mesh_from_part` meshes a `.stp` or `.igs` file
directly. It only makes triangles ({py:attr}`~easyfea.fem.ElemType.TRI3`) in 2D and
tetrahedra ({py:attr}`~easyfea.fem.ElemType.TETRA4`) in 3D.

```python
from easyfea.fem import Mesher

mesher = Mesher()
mesh = mesher.create_mesh_from_part("part.stp", dim=3, mesh_size=5.0)
```

`refine_geoms` refines the mesh locally. It takes a
{py:class}`~easyfea.geoms.Rectangle`, a {py:class}`~easyfea.geoms.Circle` or the path of
a `.pos` file of target sizes, written by
{py:meth}`~easyfea.fem.Mesher.create_pos_file`. A rotated
{py:class}`~easyfea.geoms.Rectangle` is refused.

```python
import numpy as np

sizes = mesher.create_pos_file(coord, np.full(len(coord), 1.0), folder)
mesh = mesher.create_mesh_from_part("part.stp", dim=3, mesh_size=5.0, refine_geoms=[sizes])
```

______________________________________________________________________

## From a Gmsh, Medit or Ensight file

{py:func}`io.gmsh.load_mesh <easyfea.io.gmsh.load_mesh>`,
{py:func}`io.medit.load_mesh <easyfea.io.medit.load_mesh>` and
{py:func}`io.ensight.load_mesh <easyfea.io.ensight.load_mesh>` load their format. The
`io` modules need the `io` extra (`pip install easyfea[io]`).

To load a Gmsh file from the Gmsh API instead, use
{py:meth}`~easyfea.fem.Mesher.create_mesh_from_file`. Its `coef` scales the node
coordinates, for example from metres to millimetres. `set_physical_groups_from_entities`
makes a physical group from each Gmsh entity.

After loading, {py:func}`viz.matplotlib.plot_tags <easyfea.viz.matplotlib.plot_tags>`
shows the available tags.

______________________________________________________________________

## From PyVista

{py:func}`~easyfea.io.pyvista.pyvista_to_easyfea` converts a PyVista `UnstructuredGrid`
or `MultiBlock`.

```python
import pyvista as pv
from easyfea import io

pv_mesh = pv.read("path/to/mesh.vtk")
mesh = io.pyvista.pyvista_to_easyfea(pv_mesh)
```

______________________________________________________________________

## From a format `io` does not read

A format that `io` does not read can go through meshio. Read it with `meshio.read`, then
convert with the protected helper `easyfea.io._meshio._meshio_to_easyfea`. The helpers
are not exported, so they can change between versions.

```python
import meshio
from easyfea.io._meshio import _meshio_to_easyfea

meshio_mesh = meshio.read("path/to/mesh.vtu")
mesh = _meshio_to_easyfea(meshio_mesh)
```

The reverse helper is `easyfea.io._meshio._easyfea_to_meshio`, which returns a meshio
mesh.

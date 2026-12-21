(howto-export-mesh)=

# Export a mesh

Export a mesh to write an EasyFEA {py:class}`~easyfea.fem.Mesh` to a file of another
tool. Each {py:mod}`easyfea.io` module has a `save_mesh(mesh, folder, name)` function,
and {py:func}`easyfea.io.pyvista.easyfea_to_pyvista` gives a PyVista grid.

```{seealso}
- {ref}`Import a mesh <howto-import-mesh>`, the reverse operation
- {ref}`Merge meshes <howto-merge-meshes>`
```

```python
from easyfea import ElemType, io
from easyfea.geoms import Rectangle

mesh_size = 0.5
domain = Rectangle((0, 0), (2, 1), mesh_size=mesh_size)
mesh = domain.create_mesh_2d([], ElemType.TRI3)

io.gmsh.save_mesh(mesh, folder="output", name="mesh")
```

## Other formats

{py:func}`~easyfea.io.medit.save_mesh` writes a Medit `.mesh` file and {py:func}`~easyfea.io.ensight.save_mesh` an Ensight
`.geo` file, with the same arguments. {py:func}`~easyfea.io.gltf.save_mesh` and {py:func}`~easyfea.io.usd.save_mesh` take
the same arguments too.

## To PyVista

{py:func}`~easyfea.io.pyvista.easyfea_to_pyvista` returns a PyVista `UnstructuredGrid` for plotting or
further processing in PyVista.

```python
from easyfea import io

pv_mesh = io.pyvista.easyfea_to_pyvista(mesh)
```

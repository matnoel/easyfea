(io)=

# io

The {py:mod}`easyfea.io` module reads and writes meshes and simulations. It has one
module per format family, read as `io.gmsh.load_mesh(...)`:

- {py:mod}`~easyfea.io.gmsh`, {py:mod}`~easyfea.io.medit`, {py:mod}`~easyfea.io.ensight`
  and {py:mod}`~easyfea.io.pyvista` read meshes.
- {py:mod}`~easyfea.io.paraview` and {py:mod}`~easyfea.io.vizir` write results for
  ParaView and Vizir.
- {py:mod}`~easyfea.io.usd` and {py:mod}`~easyfea.io.gltf` export scenes.

```{seealso}
- {ref}`howto-import-mesh`
- {ref}`howto-get-results`
```

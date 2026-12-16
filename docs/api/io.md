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
- {ref}`howto-postprocess`
```

## io API

```{eval-rst}
.. automodule:: easyfea.io.gmsh
.. automodule:: easyfea.io.medit
.. automodule:: easyfea.io.ensight
.. automodule:: easyfea.io.pyvista
.. automodule:: easyfea.io.paraview
.. automodule:: easyfea.io.vizir
.. automodule:: easyfea.io.usd
.. automodule:: easyfea.io.gltf
```

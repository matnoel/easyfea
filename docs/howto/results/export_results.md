(howto-export-results)=

# Export results

Export results to ParaView, Vizir, glTF or USD.

## Export to ParaView

{py:func}`~easyfea.io.paraview.save_simu` generates a `.pvd` timeline and `.vtu` files
that ParaView reads directly:

```python
from easyfea import io

io.paraview.save_simu(simu, folder_save, num_samples=200)
```

`num_samples` is the maximum number of iterations exported: EasyFEA selects up to
`num_samples` equally-spaced snapshots from the full iteration history. Open the
resulting `Paraview/simulation.pvd` file in ParaView to browse the timeline.

```{seealso}
Parallel ParaView export across MPI ranks: {ref}`howto-run-with-mpi`.
```

______________________________________________________________________

## Export to Vizir

{py:func}`~easyfea.io.vizir.save_simu` exports results to the
[Vizir](https://pyamg.saclay.inria.fr/vizir4.html) format, a high-order FEM
visualization tool developed by INRIA:

```python
from easyfea import io

command = io.vizir.save_simu(simu, folder_save, results=["uy", "Svm"], types=[1, 1])
print(command)  # prints the vizir command to run for visualization
```

______________________________________________________________________

## Export to glTF (web / interactive gallery)

{py:func}`~easyfea.io.gltf.save_simu` exports results as a
[glTF](https://www.khronos.org/gltf/) file for use in web-based 3D viewers. This is the
format used to generate the interactive {doc}`../../gallery/index` — each model
displayed there was exported with this function.

```python
from easyfea import io

io.gltf.save_simu(simu, folder_save, results=["uy", "Svm"])
```

To export a mesh without simulation results, use {py:func}`~easyfea.io.gltf.save_mesh`.
It also accepts optional displacement matrices and nodal value arrays for custom
animations:

```python
io.gltf.save_mesh(mesh, folder_save)
```

______________________________________________________________________

## Export to USD (Pixar Universal Scene Description)

{py:func}`~easyfea.io.usd.save_simu` exports to the [USD](https://openusd.org) format,
compatible with Omniverse, USD Composer, and other DCC tools:

```python
from easyfea import io

io.usd.save_simu(simu, folder_save, results=["uy", "Svm"])
```

```{seealso}
- [Save and reload a simulation](save_and_reload_simu.md)
```

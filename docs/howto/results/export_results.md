(howto-export-results)=

# Export results

Write the results of a simulation to files for ParaView, Vizir, glTF, USD or Gmsh. Each
format is a module of {py:mod}`easyfea.io`, and each module has its own
`save_simu(simu, folder)`.

```{seealso}
- {ref}`howto-plot-results` to draw results on screen
- {ref}`howto-save-and-reload-simu` to save the whole simulation
- {ref}`howto-export-mesh` to export a mesh without results
- {ref}`howto-run-with-mpi` for a ParaView export across MPI ranks
```

______________________________________________________________________

## Export to ParaView

{py:func}`io.paraview.save_simu <easyfea.io.paraview.save_simu>` writes a `.pvd`
timeline and `.vtu` files. It returns the path of the `.pvd` file, which you open in
ParaView to browse the timeline. `results` names the fields to write, and `num_samples`
caps the number of iterations: EasyFEA takes that many equally spaced snapshots from the
saved iterations.

```python
from easyfea import io

pvd_path = io.paraview.save_simu(simu, folder, num_samples=200, results=["uy", "Svm"])
```

______________________________________________________________________

## Other formats

{py:func}`io.vizir.save_simu <easyfea.io.vizir.save_simu>` writes the
[Vizir](https://pyamg.saclay.inria.fr/vizir4.html) files and returns the command that
displays them, {py:func}`io.gltf.save_simu <easyfea.io.gltf.save_simu>` and
{py:func}`io.usd.save_simu <easyfea.io.usd.save_simu>` write glTF and USD for web and 3D
tools (the {doc}`../../gallery/index` is made with glTF), and
{py:func}`io.gmsh.save_simu <easyfea.io.gmsh.save_simu>` writes Gmsh files.

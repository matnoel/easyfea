(howto-plot-results)=

# Plot results

Plot result fields, meshes and boundary conditions with matplotlib or PyVista.

## Plot with matplotlib (`viz.matplotlib`)

{py:mod}`~easyfea.viz.matplotlib` uses matplotlib and is the primary tool for 2D and 3D
result visualization.

### Plot a scalar field

{py:func}`~easyfea.viz.matplotlib.plot` plots any result field on the mesh:

```python
from easyfea import viz

viz.matplotlib.plot(simu, "uy")
viz.matplotlib.plot(simu, "Svm", plot_mesh=True, num_colors=11)
```

{py:mod}`~easyfea.viz.matplotlib` and {py:mod}`~easyfea.viz.pyvista` share their
function names and options, so a call switches viewer by changing the module. The shared
options:

| Group      | Options                                                                                         |
| ---------- | ----------------------------------------------------------------------------------------------- |
| Object     | `deform_factor` (`0` = undeformed)                                                              |
| Field      | `result`, `coef` (e.g. unit conversion), `at_nodes` (`False` for element-constant)              |
| Colorbar   | `cmap`, `num_colors`, `clim=(min, max)`, `colorbar_title`, `plot_colorbar`, `vertical_colorbar` |
| Style      | `color`, `edgecolor`, `linewidth`, `alpha`, `plot_mesh`, `plot_nodes`, `node_size`              |
| Annotation | `title`, `label`, `show_id`, `show_grid`, `plot_legend`, `bounds=(xmin, xmax, ..., zmax)`       |

The view covers everything drawn in the figure; `bounds` fixes it instead. Draw into an
existing figure with `ax=` (`viz.matplotlib`) or `plotter=` (`viz.pyvista`). Other
keywords go to the backend's draw call, except its own spelling of a shared option
(`lw`, `line_width`, ...), which raises `ValueError`. `viz.matplotlib.plot` also saves
the figure with `folder` / `filename`.

### Plot the mesh

{py:func}`~easyfea.viz.matplotlib.plot_mesh` plots the mesh:

```python
viz.matplotlib.plot_mesh(simu)                   # current state
viz.matplotlib.plot_mesh(simu, deform_factor=10)  # amplified deformation
viz.matplotlib.plot_mesh(mesh)                   # mesh object directly
```

### Plot boundary conditions

{py:func}`~easyfea.viz.matplotlib.plot_boundary_conditions` visualizes the applied loads
and constraints:

```python
viz.matplotlib.plot_boundary_conditions(simu)
```

### Plot tags

{py:func}`~easyfea.viz.matplotlib.plot_tags` shows the physical groups and tags defined
on the mesh:

```python
viz.matplotlib.plot_tags(mesh)
```

### Plot energy and iteration history

```python
viz.matplotlib.plot_energy(simu, folder=folder_save)
viz.matplotlib.plot_iter_summary(simu, folder=folder_save)
```

### Save a figure

{py:func}`~easyfea.viz.matplotlib.save_fig` saves the current matplotlib figure to disk:

```python
viz.matplotlib.save_fig(folder_save, "my_figure")
```

______________________________________________________________________

## Interactive 3D visualization (PyVista)

{py:mod}`~easyfea.viz.pyvista` provides interactive 3D rendering powered by
[PyVista](https://pyvista.org).

{py:func}`~easyfea.viz.pyvista.plot` renders a result field in an interactive window:

```python
from easyfea import viz

viz.pyvista.plot(simu, "uy")
viz.pyvista.plot(simu, "Svm", plot_mesh=True, clim=(0, 500))
viz.pyvista.plot_mesh(simu)
viz.pyvista.plot_boundary_conditions(simu)
viz.pyvista.plot_tags(simu)
```

```{seealso}
- [Animate results](animate_results.md)
- [Export results](export_results.md)
```

(howto-plot-results)=

# Plot results

Plot a result field on the mesh with
{py:func}`viz.matplotlib.plot <easyfea.viz.matplotlib.plot>` or
{py:func}`viz.pyvista.plot <easyfea.viz.pyvista.plot>`, and animate it. The two viewers
are {py:mod}`~easyfea.viz.matplotlib` and {py:mod}`~easyfea.viz.pyvista`, and they share
their function names.

```{seealso}
- {ref}`howto-get-results` to read the values a plot shows
- {ref}`howto-iterate-a-simulation` to plot each saved step
- {ref}`howto-export-results` to write results for ParaView or glTF
```

______________________________________________________________________

## Plot a field on a mesh alone

A viewer takes a mesh as `obj`, so no simulation is needed. Pass a NumPy array as
`result`: here a function of the node coordinates is drawn on a mesh:

```{eval-rst}
.. jupyter-execute::

    import numpy as np
    from easyfea import ElemType, viz
    from easyfea.geoms import Rectangle

    mesh_size = 1 / 8
    domain = Rectangle((0, 0), (2, 1), mesh_size=mesh_size)
    mesh = domain.create_mesh_2d([], ElemType.QUAD4, is_organised=True)

    x, y, _ = mesh.coord.T
    field = np.sin(np.pi * x) * np.cos(np.pi * y)

    viz.matplotlib.plot(mesh, field)
```

`result` takes one value per node, shape `(nn,)`, or one value per element, shape
`(ne,)`. `at_nodes` says which one it is: element values are converted to nodal values
by default, and with `at_nodes=False` nodal values are averaged on each element. An
array of shape `(ne, nq)`, one value per quadrature point, is averaged over its points.
Any other size raises an exception, and a name such as `"uy"` needs a simulation.

PyVista takes the same mesh and array:

```python
viz.pyvista.plot(mesh, field)
```

______________________________________________________________________

## Plot a field

Here the same clamped plate is plotted with its vertical displacement:

```{eval-rst}
.. jupyter-execute::

    from easyfea import ElemType, models, simulations, viz
    from easyfea.geoms import Rectangle

    L, H = 2.0, 1.0
    mesh_size = 1 / 4
    domain = Rectangle((0, 0), (L, H), mesh_size=mesh_size)
    mesh = domain.create_mesh_2d([], ElemType.QUAD4, is_organised=True)
    material = models.mechanics.elastic.Isotropic(E=210000, v=0.3)
    simu = simulations.mechanics.Elastic(mesh, material)

    nodes_x0 = mesh.get_nodes_where(lambda x, y, z: x == 0)
    nodes_xl = mesh.get_nodes_where(lambda x, y, z: x == L)
    simu.add_dirichlet(nodes_x0, [0, 0], ["x", "y"])
    simu.add_line_load(nodes_xl, [-100 / H], ["y"])
    _ = simu.solve()

    viz.matplotlib.plot(simu, "uy", deform_factor=1)
```

`plot_mesh=True` draws the element edges over the field. Here on the deformed plate,
with the nodes too:

```{eval-rst}
.. jupyter-execute::

    viz.matplotlib.plot(simu, "uy", deform_factor=1, plot_mesh=True, plot_nodes=True)
```

{ref}`sphx_glr_examples_custom_poisson2.py` uses `plot_mesh=True` on a custom simulation.

The viewers take the same options for the field, the colors, the style and the
annotations. `result` picks the field, `coef` scales it, and `at_nodes=False` plots
element values. `cmap`, `num_colors`, `clim`, `colorbar_title`, `plot_colorbar` and
`vertical_colorbar` set the colorbar. `color`, `edgecolor`, `linewidth`, `alpha`,
`plot_mesh`, `plot_nodes` and `node_size` set the style. `title`, `label`, `show_grid`
and `bounds` annotate and frame the figure.

Each viewer also takes its own options. matplotlib takes `ax` to draw in an existing
axes, and `folder` and `filename` to save the figure. PyVista takes `plotter` to draw in
an existing scene, and `camera_position`, `clip_axis`, `clip_center`, `style` and
`scalar_bar_kwargs`.

```{warning}
- **Use `linewidth`, not `lw`.** EasyFEA raises a `ValueError` on the matplotlib spelling.
```

______________________________________________________________________

## Plot the mesh, the boundary conditions and the tags

```python
viz.matplotlib.plot_mesh(simu)                    # current state
viz.matplotlib.plot_mesh(simu, deform_factor=10)  # amplified deformation
viz.matplotlib.plot_boundary_conditions(simu)
viz.matplotlib.plot_tags(mesh)
```

______________________________________________________________________

## Plot the energy and the iterations

These two are matplotlib only, and both take `folder`:

```python
viz.matplotlib.plot_energy(simu, folder=folder)
viz.matplotlib.plot_iter_summary(simu, folder=folder)
```

______________________________________________________________________

## Save a figure

{py:func}`viz.matplotlib.save_fig <easyfea.viz.matplotlib.save_fig>` saves the current
figure as a PDF. `extension` changes the format:

```python
viz.matplotlib.save_fig(folder, "my_figure")
```

______________________________________________________________________

## Interactive 3D view (PyVista)

{py:mod}`~easyfea.viz.pyvista` opens an interactive window with
[PyVista](https://pyvista.org):

```python
viz.pyvista.plot(simu, "uy")
viz.pyvista.plot(simu, "Svm", plot_mesh=True, clim=(0, 500))
viz.pyvista.plot_mesh(simu)
viz.pyvista.plot_boundary_conditions(simu)
viz.pyvista.plot_tags(simu)
```

______________________________________________________________________

## Animate a result

{py:func}`viz.matplotlib.create_movie_simu <easyfea.viz.matplotlib.create_movie_simu>`
draws a result at each saved iteration and writes a GIF or a movie to `folder`.
`num_samples` caps the number of frames, 200 by default. The PyVista function has the
same arguments:

```python
viz.matplotlib.create_movie_simu(simu, "uy", folder=folder, filename="animation.gif")
viz.pyvista.create_movie_simu(simu, "uy", folder=folder, filename="animation.gif")
```

For your own frames,
{py:func}`viz.matplotlib.create_movie_func <easyfea.viz.matplotlib.create_movie_func>`
and {py:func}`viz.pyvista.create_movie_func <easyfea.viz.pyvista.create_movie_func>`
call your function once per frame with the frame index `i`. They differ in what the
function gets:

- matplotlib calls `func(fig, i)`. The figure is not cleared between frames, so the
  function clears it. `dpi` (200 by default) and `show` are also arguments.
- PyVista calls `func(plotter, i)`. EasyFEA clears the plotter before each frame and
  keeps the view of the first frame for the others.

The frames are the saved iterations. `simu._get_sampled_iterations(20)` is a protected
helper: it returns at most 20 saved iterations, evenly spread, the first and last
included.

```python
iterations = simu._get_sampled_iterations(20)

def func(fig, i):
    simu.set_iter(iterations[i])
    fig.clear()
    viz.matplotlib.plot(simu, "uy", ax=fig.add_subplot(111))

viz.matplotlib.create_movie_func(func, iterations.size, folder, "animation.gif")
```

```python
def func(plotter, i):
    simu.set_iter(iterations[i])
    viz.pyvista.plot(simu, "uy", plotter=plotter)

viz.pyvista.create_movie_func(func, iterations.size, folder, "animation.gif")
```

`examples/mechanics/elastic/elas7.py` animates a result, and
`examples/mechanics/contact/contact1.py` animates its own frames.

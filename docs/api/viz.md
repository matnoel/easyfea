(viz)=

# Viz

Once `simu.solve()` has run, {py:mod}`easyfea.viz` draws the results. It has two
viewers, imported as `from easyfea import viz`:

- {py:mod}`~easyfea.viz.matplotlib`: 2D figures, `viz.matplotlib.plot(...)`.
- {py:mod}`~easyfea.viz.pyvista`: interactive 3D scenes and movies,
  `viz.pyvista.plot(...)`.

```{seealso}
- {ref}`howto-postprocess`
- {ref}`easyfea-examples-meshes` examples
```

## Viz API

```{eval-rst}
.. automodule:: easyfea.viz.matplotlib
.. automodule:: easyfea.viz.pyvista
```

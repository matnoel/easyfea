(howto-get-results)=

# Get simulation results

Query the result fields a simulation offers and read their values as NumPy arrays.

**Post-processing** tools visualize and export simulation results. The viewers live in
{py:mod}`easyfea.viz`: {py:mod}`~easyfea.viz.matplotlib` for static matplotlib figures
and {py:mod}`~easyfea.viz.pyvista` for interactive 3D views. Exports live in
{py:mod}`easyfea.io`: {py:mod}`~easyfea.io.paraview` / {py:mod}`~easyfea.io.vizir` /
{py:mod}`~easyfea.io.gltf` / {py:mod}`~easyfea.io.usd` / {py:mod}`~easyfea.io.gmsh`.

```{eval-rst}
.. autosummary::
    ~easyfea.viz.matplotlib
    ~easyfea.viz.pyvista
    ~easyfea.io.paraview
    ~easyfea.io.vizir
    ~easyfea.io.usd
    ~easyfea.io.gltf
    ~easyfea.io.gmsh
```

______________________________________________________________________

Each simulation exposes the list of computable result fields via
{py:meth}`~easyfea.simulations._Simu.get_results_available`:

```python
print(simu.get_results_available())
# e.g. ['ux', 'uy', 'uz', 'displacement_norm', 'Exx', 'Eyy', 'Sxx', 'Syy', 'Svm', ...]
```

In 2D, strains and stresses are 6-component states: `Szz`, `Ezz`, `Svm`, `Evm` and the
whole tensors (`xx, yy, zz, yz, xz, xy`) include the out-of-plane part. Where the model
leaves zz undefined (a 2D-only stiffness under plane strain, some phase-field splits),
zz, vm and the whole tensor are not offered.

A scalar or vector field can then be retrieved as a NumPy array via
{py:meth}`~easyfea.simulations._Simu.get_result`:

```python
uy  = simu.get_result("uy")                        # nodal values, shape (nn,)
svm = simu.get_result("Svm", at_nodes=False)     # element values, shape (ne,)
uy0 = simu.get_result("uy", iter=0)                # saved iteration 0, simu left as it is
```

```{seealso}
- {ref}`howto-iterate-a-simulation` to save the iterations `iter=` reads
- [Plot results](plot_results.md)
```

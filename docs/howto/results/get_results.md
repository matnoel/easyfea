(howto-get-results)=

# Get simulation results

Read a result of a solved simulation as a NumPy array with {py:meth}`~easyfea.simulations._Simu.get_result`. The names it accepts come from {py:meth}`~easyfea.simulations._Simu.get_results_available`.

```{seealso}
- {ref}`howto-iterate-a-simulation` to read a saved step with `iter=`
- {ref}`howto-plot-results` to draw a result
- {ref}`howto-export-results` to write results to files
```

______________________________________________________________________

## Read a result

Here a clamped plate gets a load on its right edge. The unknown name is caught to show the error, then the result names and two fields are read:

```{eval-rst}
.. jupyter-execute::

    from easyfea import ElemType, models, simulations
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

    try:
        simu.get_result("nope")
    except ValueError as error:
        print(error)

    print(simu.get_results_available())

    uy = simu.get_result("uy")
    print(uy)
    svm = simu.get_result("Svm", at_nodes=False)
    print(svm)
```

`uy` has one value per node. `at_nodes=False` returns one value per element, which is how `Svm` is read here.

______________________________________________________________________

## Components in 2D

In 2D, strains and stresses are 6-component states: `Szz`, `Ezz`, `Svm`, `Evm` and the whole tensors (`xx, yy, zz, yz, xz, xy`) include the out-of-plane part. Where the model leaves zz undefined (a 2D-only stiffness under plane strain, some phase-field splits), zz, vm and the whole tensor are not offered.

______________________________________________________________________

## Read a saved iteration

`iter=` reads a saved iteration and leaves the simulation where it is:

```python
uy_first = simu.get_result("uy", iter=0)
```

See {ref}`howto-iterate-a-simulation` for how the iterations are saved.

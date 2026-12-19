(howto-iterate-a-simulation)=

# Iterate a simulation

Run a simulation step by step, save each step, and go back to any saved one. The loop is yours, and the methods are on {py:class}`~easyfea.simulations._Simu`.

```{seealso}
- {ref}`howto-add-boundary-conditions` to set the conditions of each step
- {ref}`howto-get-results` to read a saved step with `iter=`
- {ref}`howto-save-and-reload-simu` to save the whole simulation
- {ref}`howto-animate-results` to draw one frame per saved step
```

______________________________________________________________________

## Run a load loop

Each step resets the boundary conditions, sets the ones of the step, solves, and saves the iteration. {py:meth}`~easyfea.simulations._Simu.solve` does not save, so call {py:meth}`~easyfea.simulations._Simu.save_iter` yourself. Here a clamped plate gets three total loads on its right edge, and each step is saved with its load:

```{eval-rst}
.. jupyter-execute::

    import numpy as np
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

    for F in [-100, -200, -300]:
        simu.reset_bc()
        simu.add_dirichlet(nodes_x0, [0, 0], ["x", "y"])
        simu.add_line_load(nodes_xl, [F / H], ["y"])
        _ = simu.solve()
        simu.save_iter({"F": F})

    print(simu.num_iterations)
```

{py:attr}`~easyfea.simulations._Simu.num_iterations` counts the saved iterations. Call {py:meth}`~easyfea.simulations._Simu.reset_bc` at the start of each step: otherwise the loads of the steps add up.

An iteration holds the simulation's own values: its fields, internal variables and external variables. Results such as stresses are computed again when you ask for them.

______________________________________________________________________

## Read and go back to an iteration

`iter=` in {py:meth}`~easyfea.simulations._Simu.get_result` reads a saved iteration and leaves the simulation where it is. {py:meth}`~easyfea.simulations._Simu.set_iter` sets the simulation back to a saved iteration, the last one by default, and returns its entries, including the scalars you saved:

```{eval-rst}
.. jupyter-execute::

    uy_first = simu.get_result("uy", iter=0)
    uy_last = simu.get_result("uy")
    print(uy_first.min(), uy_last.min())

    entries = simu.set_iter(0)
    print(entries["F"])
```

After `set_iter`, every result reads from that iteration.

______________________________________________________________________

## Change the mesh between iterations

Assign a new mesh with `simu.mesh = new_mesh`. It resets the boundary conditions and the state, so set the conditions again before solving. Each saved iteration keeps the mesh it was solved on, and `set_iter` restores that mesh with the iteration:

```python
simu.mesh = new_mesh  # resets the boundary conditions and the state
simu.reset_bc()
simu.add_dirichlet(new_nodes_x0, [0, 0], ["x", "y"])
```

The mesh optimization examples change the mesh at each step, see {ref}`sphx_glr_examples_mechanics_mesh_optimization_mesh_optim1.py`.

______________________________________________________________________

## Save the iterations to disk

The iterations stay in memory. Set {py:attr}`~easyfea.simulations._Simu.folder` to write them to disk: each iteration goes to `Results/results{N}.pickle`, and each mesh to `Meshes/mesh{i}.pickle`.

```python
simu.folder = "path/to/folder"
```

______________________________________________________________________

## Pitfalls

```{warning}
- **{py:meth}`~easyfea.simulations._Simu.solve` does not save.** A step you don't save with {py:meth}`~easyfea.simulations._Simu.save_iter` is lost at the next solve, and `iter=` never reaches it.
- **Only scalars go into the dict.** {py:meth}`~easyfea.simulations._Simu.save_iter` refuses an array; declare it as a field, an internal or an external variable of the simulation instead.
- **{py:meth}`~easyfea.simulations._Simu.set_iter` does not restore the boundary conditions.** A solve after it uses the conditions currently set; call {py:meth}`~easyfea.simulations._Simu.reset_bc` and set the ones you want first.
- **Saving after {py:meth}`~easyfea.simulations._Simu.set_iter` appends.** The new iteration is added after the last one; the iterations after the one you went back to are kept.
```

(howto-save-iterations)=

# Save iterations and go back to one

Save the state of a simulation at each step, read a saved step again, or set the
simulation back to it.

______________________________________________________________________

## Save an iteration

{py:meth}`~easyfea.simulations._Simu.solve` computes a step, and
{py:meth}`~easyfea.simulations._Simu.save_iter` saves it as a new iteration. Pass a dict
to save scalars along with it, such as the load or the time:

```python
for F in [-100, -200, -300]:
    simu.reset_bc()
    simu.add_dirichlet(nodes_x0, [0, 0], ["x", "y"])
    simu.add_surface_load(nodes_xl, [F / h / h], ["y"])
    _ = simu.solve()
    simu.save_iter({"F": F})

print(simu.num_iterations)  # 3
```

{py:attr}`~easyfea.simulations._Simu.num_iterations` counts the saved iterations. An
iteration holds the simulation's own values: its fields, internal variables and external
variables. Results such as stresses are computed again when you ask for them.

The iterations are kept in memory. Set {py:attr}`~easyfea.simulations._Simu.folder` to
write them to disk instead: each one goes to `Results/results{N}.pickle`, with the mesh
it was solved on in `Meshes/`.

## Read a saved iteration

`iter=` in {py:meth}`~easyfea.simulations._Simu.get_result` reads a saved iteration and
leaves the simulation where it is:

```python
uy0 = simu.get_result("uy", iter=0)  # the first saved iteration
uy = simu.get_result("uy")  # still the last solved step
```

## Go back to an iteration

{py:meth}`~easyfea.simulations._Simu.set_iter` sets the simulation back to a saved
iteration, the last one by default. It returns the iteration's entries, including the
scalars you saved:

```python
entries = simu.set_iter(0)
print(entries["F"])  # -100
```

The simulation then holds that iteration's values and its mesh. Every result reads from
it, which is what {ref}`howto-animate-results` uses to draw one frame per iteration.

______________________________________________________________________

## Pitfalls

```{warning}
- **{py:meth}`~easyfea.simulations._Simu.solve` does not save.** A step you don't save with {py:meth}`~easyfea.simulations._Simu.save_iter` is lost at the next solve, and `iter=` never reaches it.
- **Only scalars go into the dict.** {py:meth}`~easyfea.simulations._Simu.save_iter` refuses an array; declare it as a field, an internal or an external variable of the simulation instead.
- **{py:meth}`~easyfea.simulations._Simu.set_iter` does not restore the boundary conditions.** A solve after it uses the conditions currently set; call {py:meth}`~easyfea.simulations._Simu.reset_bc` and set the ones you want first.
- **Saving after {py:meth}`~easyfea.simulations._Simu.set_iter` appends.** The new iteration is added after the last one; the iterations after the one you went back to are kept.
```

```{seealso}
- {ref}`howto-get-results` to list the results you can read
- {ref}`howto-animate-results` to animate the saved iterations
- {ref}`howto-save-and-reload-simu` to save the whole simulation with its iterations
```

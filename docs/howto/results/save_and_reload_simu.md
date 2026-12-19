(howto-save-and-reload-simu)=

# Save and reload a simulation

Save a solved simulation to a folder and load it back, without solving it again.
{py:meth}`~easyfea.simulations._Simu.save` writes it, and
{py:func}`~easyfea.simulations.load_simu` reads it back.

```{seealso}
- {ref}`howto-iterate-a-simulation` to save each step of a simulation
- {ref}`howto-export-results` to export results for ParaView, glTF or USD
```

```python
from easyfea import simulations

simu.save("path/to/folder/")  # simu is a solved simulation

simu = simulations.load_simu("path/to/folder/")
print(simu)
```

______________________________________________________________________

## What gets written

{py:meth}`~easyfea.simulations._Simu.save` writes these files in the folder:

- `simulation.pickle`: the simulation itself.
- `summary.txt`: the date, the EasyFEA version, the text printed by `print(simu)`, and
  the `additional_infos` you pass to `save`.
- `Meshes/mesh{i}.pickle`: one file per mesh of the simulation.
- `Results/results{N}.pickle`: one file per saved iteration. They are written when the
  simulation has a folder, see {ref}`howto-iterate-a-simulation`. Without a folder, the
  iterations stay inside `simulation.pickle`.

`save` sets {py:attr}`~easyfea.simulations._Simu.folder` to the folder and returns the
path of `simulation.pickle`.

## Load a simulation

{py:func}`~easyfea.simulations.load_simu` reads `simulation.pickle` from the folder. Pass
`filename` to load a simulation saved under another name. Its `folder` is set to the
folder it was loaded from.

## Save and load under MPI

Each rank writes its own partition in `Rank{r}/`, with its `simulation.pickle`,
`Meshes/` and `Results/`. `summary.txt` stays at the top of the folder. Load the
simulation on the same number of ranks that saved it.

Pass `gather=True` to {py:meth}`~easyfea.simulations._Simu.save` to write one simulation
from rank 0, with no `Rank{r}/` folders. See {ref}`howto-run-with-mpi`.

```{warning}
- **A saved simulation is a pickle.** Loading a pickle runs the code it contains. Load
  only the folders you saved yourself.
- **Another EasyFEA version may fail to reload it.** `summary.txt` names the version that
  saved the simulation. `load_simu` does not check it, so reload with the version that
  saved it.
```

## Pin the environment

To keep the version that can reload a simulation, save the environment with it: the
`pixi.lock` of a pixi project, the `uv.lock` of a uv project, or a conda
`environment.yml` with exact versions.

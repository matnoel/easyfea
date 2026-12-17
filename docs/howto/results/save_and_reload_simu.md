(howto-save-and-reload-simu)=

# Save and reload a simulation

Save a completed simulation to disk and reload it without re-running.

A completed simulation (including all iteration history) can be saved to disk and
reloaded later without re-running via {py:meth}`~easyfea.simulations._Simu.save` and
{py:func}`~easyfea.simulations.load_simu`:

```python
from easyfea import simulations

# Save
simu.save(folder_save)

# Reload
simu = simulations.load_simu(folder_save)
```

Iteration results are stored in `Results/results{N}.pickle` files when {py:attr}`~easyfea.simulations._Simu.folder` is
set, each with the mesh it was solved on in `Meshes/`. Only primary unknowns are stored
(e.g. displacement, damage); derived quantities are recomputed on demand.

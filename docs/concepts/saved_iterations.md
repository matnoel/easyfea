(concepts-saved-iterations)=

# Saved iterations

The results of a simulation are its saved iterations: copies of its state, one per call
to {py:meth}`~easyfea.simulations._Simu.save_iter`.

## A simulation has one state

Between two solves, a simulation holds one state: the last solved values of each problem
type (the value, its rate and its acceleration), the internal variables, such as a
plastic strain, the external variables and a record of the last solve. A solve replaces
this state; nothing is edited in place.

## A saved iteration is a copy of the state

{py:meth}`~easyfea.simulations._Simu.save_iter` keeps a copy of the values the time
scheme uses, under the names of
{py:attr}`~easyfea.simulations.mechanics.Elastic.dict_dofs_values_names`, with the
internal and the external variables. It keeps neither the loads nor the record of the
solve. The copy stays in memory, or is written to disk when the simulation has a
{py:attr}`~easyfea.simulations._Simu.folder`.
{py:attr}`~easyfea.simulations._Simu.num_iterations` counts them.

## Everything else is recomputed

Only the unknowns are stored. A stress, a strain or an energy is computed from them when
you ask for it, so {py:meth}`~easyfea.simulations._Simu.get_results_available` lists
more results than were saved.

## Reading the past does not move the simulation

{py:meth}`~easyfea.simulations._Simu.get_result` with `iter=` reads a past iteration and
leaves the simulation where it was. {py:meth}`~easyfea.simulations._Simu.set_iter` moves
the simulation back to a saved iteration, for example to restart from it.

## Each iteration knows its mesh

When the mesh changes along the way, the next saved iteration records the new mesh, so
every iteration is read on the mesh it was solved on.

A whole simulation, its iterations included, is saved with
{py:meth}`~easyfea.simulations._Simu.save` and reloaded with
{py:func}`~easyfea.simulations.load_simu`, without solving it again.

```{seealso}
- {ref}`howto-get-results`
- {ref}`howto-save-and-reload-simu`
- {ref}`howto-plot-results` and {ref}`howto-export-results`
```

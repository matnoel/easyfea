(howto-choose-a-simulation)=

# Choose a simulation

Pick the {py:class}`~easyfea.simulations._Simu` class for your physics, build it from a
mesh and a model, and run it for one or several steps.

______________________________________________________________________

(howto-choose-a-simulation-classes)=

## Simulation classes

Each class takes a mesh and its model, see {ref}`howto-choose-a-model`. It also takes
`verbosity` to print and `folder` to save the iterations on disk. On a 2D mesh, the
strictly positive `thickness` keyword (default 1.0) sets the out-of-plane thickness the
integrals are multiplied by; it can be changed later through
{py:attr}`~easyfea.simulations._Simu.thickness`, and it is ignored on a 1D or 3D mesh.

- {py:class}`~easyfea.simulations.mechanics.Elastic`: a linear elastic model.
- {py:class}`~easyfea.simulations.mechanics.Hyperelastic`: a hyperelastic model, solved
  with {py:class}`~easyfea.solvers.Newton`.
- {py:class}`~easyfea.simulations.mechanics.IncompressibleHyperelastic`: a hyperelastic
  model, with pressure as unknown.
- {py:class}`~easyfea.simulations.mechanics.Inelastic`: a plastic, viscoplastic or
  viscoelastic behavior.
- {py:class}`~easyfea.simulations.mechanics.structural.Beam`: one beam model or a list
  of them.
- {py:class}`~easyfea.simulations.mechanics.fracture.PhaseField`: an elastic model and a
  phase-field model.
- {py:class}`~easyfea.simulations.scalar.Heat`: a heat model.
- {py:class}`~easyfea.simulations.Custom`: the fields and terms you declare, see
  {ref}`howto-create-a-custom-simulation`.

______________________________________________________________________

(howto-choose-a-simulation-loop)=

## Several steps or loads

The loop lives in your script, and you track the time yourself. At each step, call
{py:meth}`~easyfea.simulations._Simu.reset_bc` and set the conditions of the step, then
{py:meth}`~easyfea.simulations._Simu.solve` and
{py:meth}`~easyfea.simulations._Simu.save_iter`.
{py:meth}`~easyfea.simulations._Simu.set_iter` goes back to a saved iteration, see
{ref}`howto-save-iterations`.

Worked examples of the gallery:

- {ref}`sphx_glr_examples_scalar_heat_heat2.py`: a transient parabolic problem.
- {ref}`sphx_glr_examples_mechanics_elastic_elas9.py`: a dynamic elastic cantilever.

______________________________________________________________________

## Pitfalls

```{warning}
- **Loads accumulate.** Calling a load method twice on the same nodes adds the loads; call {py:meth}`~easyfea.simulations._Simu.reset_bc` between steps, then add the Dirichlet conditions again.
- **Reading before {py:meth}`~easyfea.simulations._Simu.solve` gives zeros.** A new simulation starts at zero: {py:meth}`~easyfea.simulations._Simu.get_result` returns zeros, with no error.
- **{py:meth}`~easyfea.simulations._Simu.save_iter` is yours to call.** {py:meth}`~easyfea.simulations._Simu.solve` does not save; `iter=` only reaches iterations you saved.
```

```{seealso}
- {ref}`howto-add-boundary-conditions` to load it
- {ref}`howto-get-results` to read it
- {ref}`howto-plot-results`
```

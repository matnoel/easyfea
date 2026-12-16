(howto-create-a-simulation)=

# Create a simulation

Build a {py:class}`~easyfea.simulations._Simu` from a mesh and a model, solve it for one or several steps, and keep the results.

______________________________________________________________________

(howto-create-a-simulation-classes)=

## Simulation classes

Each class takes a mesh and its model, see {ref}`howto-choose-a-model`; the workflow after construction is the same.

- {py:class}`~easyfea.simulations.mechanics.Elastic`: a linear elastic model.
- {py:class}`~easyfea.simulations.mechanics.Hyperelastic`: a hyperelastic model, solved with {py:class}`~easyfea.solvers.Newton`.
- {py:class}`~easyfea.simulations.mechanics.IncompressibleHyperelastic`: a hyperelastic model, with pressure as unknown.
- {py:class}`~easyfea.simulations.mechanics.Inelastic`: a plastic, viscoplastic or viscoelastic behavior.
- {py:class}`~easyfea.simulations.mechanics.structural.Beam`: one beam model or a list of them.
- {py:class}`~easyfea.simulations.mechanics.fracture.PhaseField`: an elastic model and a phase-field model.
- {py:class}`~easyfea.simulations.scalar.Heat`: a heat model.
- {py:class}`~easyfea.simulations.Custom`: the fields and terms you declare, see {ref}`howto-create-a-custom-simulation`.

______________________________________________________________________

(howto-create-a-simulation-workflow)=

## Workflow

Every simulation class follows the same steps; only the model and the boundary conditions change.

1. **Geometry and mesh.** A geometry from {py:mod}`easyfea.geoms` such as {py:class}`~easyfea.geoms.Domain` is meshed with `create_mesh_2d` or `create_mesh_extrusion`, see {ref}`howto-create-geom` and {ref}`howto-create-mesh`.
2. **Model.** A material, beam or heat model from {py:mod}`easyfea.models`, see {ref}`howto-choose-a-model`.
3. **Simulation.** The class takes the mesh and the model, with `verbosity` to print and `folder` to save the iterations on disk. On a 2D mesh, the strictly positive `thickness` keyword (default 1.0) sets the out-of-plane thickness the integrals are multiplied by; it can be changed later through {py:attr}`~easyfea.simulations._Simu.thickness`, and it is ignored on a 1D or 3D mesh. {ref}`hello-world` is a first run.
4. **Boundary conditions.** {py:meth}`~easyfea.simulations._Simu.add_dirichlet` and the load methods such as {py:meth}`~easyfea.simulations._Simu.add_point_load`, {py:meth}`~easyfea.simulations._Simu.add_line_load`, {py:meth}`~easyfea.simulations._Simu.add_surface_load`, {py:meth}`~easyfea.simulations._Simu.add_pressure_load` and {py:meth}`~easyfea.simulations._Simu.add_volume_load`; {py:meth}`~easyfea.simulations._Simu.reset_bc` clears them, see {ref}`howto-add-boundary-conditions`.
5. **Solver settings.** Optional: the {py:attr}`~easyfea.simulations._Simu.solver` property, {py:meth}`~easyfea.simulations._Simu.set_solver_parabolic_algorithm` and {py:meth}`~easyfea.simulations._Simu.set_solver_hyperbolic_algorithm` for a time scheme, {py:meth}`~easyfea.simulations._Simu.set_solver_nonlinear_strategy` for a nonlinear problem, see {ref}`howto-choose-a-solver`, {ref}`howto-choose-a-time-scheme` and {ref}`howto-choose-a-nonlinear-strategy`.
6. **Solve and save.** {py:meth}`~easyfea.simulations._Simu.solve` computes the solution and {py:meth}`~easyfea.simulations._Simu.save_iter` stores it as an iteration. Repeat in a loop for several steps, loads or time steps; you track the time yourself, and {py:meth}`~easyfea.simulations._Simu.set_iter` goes back to a saved iteration.
7. **Results.** {py:meth}`~easyfea.simulations._Simu.get_result` reads a field, {py:func}`~easyfea.viz.matplotlib.plot` draws it, {py:func}`~easyfea.io.paraview.save_simu` exports it, and {py:meth}`~easyfea.simulations._Simu.save` with {py:func}`~easyfea.simulations.load_simu` keeps and reloads the simulation, see {ref}`howto-get-results`, {ref}`howto-plot-results`, {ref}`howto-export-results` and {ref}`howto-save-and-reload-simu`.

```python
from easyfea import ElemType, models, simulations, viz
from easyfea.geoms import Domain

domain = Domain((0, 0), (2, 1), mesh_size=0.1)         # 1. geometry
mesh = domain.create_mesh_2d([], ElemType.QUAD4)       # 1. mesh
model = models.<package>.<Model>(...)                  # 2. model
simu = simulations.<package>.<Class>(mesh, model)      # 3. simulation

nodes_fixed = mesh.get_nodes_where(lambda x, y, z: x == 0)   # 4. select nodes
nodes_loaded = mesh.get_nodes_where(lambda x, y, z: x == 2)
simu.add_dirichlet(nodes_fixed, [0, 0], ["x", "y"])    # 4. conditions
simu.add_line_load(nodes_loaded, [-1000], ["y"])

simu.set_solver_parabolic_algorithm(dt)                # 5. optional settings

simu.solve()                                           # 6. solve
simu.save_iter()                                       #    and save

uy = simu.get_result("uy")                             # 7. results
viz.matplotlib.plot(simu, "uy")
simu.save(folder)
```

For several steps, loop over steps 4 to 6, calling {py:meth}`~easyfea.simulations._Simu.reset_bc` before the conditions of each step.

```{seealso}
- {ref}`howto-create-a-custom-simulation` for the fields and terms you declare yourself.
```

______________________________________________________________________

(howto-create-a-simulation-loop)=

## Several steps or loads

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

______________________________________________________________________

Next: {ref}`howto-add-boundary-conditions` to load it, {ref}`howto-get-results` to read it, then {ref}`howto-plot-results`.

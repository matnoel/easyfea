(concepts)=

# Concepts

Every EasyFEA script follows the same path. It starts from a mesh,
{ref}`built <howto-create-mesh>` from a geometry or
{ref}`imported <howto-import-mesh>` from a file. You then
{ref}`choose a physics <howto-choose-a-simulation>`: a built-in simulation such as
{py:class}`~easyfea.simulations.mechanics.Elastic`, {py:class}`~easyfea.simulations.scalar.Heat` or {py:class}`~easyfea.simulations.mechanics.fracture.PhaseField`, created from the mesh and a model that holds the
material properties. You can also create your own, as a
{ref}`Custom simulation <howto-create-a-custom-simulation>` or by
{ref}`subclassing <howto-subclass-a-simulation>` one. A simulation is static until you
give it a {ref}`time scheme <howto-choose-a-time-scheme>`, and it solves its linear
system with a default {ref}`solver <howto-choose-a-solver>` that you can change; a
nonlinear physics also takes a
{ref}`nonlinear strategy <howto-choose-a-nonlinear-strategy>`. The loop over time or
load steps lives in your script, not inside EasyFEA, so you decide what changes between
steps: at each step you can update the
{ref}`boundary conditions <howto-add-boundary-conditions>`, the model properties or the
mesh, then solve and save the iteration with {py:meth}`~easyfea.simulations._Simu.save_iter`. Once the
loop ends, the saved iterations are your results. You {ref}`plot <howto-plot-results>`
them, {ref}`export <howto-export-results>` them to ParaView, gmsh, Vizir, USD or glTF,
{ref}`read <howto-get-results>` any step again, or {ref}`save <howto-save-and-reload-simu>` the whole
simulation and reload it later. The same
script also {ref}`runs in parallel <howto-run-with-mpi>` with `mpirun`.

```{toctree}
:maxdepth: 1
:caption: Going deeper

mesh
problem_types_and_fields
pipeline
operators_and_fields
```

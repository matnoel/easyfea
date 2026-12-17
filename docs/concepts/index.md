(concepts)=

# Concepts

Every EasyFEA script follows the same five steps.

1. **Mesh**: describe a geometry with {py:mod}`easyfea.geoms` and mesh it with an
   {py:class}`~easyfea.fem.ElemType`. The result is a
   {py:class}`~easyfea.fem._mesh.Mesh`.
2. **Model**: choose the material law in {py:mod}`easyfea.models`, for example
   `models.mechanics.elastic.Isotropic`.
3. **Simulation**: combine the mesh and the model in a simulation of
   {py:mod}`easyfea.simulations`, for example `simulations.mechanics.Elastic`. It
   assembles K u + C v + M a = F.
4. **Boundary conditions**: `add_dirichlet`, `add_point_load`, `add_surface_load`, … on
   nodes selected with `mesh.get_nodes_where`.
5. **Solve and post-process**: `simu.solve()`, then plot with {py:mod}`easyfea.viz`.

See them in action in {doc}`/beginners_guide/hello_world`, then follow the {doc}`/howto/index` guides.

## What is …?

(concepts-geoms)=

### … a geometry?

{py:mod}`easyfea.geoms`: A shape: a point, line, circle, box… It only describes the domain; it is meshed later.

(concepts-fem)=

### … a mesh?

{py:mod}`easyfea.fem`: The geometry cut into elements, grouped by name so that boundary conditions, loads and results can select nodes. `fem` also holds the element types, quadratures, operators and fields used to write integrals.

```{seealso}
- {doc}`mesh`
- {doc}`operators_and_fields`
```

(concepts-models)=

### … a model?

{py:mod}`easyfea.models`: An optional class holding a material law and its parameters (Young's modulus, conductivity, …). A built-in simulation reads its coefficients from it; a {py:class}`~easyfea.simulations.Custom` simulation needs none.

```{seealso}
- {doc}`inelastic_derivation`
- {doc}`incompressible_hyperelastic`
```

(concepts-simulations)=

### … a simulation?

{py:mod}`easyfea.simulations`: It says *what* to integrate on the mesh: its terms, each filling $\Krm$, $\Crm$, $\Mrm$, $\Frm$ or $\Rrm$ in $\Krm \, \urm + \Crm \, \vrm + \Mrm \, \arm = \Frm$. It holds the boundary conditions, builds $\Arm \, \xrm = \brm$ with the time scheme, solves it and stores every step.

```{seealso}
- {doc}`pipeline`
```

(concepts-solvers)=

### … a solver?

{py:mod}`easyfea.solvers`: It solves $\Arm \, \xrm = \brm$ and knows nothing about meshes. `simu.solve()` calls it; {py:class}`~easyfea.solvers.Newton` drives nonlinear problems.

(concepts-io)=

### … io?

{py:mod}`easyfea.io`: Reading and writing files, one module per format. It loads meshes from gmsh, Medit, EnSight or PyVista. It saves meshes for gmsh, Medit, EnSight, USD and glTF, and results for gmsh, ParaView, Vizir, USD and glTF.

(concepts-viz)=

### … viz?

{py:mod}`easyfea.viz`: Plotting the results once `simu.solve()` has run: 2D figures with matplotlib, interactive 3D scenes and movies with PyVista.

(concepts-inverse)=

### … inverse?

{py:mod}`easyfea.inverse`: Measuring a field from data instead of computing it. Today that is {py:class}`~easyfea.inverse.dic.DIC`, digital image correlation, which finds a displacement field from images. It uses a mesh but is not a simulation.

(concepts-utilities)=

### … utilities?

{py:mod}`easyfea.utilities`: The small helpers every module shares: console output, paths, timing and MPI.

```{toctree}
:hidden:

mesh
problem_types_and_fields
operators_and_fields
pipeline
saved_iterations
inelastic_derivation
incompressible_hyperelastic
```

The mesh and integration machinery also serves beyond forward solves, in the {doc}`DIC </examples/inverse/dic/index>` and {doc}`machine learning </examples/machine_learning/index>` examples.

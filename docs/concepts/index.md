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

```{toctree}
:maxdepth: 1
:caption: Going deeper

mesh
operators_and_fields
pipeline
inelastic_derivation
incompressible_hyperelastic
```

The mesh and integration machinery also serves beyond forward solves, in the {doc}`DIC </examples/inverse/dic/index>` and {doc}`machine learning </examples/machine_learning/index>` examples.

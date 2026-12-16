(models)=

# Models

The {py:mod}`easyfea.models` module provides essential tools for creating and managing
models. These models are used to build {py:class}`~easyfea.simulations._Simu` instances
and mainly contain material parameters.

In the simulation workflow, `models` is the **third step**: once the mesh exists, a
model encapsulates the physics and material constants (Young's modulus, conductivity,
fracture toughness, …) before being passed to the simulation constructor.

With this module, you can construct:

(models-elastic)=

- Linear elastic materials, such as
  {py:class}`~easyfea.models.mechanics.elastic.Isotropic`,
  {py:class}`~easyfea.models.mechanics.elastic.TransverselyIsotropic`,
  {py:class}`~easyfea.models.mechanics.elastic.Orthotropic`, and
  {py:class}`~easyfea.models.mechanics.elastic.Anisotropic`, in
  {py:class}`models.mechanics.elastic <easyfea.models.mechanics.elastic>`.

(models-hyperelastic)=

- Nonlinear hyperelastic materials, such as
  {py:class}`~easyfea.models.mechanics.hyperelastic.NeoHookean`,
  {py:class}`~easyfea.models.mechanics.hyperelastic.CiarletGeymonat`,
  {py:class}`~easyfea.models.mechanics.hyperelastic.MooneyRivlin`,
  {py:class}`~easyfea.models.mechanics.hyperelastic.SaintVenantKirchhoff`, and
  {py:class}`~easyfea.models.mechanics.hyperelastic.HolzapfelOgden`, in
  {py:class}`models.mechanics.hyperelastic <easyfea.models.mechanics.hyperelastic>`.

(models-inelastic)=

- Small-strain materials whose stress depends on the *history* of strain — plasticity,
  viscoplasticity and viscoelasticity — as a
  {py:class}`~easyfea.models.mechanics.inelastic._Behavior`: one `update` and one
  `stress` written at one 3D point, in `jax.numpy`, from which EasyFEA derives the
  tangent and handles 2D. Shipped:
  {py:class}`~easyfea.models.mechanics.inelastic.Plasticity` on any surface from
  {py:class}`~easyfea.models.mechanics.inelastic.yield_surfaces` with any hardening from
  {py:class}`~easyfea.models.mechanics.inelastic.isotropic_hardening`,
  {py:class}`~easyfea.models.mechanics.inelastic.Norton`,
  {py:class}`~easyfea.models.mechanics.inelastic.Chaboche` and
  {py:class}`~easyfea.models.mechanics.inelastic.Maxwell`.
  {py:class}`~easyfea.models.mechanics.inelastic.MaterialPoint` drives one at a single
  point, with no mesh and no solver. To write one, see
  {ref}`howto-models-inelastic-own`.

(models-beam)=

- Elastic beams with {py:class}`~easyfea.models.mechanics.structural.beam.Isotropic`,
  each with its formulation,
  {py:class}`~easyfea.models.mechanics.structural.beam.EulerBernoulli` or
  {py:class}`~easyfea.models.mechanics.structural.beam.Timoshenko`, in
  {py:class}`models.mechanics.structural.beam <easyfea.models.mechanics.structural.beam>`.
- Phase-field materials with
  {py:class}`~easyfea.models.mechanics.fracture.phasefield.PhaseField`.
- Heat conduction materials with {py:class}`~easyfea.models.scalar.Heat`.

```{seealso}
- {ref}`howto-models`
```

## Models API

```{eval-rst}
.. automodule:: easyfea.models
    :imported-members:
.. automodule:: easyfea.models.mechanics
    :imported-members:
.. automodule:: easyfea.models.mechanics.elastic
    :imported-members:
.. automodule:: easyfea.models.mechanics.hyperelastic
    :imported-members:
.. automodule:: easyfea.models.mechanics.inelastic
    :imported-members:
.. automodule:: easyfea.models.mechanics.inelastic.yield_surfaces
.. automodule:: easyfea.models.mechanics.inelastic.isotropic_hardening
.. automodule:: easyfea.models.mechanics.structural
    :imported-members:
.. automodule:: easyfea.models.mechanics.structural.beam
    :imported-members:
.. automodule:: easyfea.models.mechanics.fracture.phasefield
    :imported-members:
.. automodule:: easyfea.models.mechanics.fracture.phasefield.split
    :imported-members:
.. automodule:: easyfea.models.mechanics.fracture.phasefield.regularization
    :imported-members:
.. automodule:: easyfea.models.scalar
    :imported-members:
```

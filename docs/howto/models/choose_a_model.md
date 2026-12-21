(howto-choose-a-model)=

# Choose a model

Pick the model that holds the material parameters of your problem, and find the page
that builds it.

```{seealso}
- Any parameter can vary in space, with one value per element or per quadrature point: {ref}`howto-set-heterogeneous-parameters`.
- {ref}`howto-choose-a-simulation` to build the simulation from a mesh and a model
- {ref}`howto-add-boundary-conditions` to load and fix it
```

A model is given to the constructor of the simulation, and each simulation class accepts
one model family:

- {py:class}`~easyfea.simulations.mechanics.Elastic` takes an elastic model.
- {py:class}`~easyfea.simulations.mechanics.Hyperelastic` and
  {py:class}`~easyfea.simulations.mechanics.IncompressibleHyperelastic` take a
  hyperelastic model.
- {py:class}`~easyfea.simulations.mechanics.Inelastic` takes an inelastic behavior.
- {py:class}`~easyfea.simulations.mechanics.structural.Beam` takes one beam or a list of
  beams.
- {py:class}`~easyfea.simulations.scalar.Heat` takes a heat model.
- {py:class}`~easyfea.simulations.mechanics.fracture.PhaseField` takes an elastic model
  and a phase-field model.

______________________________________________________________________

(howto-choose-a-model-elastic)=

## Elastic

The linear laws of {py:mod}`easyfea.models.mechanics.elastic`:

- {py:class}`~easyfea.models.mechanics.elastic.Isotropic`: Young's modulus `E` and
  Poisson's ratio `v`.
- {py:class}`~easyfea.models.mechanics.elastic.TransverselyIsotropic`: one axis of
  symmetry.
- {py:class}`~easyfea.models.mechanics.elastic.Orthotropic`: three orthogonal planes of
  symmetry.
- {py:class}`~easyfea.models.mechanics.elastic.Anisotropic`: a stiffness tensor you
  give, in the global frame.

See {ref}`howto-create-elastic-model`, and
{ref}`sphx_glr_examples_mechanics_elastic_elas4.py` for a worked example.

______________________________________________________________________

(howto-choose-a-model-hyperelastic)=

## Hyperelastic

The large-strain laws of {py:mod}`easyfea.models.mechanics.hyperelastic`:

- {py:class}`~easyfea.models.mechanics.hyperelastic.NeoHookean`: one coefficient `K`.
- {py:class}`~easyfea.models.mechanics.hyperelastic.MooneyRivlin`: coefficients `K1` and
  `K2`, and an optional bulk modulus `K`.
- {py:class}`~easyfea.models.mechanics.hyperelastic.CiarletGeymonat`: the same
  parameters as Mooney-Rivlin, with a logarithmic volumetric term.
- {py:class}`~easyfea.models.mechanics.hyperelastic.SaintVenantKirchhoff`: `lmbda`, `mu`
  and an optional bulk modulus `K`.
- {py:class}`~easyfea.models.mechanics.hyperelastic.HolzapfelOgden`: eight coefficients
  `C0` to `C7`, `Mu1`, `Mu2`, `K` and two directions `T1`, `T2`.
- {py:class}`~easyfea.models.mechanics.hyperelastic.AutoDiff`: your own potential
  `W(C)`, differentiated by jax (`pip install easyfea[jax]`).

See {ref}`howto-create-hyperelastic-model`, and
{ref}`sphx_glr_examples_mechanics_hyperelastic_hyperelas1.py` or
{ref}`sphx_glr_examples_mechanics_hyperelastic_auto_diff_potential.py` for worked
examples.

______________________________________________________________________

(howto-choose-a-model-inelastic)=

## Inelastic

The history-dependent behaviors of {py:mod}`easyfea.models.mechanics.inelastic`, run
with jax (`pip install easyfea[jax]`):

- {py:class}`~easyfea.models.mechanics.inelastic.Plasticity`: associated plasticity from
  an elastic model, a yield surface and an isotropic hardening.
- {py:class}`~easyfea.models.mechanics.inelastic.Norton`: a
  {py:class}`~easyfea.models.mechanics.inelastic.Plasticity` whose flow rate follows a
  Norton law.
- {py:class}`~easyfea.models.mechanics.inelastic.Chaboche`: a surface and hardening like
  {py:class}`~easyfea.models.mechanics.inelastic.Plasticity`, with Armstrong-Frederick
  back-stresses `C_X` and `gamma`.
- {py:class}`~easyfea.models.mechanics.inelastic.Maxwell`: generalized Maxwell
  viscoelasticity, from branch weights `g` and relaxation times `tau`.

See {ref}`howto-create-inelastic-model`, and {ref}`howto-create-my-inelastic-behavior`
for a law that is not here. Worked examples:
{ref}`sphx_glr_examples_mechanics_inelastic_plastic_plate.py`,
{ref}`sphx_glr_examples_mechanics_inelastic_chaboche.py` and
{ref}`sphx_glr_examples_mechanics_inelastic_time_dependent.py`.

______________________________________________________________________

(howto-choose-a-model-beam)=

## Beam

A beam model is an {py:class}`~easyfea.models.mechanics.structural.beam.Isotropic`
material with its cross-section. Its formulation is the beam element:

- {py:class}`~easyfea.models.mechanics.structural.beam.euler_bernoulli.EulerBernoulli`:
  no shear strain, the default.
- {py:class}`~easyfea.models.mechanics.structural.beam.timoshenko.Timoshenko`: with
  shear strain.

See {ref}`howto-create-beam-model`, and
{ref}`sphx_glr_examples_mechanics_structural_beam_beam2.py` for a worked example.

______________________________________________________________________

(howto-choose-a-model-heat)=

## Heat and phase field

- {py:class}`~easyfea.models.scalar.Heat`: the conductivity `k` and, for a transient
  problem, the heat capacity `c`. See {ref}`howto-create-heat-model`.
- {py:class}`~easyfea.models.mechanics.fracture.phasefield.PhaseField`: the fracture
  parameters `Gc` and `l0`, the energy split and the regularization; the elastic model
  stays separate. See {ref}`howto-create-phasefield-model` and
  {ref}`sphx_glr_examples_mechanics_fracture_phasefield_tension.py`.

______________________________________________________________________

## Pitfalls

```{warning}
- **A model of the wrong family raises `TypeError`.** {py:class}`~easyfea.simulations.mechanics.Elastic` given a {py:class}`~easyfea.models.mechanics.hyperelastic.NeoHookean`, {py:class}`~easyfea.simulations.mechanics.Hyperelastic` given an {py:class}`~easyfea.models.mechanics.elastic.Isotropic`, {py:class}`~easyfea.simulations.mechanics.Inelastic` given an elastic model and {py:class}`~easyfea.simulations.scalar.Heat` (simulation) given an elastic model all fail in the constructor, for example `'material' must be a _Elastic, got NeoHookean`.
```

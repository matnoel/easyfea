(howto-choose-a-simulation)=

# Choose a simulation

A simulation class holds the physics. Build it from a mesh and the models it needs, and
it solves for the unknown fields. The classes live in {py:mod}`easyfea.simulations`.

```{seealso}
- {py:mod}`easyfea.simulations` for every class
- {ref}`howto-choose-a-model` for the models a simulation takes
- {ref}`howto-iterate-a-simulation` to run several steps or loads
```

______________________________________________________________________

## Examples

The {ref}`examples gallery <easyfea-examples>` shows the simulations in scripts. Start
from the section of your physics:

- {ref}`Mechanics <easyfea-examples-mechanics>`: solid and structural simulations, such
  as the {ref}`elastic <easyfea-examples-mechanics-elastic>` and
  {ref}`hyperelastic <easyfea-examples-hyperelasticity>` ones.
- {ref}`Scalar simulations <easyfea-examples-scalar>`: heat diffusion.
- {ref}`Custom simulations <easyfea-examples-custom>`: weak forms built by hand.
- {ref}`Inverse simulations <easyfea-examples-inverse>`: identify a field from measured
  data.
- {ref}`Meshes <easyfea-examples-meshes>`: build the meshes the simulations run on.

On a 2D mesh, the `thickness` keyword (default 1.0) sets the out-of-plane thickness the
integrals are multiplied by. It is ignored on a 1D or 3D mesh, and
{py:attr}`~easyfea.simulations._Simu.thickness` changes it later.

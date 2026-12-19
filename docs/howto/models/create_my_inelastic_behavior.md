(howto-create-my-inelastic-behavior)=

# Write an inelastic behavior

Subclass a behavior to write your own material law.

```{seealso}
- {ref}`easyfea-examples-inelasticity`
- {py:mod}`easyfea.models.mechanics.inelastic`, the shipped behaviors
```

Subclass {py:class}`~easyfea.models.mechanics.inelastic._Behavior` and write the
material at **one 3D point**, in `jax.numpy`:

- `Internals`: a `NamedTuple` of the internal variables, whose defaults are the virgin
  material.
- `stress(eps, z)`: the stress under the internal state `z`.
- `update(eps, z, dt)`: from the internal state at the last converged step, the stress
  and the new internal state.

Strains and stresses are `(6,)` Kelvin–Mandel vectors
$[xx,\, yy,\, zz,\, \sqrt{2}\,yz,\, \sqrt{2}\,xz,\, \sqrt{2}\,xy]$. EasyFEA lifts
`update` to every quadrature point, derives the consistent tangent by `jax.jacfwd`, and
handles plane strain and plane stress. An implicit update solves its residual with
{py:func}`~easyfea.models.mechanics.inelastic.newton`, which is differentiable through
its root, so there is no Jacobian to write:

```python
from typing import NamedTuple

import jax
from easyfea.models.mechanics.inelastic import (
    _Behavior, newton, compute_von_mises_stress, ZERO_TENSOR, ZERO_SCALAR,
)

class LinearHardening(_Behavior):
    """Von Mises plasticity with linear isotropic hardening."""

    class Internals(NamedTuple):
        eps_p: jax.Array = ZERO_TENSOR  # plastic strain
        p: jax.Array = ZERO_SCALAR      # accumulated plastic strain

    def __init__(self, elastic, sigma_y, H):
        super().__init__(elastic)
        self.sigma_y = sigma_y
        self.H = H

    def stress(self, eps, z):
        return self.C @ (eps - z.eps_p)  # C: the 3D stiffness, even in 2D

    def update(self, eps, z, dt):
        def f(sig, p):
            return compute_von_mises_stress(sig) - self.sigma_y - self.H * p

        def residual(new):
            sig = self.stress(eps, new)
            N = jax.grad(f)(sig, new.p)
            return LinearHardening.Internals(
                eps_p=new.eps_p - z.eps_p - (new.p - z.p) * N,
                p=f(sig, new.p) / self.sigma_y,
            )

        flows = f(self.stress(eps, z), z.p) > 0  # elsewhere, the internal state stays z
        new = newton(residual, z, flows)
        return self.stress(eps, new), new
```

This one matches {py:class}`~easyfea.models.mechanics.inelastic.Plasticity` with
{py:class}`~easyfea.models.mechanics.inelastic.yield_surface.VonMises` and
{py:class}`~easyfea.models.mechanics.inelastic.isotropic_hardening.Linear` to roundoff.

- **Check it at one point** with
  {py:class}`~easyfea.models.mechanics.inelastic.MaterialPoint`, no mesh and no solver:
  `MaterialPoint(LinearHardening(Isotropic(3, E=210e3, v=0.3), 250.0, 1e3)).run(strain={"xx": path})`,
  with a 3D elastic model.
- **Parameters** are plain attributes: after changing one, call
  {py:meth}`~easyfea.models.mechanics.inelastic._Behavior.request_update` to rebuild the
  kernel; modifying the elastic model does it for you.
- **External variables**, such as a temperature, are declared like the internal ones, as
  the fields of a `NamedTuple` `Externals`, and read as keywords by `update` and
  `stress`. They have no defaults: a reference value, such as the temperature at which
  there is no thermal strain, is a parameter. The simulation sets them with
  {py:meth}`~easyfea.simulations._Simu.set_external` (see
  {ref}`sphx_glr_examples_mechanics_inelastic_thermo_elasticity.py`).
- **An internal state sized by the instance**, such as one strain per Maxwell branch:
  override
  {py:meth}`~easyfea.models.mechanics.inelastic._Behavior.create_virgin_internals`.

(simulations-inelastic)=

## Understand how the simulation drives your behavior

{py:class}`~easyfea.simulations.mechanics.Inelastic` solves two nested problems:

- *Globally*, a Newton on the displacement, as any nonlinear simulation: the tangent
  comes from the consistent tangent of your behavior, the residual from its stress.
- *Locally*, at every quadrature point, your `update` integrates the internal state from
  the last converged step.

A converged {py:meth}`~easyfea.simulations._Simu.solve` is a step: it commits the
internal and external variables, which the next step integrates from and the results
read. {py:meth}`~easyfea.simulations._Simu.save_iter` only records them, so it can be
skipped on some steps, and {py:meth}`~easyfea.simulations._Simu.set_iter` restarts from
a saved one. The kernel is compiled on the first step, which takes about a second.

The displacement can use another order than the mesh (see
{ref}`howto-use-function-spaces`): the internal variables then live at the quadrature
points of the displacement's elements.

(howto-create-inelastic-model)=

# Create an inelastic model

Pick an inelastic behavior built on an elastic model.

An inelastic model is a {py:class}`~easyfea.models.mechanics.inelastic._Behavior`,
driven by {py:class}`~easyfea.simulations.mechanics.Inelastic`, and relies on
[JAX](https://docs.jax.dev), an optional dependency: `pip install easyfea[jax]`. It
takes an elastic model, whose `is_plane_strain` it keeps:

```python
from easyfea import models

# plasticity: any surface from Yield, any hardening from IsotropicHardening
mat = models.mechanics.inelastic.Plasticity(
    models.mechanics.elastic.Isotropic(E=210e3, v=0.3, is_plane_strain=False),
    models.mechanics.inelastic.yield_surface.VonMises(sigma_y=250.0),
    models.mechanics.inelastic.isotropic_hardening.Voce(Q=100.0, b=10.0),
)

# viscoelasticity: one g and one tau per Maxwell branch
mat = models.mechanics.inelastic.Maxwell(
    models.mechanics.elastic.Isotropic(E=210e3, v=0.3),
    g=[0.3, 0.2],
    tau=[1.0, 10.0],
)
```

{py:class}`~easyfea.models.mechanics.inelastic.Norton` and
{py:class}`~easyfea.models.mechanics.inelastic.Chaboche` follow the same pattern.

Next: {ref}`howto-create-my-inelastic-behavior`

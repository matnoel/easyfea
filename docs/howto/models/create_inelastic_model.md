(howto-create-inelastic-model)=

# Create an inelastic model

An inelastic model adds plasticity or viscoelasticity to an elastic model, in {py:mod}`easyfea.models.mechanics.inelastic`.

```{seealso}
- {ref}`howto-create-my-inelastic-behavior`
```

An inelastic model is a {py:class}`~easyfea.models.mechanics.inelastic._Behavior`,
driven by {py:class}`~easyfea.simulations.mechanics.Inelastic`, and relies on
[JAX](https://docs.jax.dev), an optional dependency: `pip install easyfea[jax]`. It
takes an elastic model, whose `is_plane_strain` it keeps:

```python
from easyfea.models.mechanics import elastic, inelastic

# plasticity: any surface from Yield, any hardening from IsotropicHardening
mat = inelastic.Plasticity(
    elastic.Isotropic(E=210e3, v=0.3, is_plane_strain=False),
    inelastic.yield_surface.VonMises(sigma_y=250.0),
    inelastic.isotropic_hardening.Voce(Q=100.0, b=10.0),
)

# viscoelasticity: one g and one tau per Maxwell branch
mat = inelastic.Maxwell(
    elastic.Isotropic(E=210e3, v=0.3),
    g=[0.3, 0.2],
    tau=[1.0, 10.0],
)
```

{py:class}`~easyfea.models.mechanics.inelastic.Norton` and
{py:class}`~easyfea.models.mechanics.inelastic.Chaboche` follow the same pattern.

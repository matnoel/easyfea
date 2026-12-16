(simulations)=

# simulations

The {py:mod}`easyfea.simulations` module creates and manages simulations. A
{py:class}`~easyfea.simulations._Simu` is built from a {py:class}`~easyfea.fem.Mesh` and
the models it declares (see {ref}`models`), exposes the boundary-condition methods,
drives the linear solver and stores the solution history.

```{seealso}
- {ref}`howto-create-a-simulation`: the simulation classes and their models
- {ref}`concepts-pipeline`: what `solve()` does
- {ref}`howto-create-a-custom-simulation` and {ref}`howto-subclass-a-simulation`
```

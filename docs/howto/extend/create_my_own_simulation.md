(howto-create-my-own-simulation)=

# Create my own simulation

Write your own simulation in {py:mod}`easyfea.simulations` when no built-in simulation
covers your problem.

```{seealso}
- {ref}`howto-choose-a-simulation`
- {ref}`concepts-simulation`
```

If a built-in simulation already covers your physics, use it instead, see
{ref}`howto-choose-a-simulation`.

- {ref}`howto-create-a-custom-simulation`: give {py:class}`~easyfea.simulations.Custom`
  the {py:class}`~easyfea.fem.Field` objects to solve for and one
  {py:class}`~easyfea.simulations.problem.Term` per contribution to your equation.
- {ref}`howto-extend-a-simulation`: subclass a built-in simulation and add
  {py:class}`~easyfea.simulations.problem.Term` objects to
  {py:meth}`~easyfea.simulations._Simu.get_list_term`.
- {ref}`howto-subclass-a-simulation`: subclass {py:class}`~easyfea.simulations._Simu`
  directly and implement its interface.

A problem with several fields may be solved staggered or monolithic, see
{ref}`concepts-simulation`. A {py:class}`~easyfea.simulations.Custom` simulation solves
its fields as one monolithic problem, while a subclass of
{py:class}`~easyfea.simulations._Simu` can implement its own staggered `solve`, as
{py:class}`~easyfea.simulations.mechanics.fracture.PhaseField` does.

If no built-in simulation covers a physics you need, please
[open an issue](https://github.com/matnoel/EasyFEA/issues) to discuss it.

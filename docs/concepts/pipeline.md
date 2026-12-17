(howto-pipeline)=
(concepts-pipeline)=

# How a simulation builds its system

A physics in EasyFEA only lists its terms. Every simulation turns them into one linear system $\Arm \, \xrm = \brm$ the same way, and {py:meth}`~easyfea.simulations._Simu.solve` solves it.

## One equation for every physics

Every simulation solves

$$
\Krm \, \urm + \Crm \, \vrm + \Mrm \, \arm = \Frm - \Rrm
$$

with $\urm$ the displacement or the unknown values, $\vrm$ their rate, $\arm$ their acceleration, $\Frm$ the external load and $\Rrm$ the internal force of the nonlinear terms. An internal force opposes the load, so it is subtracted from it. A static problem only has $\Krm$, a diffusion problem adds $\Crm$, a dynamic one adds $\Mrm$.

(howto-pipeline-operators)=
## Terms fill the equation

A simulation lists its terms in {py:meth}`~easyfea.simulations._Simu.get_list_term`. A term is one integral of the weak form, computed on every element by an operator. {ref}`fem-operators` explains how an operator integrates a form into element matrices and vectors; this page explains where they go. A term's letters say where each element array goes:

- `K`: a matrix applied to $\urm$.
- `C`: a matrix applied to $\vrm$.
- `M`: a matrix applied to $\arm$.
- `F`: a vector added to the external load.
- `R`: a vector, an internal force.

The element arrays of every term are summed, node by node, into the global $\Krm$, $\Crm$, $\Mrm$, $\Frm$ and $\Rrm$. For instance, {py:class}`~easyfea.simulations.mechanics.Elastic` lists a stiffness term in `K` and a mass term in `M`; with Rayleigh damping, it adds the same two integrals, scaled, in `C`. A nonlinear operator returns a tangent and an internal force together, so its term is declared `"KR"`. The loads you add, such as {py:meth}`~easyfea.simulations._Simu.add_surface_load`, go into $\Frm$.

Writing a new physics means writing this list.

```{seealso}
- {ref}`fem-operators`: the operators, the fields they act on and the forms you can write
- {ref}`howto-subclass-a-simulation` and {ref}`howto-extend-a-simulation`
```

## The time scheme makes one system per step

The time scheme turns the equation into one system $\Arm \, \xrm = \brm$ per step. $\Arm$ combines $\Krm$, $\Crm$ and $\Mrm$. $\brm$ is $\Frm - \Rrm$ minus what is already known from the previous step.

| Problem   | Scheme                                                       | $\Arm$                                                                          |
| --------- | ------------------------------------------------------------ | ------------------------------------------------------------------------------- |
| static    | {py:class}`~easyfea.simulations.time_schemes.Elliptic`       | $\Krm$                                                                          |
| diffusion | {py:class}`~easyfea.simulations.time_schemes.Parabolic`      | $\Krm + \frac{1}{\alpha \dt} \Crm$                                              |
| dynamics  | {py:class}`~easyfea.simulations.time_schemes.hyperbolic.Newmark` | $\Krm + \frac{\gamma}{\beta \dt} \Crm + \frac{1}{\beta \dt^2} \Mrm$         |

Once $\xrm$ is solved, the scheme updates $\urm$, $\vrm$ and $\arm$ from it. Other schemes are in the how-to.

```{seealso}
{ref}`howto-choose-a-time-scheme`.
```

## Boundary conditions

Dirichlet values are not written into $\Arm$ or $\brm$. The solver removes the known dofs from the unknowns and moves their values to the right-hand side.

```{seealso}
{ref}`howto-add-boundary-conditions` and {ref}`howto-choose-a-solver`.
```

(howto-pipeline-nonlinear-operators)=
(howto-pipeline-newton)=
## Linear and nonlinear

A linear problem's terms do not depend on the solution, so they and $\Arm$ are kept between solves, and each solve only builds $\brm$. They are rebuilt when the scheme's coefficients change or after `request_update`.

A nonlinear problem's terms depend on the solution, so the equation cannot be solved in one go. Newton starts from the last step and improves a guess. At each iteration it:

1. Evaluates every term at the guess. A nonlinear term returns its internal force in `R` and, in `K`, its tangent: how that force changes when the guess changes.
2. Assembles $\Arm$ from $\Krm$, $\Crm$ and $\Mrm$ with the time scheme, as for a linear problem. $\Krm$ now holds the tangent.
3. Assembles $\brm$, what the guess leaves out of balance in the equation:

   $$
   \brm = \Frm - \Rrm - (\Krm \, \urm + \Crm \, \vrm + \Mrm \, \arm)
   $$

   where the products only run over the linear terms: a nonlinear term's force is already in $\Rrm$.
4. Solves $\Arm \, \Delta \xrm = \brm$ and adds $\Delta \xrm$ to the guess. The time scheme updates $\urm$, $\vrm$ and $\arm$ from it.

It stops when $\brm$ or $\Delta \xrm$ is small: $\brm = 0$ means the guess satisfies the equation. The tangent is what makes the correction right: near the guess, $\Rrm(\urm + \Delta \urm) \approx \Rrm(\urm) + \Krm \, \Delta \urm$, so step 4 solves the equation linearized at the guess.

```{seealso}
{ref}`howto-choose-a-nonlinear-strategy`.
```

## What `solve()` does

{py:meth}`~easyfea.simulations._Simu.solve` solves one step. It takes the problem types solved together in one system, builds or reuses their terms, assembles $\Arm$ and $\brm$, applies the Dirichlet conditions and solves, once or until Newton converges. It then updates the values with the time scheme and commits the step. The time loop is not inside `solve()`: you call `simu.solve()` at each step, then {py:meth}`~easyfea.simulations._Simu.save_iter`.

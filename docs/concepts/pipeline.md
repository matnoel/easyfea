(howto-pipeline)=
(concepts-pipeline)=

# How a simulation builds its system

A physics in EasyFEA only lists its terms. Every simulation turns them into one linear system $\Arm \, \Delta \xrm = \brm$ the same way, with $\Arm$ the effective matrix and $\brm$ the effective load, and {py:meth}`~easyfea.simulations._Simu.solve` solves it.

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

A step solves for one set of values $\xrm$: $\urm_{t^{n+1}}$ for most schemes, $\arm_{t^n}$ for the explicit one. The equation is written at one time $t$ of the step: the end $t^{n+1}$ for most schemes, the start $t^n$ for the explicit one, and in between for HHT, where $\urm_t = (1 - \alpha) \, \urm_{t^{n+1}} + \alpha \, \urm_{t^n}$. The time scheme gives $\urm_t$, $\vrm_t$ and $\arm_t$ from $\xrm$ and the previous step, so the equation depends on $\xrm$ alone. What it leaves out of balance is the **effective load**:

$$
\brm(\xrm) = \Frm_t - \Rrm - (\Krm \, \urm_t + \Crm \, \vrm_t + \Mrm \, \arm_t)
$$

where the products only run over the linear terms: a nonlinear term's force is already in $\Rrm$. A step looks for the $\xrm$ that makes $\brm(\xrm) = 0$. The **effective matrix** is how $\brm$ changes with $\xrm$. Every scheme is linear in $\xrm$, so the chain rule gives it with three numbers set by the scheme:

$$
\Arm = -\dpartial{\brm}{\xrm} = \lambda_u \, \Krm + \lambda_v \, \Crm + \lambda_a \, \Mrm, \qquad
\lambda_u = \dpartial{\urm_t}{\xrm}, \quad
\lambda_v = \dpartial{\vrm_t}{\xrm}, \quad
\lambda_a = \dpartial{\arm_t}{\xrm}
$$

EasyFEA reads the $\lambda$ off by evaluating $\urm_t$, $\vrm_t$ and $\arm_t$ at $\xrm = 1$, with the previous step at rest. Each step solves

$$
\Arm \, \Delta \xrm = \brm(\xrm)
$$

In a linear problem, $\brm$ is linear in $\xrm$, so one solve from $\xrm = 0$ gives the answer: $\Arm \, \xrm = \brm(0)$. A nonlinear problem repeats the solve, as described below.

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

**Linear.** $\Krm$, $\Crm$ and $\Mrm$ do not depend on the solution, so $\Arm$ only changes with the scheme's $\lambda$. It is built once and kept between steps, and each step only builds $\brm(0)$, from the new load and the previous step. $\Arm$ is rebuilt when the $\lambda$ change, for instance with a new `dt`, or after `request_update`.

**Nonlinear.** The terms depend on the solution, so $\Arm$ and $\brm$ do too, and one solve is not enough. Newton starts from the last step and improves a guess of $\xrm$. At each iteration it:

1. Evaluates every term at the guess. A nonlinear term returns its internal force in `R` and, in `K`, its tangent: how that force changes when the guess changes.
2. Builds $\Arm$ and $\brm$ at the guess, as above. $\Krm$ holds the tangent, so $\Arm$ is rebuilt at every iteration.
3. Solves $\Arm \, \Delta \xrm = \brm$ and adds $\Delta \xrm$ to the guess.

It stops when $\brm$ or $\Delta \xrm$ is small: $\brm = 0$ means the guess satisfies the equation. $\Arm$ is what makes the correction right: near the guess, $\brm(\xrm + \Delta \xrm) \approx \brm(\xrm) - \Arm \, \Delta \xrm$, and the $\Delta \xrm$ of step 3 brings this to zero. The tangent in $\Krm$ is the part of $\Arm$ that comes from $\Rrm$.

```{seealso}
{ref}`howto-choose-a-nonlinear-strategy`.
```

## What `solve()` does

{py:meth}`~easyfea.simulations._Simu.solve` solves one step. It takes the problem types solved together in one system, builds or reuses their terms, assembles $\Arm$ and $\brm$, applies the Dirichlet conditions and solves, once or until Newton converges. It then updates the values with the time scheme and commits the step. The time loop is not inside `solve()`: you call `simu.solve()` at each step, then {py:meth}`~easyfea.simulations._Simu.save_iter`.

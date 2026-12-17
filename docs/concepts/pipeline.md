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

A step solves for one set of values $\xrm$: $\urm^{n+1}$ for most schemes, $\arm^n$ for the explicit one. The equation is written at one time $t$ of the step: the end $t_{n+1}$ for most schemes, the start $t_n$ for the explicit one, and in between for HHT. At that time it reads

$$
\Krm \, \urm_t + \Crm \, \vrm_t + \Mrm \, \arm_t = \Frm_t - \Rrm
$$

The time scheme gives $\urm_t$, $\vrm_t$ and $\arm_t$ from $\xrm$ and the previous step's $\urm^n$, $\vrm^n$ and $\arm^n$. For HHT, $\urm_t = (1 - \alpha) \, \urm^{n+1} + \alpha \, \urm^n$. Every scheme is linear in $\xrm$, so each value is a number times $\xrm$ plus its value at $\xrm = 0$, what the previous step alone gives:

$$
\urm_t = c_K \, \xrm + \urm_t(0), \qquad
\vrm_t = c_C \, \xrm + \vrm_t(0), \qquad
\arm_t = c_M \, \xrm + \arm_t(0)
$$

The three numbers are how the values change with $\xrm$:

$$
c_K = \dpartial{\urm_t}{\xrm}, \qquad
c_C = \dpartial{\vrm_t}{\xrm}, \qquad
c_M = \dpartial{\arm_t}{\xrm}
$$

EasyFEA reads them off by evaluating $\urm_t$, $\vrm_t$ and $\arm_t$ at $\xrm = 1$, with the previous step at rest. Put into the equation, what multiplies $\xrm$ stays on the left and the rest moves to the right:

$$
\underbrace{(c_K \, \Krm + c_C \, \Crm + c_M \, \Mrm)}_{\Arm} \, \xrm
= \underbrace{\Frm_t - \Rrm - (\Krm \, \urm_t(0) + \Crm \, \vrm_t(0) + \Mrm \, \arm_t(0))}_{\brm}
$$

So $\Arm$ is $\Krm$, $\Crm$ and $\Mrm$ summed with three numbers set by the scheme, and $\brm$ is the load minus what the previous step already gives. $\urm_t(0)$ is not $\urm^n$ in general:

- Newmark: $\urm_t = \xrm$, so $c_K = 1$ and $\urm_t(0) = 0$. Its acceleration is $\arm_t = (\xrm - \tilde{\urm}) / (\beta \dt^2)$, with $\tilde{\urm} = \urm^n + \dt \, \vrm^n + \frac{\dt^2}{2} (1 - 2 \beta) \, \arm^n$, so $c_M = 1 / (\beta \dt^2)$ and $\arm_t(0) = -\tilde{\urm} / (\beta \dt^2)$. Likewise $c_C = \gamma / (\beta \dt)$.
- HHT: $c_K = 1 - \alpha$ and $\urm_t(0) = \alpha \, \urm^n$.
- Explicit: $\urm_t = \urm^n$ and $\vrm_t = \vrm^n$ do not depend on $\xrm = \arm^n$, so $c_K = c_C = 0$, $c_M = 1$ and $\arm_t(0) = 0$.

| Problem            | Scheme                                                                  | $\xrm$     | $\Arm$                                                              |
| ------------------ | ----------------------------------------------------------------------- | ---------- | ------------------------------------------------------------------- |
| static             | {py:class}`~easyfea.simulations.time_schemes.Elliptic`                  | $\urm$     | $\Krm$                                                              |
| diffusion          | {py:class}`~easyfea.simulations.time_schemes.Parabolic`                 | $\urm$     | $\Krm + \frac{1}{\alpha \dt} \Crm$                                  |
| dynamics           | {py:class}`~easyfea.simulations.time_schemes.hyperbolic.Newmark`        | $\urm$     | $\Krm + \frac{\gamma}{\beta \dt} \Crm + \frac{1}{\beta \dt^2} \Mrm$ |
| explicit dynamics  | {py:class}`~easyfea.simulations.time_schemes.hyperbolic.EulerExplicit`  | $\arm$     | $\Mrm$                                                              |

A static problem has no $\vrm_t$ or $\arm_t$: $c_C = c_M = 0$ and $\Arm = \Krm$. Once $\xrm$ is solved, the scheme updates $\urm^{n+1}$, $\vrm^{n+1}$ and $\arm^{n+1}$ from it. Other schemes are in the how-to.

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

**Linear.** $\Krm$, $\Crm$ and $\Mrm$ do not depend on the solution, so $\Arm$ only changes with the scheme's three numbers. It is built once and kept between steps, and each step only builds $\brm$, from the new load and the previous step. $\Arm$ is rebuilt when the numbers change, for instance with a new `dt`, or after `request_update`.

**Nonlinear.** The terms depend on the solution, so $\Arm$ and $\brm$ do too, and one solve is not enough. Newton starts from the last step and improves a guess of $\xrm$. At each iteration it:

1. Evaluates every term at the guess. A nonlinear term returns its internal force in `R` and, in `K`, its tangent: how that force changes when the guess changes.
2. Builds $\Arm = c_K \, \Krm + c_C \, \Crm + c_M \, \Mrm$ with the same three numbers as above, but with $\Krm$, $\Crm$ and $\Mrm$ taken at the guess, $\Krm$ holding the tangent. $\Arm$ is rebuilt at every iteration.
3. Builds $\brm$ with the same formula, at the guess: $\urm_t$, $\vrm_t$ and $\arm_t$ are those of the guess, so $\brm$ is what the guess leaves out of balance in the equation,

   $$
   \brm = \Frm_t - \Rrm - (\Krm \, \urm_t + \Crm \, \vrm_t + \Mrm \, \arm_t)
   $$

   where the products only run over the linear terms: a nonlinear term's force is already in $\Rrm$.
4. Solves $\Arm \, \Delta \xrm = \brm$ and adds $\Delta \xrm$ to the guess.

It stops when $\brm$ or $\Delta \xrm$ is small: $\brm = 0$ means the guess satisfies the equation. $\Arm$ is what makes the correction right: it is how $\brm$ changes with the guess, so near the guess $\brm(\xrm + \Delta \xrm) \approx \brm(\xrm) - \Arm \, \Delta \xrm$, and the $\Delta \xrm$ of step 4 brings this to zero. The tangent in $\Krm$ is the part of $\Arm$ that comes from $\Rrm$. A linear step is the same computation done once from $\xrm = 0$: that is why its $\brm$ holds $\urm_t(0)$, $\vrm_t(0)$ and $\arm_t(0)$.

```{seealso}
{ref}`howto-choose-a-nonlinear-strategy`.
```

## What `solve()` does

{py:meth}`~easyfea.simulations._Simu.solve` solves one step. It takes the problem types solved together in one system, builds or reuses their terms, assembles $\Arm$ and $\brm$, applies the Dirichlet conditions and solves, once or until Newton converges. It then updates the values with the time scheme and commits the step. The time loop is not inside `solve()`: you call `simu.solve()` at each step, then {py:meth}`~easyfea.simulations._Simu.save_iter`.

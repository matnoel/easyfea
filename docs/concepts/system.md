(howto-pipeline)=
(concepts-pipeline)=

# How a simulation builds its system

A physics in EasyFEA only lists its terms. At each step, every simulation turns them into a linear system the same way, and {py:meth}`~easyfea.simulations._Simu.solve` solves it:

$$
\Arm \, \xrm = \brm
$$

with $\xrm$ the unknown of the step, $\Arm$ the effective matrix and $\brm$ the effective load. This page explains where they come from.

## One equation for every physics

Every simulation solves

$$
\Krm \, \urm + \Crm \, \vrm + \Mrm \, \arm = \Frm
$$

with $\urm$ the nodal values of the field (the displacement, the temperature…), $\vrm = \dot{\urm}$ their rate, $\arm = \ddot{\urm}$ their acceleration and $\Frm$ the external load. A static problem only has $\Krm$, a diffusion problem adds $\Crm$, a dynamic one adds $\Mrm$.

(howto-pipeline-operators)=
A simulation lists the terms that fill this equation in {py:meth}`~easyfea.simulations._Simu.get_list_term`, and {ref}`fem-operators` explains how their local element arrays are computed.

```{seealso}
{ref}`howto-subclass-a-simulation` and {ref}`howto-extend-a-simulation`.
```

## The time scheme makes one system per step

Each step solves for one unknown $\xrm$, chosen by the time scheme: the new $\urm$ for most schemes, the new $\arm$ for the explicit one. The scheme also chooses the evaluation time $t$ of the step, at which the equation is written:

$$
\Krm \, \urm_t + \Crm \, \vrm_t + \Mrm \, \arm_t = \Frm_t
$$

The scheme gives $\urm_t(\xrm)$, $\vrm_t(\xrm)$ and $\arm_t(\xrm)$, the values at $t$, from $\xrm$ and the previous step's $\urm$, $\vrm$ and $\arm$. Each is affine in $\xrm$: a number times $\xrm$, plus a part known from the previous step. $\Frm_t$ is the load at $t$.

The **effective load** is what $\xrm$ leaves out of balance, the right side minus the left:

$$
\brm(\xrm) = \Frm_t - (\Krm \, \urm_t(\xrm) + \Crm \, \vrm_t(\xrm) + \Mrm \, \arm_t(\xrm))
$$

A step looks for the $\xrm$ that makes $\brm(\xrm) = 0$. The **effective matrix** is how $\brm$ changes with $\xrm$:

$$
\Arm = -\dpartial{\brm}{\xrm}
= \dpartial{\urm_t}{\xrm} \, \Krm + \dpartial{\vrm_t}{\xrm} \, \Crm + \dpartial{\arm_t}{\xrm} \, \Mrm
$$

where $\dpartial{\urm_t}{\xrm}$, $\dpartial{\vrm_t}{\xrm}$ and $\dpartial{\arm_t}{\xrm}$ are numbers set by the scheme (times the identity). $\Arm$ does not depend on $\xrm$. Put $\urm_t(\xrm)$, $\vrm_t(\xrm)$ and $\arm_t(\xrm)$ into the equation at $t$: the parts with $\xrm$ go to the left and give $\Arm \, \xrm$, everything else, the load and the previous step's values, goes to the right and gives $\brm$. The step is the linear system

$$
\Arm \, \xrm = \brm
$$

solved once.

$\Arm$ is built once and kept between steps; it is rebuilt when the scheme's numbers change, for instance with a new `dt`, or after `request_update`.

```{seealso}
{ref}`howto-choose-a-time-scheme`.
```

## Boundary conditions

Dirichlet values are not written into $\Arm$ or $\brm$. The solver removes the known dofs from the system and moves their values to the right-hand side. A connection between beams, such as {py:meth}`~easyfea.simulations.mechanics.structural.Beam.add_connection`, is imposed with Lagrange multipliers instead: each constraint adds one row and one unknown to the system.

```{seealso}
{ref}`howto-add-boundary-conditions` and {ref}`howto-choose-a-solver`.
```

## Several problems

A simulation can hold several problems, each with its own field, and EasyFEA solves them in a staggered or a monolithic scheme. Staggered, {py:meth}`~easyfea.simulations._Simu.solve` builds and solves one system per problem, one after the other: {py:class}`~easyfea.simulations.mechanics.fracture.PhaseField` solves the damage, then the displacement, and repeats until they agree. Monolithic, coupled fields form one system: {py:class}`~easyfea.simulations.mechanics.IncompressibleHyperelastic` solves the displacement and the pressure together.

(howto-pipeline-nonlinear-operators)=
(howto-pipeline-newton)=
## Nonlinear problems

A nonlinear term does not fit in $\Krm \, \urm$: its force depends on the solution in another way. It gives an **internal force** $\Rrm(\urm, \vrm, \arm)$, which opposes the load:

$$
\Krm \, \urm + \Crm \, \vrm + \Mrm \, \arm = \Frm - \Rrm(\urm, \vrm, \arm)
$$

At the evaluation time, $\Rrm_t(\xrm)$ is that force at $\urm_t(\xrm)$, $\vrm_t(\xrm)$ and $\arm_t(\xrm)$. The effective load and the effective matrix each gain a part from it:

$$
\brm(\xrm) = \Frm_t - \Rrm_t(\xrm) - (\Krm \, \urm_t(\xrm) + \Crm \, \vrm_t(\xrm) + \Mrm \, \arm_t(\xrm))
$$

$$
\Arm(\xrm) = \dpartial{\urm_t}{\xrm} \left( \Krm + \dpartial{\Rrm_t}{\urm_t}(\xrm) \right) + \dpartial{\vrm_t}{\xrm} \left( \Crm + \dpartial{\Rrm_t}{\vrm_t}(\xrm) \right) + \dpartial{\arm_t}{\xrm} \left( \Mrm + \dpartial{\Rrm_t}{\arm_t}(\xrm) \right)
$$

$\Krm$, $\Crm$, $\Mrm$ and the scheme's numbers stay constant: only the tangents of $\Rrm_t$ make $\Arm$ depend on $\xrm$. A nonlinear term returns them in its `K`, `C` and `M` slots, next to $\Rrm_t$ in its `R` slot, and they are scaled by the scheme's numbers like the linear matrices. $\brm$ is no longer affine, so one solve is not enough.

A nonlinear strategy iterates instead. It starts from a guess of $\xrm$, the last step, and corrects it. Near the guess, $\brm(\xrm + \Delta \xrm) \approx \brm(\xrm) - \Arm(\xrm) \, \Delta \xrm$, so each iteration solves

$$
\Arm(\xrm) \, \Delta \xrm = \brm(\xrm)
$$

and adds $\Delta \xrm$ to the guess. At each iteration, every nonlinear term is evaluated at the guess. The strategy stops when $\brm$ or $\Delta \xrm$ is small: $\brm = 0$ means the guess satisfies the equation.

```{seealso}
{ref}`howto-choose-a-nonlinear-strategy`.
```

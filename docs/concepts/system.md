(howto-pipeline)=
(concepts-pipeline)=

# How a simulation builds its system

A physics in EasyFEA only lists its terms. Every simulation turns them into one linear system $\Arm(\xrm) \, \Delta \xrm = \brm(\xrm)$ the same way, with $\Arm$ the effective matrix and $\brm$ the effective load, and {py:meth}`~easyfea.simulations._Simu.solve` solves it.

## One equation for every physics

Every simulation solves

$$
\Krm \, \urm + \Crm \, \vrm + \Mrm \, \arm = \Frm - \Rrm
$$

with $\urm$ the nodal values of the field (the displacement, the temperature…), $\vrm = \dot{\urm}$ their rate, $\arm = \ddot{\urm}$ their acceleration, $\Frm$ the external load and $\Rrm$ the internal force of the nonlinear terms. An internal force opposes the load, so it is subtracted from it. A static problem only has $\Krm$, a diffusion problem adds $\Crm$, a dynamic one adds $\Mrm$.

(howto-pipeline-operators)=
A simulation lists the terms that fill this equation in {py:meth}`~easyfea.simulations._Simu.get_list_term`, and {ref}`fem-operators` explains how their local element arrays are computed.

```{seealso}
{ref}`howto-subclass-a-simulation` and {ref}`howto-extend-a-simulation`.
```

## The time scheme makes one system per step

Each step solves for one unknown $\xrm$, chosen by the time scheme: the new $\urm$ for most schemes, the new $\arm$ for the explicit one. The scheme also chooses the evaluation time $t$ of the step, at which the equation is written:

$$
\Krm \, \urm_t + \Crm \, \vrm_t + \Mrm \, \arm_t = \Frm_t - \Rrm_t
$$

The scheme gives $\urm_t(\xrm)$, $\vrm_t(\xrm)$ and $\arm_t(\xrm)$, the values at $t$, from $\xrm$ and the previous step's $\urm$, $\vrm$ and $\arm$. Each is affine in $\xrm$: a number times $\xrm$, plus a part known from the previous step. $\Frm_t$ is the load at $t$, and $\Rrm_t(\xrm)$ the internal force at $\urm_t(\xrm)$ and $\vrm_t(\xrm)$.

The **effective load** is what $\xrm$ leaves out of balance, the right side minus the left:

$$
\brm(\xrm) = \Frm_t - \Rrm_t(\xrm) - (\Krm \, \urm_t(\xrm) + \Crm \, \vrm_t(\xrm) + \Mrm \, \arm_t(\xrm))
$$

Here $\Krm$, $\Crm$ and $\Mrm$ only hold the linear terms, those that do not depend on $\xrm$: a nonlinear term's force is entirely in $\Rrm_t$. A step looks for the $\xrm$ that makes $\brm(\xrm) = 0$. The **effective matrix** is how $\brm$ changes with $\xrm$. By the chain rule,

$$
\Arm(\xrm) = -\dpartial{\brm}{\xrm}
= \dpartial{\urm_t}{\xrm} \left( \Krm + \dpartial{\Rrm_t}{\urm_t}(\xrm) \right) + \dpartial{\vrm_t}{\xrm} \left( \Crm + \dpartial{\Rrm_t}{\vrm_t}(\xrm) \right) + \dpartial{\arm_t}{\xrm} \, \Mrm
$$

where $\dpartial{\urm_t}{\xrm}$, $\dpartial{\vrm_t}{\xrm}$ and $\dpartial{\arm_t}{\xrm}$ are numbers set by the scheme (times the identity), the same for every $\xrm$. $\Krm$, $\Crm$ and $\Mrm$ are constant too, so only the tangents of $\Rrm_t$ make $\Arm$ depend on $\xrm$.

In a linear problem, there is no $\Rrm_t$ and $\Arm$ does not depend on $\xrm$, so $\brm$ is affine: $\brm(\xrm) = \brm(0) - \Arm \, \xrm$. One solve from $\xrm = 0$ gives the answer, $\Arm \, \xrm = \brm(0)$. $\Arm$ is built once and kept between steps; it is rebuilt when the scheme's numbers change, for instance with a new `dt`, or after `request_update`.

```{seealso}
{ref}`howto-choose-a-time-scheme`.
```

## Boundary conditions

Dirichlet values are not written into $\Arm$ or $\brm$. The solver removes the known dofs from the system and moves their values to the right-hand side.

```{seealso}
{ref}`howto-add-boundary-conditions` and {ref}`howto-choose-a-solver`.
```

(howto-pipeline-nonlinear-operators)=
(howto-pipeline-newton)=
## Nonlinear problems: Newton

A nonlinear problem's terms depend on $\xrm$, so one solve is not enough. Newton starts from the last step and improves a guess of $\xrm$. At each iteration it:

1. Evaluates every nonlinear term at the guess. It returns its internal force $\Rrm_t(\xrm)$ and its tangent $\dpartial{\Rrm_t}{\urm_t}(\xrm)$, plus $\dpartial{\Rrm_t}{\vrm_t}(\xrm)$ if it depends on the rate: how that force changes when the guess changes.
2. Builds $\Arm(\xrm)$ and $\brm(\xrm)$ at the guess, as above. $\Arm(\xrm)$ changes with the guess, so it is rebuilt at every iteration.
3. Solves $\Arm(\xrm) \, \Delta \xrm = \brm(\xrm)$ and adds $\Delta \xrm$ to the guess.

It stops when $\brm$ or $\Delta \xrm$ is small: $\brm = 0$ means the guess satisfies the equation. $\Arm(\xrm)$ is what makes the correction right: near the guess, $\brm(\xrm + \Delta \xrm) \approx \brm(\xrm) - \Arm(\xrm) \, \Delta \xrm$, and the $\Delta \xrm$ of step 3 brings this to zero.

```{seealso}
{ref}`howto-choose-a-nonlinear-strategy`.
```

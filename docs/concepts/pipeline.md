(howto-pipeline)=
(concepts-pipeline)=

# Inside `simu.solve()`

A physics in EasyFEA only declares what to integrate: its terms. {py:meth}`~easyfea.simulations._Simu.solve` does the rest, the same way for every physics: it builds the linear system $\Arm \, \xrm = \brm$, applies the boundary conditions, solves it and stores the result.

The time scheme decides how the system is built at each step. A nonlinear problem rebuilds and solves it until it converges.

## The call at a glance

```text
simu.solve()
│
├─ for each monolithic problem                      _get_monolithic_problems
│  │
│  ├─ linear                                        Problem.solve
│  │   ├─ terms → contributions                     get_contributions
│  │   │     (kept from the last solve unless request_update)
│  │   │     └─ get_list_term + integrate_terms     _get_list_contribution
│  │   ├─ A and b with the time scheme              assemble_system
│  │   │     (A kept while the scheme's coefs are unchanged)
│  │   └─ Dirichlet + backend → x                   System.solve
│  │
│  ├─ nonlinear                                     Newton
│  │   └─ until converged:
│  │       ├─ terms → contributions at x            get_list_term + integrate_terms
│  │       ├─ tangent A and b = −R(x)               assemble_system(x)
│  │       ├─ Dirichlet + backend → Δx              System.solve
│  │       └─ x ← x + Δx
│  │
│  └─ x → u, v, a at step n+1                       time_scheme.evaluate_tnp1
│                                                   _set_dofs_values
│
├─ commit the internal and external states          _commit_internal_and_external_states
│
└─ return the solution
```

The time loop is not inside `solve()`. You call `simu.solve()` at each step, then {py:meth}`~easyfea.simulations._Simu.save_iter`. Names starting with an underscore are internals. A monolithic problem is a set of fields solved together in one system.

## One equation for every physics

Every simulation solves

$$
\Krm \, \urm + \Crm \, \vrm + \Mrm \, \arm = \Frm - \Rrm
$$

with $\vrm$ the velocity, $\arm$ the acceleration, $\Frm$ the external load and $\Rrm$ the internal force of the nonlinear terms. A static problem only has $\Krm$, a diffusion problem adds $\Crm$, a dynamic one adds $\Mrm$.

(howto-pipeline-operators)=
## Terms

A simulation lists its terms in `get_list_term`. A term is one integral of the weak form. Its letter says which part of the equation it fills:

- `K`: applied to $\urm$.
- `C`: applied to $\vrm$.
- `M`: applied to $\arm$.
- `F`: an external load.
- `R`: an internal force, for nonlinear terms, subtracted from $\Frm$.

A term is evaluated on every element and its element arrays are summed into the global system. Writing a new physics means writing this list.

```{seealso}
{ref}`howto-subclass-a-simulation` and {ref}`howto-extend-a-simulation`.
```

## Time scheme: one system per step

The time scheme turns the equation into one system $\Arm \, \xrm = \brm$ per step. $\Arm$ combines $\Krm$, $\Crm$ and $\Mrm$. $\brm$ is the load minus what is already known from the previous step.

| Problem   | Scheme                                                       | $\Arm$                                                                          |
| --------- | ------------------------------------------------------------ | ------------------------------------------------------------------------------- |
| static    | {py:class}`~easyfea.simulations.time_schemes.Elliptic`       | $\Krm$                                                                          |
| diffusion | {py:class}`~easyfea.simulations.time_schemes.Parabolic`      | $\Krm + \frac{1}{\alpha \dt} \Crm$                                              |
| dynamics  | {py:class}`~easyfea.simulations.time_schemes.hyperbolic.Newmark` | $\Krm + \frac{\gamma}{\beta \dt} \Crm + \frac{1}{\beta \dt^2} \Mrm$         |

Other schemes are in the how-to.

```{seealso}
{ref}`howto-choose-a-time-scheme`.
```

## Boundary conditions

Loads go into $\brm$. Dirichlet values are not written into $\Arm$ or $\brm$. The solver removes the known dofs from the unknowns and moves their values to the right-hand side.

```{seealso}
{ref}`howto-add-boundary-conditions` and {ref}`howto-choose-a-solver`.
```

(howto-pipeline-nonlinear-operators)=
(howto-pipeline-newton)=
## Linear and nonlinear

- Linear: the terms and $\Arm$ are kept between solves. Each solve builds $\brm$ and solves. They are rebuilt when the scheme's coefficients change or after `request_update`.
- Nonlinear: the terms depend on the solution, so Newton evaluates them again at each iteration. $\Arm$ is the tangent and $\brm = -\Rrm$. Each iteration solves

  $$
  \Arm(\urm) \, \Delta \urm = - \Rrm(\urm)
  $$

  and adds $\Delta \urm$, until the norm of $\brm$ or of $\Delta \urm$ is small.

```{seealso}
{ref}`howto-choose-a-nonlinear-strategy`.
```

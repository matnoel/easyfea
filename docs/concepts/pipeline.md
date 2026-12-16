(howto-pipeline)=
(concepts-pipeline)=

# Inside `solve()`

One {py:meth}`~easyfea.simulations._Simu.solve` call integrates the simulation's terms, assembles $\Arm \, \xrm = \brm$ for the time scheme, imposes the boundary conditions, solves, and stores the new state. This page follows it through its method names, to debug or extend it. For the chain from geometry to results, see {doc}`/beginners_guide/hello_world` and {ref}`howto-create-a-simulation`.

______________________________________________________________________

## One equation, one matrix

A simulation solves $\Krm \, \urm_t + \Crm \, \vrm_t + \Mrm \, \arm_t = \Frm_t$. Its time scheme, in {py:mod}`easyfea.simulations.time_schemes`, turns the unknown $\xrm$ of the step and the state $(\urm^n, \vrm^n, \arm^n)$ into the evaluation point $(\urm_t, \vrm_t, \arm_t)$ with `evaluate_t`. The coefficients of

$$\Arm = \alpha_\Krm \, \Krm + \alpha_\Crm \, \Crm + \alpha_\Mrm \, \Mrm$$

are `coefs`: `evaluate_t` at $\xrm = 1$ from rest.

| Scheme                                                                                | Unknown          | $(\alpha_\Krm, \alpha_\Crm, \alpha_\Mrm)$                |
| ------------------------------------------------------------------------------------- | ---------------- | -------------------------------------------------------- |
| {py:class}`~easyfea.simulations.time_schemes.Elliptic`                                | $\urm$           | $(1, 0, 0)$                                              |
| {py:class}`~easyfea.simulations.time_schemes.Parabolic` (weight $\alpha$)   | $\urm^{n+1}$     | $(1, \; 1/(\alpha \dt), \; 0)$                           |
| {py:class}`~easyfea.simulations.time_schemes.hyperbolic.Newmark` ($\beta$, $\gamma$)  | $\urm^{n+1}$     | $(1, \; \gamma/(\beta \dt), \; 1/(\beta \dt^2))$         |

The other hyperbolic schemes, `EulerExplicit`, `EulerImplicit`, `HHT` and `Midpoint`, are listed in the time-scheme how-to.

```{seealso}
{ref}`howto-choose-a-time-scheme` to pick and set the scheme.
```

______________________________________________________________________

## The call chain

```text
simu.solve(x0)
├─ for each monolithic problem (_get_monolithic_problems)
│  └─ _solve_problem_type
│     ├─ Problem.solve(backend)             linear
│     │  ├─ assemble_system → A, b
│     │  └─ System.solve(A, b, constraints, backend)
│     ├─ Newton loop                        nonlinear: assemble_system(x) at each iterate
│     └─ time_scheme.evaluate_tnp1 → _set_dofs_values
└─ _commit_internal_and_external_states
```

A problem is its fields solved together as one system: `u` by default, `[u | p]` for {py:class}`~easyfea.simulations.mechanics.IncompressibleHyperelastic`. Steps 1–3 are the body of `assemble_system` and `System.solve`; step 4 follows the solve.

______________________________________________________________________

(howto-pipeline-operators)=

## 1. Integrate

Each simulation implements `get_list_term`, which returns a list of `Term`: an operator, the fields it couples and a scale. Each term is integrated over every mesh group into one **contribution** per slot it fills, kept unsummed:

| Slot | Element array                                          | Reaches                             |
| ---- | ------------------------------------------------------ | ----------------------------------- |
| `K`  | $\Krm_e$, stiffness (the tangent, for nonlinear laws)  | $\Arm$, and $\brm$ through $\urm_t$ |
| `C`  | $\Crm_e$, damping                                      | $\Arm$, and $\brm$ through $\vrm_t$ |
| `M`  | $\Mrm_e$, mass                                         | $\Arm$, and $\brm$ through $\arm_t$ |
| `F`  | $\Frm_e$, an external load                             | $\brm$, added                       |
| `R`  | $\Rrm_e$, an internal force, nonlinear terms only      | $\brm$, subtracted                  |

The operators are the small functions of {py:mod}`easyfea.fem.operators`.

______________________________________________________________________

## 2. Assemble

$\Arm$ is the sum of the `K`, `C` and `M` contributions with the `coefs`; no global $\Krm$, $\Crm$ or $\Mrm$ is built. The right-hand side has one formula, in `Assembly.assemble_vector` and `Problem.assemble_system`:

$$\brm = \Frm_t - \sum \Rrm_e - \sum \left( \Krm_e \, \urm_t + \Crm_e \, \vrm_t + \Mrm_e \, \arm_t \right)$$

- $\Frm_t$ is the Neumann values plus the `F` contributions, weighted between $\Frm^n$ and $\Frm^{n+1}$ by `time_scheme.evaluate_load`.
- $(\urm_t, \vrm_t, \arm_t)$ is `time_scheme.evaluate_t(x, u_n, v_n, a_n)`; a field that is `None` or all zero is skipped.
- The products count only the terms that declare no `R`. A term with an `R` slot has its internal force in $\Rrm_e$, and its `K`, `C` and `M` arrays are its tangent: they go to $\Arm$ only.
- Dirichlet values are not in $\brm$: `System.solve` lifts them.

### Linear: x = 0

The schemes are affine in $\xrm$, so the products at $\xrm = 0$ are the part known from step $n$, and $\Arm \, \xrm = \brm$ gives the whole unknown. For an elliptic problem $\brm = \Frm$. For a parabolic one $\vrm_t = (\xrm - \tilde{\urm}) / (\alpha \dt)$ with $\tilde{\urm} = \urm^n + (1 - \alpha) \dt \, \vrm^n$, so

$$\brm = \Frm^{n+1} + \Crm \, \frac{\tilde{\urm}}{\alpha \dt}$$

A linear problem keeps its contributions and $\Arm$: a new $\brm$ is built at each solve, $\Arm$ again only when the `coefs` change or `request_update` marks it stale. An `R` contribution without a nonlinear strategy raises, as it is integrated at $\urm^n$ and not at $\xrm = 0$.

(howto-pipeline-nonlinear-operators)=

### Nonlinear: x = the iterate

At each Newton iterate `assemble_system(x)` integrates again at the trial fields, nothing is kept. $\Arm$ is then the tangent and $\brm = -\Rrm(\urm)$ is the residual of the whole system: the load minus every internal force, a linear term's $\Krm_e \, \urm_t + \Crm_e \, \vrm_t + \Mrm_e \, \arm_t$ or a nonlinear term's own $\Rrm_e$, which must be **complete**, damping included.

Each operator of {py:mod}`easyfea.fem.operators.nonlinear` returns its own (tangent, residual) pair at the iterate. The residual goes to `R`; the tangent goes to the slot of the variable it differentiates, `K` for $\urm$, `C` for $\vrm$, `M` for $\arm$, so that the one $\Arm$ combination weights it with no special case for the time scheme:

| Operator                                                                         | Contributes                                                                      |
| -------------------------------------------------------------------------------- | -------------------------------------------------------------------------------- |
| {py:func}`~easyfea.fem.operators.nonlinear.second_piola_kirchhoff_stress_tensor` | consistent tangent (material and geometric) and internal residual                |
| {py:func}`~easyfea.fem.operators.nonlinear.active_stress_tensor`                 | fiber active stress: geometric tangent and residual                              |
| {py:func}`~easyfea.fem.operators.nonlinear.kelvin_voigt_damping`                 | viscous stress: tangent and residual, plus the damping matrix for `C`            |
| {py:func}`~easyfea.fem.operators.nonlinear.following_pressure`                   | pressure on the deformed normal: non-symmetric tangent and follower load         |
| {py:func}`~easyfea.fem.operators.nonlinear.penalty_contact`                      | penalty tangent on the active contact set, and the force out of the obstacle     |

______________________________________________________________________

## 3. Constrain and solve

Dirichlet conditions are not written into $\Arm$ and $\brm$. `Problem.get_constraints` gives {py:meth}`~easyfea.solvers.System.solve` a {py:class}`~easyfea.solvers.Constraints`: the known dofs with their values and the Lagrange constraints. {py:class}`~easyfea.solvers.ResolType` says how they are enforced:

- `ResolType.R1`: the known dofs leave the unknowns and their values are lifted into $\brm$. This is the default without Lagrange constraints.
- `ResolType.R2`: a Lagrange multiplier adds one row per constraint. This is the default with them, and the only one that supports them.
- `ResolType.R3`: a penalty puts 1 on the diagonal of the known rows.

The reduced system goes to the linear algebra backend: scipy, PETSc or pypardiso.

```{seealso}
{ref}`howto-choose-a-solver` to pick the backend.
```

______________________________________________________________________

## 4. Update and commit

`time_scheme.evaluate_tnp1` turns $\xrm$ into $(\urm, \vrm, \arm)^{n+1}$ and `_set_dofs_values` stores them. `_commit_internal_and_external_states` then makes the trial internal variables and the external variables the committed ones. `save_iter` is separate: you call it to record the step.

______________________________________________________________________

(howto-pipeline-newton)=

## Nonlinear problems

A problem with a strategy, set by `set_solver_nonlinear_strategy`, goes through it instead of `Problem.solve`. {py:class}`~easyfea.solvers.Newton` repeats steps 1–3 at each iterate $\xrm$, starting from the last converged solution or from `solve(x0=...)`, and solves for the increment:

$$\Arm(\urm) \, \Delta \urm = - \Rrm(\urm)$$

It adds it, $\xrm \leftarrow \xrm + \Delta \xrm$, and stops when the norm of $\brm$ over the free dofs, its ratio to the first, or the norm of $\Delta \xrm$ falls under its tolerance. The prescribed values are increments too: `get_constraints(x)` gives the target and the solve imposes target minus the iterate, so the first norm carries the whole boundary jump.

```{seealso}
{ref}`howto-choose-a-nonlinear-strategy` for the norms, the stopping criteria and the residual history.
```

______________________________________________________________________

## Where to step in

- A new `Term`: {ref}`howto-extend-a-simulation`.
- A new physics, by overriding `get_list_term`: {ref}`howto-subclass-a-simulation`.
- A different linear solver: {ref}`howto-choose-a-solver`.

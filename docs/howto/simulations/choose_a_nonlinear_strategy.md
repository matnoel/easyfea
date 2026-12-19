(howto-choose-a-nonlinear-strategy)=

# Choose a nonlinear strategy

Set how a {py:class}`~easyfea.simulations._Simu` iterates on a nonlinear problem, and
when it decides it has converged.

```{seealso}
- {ref}`howto-choose-a-solver` for the linear solve inside each iteration
- {ref}`howto-choose-a-time-scheme` for dynamics
- {ref}`howto-create-hyperelastic-model` for the material
```

{py:class}`~easyfea.simulations.mechanics.Hyperelastic`,
{py:class}`~easyfea.simulations.mechanics.IncompressibleHyperelastic` and
{py:class}`~easyfea.simulations.mechanics.Inelastic` already come with a strategy, so
most scripts only tune its tolerances.

______________________________________________________________________

(howto-choose-a-nonlinear-strategy-newton)=

## Strategies

A strategy is given to
{py:meth}`~easyfea.simulations._Simu.set_solver_nonlinear_strategy`. EasyFEA ships one:

- {py:class}`~easyfea.solvers.Newton`: Newton-Raphson. Each iteration rebuilds the
  effective matrix $\Arm(\xrm)$ and the effective load $\brm(\xrm)$ at the guess and
  solves for a correction $\Delta \xrm$.

Its options are keyword arguments:

- `abs_tol` (default `1e-50`, effectively off): tolerance on the norm of $\brm(\xrm)$.
- `rel_tol` (default `1e-8`): tolerance on that norm over the first iteration's.
- `inc_tol` (default `1e-8`): tolerance on the norm of $\Delta \xrm$ over the norm of
  $\xrm$.
- `max_iter` (default `50`): iterations before giving up.
- `verbosity` (default `True`): print the relative norm at each iteration.

To write a strategy of your own, see {ref}`howto-create-a-nonlinear-strategy`.

The defaults are those of PETSc's nonlinear solver (SNES): with `abs_tol` off, every
criterion is a ratio, so a default {py:class}`~easyfea.solvers.Newton` stops at the same
accuracy whatever the units.

The three tolerances must lie in `]0, 1[`. The nonlinear simulations take the tolerances
and `max_iter` in their constructor and build the {py:class}`~easyfea.solvers.Newton`
for you; any other simulation is given one.

With no field, the strategy applies to every problem of the simulation. To set it on one
problem only, pass that problem's fields, all of them: a phase-field simulation solves
`U` and `D` one after the other, so
`simu.set_solver_nonlinear_strategy(Newton(), simu.D)` leaves `U` linear; an
{py:class}`~easyfea.simulations.mechanics.IncompressibleHyperelastic` solves `U` and `P`
as one system, so it takes `(Newton(), simu.U, simu.P)`, and `(Newton(), simu.U)`
raises.

______________________________________________________________________

(howto-choose-a-nonlinear-strategy-minimal-example)=

## Minimal example

```{eval-rst}
.. jupyter-execute::

    from easyfea import ElemType, models, simulations
    from easyfea.geoms import Rectangle
    from easyfea.solvers import Newton

    mesh_size = 0.25
    domain = Rectangle((0, 0), (2, 1), mesh_size=mesh_size)
    mesh = domain.create_mesh_2d([], ElemType.QUAD4, is_organised=True)
    material = models.mechanics.hyperelastic.NeoHookean(K=1000.0)
    simu = simulations.mechanics.Hyperelastic(mesh, material)

    nodes_x0 = mesh.get_nodes_where(lambda x, y, z: x == 0)
    nodes_x2 = mesh.get_nodes_where(lambda x, y, z: x == 2)
    simu.add_dirichlet(nodes_x0, [0, 0], ["x", "y"])
    simu.add_dirichlet(nodes_x2, [0.5], ["x"])

    simu.set_solver_nonlinear_strategy(Newton(abs_tol=1e-8, max_iter=15))
    _ = simu.solve()
```

______________________________________________________________________

## Read the convergence

Each iteration solves for the correction $\Delta \xrm$ and adds it to the guess
($\xrm \leftarrow \xrm + \Delta \xrm$), as {ref}`concepts-simulation-nonlinear`
describes:

$$\Arm(\xrm) \, \Delta \xrm = \brm(\xrm)$$

Three quantities are measured:

- `norm`: the 2-norm of $\brm(\xrm)$ over the free dofs only (at a prescribed dof,
  $\brm(\xrm)$ holds the reaction, which never vanishes).
- `rel_norm`: `norm` over the first iteration's `norm`. The printed `relative norm` is
  this one, so it is $1$ at iteration 1.
- $\lVert \Delta \xrm \rVert$: the 2-norm of the whole correction, prescribed dofs
  included, compared to the 2-norm of $\xrm$ after the update.

The first correction also brings the prescribed dofs to their values, so the first
`norm` carries the whole jump of the boundary values. Iteration stops as soon as one
criterion holds:

$$
\texttt{norm} < \texttt{abs\_tol}, \qquad
\texttt{rel\_norm} < \texttt{rel\_tol}, \qquad
\lVert \Delta \xrm \rVert < \texttt{inc\_tol} \, \lVert \xrm \rVert.
$$

`abs_tol` is in the units of your forces: set it only to stop on a residual you know is
small enough in those units.

With the exact tangent the convergence is quadratic: from the second iteration on, the
printed relative norms of the example above fall as
$7 \times 10^{-3} \to 1 \times 10^{-4} \to 3 \times 10^{-8} \to 2 \times 10^{-15}$.

______________________________________________________________________

## When it does not converge

Running out of `max_iter` raises {py:class}`~easyfea.solvers.NotConvergedError`; no
partial solution is returned.

- **Load in smaller steps**, solving between increments so each starts from the last
  converged solution.
- **Raise `max_iter`** only if the norms keep decreasing.
- **Set `abs_tol`** if the residual is already small in your units but `rel_tol` is out
  of reach (a first norm close to zero).

```{warning}
- **Bounds and Newton do not mix.** A phase-field simulation with `Irreversibility.BOUND_CONSTRAIN` cannot use a nonlinear strategy: {py:meth}`~easyfea.simulations._Simu.solve` raises `NotImplementedError`. Use `HISTORY` or `HISTORY_DAMAGE`.
- **{py:class}`~easyfea.solvers.NotConvergedError` is an `AssertionError`.** An `except AssertionError` around a solve catches it, and anything else asserting.
- **The simulation's `verbosity` does not silence Newton.** Pass `Newton(verbosity=False)`.
- **A strategy needs a time scheme that solves for $\urm$.** One whose unknown $\xrm$ is the velocity or the acceleration raises an `AssertionError`.
```

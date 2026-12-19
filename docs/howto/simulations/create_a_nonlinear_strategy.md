(howto-create-a-nonlinear-strategy)=

# Create a nonlinear strategy

A nonlinear strategy is any callable that solves a problem of a
{py:class}`~easyfea.simulations._Simu` from a starting guess. It is given to
{py:meth}`~easyfea.simulations._Simu.set_solver_nonlinear_strategy`, and
{py:class}`~easyfea.solvers.Newton` is the one EasyFEA ships.

```{seealso}
- {ref}`howto-choose-a-nonlinear-strategy` to set a strategy and tune Newton
- {ref}`howto-choose-a-solver` for the linear solve inside each iteration
```

______________________________________________________________________

## Core example

A damped Newton step takes a fraction $\omega$ of each correction:
$\xrm \leftarrow \xrm + \omega \, \Delta \xrm$. The class below solves the hyperelastic
plate of {ref}`howto-choose-a-nonlinear-strategy` and prints the norm of $\brm(\xrm)$ at
each iteration:

```{eval-rst}
.. jupyter-execute::

    from easyfea import ElemType, models, simulations
    from easyfea.geoms import Rectangle
    from easyfea.solvers import NotConvergedError

    class DampedNewton:
        """Newton step scaled by omega."""

        def __init__(self, omega=0.9, rel_tol=1e-8, max_iter=50):
            self.omega = omega
            self.rel_tol = rel_tol
            self.max_iter = max_iter

        def __call__(self, problem, backend, x0):
            system, comm = problem.system, problem.comm
            x = x0.copy()
            norms = []
            for _ in range(self.max_iter):
                A, b = problem.assemble_system(x)
                dx, norm = system.solve(A, b, x, problem.get_constraints(x), backend, comm)
                x += self.omega * dx
                norms.append(norm)
                print(f"iteration {len(norms)}: norm {norm:.3e}")
                if norm < self.rel_tol * norms[0]:
                    return x, norms
            raise NotConvergedError(f"no convergence in {len(norms)} iterations")

    mesh_size = 0.25
    domain = Rectangle((0, 0), (2, 1), mesh_size=mesh_size)
    mesh = domain.create_mesh_2d([], ElemType.QUAD4, is_organised=True)
    material = models.mechanics.hyperelastic.NeoHookean(K=1000.0)
    simu = simulations.mechanics.Hyperelastic(mesh, material)

    nodes_x0 = mesh.get_nodes_where(lambda x, y, z: x == 0)
    nodes_x2 = mesh.get_nodes_where(lambda x, y, z: x == 2)
    simu.add_dirichlet(nodes_x0, [0, 0], ["x", "y"])
    simu.add_dirichlet(nodes_x2, [0.5], ["x"])

    simu.set_solver_nonlinear_strategy(DampedNewton(omega=0.9))
    _ = simu.solve()
```

______________________________________________________________________

## What a strategy receives and returns

A strategy is called as `strategy(problem, backend, x0)`. It returns `(x, norms)`: the
solution and the norm of $\brm(\xrm)$ at each iteration. The simulation records those
norms with the iteration.

- `problem.assemble_system(x)` returns $\Arm(\xrm)$ and $\brm(\xrm)$ at the guess.
- `problem.get_constraints(x)` returns the boundary conditions at the guess.
- `problem.system.solve(A, b, x, constraints, backend, comm)` solves for $\Delta \xrm$
  and returns it with the norm of $\brm(\xrm)$ over the owned dofs. Here `comm` is
  `problem.comm`.

______________________________________________________________________

## Stop and raise

The strategy decides when it has converged. The example stops when the norm falls under
`rel_tol` times the first one. It raises {py:class}`~easyfea.solvers.NotConvergedError`
when `max_iter` runs out, as {py:class}`~easyfea.solvers.Newton` does.

______________________________________________________________________

## Next step: a line search

A line search would choose $\omega$ at each iteration instead of fixing it. EasyFEA does
not ship one.

With $\omega = 0.9$ the norm falls by $1 - \omega = 0.1$ per iteration from the third
iteration on, so the damping costs iterations. With $\omega = 1$ the same loop is Newton
and takes 5 iterations on this plate.

(howto-choose-a-solver)=

# Choose a solver

Choose the linear solver of a {py:class}`~easyfea.simulations._Simu` when the default is too slow, runs out of memory, or fails on your problem.

**Prerequisites**: a simulation with its model and boundary conditions, for instance from
{ref}`howto-create-elastic-model` and {ref}`howto-add-boundary-conditions`.

The default solver is picked when the simulation is created, so most scripts need no change.

______________________________________________________________________

## Read and set the solver

`simu.solver` returns the {py:class}`~easyfea.solvers.SolverType` in use, and setting it
replaces the solver:

```{eval-rst}
.. jupyter-execute::

    from easyfea import ElemType, SolverType, models, simulations
    from easyfea.geoms import Domain

    domain = Domain((0, 0), (2, 1), mesh_size=0.25)
    mesh = domain.create_mesh_2d([], ElemType.QUAD4, is_organised=True)
    simu = simulations.mechanics.Elastic(mesh, models.mechanics.elastic.Isotropic(2))

    print(simu.solver)          # the default of this environment
    simu.solver = SolverType.CG
    print(simu.solver)
```

The default is chosen in the constructor: `PETSC` under MPI, else `PYPARDISO` if
`pypardiso` imports, else `PETSC` if `petsc4py` imports, else `SCIPY`. A string such as
`"CG"` is accepted too.

With `PETSC`, the options of the solver (`ksp_type`, `pc_type`, factorization package)
are set by the protected method
{py:meth}`~easyfea.simulations._Simu._set_solver_petsc4py_options`, to be used with
caution. {ref}`howto-run-with-mpi-tune-solver` shows how, and {ref}`howto-run-with-mpi`
how to run on several processes.

______________________________________________________________________

## Variants

The members of {py:class}`~easyfea.solvers.SolverType`:

- `PYPARDISO`: use when `pypardiso` is installed and you want the fastest serial direct solve.
- `SCIPY`: use when nothing else is installed; always available, serial, direct.
- `PETSC`: use for MPI, for iterative solves on large meshes, or to pick the factorization package.
- `CG`: use for a symmetric positive definite matrix, with scipy only.
- `GMRES`, `LGMRES`, `BICG`: use for a non-symmetric matrix, with scipy only.
- `LSQ_LINEAR`: bounded least squares, used internally by the phase-field
  `BOUND_CONSTRAIN` irreversibility; you do not set it yourself.

PETSc takes a `(ksp_type, pc_type, solver_type)` triple. Its default is `cg` + `gamg` for
a scalar problem (heat) and, for a vector or coupled one, the first available direct LU
among `mumps`, `superlu` (serial) or `superlu_dist` (MPI), then PETSc's own LU (serial)
or `cg` + `gamg` (MPI). The public route is to set `simu.solver` and keep the default triple; to override it, see
the protected method above.

______________________________________________________________________

## Pitfalls

- **Missing backends are silent.** Without `pypardiso` or `petsc4py` the constructor falls
  back to `SCIPY`; nothing warns. Print `simu.solver` to see what you got.
- **Under MPI**, `petsc4py` is required (the constructor raises `ModuleNotFoundError`
  without it) and setting any other solver raises `ValueError`.
- **Setting an unknown solver does not raise.** `simu.solver = "FOO"` prints a red message
  and leaves the previous solver in place.
- **Saddle points need a direct solver.** With Lagrange constraints (for example beam
  connections) or a zero on the diagonal, an iterative solver raises `ValueError`.
- **PETSc LU is `preonly`.** `pc_type="lu"` or `"cholesky"` with another `ksp_type`
  raises `ValueError`, as does a `solver_type` or `pc_type="hypre"` the PETSc build lacks.
- **Bounds and Newton do not mix.** A problem with solver bounds (phase-field
  `BOUND_CONSTRAIN`) cannot use a nonlinear strategy.

______________________________________________________________________

Next: {ref}`howto-run-with-mpi` to run on several processes, {ref}`howto-create-heat-model`
for a scalar problem, and the {ref}`solvers` API.

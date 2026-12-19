(howto-choose-a-solver)=

# Choose a solver

{py:class}`~easyfea.solvers.SolverType` selects the backend that solves Ax=b in a
{py:class}`~easyfea.simulations._Simu`. Read it and set it with
{py:attr}`~easyfea.simulations._Simu.solver`.

```{seealso}
- {ref}`howto-run-with-mpi` to run on several processes
- {ref}`howto-create-heat-model` for a scalar problem
```

The default is picked when the simulation is created, so most scripts need no change.

______________________________________________________________________

## Read and set the solver

```{eval-rst}
.. jupyter-execute::

    from easyfea import ElemType, SolverType, models, simulations
    from easyfea.geoms import Rectangle

    mesh_size = 0.25
    domain = Rectangle((0, 0), (2, 1), mesh_size=mesh_size)
    mesh = domain.create_mesh_2d([], ElemType.QUAD4, is_organised=True)
    material = models.mechanics.elastic.Isotropic(E=210000, v=0.3)
    simu = simulations.mechanics.Elastic(mesh, material)

    print(simu.solver)
    simu.solver = SolverType.CG
    print(simu.solver)
```

The default is chosen in the constructor: `PETSC` under MPI, else `PYPARDISO` if
`pypardiso` imports, else `PETSC` if `petsc4py` imports, else `SCIPY`. A string such as
`"CG"` is accepted too.

______________________________________________________________________

## Variants

The members of {py:class}`~easyfea.solvers.SolverType` are:

- `PYPARDISO`: the fastest serial direct solve, when `pypardiso` is installed.
- `SCIPY`: a serial direct solve, always available.
- `PETSC`: MPI runs, iterative solves on large meshes, or a choice of factorization
  package.

The other members (`CG`, `BICG`, `GMRES`, `LGMRES`) are iterative scipy solvers, listed
in the {py:class}`~easyfea.solvers.SolverType` API reference.

______________________________________________________________________

## Pitfalls

```{warning}
- **Missing backends are silent.** Without `pypardiso` or `petsc4py` the constructor falls back to `SCIPY`; nothing warns. Print `simu.solver` to see what you got.
- **MPI requires PETSC.** Under MPI, `petsc4py` is required (the constructor raises `ModuleNotFoundError` without it) and setting any other solver raises `ValueError`.
- **An unknown solver does not raise.** `simu.solver = "FOO"` prints a red message and leaves the previous solver in place.
```

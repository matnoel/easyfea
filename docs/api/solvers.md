(solvers)=

# solvers

The {py:mod}`easyfea.solvers` module solves the linear system $\Arm \, \xrm = \brm$ a
simulation assembles. It knows nothing about meshes: a
{py:class}`~easyfea.solvers.System` holds the matrix and the right-hand side,
{py:class}`~easyfea.solvers.Constraints` the boundary conditions, and a
{py:class}`~easyfea.solvers.Backend` the library that factorizes or iterates.

In the simulation workflow, solvers are the **last step** of
{py:func}`~easyfea.simulations._Simu.solve`: a simulation builds the system, applies the
constraints and hands them over. Use the module directly to solve a system of your own,
or to drive a nonlinear problem with {py:func}`~easyfea.solvers.Newton`.

- {py:class}`~easyfea.solvers.SolverType` selects the algorithm (direct or iterative).
- {py:class}`~easyfea.solvers.ResolType` selects how the constraints are enforced.
- {py:class}`~easyfea.solvers.LagrangeConstraint` adds a constraint with a multiplier.
- {py:class}`~easyfea.solvers.NotConvergedError` is raised when an iteration fails.

```{seealso}
- {ref}`simulations`: the matrix systems a simulation solves
- {ref}`howto-mpi`
```

## solvers API

```{eval-rst}
.. automodule:: easyfea.solvers
   :no-members:

.. autoclass:: easyfea.solvers.ResolType
   :members:
   :undoc-members:

.. autoclass:: easyfea.solvers.SolverType
   :members:
   :undoc-members:

.. autoclass:: easyfea.solvers.Constraints

.. autoclass:: easyfea.solvers.LagrangeConstraint

.. autoclass:: easyfea.solvers.System
   :members: Solve

.. autoclass:: easyfea.solvers.Backend

.. autofunction:: easyfea.solvers.Newton

.. autoclass:: easyfea.solvers.NotConvergedError
```

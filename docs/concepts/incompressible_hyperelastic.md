(simulations-incompressible)=

# Incompressible hyperelasticity

How {py:class}`~easyfea.simulations.mechanics.IncompressibleHyperelastic` enforces $J = 1$.

{py:class}`~easyfea.simulations.mechanics.IncompressibleHyperelastic` enforces $J = 1$
exactly: one Newton solves the displacement $\ub$ and the pressure $p$ together, as one
system `[u | p]`.

$$
\Sb = \dpartial{W}{\eb} - p \, J \, \Cb^{-1}, \qquad
\int_{\Omega_0} q \, (1 - J) \, \dO = 0 \quad \forall \, q
$$

$p$ is a Lagrange multiplier, positive in compression. It is the hydrostatic pressure
only with a decoupled law. It is computed, never prescribed, so
{py:func}`~easyfea.simulations._Simu.add_dirichlet` on it raises.

When the whole boundary has prescribed normal displacement, nothing sets the level of
$p$: the simulation pins its constant mode, then shifts $p$ to zero mean. That mean is
taken on the straight sides of the elements, so on a curved mesh $p$, and the total
stress through it, are off by a constant that shrinks as the mesh is refined. $\ub$ and
$J$ are not affected.

The pressure space comes from the displacement's elements, on their vertices:

| $\ub$ | TRI6 | QUAD9 | TETRA10 | HEXA27 | PRISM18 |
| ----- | ---- | ----- | ------- | ------ | ------- |
| $p$   | TRI3 | QUAD4 | TETRA4  | HEXA8  | PRISM6  |

Any other displacement element raises. On a linear mesh, raise the displacement's order
first (see {ref}`howto-use-function-spaces`):

```python
from easyfea import ElemType, models, simulations
from easyfea.geoms import Domain

contour = Domain((0, 0), (1, 1), 0.1)
mesh = contour.create_mesh_2d([], ElemType.QUAD4, is_organised=True)
mesh_q2 = mesh._with_function_space(simulations.mechanics.IncompressibleHyperelastic.U, 2)

# here K is a shear coefficient, not a bulk modulus: the pressure enforces J = 1
material = models.mechanics.hyperelastic.NeoHookean(K=0.5)
simu = simulations.mechanics.IncompressibleHyperelastic(mesh_q2, material)

U = simulations.mechanics.IncompressibleHyperelastic.U
nodes_left = mesh_q2.get_nodes_where(lambda x, y, z: x == 0, problem_type=U)
nodes_right = mesh_q2.get_nodes_where(lambda x, y, z: x == 1, problem_type=U)
simu.add_dirichlet(nodes_left, [0, 0], ["x", "y"])
simu.add_surface_load(nodes_right, [0.01], ["y"])
simu.solve()

p_n = simu.result("pressure")  # at the nodes
J_e = simu.result("J", at_nodes=False)  # on the elements
```

- A law with a non-zero bulk term is refused, because it locks against the pressure: set
  its bulk modulus `K` to 0. `NeoHookean` has none: its `K` is a shear coefficient. A
  viscosity or an active stress is refused too: the simulation is static and elastic.
- The system is a saddle point, so it needs a direct solver: iterative solvers raise.
  Under MPI it defaults to PETSc with MUMPS (see {ref}`howto-run-with-mpi`).
- The simulation works on a copy of the given mesh that carries the pressure space,
  `simu.mesh`: node ids are the same, but moving the given mesh does not reach it.
- `simu.pressure` is the vector of pressure DOFs. `simu.U` and `simu.P` name the two
  problem types, and `simu.assemble((simu.U, simu.P))` assembles the coupled system; one
  field alone raises.

```{seealso}
- {ref}`easyfea-examples-hyperelasticity` — `Hyperelas5` and `Hyperelas6`
- {ref}`howto-use-function-spaces`
```

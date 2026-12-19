(howto-create-hyperelastic-model)=

# Create a hyperelastic model

Pick a hyperelastic law and set its parameters.

## {py:class}`~easyfea.models.mechanics.hyperelastic.NeoHookean`

```python
from easyfea import models

mat = models.mechanics.hyperelastic.NeoHookean(K=100000)
```

## {py:class}`~easyfea.models.mechanics.hyperelastic.MooneyRivlin`

```python
from easyfea import models

mat = models.mechanics.hyperelastic.MooneyRivlin(K1=80000, K2=20000, K=0.0)
```

## {py:class}`~easyfea.models.mechanics.hyperelastic.SaintVenantKirchhoff`

```python
from easyfea import models

E, nu = 210000.0, 0.3
lmbda = E * nu / ((1 + nu) * (1 - 2 * nu))
mu    = E / (2 * (1 + nu))

mat = models.mechanics.hyperelastic.SaintVenantKirchhoff(lmbda=lmbda, mu=mu)
```

## {py:class}`~easyfea.models.mechanics.hyperelastic.HolzapfelOgden`

For fiber-reinforced soft tissues with two fiber families:

```python
import numpy as np
from easyfea import models

mat = models.mechanics.hyperelastic.HolzapfelOgden(
    C0=0.059, C1=8.0, C2=0.0,
    C3=18.6, C4=16.5, C5=0.0,
    C6=0.0, C7=0.0,
    K=100.0,
    Mu1=0.059, Mu2=0.059,
    T1=np.array([1, 0, 0]),   # fiber direction 1
    T2=np.array([0, 1, 0]),   # fiber direction 2
)
```

(simulations-incompressible)=

## Make the material incompressible

{py:class}`~easyfea.simulations.mechanics.IncompressibleHyperelastic` enforces $J = 1$
exactly: one Newton solves the displacement $\ub$ and the pressure $p$ together, as one
system `[u | p]`.

$$
\Sb = \dpartial{W}{\eb} - p \, J \, \Cb^{-1}, \qquad
\int_{\Omega_0} q \, (1 - J) \, \dO = 0 \quad \forall \, q
$$

$p$ is a Lagrange multiplier, positive in compression. It is computed, never prescribed.
The pressure space comes from the displacement's elements, on their vertices:

| $\ub$ | {py:attr}`~easyfea.fem.ElemType.TRI6` | {py:attr}`~easyfea.fem.ElemType.QUAD9` | {py:attr}`~easyfea.fem.ElemType.TETRA10` | {py:attr}`~easyfea.fem.ElemType.HEXA27` | {py:attr}`~easyfea.fem.ElemType.PRISM18` |
| ----- | ------------------------------------- | -------------------------------------- | ---------------------------------------- | --------------------------------------- | ---------------------------------------- |
| $p$   | {py:attr}`~easyfea.fem.ElemType.TRI3` | {py:attr}`~easyfea.fem.ElemType.QUAD4` | {py:attr}`~easyfea.fem.ElemType.TETRA4`  | {py:attr}`~easyfea.fem.ElemType.HEXA8`  | {py:attr}`~easyfea.fem.ElemType.PRISM6`  |

On a linear mesh, raise the displacement's order first:

```python
from easyfea import ElemType, models, simulations
from easyfea.geoms import Rectangle

U = simulations.mechanics.IncompressibleHyperelastic.U

contour = Rectangle((0, 0), (1, 1), 0.1)
mesh = contour.create_mesh_2d([], ElemType.QUAD4, is_organised=True)
mesh_q2 = mesh._with_function_space(U, 2)

# K is a shear coefficient here: the pressure enforces J = 1
material = models.mechanics.hyperelastic.NeoHookean(K=0.5)
simu = simulations.mechanics.IncompressibleHyperelastic(mesh_q2, material)

nodes_left = mesh_q2.get_nodes_where(lambda x, y, z: x == 0, field=U)
nodes_right = mesh_q2.get_nodes_where(lambda x, y, z: x == 1, field=U)
simu.add_dirichlet(nodes_left, [0, 0], ["x", "y"])
simu.add_surface_load(nodes_right, [0.01], ["y"])
_ = simu.solve()
```

{py:meth}`~easyfea.fem.Mesh._with_function_space` is an advanced method: use with caution.

```{warning}
- A law with a non-zero bulk term is refused, because it locks against the pressure:
  set its bulk modulus `K` to 0. A viscosity or an active stress is refused too.
- The system is a saddle point, so iterative solvers raise: use a direct one.
- {py:meth}`~easyfea.simulations._Simu.add_dirichlet` on the pressure raises.
- The simulation works on a copy of the given mesh, `simu.mesh`: moving the given mesh
  does not reach it.
```

```{seealso}
- {ref}`easyfea-examples-hyperelasticity`
- {ref}`howto-use-function-spaces`
```

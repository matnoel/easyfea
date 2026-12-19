(howto-create-hyperelastic-model)=

# Create a hyperelastic model

A hyperelastic model stores the parameters of a hyperelastic law and gives its energy $W$,
its stress and its tangent. The laws live in {py:mod}`easyfea.models.mechanics.hyperelastic`.

```{seealso}
- {ref}`concepts-model`
- {ref}`howto-choose-a-model`
- {py:class}`~easyfea.simulations.mechanics.Hyperelastic`
- {ref}`easyfea-examples-hyperelasticity`
- {ref}`howto-use-function-spaces`
```

The core example solves a plate pulled on its right edge, with a Neo-Hookean law. The
left edge is fixed.

```{eval-rst}
.. jupyter-execute::

    from easyfea import ElemType, models, simulations
    from easyfea.geoms import Rectangle

    mesh = Rectangle((0, 0), (1, 0.2), 0.1).create_mesh_2d(
        [], ElemType.QUAD4, is_organised=True
    )

    material = models.mechanics.hyperelastic.NeoHookean(K=80)
    simu = simulations.mechanics.Hyperelastic(mesh, material)

    nodes_left = mesh.get_nodes_where(lambda x, y, z: x == 0)
    nodes_right = mesh.get_nodes_where(lambda x, y, z: x == 1)
    simu.add_dirichlet(nodes_left, [0, 0], ["x", "y"])
    simu.add_surface_load(nodes_right, [20], ["x"])
    _ = simu.solve()

    print(f"max ux: {simu.get_result('ux').max():.4f}")
```

## Symbols and invariants

The law gives the strain energy $W(\boldsymbol{e})$ per unit reference volume, as a function
of the Green-Lagrange strain $\boldsymbol{e}$. With the right Cauchy-Green tensor
$\boldsymbol{C} = \boldsymbol{I} + 2\boldsymbol{e}$, the chain rule gives:

$$
\boldsymbol{\Sigma} = \dfrac{\partial W}{\partial \boldsymbol{e}} = 2\,\dfrac{\partial W}{\partial \boldsymbol{C}},
\qquad
\dfrac{\partial^2 W}{\partial \boldsymbol{e}^2} = 4\,\dfrac{\partial^2 W}{\partial \boldsymbol{C}^2}
$$

`compute_strain_energy` returns $W$, `compute_dWde` returns $\boldsymbol{\Sigma}$ and
`compute_d2Wde` returns the tangent $\partial^2 W / \partial \boldsymbol{e}^2$.

The laws use these invariants of $\boldsymbol{C}$:

$$
I_1 = \operatorname{tr} \boldsymbol{C}, \quad
I_2 = \dfrac{1}{2}\left[(\operatorname{tr} \boldsymbol{C})^2 - \operatorname{tr}(\boldsymbol{C}^2)\right], \quad
I_3 = \det \boldsymbol{C}
$$

and, for two fibre directions $\boldsymbol{T}_1$ and $\boldsymbol{T}_2$ (unit vectors, normalised
by the law):

$$
I_4 = \boldsymbol{T}_1 \cdot \boldsymbol{C}\boldsymbol{T}_1, \quad
I_6 = \boldsymbol{T}_2 \cdot \boldsymbol{C}\boldsymbol{T}_2, \quad
I_8 = \boldsymbol{T}_1 \cdot \boldsymbol{C}\boldsymbol{T}_2
$$

The reduced invariants are $J_1 = I_1 I_3^{-1/3}$, $J_2 = I_2 I_3^{-2/3}$ and $J = \sqrt{I_3}$.

## {py:class}`~easyfea.models.mechanics.hyperelastic.NeoHookean`

Use it for the simplest rubber-like law, with one parameter.

$$
W = K \left(J_1 - 3\right)
$$

`K` is the shear coefficient. The law has no bulk term.

```python
from easyfea import models

mat = models.mechanics.hyperelastic.NeoHookean(K=100000)
```

## {py:class}`~easyfea.models.mechanics.hyperelastic.MooneyRivlin`

Use it with two fitted coefficients, `K1` and `K2`. With `K2 = 0`, it is Neo-Hookean.

$$
W = K_1 \left(J_1 - 3\right) + K_2 \left(J_2 - 3\right) + K \left(J - 1\right)^2
$$

`K` is the bulk modulus, `0.0` by default.

```python
from easyfea import models

mat = models.mechanics.hyperelastic.MooneyRivlin(K1=80000, K2=20000, K=0.0)
```

## {py:class}`~easyfea.models.mechanics.hyperelastic.CiarletGeymonat`

Use it with the same two coefficients as Mooney-Rivlin. Its bulk term is in $\ln J$.

$$
W = K_1 \left(J_1 - 3\right) + K_2 \left(J_2 - 3\right) + K \left(J - 1 - \ln J\right)
$$

`K` is the bulk modulus, `0.0` by default.

```python
from easyfea import models

mat = models.mechanics.hyperelastic.CiarletGeymonat(K1=80000, K2=20000, K=1e5)
```

## {py:class}`~easyfea.models.mechanics.hyperelastic.SaintVenantKirchhoff`

Use it for large displacements with small strains. Its Lamé parameters are $\lambda$ and
$\mu$.

$$
W = \left(\dfrac{\lambda}{8} + \dfrac{\mu}{4}\right) I_1^2
- \left(\dfrac{3\lambda}{4} + \dfrac{\mu}{2}\right) I_1
- \dfrac{\mu}{2} I_2
+ \dfrac{K}{2} \left(I_3 - 1\right)^2
+ \dfrac{9\lambda}{8} + \dfrac{3\mu}{4}
$$

`K` is the bulk modulus, `0.0` by default.

```python
from easyfea import models

E, nu = 210000.0, 0.3
lmbda = E * nu / ((1 + nu) * (1 - 2 * nu))
mu    = E / (2 * (1 + nu))

mat = models.mechanics.hyperelastic.SaintVenantKirchhoff(lmbda=lmbda, mu=mu)
```

## {py:class}`~easyfea.models.mechanics.hyperelastic.HolzapfelOgden`

Use it for fiber-reinforced soft tissues with two fiber families. Each fiber term is
switched off in compression by a sigmoid $\chi(I) = 1 / (1 + e^{-k_s (I - 1)})$, where
$k_s$ is the `ks` argument.

$$
\begin{aligned}
W &= C_0 \left(e^{C_1 (J_1 - 3)} - 1\right)
+ C_2 \, \chi(I_4) \left(e^{C_3 (I_4 - 1)^2} - 1\right)
+ C_4 \, \chi(I_6) \left(e^{C_5 (I_6 - 1)^2} - 1\right) \\
&+ C_6 \left(e^{C_7 I_8^2} - 1\right)
+ \dfrac{K}{4} \left(I_3 - 2 \ln J - 1\right)
+ \mu_1 \left(J_1 - 3\right) + \mu_2 \left(J_2 - 3\right)
\end{aligned}
$$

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

## {py:class}`~easyfea.models.mechanics.hyperelastic.AutoDiff`

Use it for a potential the library does not ship. Write only $W(\boldsymbol{C})$ with
`jax.numpy`: the stress and the tangent come from `jax`, with the chain rule above applied
once. Needs `pip install easyfea[jax]`.

A Neo-Hookean potential, which matches the law above:

```python
import jax.numpy as jnp
from easyfea import models

def neo_hookean(C, K):
    I1 = jnp.trace(C)
    I3 = jnp.linalg.det(C)
    return K * (I1 * I3 ** (-1 / 3) - 3)

mat = models.mechanics.hyperelastic.AutoDiff(
    neo_hookean, aux=(80.0,), in_axes=(0, None)
)
```

A new potential, a Yeoh law in $J_1$ with three coefficients:

$$
W = C_{10} \left(J_1 - 3\right) + C_{20} \left(J_1 - 3\right)^2 + C_{30} \left(J_1 - 3\right)^3
$$

```python
import jax.numpy as jnp
from easyfea import models

def yeoh(C, C10, C20, C30):
    J1 = jnp.trace(C) * jnp.linalg.det(C) ** (-1 / 3)
    return C10 * (J1 - 3) + C20 * (J1 - 3) ** 2 + C30 * (J1 - 3) ** 3

mat = models.mechanics.hyperelastic.AutoDiff(
    yeoh, aux=(80.0, 5.0, 0.5), in_axes=(0, None, None, None)
)
```

The `aux` arguments are the fields `W` takes after $\boldsymbol{C}$. `in_axes` says which
of them vary per point. The library example `examples/mechanics/hyperelastic/auto_diff_potential.py`
checks each shipped law against its hand-written derivatives.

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

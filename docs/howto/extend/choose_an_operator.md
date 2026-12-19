(howto-choose-an-operator)=

# Choose an operator

Pick an element operator from {py:mod}`easyfea.fem.operators` to fill one term of
$\Krm \urm + \Crm \vrm + \Mrm \arm = \Frm$ in a
{py:class}`~easyfea.simulations.problem.Term`.

```{seealso}
- {ref}`howto-create-a-custom-simulation`
- {ref}`howto-extend-a-simulation`
- {ref}`howto-subclass-a-simulation`
```

Each operator integrates a form over the quadrature points of an element group. It
returns element arrays. Assembly scatters each array into the global system.

A term declares one slot letter per returned array, in order. The letters are `K`, `C`
and `M` for matrices, `F` for an external load vector and `R` for an internal force
vector. An `R` array reaches `F` negated. Below, $c$ is a scalar or field coefficient,
$\Brm$ is the strain displacement operator and $\Nrm$ are the shape functions.

## Bilinear operators

Each bilinear operator returns one element matrix. The slot follows its role in the
equation. A stiffness or diffusion term takes `K`. A damping term takes `C`. A mass term
takes `M`.

### {py:mod}`~easyfea.fem.operators.bilinear`

- {py:func}`~easyfea.fem.operators.bilinear.uv`: slot `K`, `C` or `M`.
  $\int_\Omega c \, u \, v \, \dO$. This is the mass form. It takes `M` for inertia, `C`
  for a capacity term and `K` for a reaction term.
- {py:func}`~easyfea.fem.operators.bilinear.grad_u_grad_v`: slot `K`.
  $\int_\Omega c \, \grad u \cdot \grad v \, \dO$. This is diffusion or the Laplacian.
  `num_dofs_per_node` repeats the scalar block on each component of a vector field.
- {py:func}`~easyfea.fem.operators.bilinear.grad_u_a_grad_v`: slot `K`.
  $\int_\Omega c \, \grad u \cdot \Abf \cdot \grad v \, \dO$. This is anisotropic
  diffusion.
- {py:func}`~easyfea.fem.operators.bilinear.linearized_elasticity`: slot `K`.
  $\int_\Omega \Eps(u) : \Cbf : \Eps(v) \, \dO$. This is the small strain stiffness.
- {py:func}`~easyfea.fem.operators.bilinear.mass_along_normal`: slot `K`.
  $\int_\Gamma c \, (u \cdot \nbf)(v \cdot \nbf) \, \dS$. This is a surface mass
  projected on the normal, for Robin terms. The same matrix takes slot `C` when it
  models surface damping.

## Linear operators

Each linear operator returns one element vector.

### {py:mod}`~easyfea.fem.operators.linear`

- {py:func}`~easyfea.fem.operators.linear.v`: slot `F`.
  $\int_\Omega \fbf \cdot v \, \dO$. This is a body or surface load.
- {py:func}`~easyfea.fem.operators.linear.internal_force`: slot `R`.
  $\int_\Omega \Brm^\top \boldsymbol{\sigma} \, \dO$. This is the internal force of a
  known stress field. Assembly subtracts it.

## Nonlinear operators

Each nonlinear operator returns a tangent matrix and an internal force. Declare it `KR`,
in that order. `K` is the tangent $\partial R / \partial u$. `R` is the internal force.
Assembly subtracts `R`.

### {py:mod}`~easyfea.fem.operators.nonlinear`

- {py:func}`~easyfea.fem.operators.nonlinear.second_piola_kirchhoff_stress_tensor`:
  slots `KR`. It returns $\int \Brm^\top \boldsymbol{\Sigma} \, \dO$ with its consistent
  tangent. The tangent has a material part and a geometric part.
- {py:func}`~easyfea.fem.operators.nonlinear.active_stress_tensor`: slots `KR`. It
  returns the active fiber stress $\tau \, \hat{\Tb} \otimes \hat{\Tb}$ and its
  geometric tangent. The stress does not depend on the strain. It has no material
  tangent.
- {py:func}`~easyfea.fem.operators.nonlinear.kelvin_voigt_damping`: slots `KRC`. It
  returns a configuration tangent, a viscous residual and the damping matrix
  $\Crm_e = c \, \eta \int \Brm^\top \Brm \, \dO$, in that order.
- {py:func}`~easyfea.fem.operators.nonlinear.following_pressure`: slots `KR`. It returns
  the pressure load $\int_\Gamma p \, v \cdot \nbf(u) \, \dS$ on the deformed surface,
  with its non-symmetric tangent.
- {py:func}`~easyfea.fem.operators.nonlinear.penalty_contact`: slots `KR`. It returns
  the normal penalty over the active zone where the signed gap $g_n < 0$. See
  {py:func}`~easyfea.fem.operators.bilinear.mass_along_normal` for the `K` part.

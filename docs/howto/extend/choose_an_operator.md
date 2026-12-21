(howto-choose-an-operator)=

# Choose an operator

Pick an element operator from {py:mod}`easyfea.fem.operators` to fill one term of
$\Krm \urm + \Crm \vrm + \Mrm \arm = \Frm$ in a
{py:class}`~easyfea.simulations.problem.Term`.

```{seealso}
- {ref}`howto-create-my-own-operator`
- {ref}`howto-create-a-custom-simulation`
- {ref}`howto-extend-a-simulation`
- {ref}`howto-subclass-a-simulation`
```

Each operator integrates a form over the quadrature points of an element group. It
returns NumPy arrays, one per element of the group, or a tuple of them. An array can be
`None` to skip a contribution. The {py:class}`~easyfea.simulations.problem.Term` checks
each shape against its slot. Assembly scatters each array into the global system.

## An operator does not know its slot

An operator computes an array. It never knows where the array goes. The
{py:class}`~easyfea.simulations.problem.Term` declares the slot, so the same operator
can be used anywhere its array shape allows.

- A **linear** operator returns an element vector, so its slot is `F` or `R`.
- A **bilinear** operator returns an element matrix, so its slot is `K`, `C` or `M`.
- A **nonlinear** operator returns several arrays, so its slots can be any letters. Give
  one letter per returned array, in the order of the returned tuple.

```python
Term("M", bilinear.uv, coef=rho)  # inertia
Term("C", bilinear.uv, coef=capacity)  # the same operator as a capacity
Term("K", bilinear.uv, coef=reaction)  # the same operator as a reaction
Term("KR", nonlinear.following_pressure, u=u, pressure=p)
```

The letters are `K`, `C` and `M` for matrices, `F` for an external load vector and `R`
for an internal force vector. An `R` array reaches `F` negated. A slot routes an array,
it never copies one into several.

(howto-reuse-an-operator)=

## Reuse an operator with other coefficients

Declare a term once, then scale it and re-route it with
{py:meth}`~easyfea.simulations.problem.Term.with_scale`. It returns a copy whose arrays
are multiplied by a coefficient, sent to another slot if you give one.

```python
spring = Term(
    "K",
    operators.bilinear.mass_along_normal,
    dim=2,
    tag="epi",
    is_constant=True,
)
terms = [
    spring.with_scale(k),  # stiffness: k times the matrix, in K
    spring.with_scale(c, "C"),  # damping: c times the same matrix, in C
]
```

With `is_constant=True` the operator integrates once. Every scaled copy reuses its
array, so a coefficient that changes in time costs a product, not a new integration.

## Call an operator

A term calls `operator(group_elem, **kwargs)`. Every operator follows the same
signature:

1. `group_elem` comes first, positional. It is the only positional argument.
2. The data of the form come next, as keywords: a coefficient `coef`, a source `f`, a
   tensor `C` or `A`, a state `u`.
3. The options come last, as keywords: `num_dofs_per_node`, `elements` and
   `matrix_type`.

Pass everything but `group_elem` by keyword. A
{py:class}`~easyfea.simulations.problem.Term` forwards its keywords as given.

- `coef` and `f` are a scalar, an `(ne,)` array or an `(ne, nq)` array.
- `num_dofs_per_node` repeats a scalar block on each component of a vector field. Its
  default is `1`.
- `elements` restricts the integral to some elements. The array keeps one row per
  element of the group and is exactly zero outside. A term with a `tag` needs it.
- `matrix_type` is the integration rule. Each operator has its own default, `RIGI` for a
  gradient form and `MASS` otherwise.

In the entries below, $c$ is a scalar or field coefficient, $\Brm$ is the strain
displacement operator and $\Nrm$ are the shape functions. `ne` is the number of elements
of the group, `npe` its nodes per element, and `dpn` or `dim` the components of the
field.

## Bilinear operators

Each bilinear operator returns one element matrix of shape `(ne, npe·dpn, npe·dpn)`,
with `dpn` the components of the field. Use it in `K`, `C` or `M`. A bilinear form with
a trial and a test field on different spaces returns `(ne, n_test, n_trial)`.

### {py:mod}`~easyfea.fem.operators.bilinear`

- {py:func}`~easyfea.fem.operators.bilinear.uv`: $\int_\Omega c \, u \cdot v \, \dO$.
  This is the mass form. It returns `(ne, npe·dpn, npe·dpn)`. Use it for inertia, a
  capacity or a reaction term.
- {py:func}`~easyfea.fem.operators.bilinear.grad_u_grad_v`:
  $\int_\Omega c \, \grad u \cdot \grad v \, \dO$. This is diffusion or the Laplacian.
  It returns `(ne, npe·dpn, npe·dpn)`. `num_dofs_per_node` repeats the scalar block on
  each component of a vector field. Use it for a stiffness or a viscous term.
- {py:func}`~easyfea.fem.operators.bilinear.grad_u_a_grad_v`:
  $\int_\Omega c \, \grad u \cdot \Abf \cdot \grad v \, \dO$. This is anisotropic
  diffusion. It returns `(ne, npe·dpn, npe·dpn)`, like
  {py:func}`~easyfea.fem.operators.bilinear.grad_u_grad_v`.
- {py:func}`~easyfea.fem.operators.bilinear.linearized_elasticity`:
  $\int_\Omega \Eps(u) : \Cbf : \Eps(v) \, \dO$. This is the small strain stiffness. It
  returns `(ne, npe·dim, npe·dim)`.
- {py:func}`~easyfea.fem.operators.bilinear.mass_along_normal`:
  $\int_\Gamma c \, (u \cdot \nbf)(v \cdot \nbf) \, \dS$. This is a surface mass
  projected on the normal. It returns `(ne, npe·3, npe·3)`. Use it for a Robin term or a
  surface damping.

## Linear operators

Each linear operator returns one element vector of shape `(ne, npe·dpn)`. Use it in `F`
or `R`.

### {py:mod}`~easyfea.fem.operators.linear`

- {py:func}`~easyfea.fem.operators.linear.v`: $\int_\Omega f \, v \, \dO$. This is a
  body or surface load. It returns `(ne, npe·dpn)`. Use it in `F`.
- {py:func}`~easyfea.fem.operators.linear.linearized_elasticity`:
  $\int_\Omega \boldsymbol{\sigma} : \Eps(v) \, \dO$. This is the residual of linearized
  elasticity for a known stress field. It returns `(ne, npe·dim)`. Use it in `R`,
  assembly subtracts it.

## Nonlinear operators

A nonlinear operator reads the current state. It returns a tuple, usually a tangent
matrix `(ne, npe·dim, npe·dim)` and an internal force `(ne, npe·dim)`. The recommended
slots are `KR`. `K` is the tangent $\partial R / \partial u$ and `R` is the internal
force. Assembly subtracts `R`. The slots are recommended, not imposed: a nonlinear
operator can fill any slot.

### {py:mod}`~easyfea.fem.operators.nonlinear`

- {py:func}`~easyfea.fem.operators.nonlinear.second_piola_kirchhoff_stress_tensor`:
  returns `(K_e, R_e)` of shapes `(ne, npe·dim, npe·dim)` and `(ne, npe·dim)`,
  $\int_\Omega \boldsymbol{\Sigma} : \delta\boldsymbol{E}(v) \, \dO$ with its consistent
  tangent
  $\int_\Omega \delta\boldsymbol{E}(u) : \partial\boldsymbol{\Sigma}/\partial\boldsymbol{E} : \delta\boldsymbol{E}(v) \, \dO + \int_\Omega \boldsymbol{\Sigma} : (\grad u^\top \cdot \grad v) \, \dO$.
  The tangent has a material part and a geometric part.
- {py:func}`~easyfea.fem.operators.nonlinear.active_stress_tensor`: returns
  `(K_e, R_e)`, the active fiber stress $\tau \, \Tb \otimes \Tb$ and its geometric
  tangent. The stress does not depend on the strain, so it has no material tangent. It
  returns `(None, None)` when the stress is zero.
- {py:func}`~easyfea.fem.operators.nonlinear.mixed_incompressibility`: returns
  `(K_uu, R_u, K_up, K_pu, R_p)`, of shapes `(ne, npe_u·dim, npe_u·dim)`,
  `(ne, npe_u·dim)`, `(ne, npe_u·dim, npe_p)`, `(ne, npe_p, npe_u·dim)` and
  `(ne, npe_p)`, the constraint $\int_\Omega p \, (1 - J) \, \dO$ of an incompressible
  displacement pressure formulation. Declare it `KRKKR`, with the blocks
  `((u, u), u, (u, p), (p, u), p)`.
- {py:func}`~easyfea.fem.operators.nonlinear.kelvin_voigt_damping`: returns
  `(K_e, R_e, C_e)` of shapes `(ne, npe·dim, npe·dim)`, `(ne, npe·dim)` and
  `(ne, npe·dim, npe·dim)`, a configuration tangent, a viscous residual and the damping
  matrix $\Crm_e = \eta \int \Brm^\top \Brm \, \dO$. Declare it `KRC`.
- {py:func}`~easyfea.fem.operators.nonlinear.following_pressure`: returns `(K_e, R_e)`,
  the pressure load $\int_\Gamma p \, v \cdot \nbf(u) \, \dS$ on the deformed surface,
  with its non-symmetric tangent.
- {py:func}`~easyfea.fem.operators.nonlinear.penalty_contact`: returns `(K_e, R_e)`, the
  normal penalty over the active zone where the signed gap $g_n < 0$. See
  {py:func}`~easyfea.fem.operators.bilinear.mass_along_normal` for the `K` part.

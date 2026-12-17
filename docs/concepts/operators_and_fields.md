(fem-operators)=

# Operators, fields and forms

How a simulation turns a mesh into element matrices: the operators that integrate a
form, the fields they act on, and the forms you can write.

## Operators

The {py:mod}`easyfea.fem.operators` module provides the element-level operators that
integrate a form over the quadrature points and produce the element matrices/vectors
assembled into the global system (see {ref}`howto-pipeline`). Below, $c$ is a
scalar/field coefficient, $\Brm$ the strain-displacement operator and $\Nrm$ the shape
functions.

### {py:mod}`~easyfea.fem.operators.bilinear` — element matrices

- {py:func}`~easyfea.fem.operators.bilinear.uv` — $\int_\Omega c \, u \, v \, \dO$
  (mass).
- {py:func}`~easyfea.fem.operators.bilinear.grad_u_grad_v` —
  $\int_\Omega c \, \grad u \cdot \grad v \, \dO$ (diffusion / Laplacian; `dpn` for a
  vector field).
- {py:func}`~easyfea.fem.operators.bilinear.grad_u_a_grad_v` —
  $\int_\Omega c \, \grad u \cdot \Abf \cdot \grad v \, \dO$ (anisotropic diffusion).
- {py:func}`~easyfea.fem.operators.bilinear.linearized_elasticity` —
  $\int_\Omega \Eps(u) : \Cbf : \Eps(v) \, \dO$ (small-strain stiffness).
- {py:func}`~easyfea.fem.operators.bilinear.mass_along_normal` —
  $\int_\Gamma c \, (u \cdot \nbf)(v \cdot \nbf) \, \dS$ (surface mass projected on the
  normal; Robin terms).

### {py:mod}`~easyfea.fem.operators.linear` — element load vectors

- {py:func}`~easyfea.fem.operators.linear.v` — $\int_\Omega \fbf \cdot v \, \dO$ (body /
  surface load).
- {py:func}`~easyfea.fem.operators.linear.internal_force` —
  $\int_\Omega \Brm^\top \boldsymbol{\sigma} \, \dO$ (internal force from a known stress
  field).

### {py:mod}`~easyfea.fem.operators.nonlinear` — tangent + residual

Each of these returns a tangent together with an **internal** force, which the assembly
subtracts — so a `Term` declares them `"KR"`, or `"KRC"` when a damping matrix comes
too. The derivation of each is in its docstring, below.

- {py:func}`~easyfea.fem.operators.nonlinear.second_piola_kirchhoff_stress_tensor` —
  $\int \Brm^\top \boldsymbol{\Sigma} \, \dO$ with its consistent tangent (material +
  geometric).
- {py:func}`~easyfea.fem.operators.nonlinear.active_stress_tensor` — active fiber stress
  $\tau \, \hat{\Tb} \otimes \hat{\Tb}$; strain-independent, so it carries a geometric
  tangent only.
- {py:func}`~easyfea.fem.operators.nonlinear.kelvin_voigt_damping` — large-strain
  Kelvin–Voigt: damping $\Crm_e = c \, \eta \int \Brm^\top \Brm \, \dO$ plus the
  configuration tangent $\dpartial{(\Crm \vrm)}{\urm}$.
- {py:func}`~easyfea.fem.operators.nonlinear.following_pressure` — pressure
  $\int_\Gamma p \, v \cdot \nbf(u) \, \dS$ following the deformed normal; non-symmetric
  tangent.
- {py:func}`~easyfea.fem.operators.nonlinear.penalty_contact` — normal penalty
  $\varepsilon_n$ over the active zone where the signed gap $g_n < 0$; cf.
  {py:func}`~easyfea.fem.operators.bilinear.mass_along_normal`.

(fem-fields)=

## Fields and forms

A {py:class}`~easyfea.fem.Field` is the unknown of a problem type: its number of
components and, optionally, its space order (`order=None` is the mesh's isoparametric
space). It is immutable, hashable and equal by value.

```python
from easyfea.fem import Field
from easyfea.simulations import ProblemType

U = ProblemType("u")
u = Field(U, num_dofs_per_node=2, order=2)   # a P2 vector unknown
p = Field(ProblemType("p"), num_dofs_per_node=1)  # isoparametric scalar
```

A form is a plain function of its trial and test
({py:func}`~easyfea.fem.operators.bilinear.form`) or of its test only
({py:func}`~easyfea.fem.operators.linear.form`). Coefficients are keyword-only:

```python
from easyfea.fem.operators import bilinear, linear

@bilinear.form
def viscous(u: Field, v: Field, *, mu):
    return mu * u.grad.ddot(v.grad)

@linear.form
def source(v: Field, *, f):
    return f.dot(v)
```

A form receives the private per-group field of each unknown. Annotate its parameters
with `Field`: your editor then completes the per-group API (`grad`, `div`, `dot`,
`ddot`, `get_coords`, `interpolate`) the form actually runs on.

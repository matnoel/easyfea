(howto-create-my-own-operator)=

# Create my own operator

Write your own operator when none of {ref}`howto-choose-an-operator` covers a term of
your equation. The two examples below show how
{py:func}`~easyfea.fem.operators.bilinear.uv` and
{py:func}`~easyfea.fem.operators.bilinear.linearized_elasticity` are computed, first as
a form, then as the built-in operator.

```{seealso}
- {ref}`howto-choose-an-operator`
- {ref}`howto-create-a-custom-simulation`
```

An operator integrates a form on one element group and returns NumPy arrays, `(ne, n)`
for a vector and `(ne, n, n)` for a matrix, or a tuple of them. It never knows its slot,
the {py:class}`~easyfea.simulations.problem.Term` declares where each array goes.

## As a form

Write the variational form as a function of the trial field `u` and the test field `v`.
Decorate it with {py:func}`~easyfea.fem.operators.bilinear.form`. Every other parameter
is a keyword only coefficient. The form receives the fields on one group, so `u.dot(v)`
and `sym_grad(u)` are arrays at the quadrature points, and no loop over elements is
needed.

### The mass form `uv`

$\int_\Omega c \, u \cdot v \, \dO$

```python
from easyfea.fem import operators, Field

@operators.bilinear.form
def uv(u: Field, v: Field, *, c):
    return c * u.dot(v)
```

### The linearized elasticity form

$\int_\Omega \boldsymbol{\sigma}(u) : \Eps(v) \, \dO$, with the isotropic stress
$\boldsymbol{\sigma}(u) = \lambda \, \mathrm{tr}\,\Eps(u) \, \mathbf{I} + 2 \mu \, \Eps(u)$.

```python
import numpy as np

from easyfea.fem import Field, MatrixType, sym_grad, trace


@bilinear.form(matrix_type=MatrixType.RIGI)
def elasticity(u: Field, v: Field, *, lmbda, mu):
    eps = sym_grad(u)
    sigma = lmbda * trace(eps) * np.eye(2) + 2 * mu * eps  # 2D
    return sigma.ddot(sym_grad(v))
```

`matrix_type=MatrixType.RIGI` is the integration rule, the one the built-in stiffness
uses. A form takes `MASS` by default.

Call either form on a group with its fields as keywords. It returns the element matrices
`(ne, npe·dpn, npe·dpn)`:

```python
u = Field("U", 2)
M_e = uv(group_elem, u=u, v=u, c=2.0)
K_e = elasticity(group_elem, u=u, v=u, lmbda=1.5, mu=0.7)
```

## Discretized: the built-in operators

This section works on the discretized form. A built-in operator takes the arrays of the
group, the weighted jacobian, the shape functions and the strain matrix, and contracts
them with one `einsum`. It does not loop over the dofs as a form does. The helpers come
from `easyfea.fem.operators._utils`: `restrict` keeps the rows of `elements`, `scatter`
puts them back in a full group array, `repeat` puts a scalar block on each component and
`compute_einsum` is `np.einsum` with path optimization.

### `uv`

The mass matrix is one contraction of the weighted jacobian with the shape functions.

```python
from easyfea.fem import FeArray, MatrixType
from easyfea.fem.operators._utils import compute_einsum, repeat, restrict, scatter


def uv(
    group_elem,
    coef=1.0,
    num_dofs_per_node=1,
    elements=None,
    matrix_type=MatrixType.MASS,
):
    wj_e_q = group_elem.get_weighted_jacobian(matrix_type)  # (ne, nq)
    N_q = group_elem.get_shape_functions(matrix_type)  # (nq, 1, npe)
    ne, nq = wj_e_q.shape
    coef = FeArray.broadcast_coef(coef, ne, nq)  # scalar, (ne,) or (ne, nq)
    coef, wj_e_q = restrict(elements, coef, wj_e_q)
    values_e = compute_einsum("eq,qki,qkj->eij", coef * wj_e_q, N_q, N_q)
    return scatter(repeat(values_e, num_dofs_per_node), ne, elements)
```

### {py:func}`~easyfea.fem.operators.bilinear.linearized_elasticity`

The stiffness contracts the strain matrix $\Brm$ with `C`, the Hooke tensor in Kelvin
Mandel notation, of shape `(nstrain, nstrain)`.

```python
from easyfea.fem import FeArray, MatrixType
from easyfea.fem.operators._utils import compute_einsum, restrict, scatter


def linearized_elasticity(
    group_elem,
    C,
    elements=None,
    matrix_type=MatrixType.RIGI,
):
    wj_e_q = group_elem.get_weighted_jacobian(matrix_type)  # (ne, nq)
    B_e_q = group_elem.get_strain_matrix(matrix_type)  # (ne, nq or 1, nstrain, npe·dim)
    ne, nq, nstrain = B_e_q.shape[:3]
    C = FeArray.broadcast(C, ne, nq, tensor_shape=(nstrain, nstrain))
    C, wj_e_q, B_e_q = restrict(elements, C, wj_e_q, B_e_q)
    values_e = compute_einsum("eqji,eqjk->eik", wj_e_q * B_e_q, C @ B_e_q)
    return scatter(values_e, ne, elements)
```

## Your own operator

- Write the weak form first, as a form. A form is enough in most cases.
- Write a plain function only for a term a form cannot express, for example a nonlinear
  term that returns several arrays. Follow the signature of the built-in operators, see
  {ref}`howto-choose-an-operator`.
- Return as many arrays as the term has slot letters, in the same order. Rows outside
  `elements` are exactly zero.
- Write the element math with {py:class}`~easyfea.fem.FeArray`, not with element loops.
- Document what the function returns, with its shapes, in its docstring.

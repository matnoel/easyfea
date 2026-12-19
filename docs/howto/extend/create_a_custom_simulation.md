(howto-create-a-custom-simulation)=

# Create a `Custom` simulation

{py:class}`~easyfea.simulations.Custom` (in {py:mod}`easyfea.simulations`) solves a
problem you write yourself from declared fields and terms. You give it a mesh, the
{py:class}`~easyfea.fem.Field` objects to solve for, and one
{py:class}`~easyfea.simulations.problem.Term` per contribution to
$\Krm \urm + \Crm \vrm + \Mrm \arm = \Frm$.

```{seealso}
- {ref}`howto-choose-an-operator`
- {ref}`concepts-simulation`
- {ref}`easyfea-examples-custom`
```

______________________________________________________________________

## The problem

Poisson on the unit square, with a sine load and zero on the boundary:

$$
-\Delta u = \sin(\pi x)\sin(\pi y) \quad \text{in } \Omega, \qquad u = 0 \quad \text{on } \partial\Omega.
$$

The exact solution is $u = \sin(\pi x)\sin(\pi y) / (2\pi^2)$. It is the same problem as
`examples/custom/poisson2.py` in {ref}`easyfea-examples-custom`, on a finer mesh here. The weak form multiplies
by a test function $v$ that vanishes on $\partial\Omega$ and integrates by parts:

$$
\int_\Omega \nabla u \cdot \nabla v \, \mathrm{d}\Omega
= \int_\Omega \sin(\pi x)\sin(\pi y) \, v \, \mathrm{d}\Omega
\qquad \forall v.
$$

A bilinear form $a(u, v)$ gives the stiffness matrix $\Krm$. A linear form $\ell(v)$
gives the load vector $\Frm$. Assembly integrates both over the elements.

______________________________________________________________________

## With existing operators

{py:mod}`easyfea.fem.operators` already contains this diffusion and load. Name them in a
`Term`, with the slot letter of the array each returns. `linear.v` takes the load $f$ at
the quadrature points of each group, so a small function computes $f$ on the group it is
called with and passes it to `v`.

```{eval-rst}
.. jupyter-execute::

    import numpy as np

    from easyfea import ElemType, simulations
    from easyfea.fem import Field, MatrixType, operators
    from easyfea.geoms import Rectangle
    from easyfea.simulations import Term

    mesh_size = 1 / 2**6
    rect = Rectangle((0, 0), (1, 1), mesh_size=mesh_size)
    mesh = rect.create_mesh_2d([], ElemType.TRI6, is_organised=True)
    boundary = mesh.get_nodes_tags(["L0", "L1", "L2", "L3"])
    u = Field("U", 1)


    def source(group_elem, matrix_type=MatrixType.MASS):
        coords = group_elem.get_quadrature_coordinates(matrix_type)
        x, y = coords[..., 0], coords[..., 1]
        f = np.sin(np.pi * x) * np.sin(np.pi * y)
        return operators.linear.v(group_elem, f)


    simu = simulations.Custom(
        mesh,
        [u],
        [
            Term("K", operators.bilinear.grad_u_grad_v),
            Term("F", source),
        ],
    )
    simu.add_dirichlet(boundary, [0], ["U"])
    simu.solve()

    x, y, _ = mesh.coord.T
    u_exact = np.sin(np.pi * x) * np.sin(np.pi * y) / (2 * np.pi**2)
    error = np.linalg.norm(u_exact - simu.get_result("U")) / np.linalg.norm(u_exact)
    print(f"Relative error with operators: {error:.3e}")
```

______________________________________________________________________

## With forms

The same problem with the form decorators. A form is a plain function of its trial and
test fields, or of its test field only. It receives the private field on a group elem,
so `u.grad` and `v` are element arrays at the quadrature points and no loop over
elements is needed.

```{eval-rst}
.. jupyter-execute::

    import numpy as np

    from easyfea import ElemType, simulations
    from easyfea.fem import Field, operators
    from easyfea.geoms import Rectangle
    from easyfea.simulations import Term

    mesh_size = 1 / 2**6
    rect = Rectangle((0, 0), (1, 1), mesh_size=mesh_size)
    mesh = rect.create_mesh_2d([], ElemType.TRI6, is_organised=True)
    boundary = mesh.get_nodes_tags(["L0", "L1", "L2", "L3"])
    u = Field("U", 1)


    @operators.bilinear.form
    def bilinear_form(u: Field, v: Field):
        return u.grad.dot(v.grad)


    @operators.linear.form
    def linear_form(v: Field):
        x, y, _ = v.get_coords()
        f = np.sin(np.pi * x) * np.sin(np.pi * y)
        return f * v


    simu = simulations.Custom(
        mesh,
        [u],
        [Term("K", bilinear_form), Term("F", linear_form)],
    )
    simu.add_dirichlet(boundary, [0], ["U"])
    simu.solve()

    x, y, _ = mesh.coord.T
    u_exact = np.sin(np.pi * x) * np.sin(np.pi * y) / (2 * np.pi**2)
    error = np.linalg.norm(u_exact - simu.get_result("U")) / np.linalg.norm(u_exact)
    print(f"Relative error with forms: {error:.3e}")
```

Both variants print the same relative error on this mesh.

Reach for an existing operator first. {ref}`howto-choose-an-operator` lists them with
the slot letters each returns.

| Operator                                                 | Slot            | Integrates                                                            |
| -------------------------------------------------------- | --------------- | --------------------------------------------------------------------- |
| {py:func}`~easyfea.fem.operators.bilinear.grad_u_grad_v` | `K`             | $\int_\Omega c \, \nabla u \cdot \nabla v \, \mathrm{d}\Omega$        |
| {py:func}`~easyfea.fem.operators.bilinear.uv`            | `K`, `C` or `M` | $\int_\Omega c \, u \, v \, \mathrm{d}\Omega$                         |
| {py:func}`~easyfea.fem.operators.linear.v`               | `F`             | $\int_\Omega \mathbf{f} \cdot v \, \mathrm{d}\Omega$                  |
| {py:func}`~easyfea.fem.operators.linear.internal_force`  | `R`             | $\int_\Omega \mathbf{B}^\top \boldsymbol{\sigma} \, \mathrm{d}\Omega$ |

Write a form when no operator covers your term. A bilinear form is a function of its
trial and test fields, decorated with {py:func}`~easyfea.fem.operators.bilinear.form`. A
linear form is a function of its test field only, decorated with
{py:func}`~easyfea.fem.operators.linear.form`. Every other parameter is a keyword only
coefficient.

```python
from easyfea.fem import Field
from easyfea.fem.operators import bilinear, linear


@bilinear.form
def viscous(u: Field, v: Field, *, mu):
    return mu * u.grad.ddot(v.grad)


@linear.form
def load(v: Field, *, f):
    return f.dot(v)
```

Annotate the parameters with `Field`. Your editor then completes the per group API the
form runs on: `grad`, `div`, `dot`, `ddot`, `get_coords` and `interpolate`. At runtime
the form receives the private field on a group elem, not the `Field` you declared.

On that private field, `u.grad` is $\nabla u$, {py:func}`~easyfea.fem.sym_grad` is
$\tfrac12(\nabla u + \nabla u^\top)$, and `dot`, `ddot`, `trace`, `transpose`, `det`,
`inv`, `tensor_prod` and `norm` are the usual `FeArray` operations. All of them act
element and quadrature point wise, on arrays of shape `(ne, nq, ...)`.

More weak form simulations are in {ref}`easyfea-examples-custom`.

______________________________________________________________________

## Fields

A {py:class}`~easyfea.fem.Field` is what a simulation solves for: its name, its number
of components per node and, optionally, its space order. `order=None` means the mesh
isoparametric space. A `Field` holds no values. It is immutable, hashable and equal by
value.

```python
from easyfea.fem import Field

u = Field("U", num_dofs_per_node=2, order=2)  # a P2 vector unknown
p = Field("P", num_dofs_per_node=1)  # isoparametric scalar
```


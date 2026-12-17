(howto-create-a-custom-simulation)=

# Create a custom simulation

A **simulation** drives the full assembly–solve–store pipeline for a given physics.
Every simulation inherits from {py:class}`~easyfea.simulations._Simu` and is accessible
in the {py:mod}`easyfea.simulations` namespace.

```{tip}
**Most users will never need this guide.** EasyFEA ships with ready-to-use
simulation classes that cover the vast majority of common problems:

| Class | Physics |
|---|---|
| {py:class}`~easyfea.simulations.mechanics.Elastic` | Linear elasticity (static, dynamic, contact) |
| {py:class}`~easyfea.simulations.scalar.Heat` | Heat conduction (static, transient) |
| {py:class}`~easyfea.simulations.mechanics.fracture.PhaseField` | Phase-field brittle fracture |
| {py:class}`~easyfea.simulations.mechanics.structural.Beam` | Euler–Bernoulli and Timoshenko beams |
| {py:class}`~easyfea.simulations.mechanics.Hyperelastic` | Hyperelasticity (static, dynamic) |
| {py:class}`~easyfea.simulations.mechanics.IncompressibleHyperelastic` | Perfectly incompressible hyperelasticity, `[u \| p]` (static) |

If your physics is not listed above, consider
[opening an issue](https://github.com/matnoel/EasyFEA/issues) to propose it
before writing custom code — new physics contributions are very welcome.
```

For problems outside the built-in classes, EasyFEA provides three extension points, from
easiest to most flexible:

1. **{py:class}`~easyfea.simulations.Custom`** — define any PDE in variational form with
   a few lines of Python. Covers scalar problems (Poisson), vector problems
   (elasticity), and transient or non-linear problems. No FEM assembly knowledge
   required.
2. **Extend an existing simulation** — when a built-in class already covers most of your
   physics and you only need to add extra terms (a boundary contribution, a penalty, a
   coupling), subclass it and compose them into
   {py:meth}`~easyfea.simulations._Simu.get_list_term`. See
   {ref}`howto-extend-a-simulation`.
3. **Subclass {py:class}`~easyfea.simulations._Simu`** — provides full control over the
   assembly at the element level for problems that are difficult to model in
   {py:class}`~easyfea.simulations.Custom`, or to improve performance. Knowledge of
   finite element methods is required.

EasyFEA supports multi-physics problems such as phase-field fracture simulations, which
couple an elastic sub-problem with a damage sub-problem via a staggered algorithm: each
sub-problem is solved in turn with the other held fixed, and the two are iterated to
convergence within each load step. This pattern is already implemented in
{py:class}`~easyfea.simulations.mechanics.fracture.PhaseField`. Monolithic
coupling—assembling all physics into a single global system—is not currently
implemented, but there is no fundamental limitation preventing it.

```{note}
{py:class}`~easyfea.simulations.Custom` is still evolving. Contributions
are welcome to extend its capabilities — in particular, support for contact
mechanics and elastoplastic simulations would benefit greatly from community
involvement. See the
[Contributing Guide](https://github.com/matnoel/EasyFEA/blob/main/CONTRIBUTING.md)
if you would like to help.
```

## The weak form approach

A weak form is defined by:

- a **bilinear form** $a(u, v)$ that produces the stiffness matrix $\Krm$,
- a **linear form** $\ell(v)$ that produces the load vector $\Frm$.

EasyFEA assembles $\Krm$ and $\Frm$ automatically from these forms using quadrature over
the mesh elements.

### Available operators

A form receives the private field on a group elem of each unknown; declare the unknowns
themselves with {py:class}`~easyfea.fem.Field`. The following operators act on the field
a form receives and return {py:class}`~easyfea.fem.FeArray` tensors:

| Operator            | Description                                                               |
| ------------------- | ------------------------------------------------------------------------- |
| `u.grad`            | Gradient $\nabla u$ — shape `(ne, nq, dpn, dim)`                          |
| `sym_grad(u)`       | Symmetric gradient $\frac{1}{2}(\nabla u + \nabla u^\top)$                |
| `trace(A)`          | Trace of a square `FeArray`                                               |
| `transpose(A)`      | Transpose of a `FeArray`                                                  |
| `det(A)`            | Determinant of a square `FeArray`                                         |
| `inv(A)`            | Inverse of a square `FeArray`                                             |
| `tensor_prod(a, b)` | Tensor (outer) product $a \otimes b$                                      |
| `norm(a)`           | Euclidean norm                                                            |
| `A.dot(B)`          | Contracted product (inner product for vectors, matrix–vector for tensors) |
| `A.ddot(B)`         | Double contraction $A : B$ — used for stress–strain products              |

All operators act element- and quadrature-point-wise over arrays of shape
`(ne, nq, ...)`, so **no Python loops are needed** over elements or integration points.

All weak-form-based simulations are available in {ref}`easyfea-examples-custom`.

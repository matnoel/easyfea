(howto-subclass-a-simulation)=

# Subclass `_Simu` for a fully custom simulation

Take full control of the element-level assembly by subclassing `_Simu` directly.

If your problem requires custom assembly logic that cannot be expressed as a weak form,
subclass {py:class}`~easyfea.simulations._Simu` directly.
{py:class}`~easyfea.simulations.scalar.Heat` is the simplest existing subclass and is a
good starting point; consult
[\_heat.py](https://github.com/matnoel/EasyFEA/blob/main/src/easyfea/simulations/scalar/_heat.py)
for implementation details.

The complete interface to implement (abstract unless marked optional;
{py:meth}`~easyfea.simulations._Simu.get_num_dofs_per_node` defaults to the number of
components):

```python
import numpy as np
from easyfea.simulations import _Simu, Term, TrialValues

class MySimulation(_Simu):

    U = "U"
    fields = (U,)  # the first is the default, `simu.field`
    dict_dofs_values_names = {U: ("u", "v", "a")}  # see below

    def __init__(self, mesh, folder="", verbosity=False, thickness=1.0):
        super().__init__(mesh, folder, verbosity, thickness)

    # --- problem definition ---

    def get_field_components(self, field=None) -> list[str]:
        ...  # get_num_dofs_per_node is their number

    # --- physics (see below for details) ---

    def get_list_term(self, x: TrialValues, field=None) -> list[Term]:
        ...

    # --- post-processing ---

    def get_results_at_nodes_and_elements(self, details=False):
        ...

    # --- optional: the dof-field results of `dict_dofs_values_names` by default, extend them ---

    def get_results_available(self) -> list[str]:
        return [*super().get_results_available(), "my_result"]

    def _get_result(self, result: str, at_nodes=True):
        if result == "my_result":
            ...
        return super()._get_result(result, at_nodes)

    # --- optional: no summary, no energy, zero displacement by default ---

    def get_results_iter_summary(self):
        ...

    def get_results_dict_energy(self) -> dict[str, float]:
        ...

    def get_results_displacement_matrix(self):
        ...
```

## Declaring `fields` and `dict_dofs_values_names`

`fields` lists the names of the fields the simulation solves for, preferably in
capitals, the first being its default `field`. Both are abstract properties of
{py:class}`~easyfea.simulations._Simu`: a class attribute implements them, and a
subclass missing either cannot be instantiated. `dict_dofs_values_names` names, for each
of them, its values in a saved iteration, by role: u, then v (velocity) and a
(acceleration) when the simulation has them:

```python
fields = (U,)
dict_dofs_values_names = {U: ("displacement", "velocity", "accel")}
```

{py:meth}`~easyfea.simulations._Simu.save_iter` stores the roles the algorithm
integrates (u when elliptic, u and v when parabolic, u, v and a when hyperbolic) and
{py:meth}`~easyfea.simulations._Simu.set_iter` restores them, a role not saved as zero:
neither is yours to write. A problem without time derivatives declares u alone, e.g.
`{U: ("displacement",), P: ("pressure",)}`. The names are the keys of
`simu._get_dict_results(i)`, and the base results: each name the scheme integrates, then
`<name>_norm` and one component per unknown, `<role><unknown>` (`ux`, `vy`), when a node
carries several dofs. A component is `<role><unknown>` by default;
{py:class}`~easyfea.simulations.Custom` names it after its field (`ux`, `dux_dt`,
`d2ux_dt2`).

## Internal and external variables

A simulation whose state is more than its dof fields declares it, and
{py:class}`~easyfea.simulations._Simu` saves, restores and commits it:

```python
def _compute_trial_internals(self) -> dict[_GroupElem, dict[str, FeArray]]:
    # PhaseField: the history field H, the running max of psi+ with the committed H
    internals = {}
    for group_elem in self._get_function_space().get_list_group_elem():
        psip = self.__compute_psi_plus(group_elem)  # of the current displacement
        # none before a commit
        H = self._state.dict_internals.get(group_elem.elem_type, {}).get("H")
        internals[group_elem] = {"H": psip if H is None else np.maximum(psip, H)}
    return internals

@property
def _external_names(self) -> tuple[str, ...]:
    # e.g. a temperature, given by simu.set_external(T=...) and read as self.external
    return ("T",)
```

At the end of a converged {py:meth}`~easyfea.simulations._Simu.solve`,
{py:meth}`~easyfea.simulations._Simu._commit_internal_and_external_states` makes the
trial internal variables and the external variables set the committed
`self._state.dict_internals` (keyed by `ElemType`) and `dict_solved_externals`, which
the next solve integrates from and results read; a `solve` override calls
`_commit_internal_and_external_states()` once converged.
{py:meth}`~easyfea.simulations._Simu.save_iter` stores the committed ones, by kind,
beside the dof fields and the scalars (`simu._get_dict_results(i)` shows them as
`internal/<elem_type>/<name>` and `external/<name>`),
{py:meth}`~easyfea.simulations._Simu.set_iter` restores copies and drops every problem's
contributions.

Key the internal variables by the groups of the default problem's space, on which
`set_iter` restores them. {py:class}`~easyfea.simulations.mechanics.fracture.PhaseField`
is the full example: beside the `_compute_trial_internals` above, its staggered `solve`
records its loop with `_iter_record(...)`, stored by the next `save_iter` and restored
by `set_iter`, and calls `_commit_internal_and_external_states()` once converged.

The scalars of a saved iteration (the record, `index_mesh`) are written with it and kept
in memory too: {py:meth}`~easyfea.simulations._Simu.get_results_iter_summary` reads them
with `_get_results_scalars(i)`, which opens no result file; PhaseField records
`damage_max` for its summary.

## Reading a past iteration

`_get_result` reads the current state only.
{py:meth}`~easyfea.simulations._Simu.get_result` checks the name and, given `iter`,
reads inside {py:meth}`~easyfea.simulations._Simu._iter_visit`:
{py:meth}`~easyfea.simulations._Simu.set_iter` moves the simulation, and on exit every
attribute is bound back to what it was. Rebind any state the subclass derives
(`self.__K = ...`), never write it in place: an in-place write outlives the read.

## Implementing `get_list_term`

{py:meth}`~easyfea.simulations._Simu.get_list_term` is the only method where you provide
physics-specific data: it returns the list of `Term` objects that make up the local
matrix system, at the trial solution `x` (`TrialValues`: each field's value, the iterate
during a Newton solve, the committed state otherwise). From the element-level matrices
they produce, {py:class}`~easyfea.simulations._Simu` automatically:

1. assembles the global sparse system $\Krm$, $\Crm$, $\Mrm$, $\Frm$,
2. applies boundary conditions,
3. selects the appropriate combination of $\Krm$, $\Crm$, $\Mrm$ for the active
   time-integration algorithm,
4. solves the resulting linear system $\Krm \urm + \Crm \vrm + \Mrm \arm = \Frm$ (where
   $\vrm$ and $\arm$ are the velocity and acceleration computed by the time scheme).

**Your only responsibility is to declare the right terms.** Everything else is handled
by {py:class}`~easyfea.simulations._Simu` internally.

```{seealso}
- {ref}`concepts-simulation`
```

A `Term` names one {ref}`operator <howto-choose-an-operator>` and, with a string of slot
letters, where each array it returns belongs — one letter per array:

| Letter | Goes to | Meaning                                        |
| ------ | ------- | ---------------------------------------------- |
| `K`    | $\Krm$  | stiffness, or the tangent of a non-linear term |
| `C`    | $\Crm$  | damping (parabolic / hyperbolic)               |
| `M`    | $\Mrm$  | mass (hyperbolic only)                         |
| `F`    | $\Frm$  | an external load, added as-is                  |
| `R`    | $\Frm$  | an **internal** force, so it is subtracted     |

So `Term("K", op)` is a stiffness, `Term("KR", op)` an operator returning a tangent
*and* an internal force, `Term("KF", op)` a tangent and a load.

`integrate_terms` takes care of the rest: contributions **accumulate** when several
terms target one element group, the 2D {py:attr}`~easyfea.simulations._Simu.thickness`
is applied once, and a term filling a **single** slot also gets its residual —
$-\Krm_e \urm_t$, $-\Crm_e \vrm_t$, $-\Mrm_e \arm_t$ — contracted for it, since one slot
means the contribution is linear in that field. Add `is_constant=True` when a
contribution does not depend on the solution: it is then built once and reused across
Newton iterations and time steps, until one of its arguments changes. So a constant term
must get everything it reads through its arguments — a plain operator such as
{py:func}`~easyfea.fem.operators.bilinear.uv` with `coef=self.rho`, never a bound
method, which `Term` refuses.

A linear problem calls {py:meth}`~easyfea.simulations._Simu.get_list_term` once and
keeps what it built until {py:meth}`~easyfea.simulations._Simu.request_update`. A mesh,
a model or a `_params` descriptor (use with caution, see
{ref}`howto-extend-a-simulation`) calls it when it changes; a plain attribute does not,
so call {py:meth}`~easyfea.simulations._Simu.request_update` yourself after changing
one.

To inspect what it built, filter its flat list of contributions, one per term, element
group and slot, unsummed:

```python
from easyfea.simulations import integrate_terms

x = {field_name: simu._get_u(field_name)}  # the trial solution to integrate at
list_contribution = integrate_terms(simu, simu.get_list_term(x, field_name), field_name)
K_es = [
    contribution.array
    for contribution in list_contribution
    if contribution.slot == "K" and contribution.block == (rows, cols)
]
coefs = [
    contribution.coef for contribution in list_contribution if contribution.slot == "K"
]
```

`rows` and `cols` are both `field_name` unless the term's `fields` says otherwise;
`contribution.coef` (thickness times the term's scale) is not applied to
`contribution.array`.

```{warning}
A **non-linear** problem needs no special handling here: put the tangent in `K`
and the internal force in `R`, and the residual follows. See
[`Hyperelastic.get_list_term`](https://github.com/matnoel/EasyFEA/blob/main/src/easyfea/simulations/mechanics/_hyperelastic.py)
for a worked finite-deformation example,
{ref}`concepts-simulation-nonlinear` for how the tangent and damping terms
are weighted into the time scheme, and
{ref}`easyfea-examples-hyperelasticity` for the corresponding examples.
```

### The `group_elem.get_*` interface

Writing an operator of your own — the integration hands it one `group_elem` at a time —
means reading its integration data through three functions, each taking a
{py:class}`~easyfea.fem.MatrixType`:

```python
from easyfea.fem import MatrixType

# weighted Jacobians: shape (ne, nq)
wj_e_q = group_elem.get_weighted_jacobian(matrix_type)

# shape function gradients: shape (ne, nq, dim, npe)
dN_e_q = group_elem.get_shape_derivatives(matrix_type, 1)

# shape functions (reaction term): shape (ne, nq, npe, npe)
N_e_q  = group_elem.get_reaction_part(matrix_type)
```

The choice of `MatrixType` must match the **integrand form**:

| Integrand                 | `MatrixType`      | Typical use                                 |
| ------------------------- | ----------------- | ------------------------------------------- |
| $\nabla N \cdot \nabla N$ | `MatrixType.RIGI` | Stiffness, damping ($\Krm$, $\Crm$)         |
| $N \cdot N$               | `MatrixType.MASS` | Mass, reaction, capacity ($\Mrm$, $\Crm_t$) |

**Using the wrong matrix type causes under- or over-integration.** `RIGI` and `MASS`
select different quadrature rules: `RIGI` uses a rule exact for the polynomial degree of
$\nabla N \nabla N$, while `MASS` uses a higher rule suited to $N N$. Applying `RIGI` to
an $N N$ form **under-integrates** it (too few quadrature points, quadrature error);
applying `MASS` to a $\nabla N \nabla N$ form **over-integrates** it (unnecessary cost
but also potential numerical issues with some element types). Either mistake silently
produces wrong matrices.

These arrays are {py:class}`~easyfea.fem.FeArray` objects: they cover all `ne` elements
and `pg` quadrature points simultaneously. **No Python loops** are needed. Intermediate
quantities such as `jacobian_e_q` are computed once and cached on the group element
object via a cache decorator, so repeated calls are free.

### Example: heat stiffness and capacity matrices

The following example assembles both the conductivity matrix $K_t$
($\int_\Omega k \, \nabla t \cdot \nabla \delta t \, \dO$ — a $\nabla N \nabla N$ form)
and the heat capacity matrix $C_t$ ($\int_\Omega \rho c \, t \, \delta t \, \dO$ — an
$N N$ form).

Both forms already exist in {py:mod}`~easyfea.fem.operators.bilinear`, so neither the
quadrature nor the quadrature-point summation has to be written by hand — this is
essentially all of {py:class}`~easyfea.simulations.scalar.Heat`'s assembly:

```python
from easyfea.fem import operators
from easyfea.simulations import Term

def get_list_term(self, x, field=None):
    model = self.model

    return [
        # conductivity — ∫ k ∇t·∇δt dΩ  (∇N·∇N form)
        Term("K", operators.bilinear.grad_u_grad_v, coef=model.k),
        # capacity — ∫ ρc t·δt dΩ  (N·N form, one dof per node)
        Term("C", operators.bilinear.uv, coef=self.rho * model.c, num_dofs_per_node=1),
    ]
```

No mass term: the heat problem has no inertia. No load term either — volumetric sources
are applied as Neumann boundary conditions. For structural dynamics you would add
`Term("M", operators.bilinear.uv, coef=self.rho, num_dofs_per_node=self.mesh.dim)`.

```{warning}
Neither term passes `dim=`, so each is integrated over the groups of the mesh's own
dimension. Do not confuse `dim=` with the number of dofs per node: `dim=1` on a 2D
mesh would silently assemble over its `SEG2` boundary edges instead of its `QUAD4`
cells, and the dof count is `num_dofs_per_node`.
```

Each operator returns the element matrix already integrated, of shape
`(ne, npe·dpn, npe·dpn)`, and picks the `MatrixType` its form requires — `RIGI` for
{py:func}`~easyfea.fem.operators.bilinear.grad_u_grad_v`, `MASS` for
{py:func}`~easyfea.fem.operators.bilinear.uv` — so the under- and over-integration
mistake described above cannot be made by accident. Pass `matrix_type=` explicitly only
to override that choice deliberately.

`coef` is not restricted to a scalar: it broadcasts from `(ne,)`, `(nq,)` or `(ne, nq)`,
which is how a spatially varying conductivity or a temperature-dependent capacity is
supplied.

```{tip}
Reach for an existing operator first — the catalogue of
{py:mod}`~easyfea.fem.operators.bilinear`,
{py:mod}`~easyfea.fem.operators.linear` and
{py:mod}`~easyfea.fem.operators.nonlinear` forms is in {ref}`howto-choose-an-operator`.
Write the quadrature by hand only for a form the module does not cover, and
prefer adding it there over inlining it in a simulation, so the next
simulation needing it gets it too.
```

```{note}
Declare only the terms the formulation actually has: a parabolic problem
(heat equation) needs a `C` term, a hyperbolic one (structural dynamics) both
`C` and `M`. A slot with no term is simply absent from the system.
```

```{note}
Implementing {py:meth}`~easyfea.simulations._Simu.get_list_term` requires familiarity with FEM
formulations.  For most new physics, the form-term approach described above
is simpler and should be preferred.
```

```{seealso}
- {ref}`concepts-simulation`
```

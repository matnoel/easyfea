(concepts-simulation)=

# Simulation

A simulation in {py:mod}`easyfea.simulations` stores a mesh and models and declares its
terms: their contributions to $\Krm \urm + \Crm \vrm + \Mrm \arm = \Frm$, for a linear
or a nonlinear problem. It builds one system $\Arm \xrm = \brm$ with the current
boundary conditions and solves it with a solver backend.
{py:class}`~easyfea.simulations._Simu` stores what is needed to apply boundary condition
values, read mesh data, solve, and save iterations.

```{seealso}
- {ref}`howto-choose-a-simulation`
- {ref}`howto-add-boundary-conditions`
- {ref}`howto-choose-a-solver`
```

A simulation with several problems solves them staggered or monolithic.

## How it builds its system

Every simulation solves

$$
\Krm \, \urm + \Crm \, \vrm + \Mrm \, \arm = \Frm
$$

with $\urm$ the nodal values, $\vrm = \dot{\urm}$ their rate, $\arm = \ddot{\urm}$ their
acceleration and $\Frm$ the external load. A static problem only has $\Krm$, a diffusion
problem adds $\Crm$, a dynamic one adds $\Mrm$.

A simulation lists the terms that fill this equation in
{py:meth}`~easyfea.simulations._Simu.get_list_term`. Each term names an operator and the
slot, `K`, `C`, `M` or `F`, its array belongs to. For each group of elements, the
operator returns local arrays. The simulation integrates the terms, scatters each local
array into the global system at the dofs of its elements, and sums the contributions of
the groups and of the terms.

Models and operators answer per group. A coefficient or a model response at the
integration points has the shape `(ne, nq, ...)`: one entry per element and per
quadrature point. An operator integrates over the element and returns one block per
element. The local algebra is NumPy and {py:class}`~easyfea.fem.FeArray` per element.
Assembly scatter-adds each block at its dofs, `(ne, npe*dpn)` in node major order, into
the sparse global matrix. {ref}`howto-choose-an-operator` lists the operators.

```{eval-rst}
.. jupyter-execute::

    import numpy as np
    import scipy.sparse as sp

    from easyfea import ElemType, viz
    from easyfea.fem import GroupElemFactory, Mesh
    from easyfea.fem.operators import bilinear

    # Nodes 0 to 8. Read by rows from the top, the numbering is
    # 3 6 2 / 7 8 5 / 0 4 1.
    coord = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.5, 0.0, 0.0],
            [1.0, 0.5, 0.0],
            [0.5, 1.0, 0.0],
            [0.0, 0.5, 0.0],
            [0.5, 0.5, 0.0],
        ]
    )
    connect = np.array(
        [
            [0, 4, 8, 7],
            [4, 1, 5, 8],
            [7, 8, 6, 3],
            [8, 5, 2, 6],
        ]
    )
    group_elem = GroupElemFactory.create(ElemType.QUAD4, connect, coord)
    mesh = Mesh([group_elem])

    ax = viz.matplotlib.plot_mesh(mesh)
    viz.matplotlib.plot_nodes(mesh, show_id=True, ax=ax)

    nn = group_elem.num_nodes
    ne = group_elem.num_elements
    npe = group_elem.num_nodes_per_element
    dpn = 1  # one scalar dof per node

    # The Laplacian: the local stiffness of each element.
    K_e = bilinear.grad_u_grad_v(group_elem)
    print("local stiffness:", K_e.shape)

    # Scatter-add each block at its dofs, node major.
    rows = np.repeat(connect, npe * dpn, axis=1).ravel()
    cols = np.tile(connect, (1, npe * dpn)).ravel()
    A = sp.coo_matrix((K_e.ravel(), (rows, cols)), shape=(nn*dpn, nn*dpn)).tocsr()
    print("assembled A:", A.shape)
    print(np.round(A.toarray(), 3))
```

The plot shows the mesh of the block with its node numbers. The local stiffness has
shape `(ne, npe*dpn, npe*dpn)`: here `ne` elements, `npe` nodes per element and `dpn`
dof per node, so `(4, 4, 4)`. The assembled matrix is sparse `(9, 9)`: two dofs couple
only if an element holds both nodes.

### One system per step

Each step solves for one unknown $\xrm$, chosen by the time scheme: the new $\urm$ for
most schemes, the new $\arm$ for the explicit one. The scheme also chooses the
evaluation time $t$ of the step, at which the equation is written:

$$
\Krm \, \urm_t + \Crm \, \vrm_t + \Mrm \, \arm_t = \Frm_t
$$

$\Frm_t$ is the load at $t$. The scheme writes each value at $t$ as a number times
$\xrm$, plus a part known from the previous step:

$$
\urm_t(\xrm) = \dpartial{\urm_t}{\xrm} \, \xrm + \urm_t(0)
$$

and the same for $\vrm_t$ and $\arm_t$. Put them into the equation, keep the terms in
$\xrm$ on the left and move the rest to the right:

$$
\underbrace{\left( \dpartial{\urm_t}{\xrm} \, \Krm + \dpartial{\vrm_t}{\xrm} \, \Crm + \dpartial{\arm_t}{\xrm} \, \Mrm \right)}_{\Arm} \, \xrm
= \underbrace{\Frm_t - \left( \Krm \, \urm_t(0) + \Crm \, \vrm_t(0) + \Mrm \, \arm_t(0) \right)}_{\brm}
$$

$\Arm$ is the **effective matrix** and $\brm$ the **effective load**. One solve gives
the step.

$\Arm$ is built once and kept between steps. It is rebuilt when what it depends on
changes: a new `dt`, a new mesh, or a model or parameter of the simulation, which tell
the simulation themselves. Call {py:meth}`~easyfea.simulations._Simu.request_update`
yourself only after changing something EasyFEA does not watch, such as a plain attribute
of your own subclass.

```{seealso}
{ref}`howto-choose-a-time-scheme`.
```

### Boundary conditions

Dirichlet values are not written into $\Arm$ or $\brm$. The solver removes the known
dofs from the system and moves their values to the right-hand side. A connection between
beams, such as {py:meth}`~easyfea.simulations.mechanics.structural.Beam.add_connection`,
is imposed with Lagrange multipliers instead: each constraint adds one row and one
unknown to the system.

The boundary conditions are stored apart from $\Arm$. Changing them does not rebuild
$\Arm$: the next solve builds $\brm$ with the current values. Reset them with
{py:meth}`~easyfea.simulations._Simu.reset_bc` and apply new ones before the next solve.

```{seealso}
{ref}`howto-add-boundary-conditions` and {ref}`howto-choose-a-solver`.
```

(concepts-simulation-nonlinear)=

### Nonlinear problems

A nonlinear term does not fit in $\Krm \, \urm$: its force depends on the solution in
another way. It gives an **internal force** $\Rrm(\urm, \vrm, \arm)$, which opposes the
load:

$$
\Krm \, \urm + \Crm \, \vrm + \Mrm \, \arm = \Frm - \Rrm(\urm, \vrm, \arm)
$$

At the evaluation time, $\Rrm_t(\xrm)$ is that force at $\urm_t(\xrm)$, $\vrm_t(\xrm)$
and $\arm_t(\xrm)$. The equation can no longer be split into $\Arm \, \xrm$ and $\brm$.
The effective load becomes what $\xrm$ leaves out of balance, the right side minus the
left, and the effective matrix how it changes with $\xrm$,
$\Arm(\xrm) = -\partial \brm / \partial \xrm$:

$$
\brm(\xrm) = \Frm_t - \Rrm_t(\xrm) - (\Krm \, \urm_t(\xrm) + \Crm \, \vrm_t(\xrm) + \Mrm \, \arm_t(\xrm))
$$

$$
\Arm(\xrm) = \dpartial{\urm_t}{\xrm} \left( \Krm + \dpartial{\Rrm_t}{\urm_t}(\xrm) \right) + \dpartial{\vrm_t}{\xrm} \left( \Crm + \dpartial{\Rrm_t}{\vrm_t}(\xrm) \right) + \dpartial{\arm_t}{\xrm} \left( \Mrm + \dpartial{\Rrm_t}{\arm_t}(\xrm) \right)
$$

$\Krm$, $\Crm$, $\Mrm$ and the scheme's numbers stay constant: only the tangents of
$\Rrm_t$ make $\Arm$ depend on $\xrm$. A nonlinear term returns them in its `K`, `C` and
`M` slots, next to $\Rrm_t$ in its `R` slot, and they are scaled by the scheme's numbers
like the linear matrices. $\brm(\xrm)$ is no longer linear in $\xrm$, so one solve is
not enough.

A nonlinear strategy iterates instead. It starts from a guess of $\xrm$, the last step,
and corrects it. Near the guess,
$\brm(\xrm + \Delta \xrm) \approx \brm(\xrm) - \Arm(\xrm) \, \Delta \xrm$, so each
iteration solves

$$
\Arm(\xrm) \, \Delta \xrm = \brm(\xrm)
$$

and adds $\Delta \xrm$ to the guess. At each iteration, every nonlinear term is
evaluated at the guess. The strategy stops when $\brm$ or $\Delta \xrm$ is small:
$\brm = 0$ means the guess satisfies the equation.

```{seealso}
{ref}`howto-choose-a-nonlinear-strategy`.
```

## Iterations

The loop is yours. One iteration is: reset the boundary conditions, apply the new ones,
solve, and save the iteration.

```python
for F in loads:
    simu.reset_bc()
    simu.add_dirichlet(nodes, values, components)
    simu.solve()
    simu.save_iter({"F": F})
```

{py:meth}`~easyfea.simulations._Simu.solve` does not save. Call
{py:meth}`~easyfea.simulations._Simu.save_iter` yourself to keep the state of an
iteration. In post-processing, {py:meth}`~easyfea.simulations._Simu.set_iter` restores a
saved iteration as the current state.

The mesh can change between iterations. Assign the new mesh with `simu.mesh = new_mesh`:
this resets the boundary conditions and the state, so apply the boundary conditions
again before solving. Each saved iteration keeps the mesh it was saved on, and
`set_iter` restores that mesh with its iteration.

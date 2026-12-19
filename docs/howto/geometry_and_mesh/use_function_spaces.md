(howto-use-function-spaces)=

# Use function spaces

Use a different field order than the mesh's elements (non-isoparametric fields).

```{seealso}
- {ref}`howto-add-boundary-conditions`
- {ref}`howto-create-mesh`
- {ref}`howto-import-mesh`
```

By default a field uses the mesh's elements: it is isoparametric.
{py:meth}`~easyfea.fem.Mesh._with_function_space` returns a new mesh on which one field uses the complete
Lagrange elements of another order, on the same geometry. "P2 on TRI3" below means a
quadratic field on a linear mesh, "P1 on TRI6" the opposite.

```python
from easyfea import ElemType, models, simulations
from easyfea.geoms import Rectangle

contour = Rectangle((0, 0), (1, 1), 0.1)
mesh = contour.create_mesh_2d([], ElemType.TRI3)
# u on TRI6, the geometry on TRI3
mesh_p2 = mesh._with_function_space(simulations.mechanics.Elastic.U, 2)

material = models.mechanics.elastic.Isotropic(E=210000, v=0.3)
simu = simulations.mechanics.Elastic(mesh_p2, material)
```

The space belongs to one field. The displacement has the same name in every simulation:
`simulations.mechanics.Inelastic.U` is `simulations.mechanics.Elastic.U`. Other fields
have their own, such as `simulations.scalar.Heat.T`: a space set for `T` leaves the
displacement isoparametric, without an error.

## Select the nodes of a field

On a non-isoparametric space, pass `field=` to the `nodes_*` functions:

```python
U = simulations.mechanics.Elastic.U
nodes_clamped = mesh_p2.get_nodes_where(lambda x, y, z: x == 0, field=U)
simu.add_dirichlet(nodes_clamped, [0, 0], ["x", "y"])
```

Without it they select the geometry's nodes. Under P2 on TRI3 the nodes the space adds
are then left out and, in a Dirichlet condition, stay free. The first such selection
prints a warning. The figures select `x <= 0.5` both ways:

```{eval-rst}
.. jupyter-execute::

    from easyfea import viz, ElemType, simulations
    from easyfea.geoms import Rectangle

    U = simulations.mechanics.Elastic.U
    domain = Rectangle((0, 0), (1, 1), mesh_size=0.25)
    mesh = domain.create_mesh_2d([], ElemType.TRI3)._with_function_space(U, 2)
    mesh_u = mesh._get_function_space(U).get_mesh()

    nodes = mesh.get_nodes_where(lambda x, y, z: x <= 0.5)
    ax = viz.matplotlib.plot_mesh(mesh, alpha=0)
    viz.matplotlib.plot_nodes(mesh_u, nodes, title="without field=", ax=ax)

    nodes = mesh.get_nodes_where(lambda x, y, z: x <= 0.5, field=U)
    ax = viz.matplotlib.plot_mesh(mesh, alpha=0)
    viz.matplotlib.plot_nodes(mesh_u, nodes, title="with field=", ax=ax)
```

Two things to know about a selection made with `field=`:

- Its ids can go past `mesh.num_nodes`, so `mesh.coord[nodes]` raises `IndexError`. Read
  the coordinates with `mesh._get_function_space(U).coord[nodes]`.
- It can serve another field: a condition skips the nodes that carry none of that
  field's DOFs.

## Curved boundaries

With P2 on TRI3 an edge stays straight, so its mid-edge node lies on the chord, not on
the circle, and a test on the radius misses it. So when a space adds nodes,
{py:meth}`~easyfea.fem.Mesh.get_nodes_where`,
{py:meth}`~easyfea.fem.Mesh.get_nodes_circle` and
{py:meth}`~easyfea.fem.Mesh.get_nodes_cylinder` with `field=` also take every node of a
boundary edge or face whose vertices are all selected. On a partitioned mesh these calls
are then collective under MPI: make them on every rank.

The figure selects the outer radius of a thick cylinder, mid-edge nodes included:

```{eval-rst}
.. jupyter-execute::

    import numpy as np
    from easyfea import viz, ElemType, simulations
    from easyfea.geoms import Point, Points

    a, b = 100.0, 200.0  # inner and outer radius
    mesh_size = (b - a) / 3
    # r > 0 rounds the corner (b, b), r < 0 cuts an arc centred on the origin
    contour = Points(
        [
            Point(0, 0, r=-a),
            (b, 0),
            Point(b, b, r=b),
            (0, b),
        ],
        mesh_size,
    ).get_contour()

    U = simulations.mechanics.Elastic.U
    mesh = contour.create_mesh_2d([], ElemType.TRI3)._with_function_space(U, 2)

    mesh_u = mesh._get_function_space(U).get_mesh()
    nodes = mesh.get_nodes_where(
        lambda x, y, z: np.isclose(np.hypot(x, y), b), field=U
    )
    ax = viz.matplotlib.plot_mesh(mesh, alpha=0)
    viz.matplotlib.plot_geoms(
        contour,
        ax=ax,
        plot_points=False,
        plot_legend=False,
        show_grid=False,
    )
    viz.matplotlib.plot_nodes(mesh_u, nodes, title="the rim", ax=ax)
```

This rule only looks at vertices, so one call spanning two faces can take an edge
between them: selecting the top and bottom of a strip one element thick also takes its
end sides' mid-edge nodes
({ref}`see the figure <howto-select-nodes-and-elements-check-selection>`). To avoid
this, select one face per call, or by tag: here `mesh.get_nodes_tags("L2", field=U)`
takes exactly the nodes of the outer arc. {py:func}`viz.matplotlib.plot_tags <easyfea.viz.matplotlib.plot_tags>`
shows that name:

```{eval-rst}
.. jupyter-execute::

    viz.matplotlib.plot_tags(mesh, use_color_cycler=True)
```

Check what was picked with {py:func}`viz.matplotlib.plot_boundary_conditions <easyfea.viz.matplotlib.plot_boundary_conditions>`,
which draws every selected node.

The geometry does not change, which sets the limits on a curved boundary:

- Above the geometry's order (P2 on TRI3), edges stay straight. To follow the curve,
  mesh with quadratic elements instead (TRI6).
- Below it (P1 on TRI6), the field integrates on the chord, loads included.

## Limits

These do not support another order:

| Feature                                                                    | With a non-isoparametric displacement    |
| -------------------------------------------------------------------------- | ---------------------------------------- |
| {py:class}`~easyfea.simulations.mechanics.structural.Beam`                 | raises at construction                   |
| External variables of {py:class}`~easyfea.simulations.mechanics.Inelastic` | raises: they are set on the mesh's nodes |

{py:class}`~easyfea.simulations.mechanics.fracture.PhaseField` needs one order for both
fields: give `simulations.mechanics.fracture.PhaseField.U` and
`simulations.mechanics.fracture.PhaseField.D` the same, or
{py:meth}`~easyfea.simulations.mechanics.fracture.PhaseField.solve` raises.

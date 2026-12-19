(howto-select-nodes-and-elements)=

# Select nodes and elements

Pick the nodes or elements of a region, to apply boundary conditions, load cases or
per-region material parameters.

```{admonition} Prerequisites
- A mesh: {ref}`howto-create-mesh` or {ref}`howto-import-mesh`.
- For tags: {ref}`howto-tag-mesh`.
```

## Selectors

All selectors belong to {py:class}`~easyfea.fem.Mesh` and return an integer array of
node (or element) indices. Those that take a geometry accept several objects at once and
return the union.

| Selector                                                                                     | Selects                                                                                                  |
| -------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| {py:meth}`~easyfea.fem.Mesh.get_nodes_point`                                                 | the nodes at a point: exact match first, then within `1e-6` times the largest extent of the mesh         |
| {py:meth}`~easyfea.fem.Mesh.get_nodes_line`                                                  | the nodes on a segment, within `1e-12`                                                                   |
| {py:meth}`~easyfea.fem.Mesh.get_nodes_rectangle`                                             | the nodes inside or on a rectangle, in its plane, within `1e-12`                                         |
| {py:meth}`~easyfea.fem.Mesh.get_nodes_circle`                                                | the nodes on the edge of a circle, or in the whole disc with `only_on_edge=False`                        |
| {py:meth}`~easyfea.fem.Mesh.get_nodes_cylinder`                                              | the nodes of a circle extruded along `direction`; unlike the circle, it defaults to `only_on_edge=False` |
| {py:meth}`~easyfea.fem.Mesh.get_nodes_where`                                                 | the nodes where a condition on the coordinates holds                                                     |
| {py:meth}`~easyfea.fem.Mesh.get_nodes_tags` / {py:meth}`~easyfea.fem.Mesh.get_elements_tags` | the nodes or elements of one or several tags                                                             |
| {py:meth}`~easyfea.fem.Mesh.get_elements_nodes`                                              | the elements built on a set of nodes                                                                     |

```{seealso}
A function space that adds nodes needs `field=`: {ref}`howto-select-nodes-and-elements-check-selection`.
```

## Minimal example

```{eval-rst}
.. jupyter-execute::

    import numpy as np

    from easyfea import viz, ElemType
    from easyfea.geoms import Circle, Rectangle, Line, Point

    L, H = 2.0, 1.0
    circle = Circle(Point(L / 2, H / 2), 0.4, mesh_size=0.1, is_filled=True)
    rectangle = Rectangle((0, 0), (L, H), mesh_size=0.2)
    mesh = rectangle.create_mesh_2d([circle], ElemType.TRI3)

    nodes_bottom = mesh.get_nodes_line(Line(Point(0, 0), Point(L, 0)))
    nodes_box = mesh.get_nodes_rectangle(Rectangle((0, 0), (0.5, H)))
    nodes_hole = mesh.get_nodes_circle(circle)
    nodes_corner = mesh.get_nodes_where(lambda x, y, z: (x > 1.5) & (y > 0.5))

    selections = {
        "bottom": nodes_bottom,
        "box": nodes_box,
        "hole": nodes_hole,
        "corner": nodes_corner,
    }
    ax = viz.matplotlib.plot_mesh(mesh, alpha=0, title="selected nodes")
    for (label, nodes), color in zip(selections.items(), viz.matplotlib.tab10_colors):
        viz.matplotlib.plot_nodes(mesh, nodes, color=color, label=label, ax=ax)
    ax.legend()
```

## Nodes by condition

{py:meth}`~easyfea.fem.Mesh.get_nodes_where` calls `func(x, y, z)` with the coordinate
arrays of the nodes and needs a boolean array back. Combine tests with `&` and `|`, not
`and` and `or`. In a 2D mesh `z` is zero.

```{eval-rst}
.. jupyter-execute::

    nodes_where = mesh.get_nodes_where(lambda x, y, z: (x == 0) | (x == L))
    nodes_where.size
```

The comparison is exact: there is no tolerance. Prefer `<=`/`>=` or a range to `==` on a
computed value.

## Nodes and elements by tag

`get_nodes_tags("L0", "L1")` and `get_elements_tags("S0")` take any number of tag names
(or lists of them) and return the union, without duplicates. Tags come from the mesher
or from {py:meth}`~easyfea.fem.Mesh.set_tag`; see {ref}`howto-tag-mesh`. The elements
are those of the mesh's highest dimension.

```{eval-rst}
.. jupyter-execute::

    print(mesh.get_nodes_tags("L0", "L1").size, mesh.get_elements_tags("S0").size)
```

```{seealso}
For per-region material parameters, use the elements of a tag: {ref}`howto-set-heterogeneous-parameters`.
```

## Elements from nodes

`get_elements_nodes(nodes, exclusively=True, neighbor_layer=1)` returns elements:

- `exclusively=True`: only those whose nodes all belong to `nodes`;
- `exclusively=False`: every element that uses at least one of `nodes`;
- `neighbor_layer=n`: repeats the search `n` times, each time from all the nodes of the
  elements found, so it grows the region by `n - 1` layers of elements.

```{eval-rst}
.. jupyter-execute::

    elems_in = mesh.get_elements_nodes(nodes_box)
    elems_touch = mesh.get_elements_nodes(nodes_box, exclusively=False)
    print(elems_in.size, elems_touch.size)

    ax = viz.matplotlib.plot_mesh(mesh, alpha=0, title="exclusively=True")
    viz.matplotlib.plot_elements(mesh, nodes_box, ax=ax)

    ax = viz.matplotlib.plot_mesh(mesh, alpha=0, title="exclusively=False")
    viz.matplotlib.plot_elements(mesh, np.unique(mesh.connect[elems_touch]), ax=ax)
```

(howto-select-nodes-and-elements-check-selection)=

## Check a selection on a function space

On a mesh whose function space adds nodes (P2 on TRI3), a selector without `field=`
returns the geometry's nodes only; the nodes the space adds stay out of the selection.
Pass the field's name, here {py:attr}`~easyfea.simulations.mechanics.Elastic.U`, to
select them too. See {ref}`howto-use-function-spaces`.

To check what a selection picked, apply it as a condition and draw it with
{py:func}`viz.matplotlib.plot_boundary_conditions <easyfea.viz.matplotlib.plot_boundary_conditions>`,
or {py:func}`viz.pyvista.plot_boundary_conditions <easyfea.viz.pyvista.plot_boundary_conditions>`
for an interactive 3D view: it
draws every selected node, those a space adds included. On a strip one element thick,
selecting the top and the bottom in one call also takes the mid-edge nodes of the end
sides, whose two vertices are selected. One call per face does not:

```{eval-rst}
.. jupyter-execute::

    from easyfea import models, simulations

    U = simulations.mechanics.Elastic.U
    domain = Rectangle((0, 0), (3, 1), mesh_size=1.0)
    mesh_p2 = domain.create_mesh_2d([], ElemType.TRI3)._with_function_space(U, 2)
    material = models.mechanics.elastic.Isotropic(E=210000, v=0.3)

    simu = simulations.mechanics.Elastic(mesh_p2, material)
    nodes = mesh_p2.get_nodes_where(lambda x, y, z: (y == 0) | (y == 1), field=U)
    simu.add_dirichlet(nodes, [0, 0], ["x", "y"])
    viz.matplotlib.plot_boundary_conditions(simu, title="one call", plot_legend=False)

    simu = simulations.mechanics.Elastic(mesh_p2, material)
    nodes_bottom = mesh_p2.get_nodes_where(lambda x, y, z: y == 0, field=U)
    nodes_top = mesh_p2.get_nodes_where(lambda x, y, z: y == 1, field=U)
    simu.add_dirichlet(nodes_bottom, [0, 0], ["x", "y"])
    simu.add_dirichlet(nodes_top, [0, 0], ["x", "y"])
    viz.matplotlib.plot_boundary_conditions(simu, title="two calls", plot_legend=False)
```

```{seealso}
Apply the selection as a condition: {ref}`howto-add-boundary-conditions`.
```

## Pitfalls

```{warning}
- **Floats**: `get_nodes_where(lambda x, y, z: x == 0.7)` returns an empty array if no
  node sits exactly at `0.7`. Use a range, or a geometry selector.
- **Nothing matches**: the selectors return an empty integer array; {py:meth}`~easyfea.fem.Mesh.get_nodes_tags`
  and {py:meth}`~easyfea.fem.Mesh.get_elements_tags` raise `KeyError` for an unknown tag. Check the size before
  applying a condition.
- **Not a boolean**: {py:meth}`~easyfea.fem.Mesh.get_nodes_where` with a function that returns numbers prints
  `The function must return a Boolean.` and returns `None`.
- **Order**: the returned indices are not guaranteed sorted (point, line, domain,
  circle and tag selectors go through a set); use `np.sort` if needed.
```

## Next

- {ref}`howto-add-boundary-conditions`
- {ref}`howto-set-heterogeneous-parameters`

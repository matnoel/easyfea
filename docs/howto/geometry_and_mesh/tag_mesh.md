(howto-tag-mesh)=

# Tag a mesh

Name node and element sets of a mesh and use them to apply boundary conditions.

Tags are named node and element sets attached to the mesh — they correspond to physical
groups defined in the meshing tool (Gmsh, Medit, …). Once a mesh is imported with its
physical groups, tags are the most reliable way to identify boundaries without
hard-coding coordinates.

## Show the available tags

Start from a plate with a hole:

```{eval-rst}
.. jupyter-execute::

    from easyfea import viz, ElemType, models, simulations
    from easyfea.geoms import Circle, Rectangle, Point

    L, H = 2.0, 1.0
    material = models.mechanics.elastic.Isotropic(2)
```

{py:func}`~easyfea.viz.matplotlib.plot_tags` draws the tags of a mesh with their names,
as does {py:func}`~easyfea.viz.pyvista.plot_tags`. A mesh built from a geometry names
its points, lines, surfaces and volumes `P0`, `L0`, `S0`, `V0`, and so on; an imported
mesh keeps the names of its physical groups. By default it names the mesh's two highest
dimensions: surfaces and lines in 2D, volumes and surfaces in 3D. `dim_elems` picks
others, and the lines are always drawn. In 3D everything is see-through.

```{eval-rst}
.. jupyter-execute::

    circle = Circle(Point(L / 2, H / 2), 0.3, mesh_size=0.1, is_filled=True)
    domain = Rectangle((0, 0), (L, H), mesh_size=0.1)
    mesh = domain.create_mesh_2d([circle], ElemType.TRI3)

    viz.matplotlib.plot_tags(mesh, title="by default")
    viz.matplotlib.plot_tags(mesh, use_color_cycler=True, title="use_color_cycler=True")
    viz.matplotlib.plot_tags(mesh, dim_elems=[1, 0], title="dim_elems=[1, 0]")
    viz.matplotlib.plot_tags(mesh, show_id=False, title="show_id=False")
```

Both viewers take the same options:

| Option               | Effect                                                                                     |
| -------------------- | ------------------------------------------------------------------------------------------ |
| `dim_elems`          | the dimensions to draw and name, by default the mesh's two highest; lines are always drawn |
| `use_color_cycler`   | one colour per tag and its name on the highest surfaces or volumes drawn                   |
| `show_id`            | writes the names, on by default                                                            |
| `alpha`              | opacity of the surfaces and volumes                                                        |
| `linewidth`          | width of the tagged lines                                                                  |
| `deform_factor`      | draws a simulation's mesh deformed                                                         |
| `bounds`             | fixed view box `(xmin, xmax, ymin, ymax, zmin, zmax)`                                      |
| `title`, `show_grid` | title and grid                                                                             |

{py:mod}`~easyfea.viz.matplotlib` also takes `ax` and `folder`, {py:mod}`~easyfea.viz.pyvista`
`plotter`.

Each element group holds the tags of its own dimension:

```{eval-rst}
.. jupyter-execute::

    print(mesh.group_elem.node_tags)
    print(mesh.get_list_group_elem(mesh.dim - 1)[0].node_tags)
```

## Apply boundary conditions from tags

{py:meth}`~easyfea.fem.Mesh.get_nodes_tags` returns the nodes of one or several tags,
which go to any `add_*` method like nodes from a coordinate condition. On a
non-isoparametric space, `problem_type=` returns the field's nodes on them.
{py:meth}`~easyfea.fem.Mesh.get_elements_tags` returns the elements of a tag.

```{eval-rst}
.. jupyter-execute::

    simu = simulations.mechanics.Elastic(mesh, material)
    nodes_left = mesh.get_nodes_tags("L3")
    nodes_rollers = mesh.get_nodes_tags("L0", "L2")
    nodes_right = mesh.get_nodes_tags("L1")
    simu.add_dirichlet(nodes_left, [0, 0], ["x", "y"])
    simu.add_dirichlet(nodes_rollers, [0], ["y"])
    simu.add_line_load(nodes_right, [1000], ["x"])
    viz.matplotlib.plot_boundary_conditions(simu, title="from tags")
```

## Assign a custom tag

{py:meth}`~easyfea.fem.Mesh.set_tag` names the elements a selection holds, here the
upper half of the left side, and {py:func}`~easyfea.viz.matplotlib.plot_tags` then draws
it:

```{eval-rst}
.. jupyter-execute::

    nodes = mesh.get_nodes_where(lambda x, y, z: (x == 0) & (y >= H / 2))
    mesh.set_tag(nodes, "clamped")
    viz.matplotlib.plot_tags(mesh, title="set_tag")

    simu.reset_bc()
    nodes_clamped = mesh.get_nodes_tags("clamped")
    simu.add_dirichlet(nodes_clamped, [0, 0], ["x", "y"])
    viz.matplotlib.plot_boundary_conditions(simu, title="clamped")
```

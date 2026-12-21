(howto-add-boundary-conditions)=

# Apply boundary conditions

Boundary conditions set the values and the loads on the degrees of freedom of a node
set. They are the `add_*` methods of {py:class}`~easyfea.simulations._Simu`, which every
simulation has.

```{seealso}
- {ref}`howto-tag-mesh` and {ref}`howto-select-nodes-and-elements` build the node sets.
- {ref}`howto-use-function-spaces` covers a field on another order than the mesh.
- {ref}`howto-select-nodes-and-elements-check-selection` checks a selection.
```

______________________________________________________________________

## What the conditions add

The `add_*` methods prescribe Dirichlet and Neumann conditions only. The solution
satisfies $u = u_d$ on the Dirichlet boundary $\Gamma_D$, and the external work is

$$
W_{ext}(v) = \int_\Omega f \cdot v \, d\Omega + \int_\Gamma t \cdot v \, d\Gamma + \sum_i F_i \cdot v_i
$$

Each term is one method:

- {py:meth}`~easyfea.simulations._Simu.add_volume_load` gives the body force $f$ on
  $\Omega$,
- {py:meth}`~easyfea.simulations._Simu.add_line_load`,
  {py:meth}`~easyfea.simulations._Simu.add_surface_load` and
  {py:meth}`~easyfea.simulations._Simu.add_pressure_load` give the traction $t$ on
  $\Gamma$,
- {py:meth}`~easyfea.simulations._Simu.add_point_load` gives the forces $F_i$ at nodes,
- {py:meth}`~easyfea.simulations._Simu.add_dirichlet` gives $u_d$ on $\Gamma_D$.

Each method takes `nodes`, `values` and `components`. Except
{py:meth}`~easyfea.simulations._Simu.add_point_load`, it finds the elements whose nodes
are all selected and integrates on their lines, surfaces or volumes. In 2D, the surface
and volume loads are the line and area loads times the thickness.

______________________________________________________________________

## Clamp one side and load the top

Clamp the left side with {py:meth}`~easyfea.simulations._Simu.add_dirichlet`, then load
the top edge with {py:meth}`~easyfea.simulations._Simu.add_line_load`. Here −1000 N/m
along y on the top edge, a total of −2000 N since the edge is 2 m long:

```{eval-rst}
.. jupyter-execute::

    from easyfea import viz, ElemType, models, simulations
    from easyfea.geoms import Rectangle

    L, H = 2.0, 1.0
    domain = Rectangle((0, 0), (L, H), mesh_size=0.25)
    mesh = domain.create_mesh_2d([], ElemType.QUAD4, is_organised=True)
    material = models.mechanics.elastic.Isotropic(2)
    simu = simulations.mechanics.Elastic(mesh, material)

    nodes_left = mesh.get_nodes_where(lambda x, y, z: x == 0)
    nodes_top = mesh.get_nodes_where(lambda x, y, z: y == H)
    simu.add_dirichlet(nodes_left, [0, 0], ["x", "y"])
    simu.add_line_load(nodes_top, [-1000], ["y"])
    viz.matplotlib.plot_boundary_conditions(simu, title="add_line_load")
```

### Components

Each condition names the components it sets: `x` and `y` for a 2D elastic simulation,
`t` for heat. A subset is allowed, so `["x"]` fixes the horizontal motion only. The
components of this simulation:

```{eval-rst}
.. jupyter-execute::

    print(simu.get_field_components())
```

______________________________________________________________________

## Concentrated force with {py:meth}`~easyfea.simulations._Simu.add_point_load`

A point load is not integrated: its value is the total force, and the selected nodes
share it evenly. Here -500 N along y on the top right corner:

```{eval-rst}
.. jupyter-execute::

    simu.reset_bc()
    nodes_corner = mesh.get_nodes_point((L, H))
    simu.add_point_load(nodes_corner, [-500], ["y"])
    viz.matplotlib.plot_boundary_conditions(simu, title="add_point_load")
```

## Surface load with {py:meth}`~easyfea.simulations._Simu.add_surface_load`

A force per unit area on the faces of a 3D mesh. In 2D it is a force per unit length on
the edges, times the thickness. Here -800 along x on the right side:

```{eval-rst}
.. jupyter-execute::

    simu.reset_bc()
    nodes_right = mesh.get_nodes_where(lambda x, y, z: x == L)
    simu.add_surface_load(nodes_right, [-800], ["x"])
    viz.matplotlib.plot_boundary_conditions(simu, title="add_surface_load")
```

## Volume load with {py:meth}`~easyfea.simulations._Simu.add_volume_load`

A body force per unit volume on the elements of the selection. In 2D it is a force per
unit area, times the thickness. Here a gravity load along -y, with $\rho = 7800$ kg/m³:

```{eval-rst}
.. jupyter-execute::

    simu.reset_bc()
    simu.add_volume_load(mesh.nodes, [-7800 * 9.81], ["y"])
    viz.matplotlib.plot_boundary_conditions(simu, title="add_volume_load")
```

## Pressure with {py:meth}`~easyfea.simulations._Simu.add_pressure_load`

A normal pressure on a boundary. The traction is the magnitude times the boundary
normal, so the method takes no `components`. Here -1e3 on the top edge:

```{eval-rst}
.. jupyter-execute::

    simu.reset_bc()
    simu.add_pressure_load(nodes_top, magnitude=-1e3)
    viz.matplotlib.plot_boundary_conditions(simu, title="add_pressure_load")
```

```{warning}
The sign follows the orientation of the boundary, not the material. On the top edge of this plate, `magnitude=-1e3` gives a total force of +2000 along y, so it pulls the plate up. Check the direction in {py:func}`viz.matplotlib.plot_boundary_conditions <easyfea.viz.matplotlib.plot_boundary_conditions>` and flip the sign if needed.
```

## Spatially varying values

A value is a float, a NumPy array with one value per selected node, or a function
`lambda x, y, z: ...` of the coordinates. A function always takes `x, y, z`, whatever
the dimension. An array of the wrong length raises. A function has no such constraint.

```{eval-rst}
.. jupyter-execute::

    simu.reset_bc()
    simu.add_line_load(nodes_top, [lambda x, y, z: -500 * (1 + x / L)], ["y"])
    viz.matplotlib.plot_boundary_conditions(simu, title="a function")

    simu.reset_bc()
    simu.add_dirichlet(nodes_top, [0.1 * mesh.coord[nodes_top, 0]], ["y"])
    viz.matplotlib.plot_boundary_conditions(simu, title="an array")
```

## Reset boundary conditions

Call {py:meth}`~easyfea.simulations._Simu.reset_bc` to clear every condition, for
instance between load steps.

## Non-isoparametric spaces

On a non-isoparametric space, such as a P2 field on a TRI3 mesh, the space adds nodes
that a selection of the geometry's nodes does not hold. Pass `field=` to the selection,
or the added nodes stay free in a Dirichlet condition. Distributed loads work with or
without it. A selection with no complete element raises. See
{ref}`howto-use-function-spaces`.

```python
U = simulations.mechanics.Elastic.U
nodes_left = mesh_p2.get_nodes_where(lambda x, y, z: x == 0, field=U)
simu_p2.add_dirichlet(nodes_left, [0, 0], ["x", "y"])
```

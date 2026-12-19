(howto-merge-meshes)=

# Merge meshes

Merge meshes to combine several {py:class}`~easyfea.fem.Mesh` objects into one, with the
static method {py:meth}`~easyfea.fem.Mesh.merge`. Coincident nodes are merged, so parts
that share an edge become one conforming mesh.

```{seealso}
- {ref}`Apply geometric operations <howto-apply-geometric-operations>` to place each part before merging
- {ref}`Create a mesh <howto-create-mesh>`
```

Here a second rectangle is rotated and moved so that it sits on top of the first and
shares its edge.

```{eval-rst}
.. jupyter-execute::

    from easyfea import viz, ElemType
    from easyfea.fem import Mesh
    from easyfea.geoms import Rectangle

    mesh_size = 0.5
    domain_1 = Rectangle((0, 0), (2, 1), mesh_size=mesh_size)
    part_1 = domain_1.create_mesh_2d([], ElemType.TRI3)

    domain_2 = Rectangle((0, 0), (1, 2), mesh_size=mesh_size)
    part_2 = domain_2.create_mesh_2d([], ElemType.TRI3)
    part_2.rotate(theta=90, point=(0, 0, 0), axis=(0, 0, 1))
    part_2.translate(dx=2.0, dy=1.0)

    merged = Mesh.merge([part_1, part_2])
    viz.matplotlib.plot_mesh(merged, title="merged")
```

## Keep duplicate elements

By default, elements that appear twice, with the same nodes, are removed.
`construct_unique_elements=False` skips this step and keeps every element.

```python
merged = Mesh.merge([part_1, part_2], construct_unique_elements=False)
```

## Node mapping

`return_mapping=True` also returns, for each input mesh, the index of each of its nodes
in the merged mesh.

```python
merged, mapping = Mesh.merge([part_1, part_2], return_mapping=True)
```

```{warning}
A partitioned mesh cannot be merged, because it holds the nodes of one rank only. Gather it first.
```

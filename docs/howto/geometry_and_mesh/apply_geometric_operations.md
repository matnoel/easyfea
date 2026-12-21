(howto-apply-geometric-operations)=

# Apply geometric operations

Apply geometric operations to move a {py:class}`~easyfea.fem.Mesh` or a geometric object
with {py:meth}`~easyfea.fem.Mesh.translate`, {py:meth}`~easyfea.fem.Mesh.rotate` and
{py:meth}`~easyfea.fem.Mesh.mirror`. The methods are on {py:class}`~easyfea.fem.Mesh`
and on {py:class}`~easyfea.geoms._Geom`.

```{seealso}
- {ref}`Create a mesh <howto-create-mesh>`
- {ref}`Merge meshes <howto-merge-meshes>`, which often needs these operations first
```

Here a mesh is rotated by 30 degrees around the z-axis, then moved along x.

```{eval-rst}
.. jupyter-execute::

    from easyfea import viz, ElemType
    from easyfea.geoms import Rectangle

    mesh_size = 0.5
    domain = Rectangle((0, 0), (2, 1), mesh_size=mesh_size)
    mesh = domain.create_mesh_2d([], ElemType.TRI3)
    viz.matplotlib.plot_mesh(mesh, title="before")

    mesh.rotate(theta=30, point=(0, 0, 0), axis=(0, 0, 1))
    mesh.translate(dx=3.0)
    viz.matplotlib.plot_mesh(mesh, title="after rotate and translate")
```

______________________________________________________________________

## Translate

`translate(dx, dy, dz)` moves the mesh by a vector. Unset components are zero.

```python
mesh.translate(dx=1.0, dy=-0.5)
```

## Rotate

`rotate(theta, point, axis)` turns the mesh by `theta` degrees around the line through
`point` along `axis`.

```python
mesh.rotate(theta=90, point=(0, 0, 0), axis=(0, 0, 1))
```

## Mirror

`mirror(point, n)` reflects the mesh through the plane through `point` with normal `n`.

```python
mesh.mirror(point=(0, 0, 0), n=(1, 0, 0))
```

## On a geometric object

The same three methods work on a {py:class}`~easyfea.geoms.Rectangle`, a
{py:class}`~easyfea.geoms.Circle` or another geometric object. Their `copy` argument
keeps the original and returns the new object.

```python
from easyfea.geoms import Rectangle

domain = Rectangle((0, 0), (2, 1))
moved = domain.translate(dx=3.0, copy=True)
```

```{warning}
Without `copy=True`, `translate`, `rotate` and `mirror` change the object in place and return `None`.
```

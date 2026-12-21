(howto-create-geom)=

# Create a geometric object

A **geometric object** (accessible in the {py:mod}`easyfea.geoms` namespace) describes
the shape of the domain before its discretization using the meshing methods
{py:meth}`~easyfea.geoms._Geom.create_mesh_2d`,
{py:meth}`~easyfea.geoms._Geom.create_mesh_extrusion`, and
{py:meth}`~easyfea.geoms._Geom.create_mesh_revolution`.

```{seealso}
- {ref}`howto-create-mesh`
```

______________________________________________________________________

## Basic shapes

### {py:class}`~easyfea.geoms.Line`

```{eval-rst}
.. jupyter-execute::

    from easyfea import viz
    from easyfea.geoms import Line

    line = Line((0, 0), (1, 1))
    viz.matplotlib.plot_geoms(line)
```

### {py:class}`~easyfea.geoms.Rectangle`

{py:class}`~easyfea.geoms.Rectangle` is a contour of four lines on four shared corners,
so {py:meth}`~easyfea.geoms._Geom.rotate` and {py:meth}`~easyfea.geoms._Geom.mirror`
move it exactly. Give two opposite corners sharing exactly one coordinate, which fixes
its plane (same z: edges along x and y):

```{eval-rst}
.. jupyter-execute::

    from easyfea import viz
    from easyfea.geoms import Rectangle

    rectangle = Rectangle((0, 0), (2, 1))
    viz.matplotlib.plot_geoms(rectangle)
```

{py:meth}`~easyfea.geoms.Rectangle.from_axes` places one at any angle, from a corner,
its two sides and their orthogonal directions:

```{eval-rst}
.. jupyter-execute::

    from easyfea import viz
    from easyfea.geoms import Rectangle

    tilted = Rectangle.from_axes((0, 0), 2, 1, axis_a=(1, 1), axis_b=(-1, 1))
    viz.matplotlib.plot_geoms(tilted)
```

For a box, extrude a rectangle with
{py:meth}`~easyfea.geoms._Geom.create_mesh_extrusion`.

### {py:class}`~easyfea.geoms.Circle`

```{eval-rst}
.. jupyter-execute::

    from easyfea import viz
    from easyfea.geoms import Circle

    circle = Circle(center=(0, 0), diam=1.0)
    viz.matplotlib.plot_geoms(circle)
```

`is_filled=False` (default) defines the circle as a boundary (hole or outer contour).
`is_filled=True` defines it as a filled inclusion.

A circle can also be oriented in 3D by specifying a normal vector `n`:

```{eval-rst}
.. jupyter-execute::

    from easyfea import viz
    from easyfea.geoms import Circle

    circle = Circle((0, 0), diam=1.0, n=(0.5, 0.5, 0.5))
    viz.matplotlib.plot_geoms(circle)
```

### {py:class}`~easyfea.geoms.CircleArc`

Three construction modes are available:

```{eval-rst}
.. jupyter-execute::

    from easyfea import viz
    from easyfea.geoms import CircleArc

    # from two end points and a center
    arc = CircleArc((1, 0), (0, 1), center=(0, 0))
    viz.matplotlib.plot_geoms(arc)
```

```{eval-rst}
.. jupyter-execute::

    from easyfea import viz
    from easyfea.geoms import CircleArc

    # from two end points and a radius
    arc = CircleArc((1, 0), (0, 1), R=1)
    viz.matplotlib.plot_geoms(arc)
```

```{eval-rst}
.. jupyter-execute::

    from easyfea import viz
    from easyfea.geoms import CircleArc

    # from two end points and a point on the arc
    arc = CircleArc((1, 0), (0, 1), P=(0.8, 0.8))
    viz.matplotlib.plot_geoms(arc)
```

______________________________________________________________________

## Polygons and contours

### {py:class}`~easyfea.geoms.Points`

```{eval-rst}
.. jupyter-execute::

    from easyfea import viz
    from easyfea.geoms import Points

    contour = Points([(0, 0), (1, 0), (1, 1), (0, 1)]).get_contour()
    viz.matplotlib.plot_geoms(contour)
```

### Add fillets at corners

Assign a fillet radius `r` on individual {py:class}`~easyfea.geoms.Point` objects.
Positive `r` rounds the corner outward; negative `r` rounds it inward:

```{eval-rst}
.. jupyter-execute::

    from easyfea import viz
    from easyfea.geoms import Point, Points

    contour = Points([Point(0, 0, r=0.2), (1, 0), (1, 1), (0, 1)]).get_contour()
    viz.matplotlib.plot_geoms(contour)
```

```{eval-rst}
.. jupyter-execute::

    from easyfea import viz
    from easyfea.geoms import Point, Points

    contour = Points([Point(0, 0, r=-0.2), (1, 0), (1, 1), (0, 1)]).get_contour()
    viz.matplotlib.plot_geoms(contour)
```

### {py:class}`~easyfea.geoms.Contour`

Assemble a closed loop from any mix of {py:class}`~easyfea.geoms.Line`,
{py:class}`~easyfea.geoms.CircleArc`, and {py:class}`~easyfea.geoms.Points`:

```{eval-rst}
.. jupyter-execute::

    from easyfea import viz
    from easyfea.geoms import Line, CircleArc, Points, Contour

    line       = Line((0, 0), (1, 0))
    points     = Points([(1, 0), (1.5, 0.5), (1, 1)])
    circle_arc = CircleArc((1, 1), (0, 0), center=(1, 0))
    contour    = Contour([line, points, circle_arc])
    viz.matplotlib.plot_geoms(contour)
```

______________________________________________________________________

(howto-create-geom-manipulate-example-section)=

## Geometric transformations

All geometry objects support {py:meth}`~easyfea.geoms._Geom.copy`,
{py:meth}`~easyfea.geoms._Geom.translate`, {py:meth}`~easyfea.geoms._Geom.rotate`, and
{py:meth}`~easyfea.geoms._Geom.mirror`. These operations modify the object **in place**;
use `copy=True` to preserve the original.

```{eval-rst}
.. jupyter-execute::

    from easyfea import viz
    from easyfea.geoms import Points

    contour1 = Points([(0, 0), (1, 0), (1, 1), (0, 1)]).get_contour()
    contour2 = contour1.translate(dx=2, copy=True)
    contour3 = contour2.rotate(90, point=(0, 0), axis=(0, 0, 1), copy=True)
    contour4 = contour3.mirror(point=(0, 0), n=(0, 1, 0), copy=True)

    ax = viz.matplotlib.plot_geoms(
        contour1,
        contour2,
        contour3,
        contour4,
        plot_points=False,
    )
    ax.legend(["original", "translated", "rotated", "symmetry"])
```

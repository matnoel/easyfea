(howto-create-mesh)=

# Create a mesh

A **mesh** is a discrete representation of the continuous simulation domain / geometry.
Meshes are produced by {py:class}`~easyfea.fem.Mesher` (which wraps
[Gmsh](https://gmsh.info/)) and are accessible in the {py:mod}`easyfea.fem` module.

```{seealso}
- {ref}`Import a mesh <howto-import-mesh>` to load a mesh file instead of creating one
- {ref}`What a mesh is <concepts-mesh>`
```

The domain comes from a geometric object, see
{ref}`Create a geometric object <howto-create-geom>`, where `mesh_size` sets the local
element size.

______________________________________________________________________

```{tip}
All examples below use {py:mod}`~easyfea.viz.matplotlib` for inline output.
For an interactive 3D view, use {py:func}`viz.pyvista.plot_mesh <easyfea.viz.pyvista.plot_mesh>`
instead of {py:func}`viz.matplotlib.plot_mesh <easyfea.viz.matplotlib.plot_mesh>`, see {ref}`howto-get-results`.
```

## 2D mesh

{py:meth}`~easyfea.geoms._Geom.create_mesh_2d` meshes the surface of the geometry, with
optional inclusions (holes, filled regions), cracks, and local refinement.

### Simple rectangle

```{eval-rst}
.. jupyter-execute::

    from easyfea import viz, ElemType
    from easyfea.geoms import Rectangle

    domain = Rectangle((0, 0), (100, 20), mesh_size=5.0)
    mesh = domain.create_mesh_2d([], ElemType.TRI3)
    viz.matplotlib.plot_mesh(mesh)
    viz.matplotlib.plot_tags(mesh, use_color_cycler=True)
```

{py:func}`viz.matplotlib.plot_tags <easyfea.viz.matplotlib.plot_tags>` names the surface
and lines of the mesh, which can then {ref}`select nodes <howto-tag-mesh>`.

### Rectangle with a circular hole

When the geometry is not used as a contour in `Mesh_*` functions `is_filled=False` (the
default) means the geometry defines a hole or boundary only; `is_filled=True` means it
defines a filled region.

```{eval-rst}
.. jupyter-execute::

    from easyfea import viz, ElemType
    from easyfea.geoms import Rectangle, Circle

    domain = Rectangle((0, 0), (100, 50), mesh_size=5.0)
    hole   = Circle(center=(50, 25), diam=20, mesh_size=1.0)

    mesh = domain.create_mesh_2d([hole], ElemType.TRI6)
    viz.matplotlib.plot_mesh(mesh, title="hole.is_filled=False by default")

    hole.is_filled=True
    mesh = domain.create_mesh_2d([hole], ElemType.TRI6)
    viz.matplotlib.plot_mesh(mesh, title="hole.is_filled=True")
```

### Structured quad mesh

By setting `is_organised=True`, you obtain a structured mesh that requires a
structurable polygon consisting of four or three segments:

```{eval-rst}
.. jupyter-execute::

    from easyfea import viz, ElemType
    from easyfea.geoms import Rectangle

    domain = Rectangle((0, 0), (100, 20), mesh_size=5.0)
    mesh = domain.create_mesh_2d([], ElemType.QUAD4, is_organised=True)
    viz.matplotlib.plot_mesh(mesh)
```

______________________________________________________________________

## 3D mesh by extrusion

{py:meth}`~easyfea.geoms._Geom.create_mesh_extrusion` creates a 3D volume by extruding a
2D surface along a direction vector.

```{eval-rst}
.. jupyter-execute::

    from easyfea import viz, ElemType
    from easyfea.geoms import Rectangle

    domain = Rectangle((0, 0), (100, 20), mesh_size=5.0)
    mesh = domain.create_mesh_extrusion(
        extrude=(0, 0, 10),   # extrusion direction and length
        layers=[3],            # number of layers along the extrusion
        elem_type=ElemType.HEXA8,
        is_organised=True,
    )
    viz.matplotlib.plot_mesh(mesh)
```

______________________________________________________________________

## 3D mesh by revolution

{py:meth}`~easyfea.geoms._Geom.create_mesh_revolution` sweeps a 2D cross-section around
an axis to create an axisymmetric volume.

```{eval-rst}
.. jupyter-execute::

    from easyfea import viz, ElemType
    from easyfea.geoms import Rectangle, Line, Point

    cross_section = Rectangle((5, 0), (8, 8), mesh_size=2.0)

    mesh = cross_section.create_mesh_revolution(
        [],
        (0, 0),
        (0, 1),
        angle=270,
        layers=[30],    # number of angular divisions
        elem_type=ElemType.PRISM6,
    )
    viz.matplotlib.plot_mesh(mesh)
```

______________________________________________________________________

## Element types

The types of isoparametric geometric elements that can be used to discretize the domain
are available in the {py:class}`~easyfea.fem.ElemType` class.

(howto-set-heterogeneous-parameters)=

# Set heterogeneous parameters

Give a model parameter one value per element or per quadrature point.

A model parameter is a scalar, an `(ne,)` array (one value per element) or an `(ne, nq)`
array (one value per quadrature point), `ne` and `nq` being those of the mesh's element
group. Both shapes plot as element values with `at_nodes=False`.

## Per element, from tags

```{eval-rst}
.. jupyter-execute::

    import numpy as np
    from easyfea import ElemType, viz, models
    from easyfea.geoms import Circle, Rectangle

    domain = Rectangle((0, 0), (1, 1), 1 / 20)
    inclusion = Circle((0.5, 0.5), 0.4, 1 / 20, is_filled=True)
    mesh = domain.create_mesh_2d([inclusion], ElemType.TRI6)  # tags S0 (matrix), S1 (inclusion)

    E = np.full(mesh.num_elements, 1.0)
    E[mesh.get_elements_tags(["S1"])] = 50.0
    material = models.mechanics.elastic.Isotropic(E, v=0.3)

    viz.matplotlib.plot(mesh, E, at_nodes=False, title="E (ne,)")
```

## Per quadrature point, from coordinates

The quadrature points are those of the matrix the parameter enters: `MatrixType.RIGI`
for a stiffness.

```{eval-rst}
.. jupyter-execute::

    from easyfea import MatrixType

    x_e_q = mesh.group_elem.get_quadrature_coordinates(MatrixType.RIGI)[..., 0]  # (ne, nq)
    E = 1.0 + 49.0 * x_e_q
    material = models.mechanics.elastic.Isotropic(E, v=0.3)

    viz.matplotlib.plot(mesh, E, at_nodes=False, title="E (ne, nq)")
```

In 3D, `viz.pyvista.plot(mesh, E, at_nodes=False)` plots the same.

## Mixed meshes: one model per group

When the mesh's main dimension has several element groups (e.g. QUAD8 + TRI6, HEXA27 +
PRISM18), an array fits one group only, and built-in simulations take a single model.
One way to do it, among others: build one model per group, then override
{py:meth}`~easyfea.simulations._Simu.get_list_term` to restrict one {py:class}`~easyfea.simulations.problem.Term` to each group
with `group_elem=` (see {ref}`howto-extend-a-simulation`). Three points:

- the per-group dispatch happens in {py:meth}`~easyfea.simulations._Simu.get_list_term`,
  nowhere else;
- the simulation still needs one model at construction: give it any of them, here the
  first;
- the `thickness` is the simulation's, so every group is scaled by the same one.

On the dam of {ref}`sphx_glr_examples_mechanics_elastic_elas3.py`, with stiffer
triangles (`(ne,)` values here; `(ne, nq)` values work the same):

```{eval-rst}
.. jupyter-execute::

    from easyfea import simulations
    from easyfea.fem import operators, _GroupElem
    from easyfea.geoms import Points
    from easyfea.simulations import Term

    h = 180
    contour = Points([(0, 0), (h, 0), (0, h)], h / 10)
    mesh = contour.create_mesh_2d([], ElemType.QUAD8)  # QUAD8 + TRI6

    materials: dict[_GroupElem, models.mechanics.elastic.Isotropic] = {}
    for group_elem in mesh.get_list_group_elem():
        value = 15e9 if group_elem.topology == "QUAD" else 30e9
        E = np.full(group_elem.num_elements, value)
        materials[group_elem] = models.mechanics.elastic.Isotropic(
            E=E,
            v=0.25,
        )


    class MixedElastic(simulations.mechanics.Elastic):

        def __init__(self, mesh, materials, thickness=1.0):
            super().__init__(mesh, next(iter(materials.values())), thickness=thickness)
            self._materials = materials

        def get_list_term(self, x, field=None):
            return [
                Term(
                    "K",
                    operators.bilinear.linearized_elasticity,
                    group_elem=group_elem,
                    C=material.get_stiffness(self.mesh.dim),
                    is_constant=True,
                )
                for group_elem, material in self._materials.items()
            ]


    nodes_clamped = mesh.get_nodes_where(lambda x, y, z: y == 0)
    nodes_water = mesh.get_nodes_where(lambda x, y, z: x == 0)

    simu = MixedElastic(mesh, materials, thickness=2 * h)
    simu.add_dirichlet(nodes_clamped, [0, 0], ["x", "y"])
    simu.add_surface_load(nodes_water, [lambda x, y, z: 1000 * 9.81 * (h - y)], ["x"])
    simu.add_volume_load(mesh.nodes, [-2400 * 9.81], ["y"])
    simu.solve()

    E = {g: m.E for g, m in materials.items()}  # a {group_elem: values} dict plots as is
    viz.matplotlib.plot(simu, E, at_nodes=False, title="E per group")
    viz.matplotlib.plot(simu, "uy")
```

Overriding {py:meth}`~easyfea.simulations._Simu.get_list_term` replaces the built-in
terms: add back the ones you need (mass, Rayleigh damping, ...), one per group.
`simu.material` is the first group's model, so post-processing that reads it is only
right on that group.

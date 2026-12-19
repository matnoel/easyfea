(howto-choose-a-simulation)=

# Choose a simulation

A simulation class holds the physics. Build it from a mesh and the models it needs, and it solves for the unknown fields. The classes live in {py:mod}`easyfea.simulations`.

```{seealso}
- {ref}`howto-choose-a-model` for the models a simulation takes
- {ref}`howto-iterate-a-simulation` to run several steps or loads
- {py:mod}`easyfea.simulations` for every class
```

______________________________________________________________________

## An elastic simulation

{py:class}`~easyfea.simulations.mechanics.Elastic` takes a mesh and a linear elastic model:

```{eval-rst}
.. jupyter-execute::

    from easyfea import ElemType, models, simulations
    from easyfea.geoms import Rectangle

    mesh_size = 1 / 4
    domain = Rectangle((0, 0), (2, 1), mesh_size=mesh_size)
    mesh = domain.create_mesh_2d([], ElemType.QUAD4, is_organised=True)
    material = models.mechanics.elastic.Isotropic(E=210000, v=0.3)
    simu = simulations.mechanics.Elastic(mesh, material)

    print(simu)
```

On a 2D mesh, the `thickness` keyword (default 1.0) sets the out-of-plane thickness the integrals are multiplied by. It is ignored on a 1D or 3D mesh, and {py:attr}`~easyfea.simulations._Simu.thickness` changes it later.

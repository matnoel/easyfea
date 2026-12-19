(concepts-model)=

# Model

A model in {py:mod}`easyfea.models` is a class that stores parameters and the functions
using them.

```{seealso}
- {ref}`howto-choose-a-model`
- {ref}`howto-set-heterogeneous-parameters`
```

## Optional, and possibly several

A model is optional for a simulation. {py:class}`~easyfea.simulations.Custom` holds
none: it takes fields and terms only. A simulation can hold several models:
{py:class}`~easyfea.simulations.mechanics.fracture.PhaseField` holds an elastic material
and a phase-field model. {py:class}`~easyfea.simulations.mechanics.structural.Beam`
takes one beam or a list of beams.

A simulation calls the model's functions at the integration points of each element
group. For one {py:class}`~easyfea.models.mechanics.elastic.Isotropic` model in an
{py:class}`~easyfea.simulations.mechanics.Elastic` simulation, a parameter write marks
the simulation outdated, and the next solve rebuilds its system.

```{eval-rst}
.. jupyter-execute::

    from easyfea import geoms, models, simulations

    material = models.mechanics.elastic.Isotropic(E=210000, v=0.3)
    mesh_size = 1 / 4
    rect = geoms.Rectangle((0, 0), (1, 1), mesh_size=mesh_size)
    mesh = rect.create_mesh_2d([], is_organised=True)
    simu = simulations.mechanics.Elastic(mesh, material)
    simu.add_dirichlet(
        mesh.get_nodes_where(lambda x, y, z: x == 0), [0, 0], ["x", "y"]
    )
    simu.solve()
    print("needs update after the solve:", simu.needs_update)

    material.E = 100000
    print("needs update after material.E =", material.E, ":", simu.needs_update)
```

## Checked parameters

A parameter is checked when written, before the new value is stored. For
{py:class}`~easyfea.models.mechanics.elastic.Isotropic`, `E` must be at least 0 and `v`
must lie in \]-1, 0.5\[. Both writes below are refused.

```python
material.E = -1
material.v = 0.7
```

## When a parameter changes

The simulation observes its models. Writing a parameter marks the model outdated and
warns the simulation, which drops its contributions and its matrix A. The next solve
rebuilds A and b from the current parameters. A linear simulation keeps its
contributions, A and b until then: it does not recompute them at each solve. Call
{py:meth}`~easyfea.simulations._Simu.request_update` to mark them outdated yourself, for
example after changing data the simulation does not observe.

## Changing a parameter in a loop

Changing a parameter and solving again is enough to evaluate a new value. This sketch is
not executed.

```python
def cost_function(E):
    material.E = E
    u = simu.solve()
    return float(np.linalg.norm(u - u_measured))
```

Using such a cost function to identify parameters from a measurement is FEMU.

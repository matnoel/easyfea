(howto-create-beam-model)=

# Create a beam model

Define beams from a neutral line, a cross-section and a formulation.

A {py:class}`~easyfea.models.mechanics.structural.beam.Isotropic` beam takes its neutral
line, a 2D mesh of its cross-section, `space_dim` (1 for a bar, 2 for a plane frame, 3
for a space frame) and its formulation, the beam element: {py:class}`~easyfea.models.mechanics.structural.beam.euler_bernoulli.EulerBernoulli` (default) or
{py:class}`~easyfea.models.mechanics.structural.beam.timoshenko.Timoshenko`. The beams of a structure can differ:

```python
from easyfea import Mesher, simulations
from easyfea.geoms import Rectangle, Line
from easyfea.models.mechanics import structural

contour = Rectangle((0, 0), (13, 13))
section = contour.create_mesh_2d()
line = Line((0, 0), (120, 0), 12)

beam = structural.beam.Isotropic(
    line,
    section,
    E=210e3,
    v=0.3,
    space_dim=2,
    formulation=structural.beam.Timoshenko(),
)

list_beam = [beam]
mesh = Mesher().create_mesh_beams(list_beam)
simu = simulations.mechanics.structural.Beam(mesh, list_beam)
```

(howto-create-beam-model-formulation)=

## Write a formulation

Subclass `_BeamFormulation` and implement
`get_local_shape_functions(group_elem, space_dim, matrix_type)` and
`get_local_strain_matrix(group_elem, space_dim, matrix_type)`, the local N and B, valid
at any rule (rows `COMPONENTS` and `STRAINS`, 0 on a strain the element lacks). The base
rotates them to global dofs and integrates K and M, so pass an instance to a beam as any
other formulation.

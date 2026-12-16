(howto-models)=

# Create a model

A **model** encapsulates the material parameters and physics of a simulation
({py:class}`~easyfea.simulations._Simu`) and is accessible in the
{py:mod}`easyfea.models` namespace.

```{seealso}
- {ref}`models` API
```

______________________________________________________________________

## Linear elastic models

All elastic models expose `.get_stiffness(dim)`: the **stiffness tensor in Kelvin–Mandel
notation**, a symmetric positive-definite matrix that maps strains
$\boldsymbol{\varepsilon}$ to stresses $\boldsymbol{\sigma}$:

$$
\boldsymbol{\sigma} = \Crm \, \boldsymbol{\varepsilon}
$$

- In 2D: $\Crm$ is $(3 \times 3)$, with components
  $[\sigma_{xx},\, \sigma_{yy},\, \sqrt{2}\,\sigma_{xy}]$.
- In 3D: $\Crm$ is $(6 \times 6)$, with components
  $[\sigma_{xx},\, \sigma_{yy},\, \sigma_{zz},\, \sqrt{2}\,\sigma_{yz},\, \sqrt{2}\,\sigma_{xz},\, \sqrt{2}\,\sigma_{xy}]$.

### {py:class}`~easyfea.models.mechanics.elastic.Isotropic`

Defined by Young's modulus `E` and Poisson's ratio `v`:

```python
from easyfea import models

# plane strain on a 2D mesh (default), steel
mat = models.mechanics.elastic.Isotropic(E=210000, v=0.3)

# plane stress on a 2D mesh
mat_plane_stress = models.mechanics.elastic.Isotropic(
    E=210000, v=0.3, is_plane_strain=False
)
```

`is_plane_strain=True` (default) applies the plane-strain assumption on a 2D mesh,
`is_plane_strain=False` the plane-stress one; a 3D mesh ignores it. The out-of-plane
thickness of a 2D mesh is a keyword of the simulation,
`simulations.mechanics.Elastic(mesh, mat, thickness=h)`.

### {py:class}`~easyfea.models.mechanics.elastic.TransverselyIsotropic`

One isotropic plane (T, R) with a distinct longitudinal direction `L`:

```python
from easyfea import models

mat = models.mechanics.elastic.TransverselyIsotropic(
    El=12000,    # longitudinal Young's modulus
    Et=800,      # transverse Young's modulus
    Gl=500,      # longitudinal shear modulus
    vl=0.3,      # longitudinal Poisson ratio
    vt=0.4,      # transverse Poisson ratio
    axis_l=(1, 0, 0),
    axis_t=(0, 1, 0),
)
```

### {py:class}`~easyfea.models.mechanics.elastic.Orthotropic`

Three distinct material axes, each with its own Young's modulus, shear modulus, and
Poisson ratio:

```python
from easyfea import models

mat = models.mechanics.elastic.Orthotropic(
    E1=12000, E2=800, E3=500,
    G23=200, G13=300, G12=400,
    v23=0.3, v13=0.25, v12=0.4,
    axis_1=(1, 0, 0),
    axis_2=(0, 1, 0),
)
```

### {py:class}`~easyfea.models.mechanics.elastic.Anisotropic`

Provide the full stiffness matrix `C` in the global frame: a (6, 6), or a (3, 3) in 2D
plane strain. A C known in a material frame is rotated first:

```python
import numpy as np
from easyfea import models

C_material = np.eye(6) * 210000  # example — replace with your actual matrix
P = models.mechanics.get_pmat(np.array([1.0, 1.0, 0.0]), np.array([-1.0, 1.0, 0.0]))
C = models.mechanics.apply_pmat(P, C_material)
mat = models.mechanics.elastic.Anisotropic(C, use_voigt_notation=False)
```

`mat.set_stiffness(C, use_voigt_notation)` changes it afterwards;
`mat.get_stiffness(dim)` reads it back.

______________________________________________________________________

## Hyperelastic models

### {py:class}`~easyfea.models.mechanics.hyperelastic.NeoHookean`

```python
from easyfea import models

mat = models.mechanics.hyperelastic.NeoHookean(K=100000)
```

### {py:class}`~easyfea.models.mechanics.hyperelastic.MooneyRivlin`

```python
from easyfea import models

mat = models.mechanics.hyperelastic.MooneyRivlin(K1=80000, K2=20000, K=0.0)
```

### {py:class}`~easyfea.models.mechanics.hyperelastic.SaintVenantKirchhoff`

```python
from easyfea import models

E, nu = 210000.0, 0.3
lmbda = E * nu / ((1 + nu) * (1 - 2 * nu))
mu    = E / (2 * (1 + nu))

mat = models.mechanics.hyperelastic.SaintVenantKirchhoff(lmbda=lmbda, mu=mu)
```

### {py:class}`~easyfea.models.mechanics.hyperelastic.HolzapfelOgden`

For fiber-reinforced soft tissues with two fiber families:

```python
import numpy as np
from easyfea import models

mat = models.mechanics.hyperelastic.HolzapfelOgden(
    C0=0.059, C1=8.0, C2=0.0,
    C3=18.6, C4=16.5, C5=0.0,
    C6=0.0, C7=0.0,
    K=100.0,
    Mu1=0.059, Mu2=0.059,
    T1=np.array([1, 0, 0]),   # fiber direction 1
    T2=np.array([0, 1, 0]),   # fiber direction 2
)
```

______________________________________________________________________

(howto-models-inelastic)=

## Inelastic models

An inelastic model is a {py:class}`~easyfea.models.mechanics.inelastic._Behavior`,
driven by {py:class}`~easyfea.simulations.mechanics.Inelastic`, and relies on
[JAX](https://docs.jax.dev), an optional dependency: `pip install easyfea[jax]`. It
takes an elastic model, whose `is_plane_strain` it keeps:

```python
from easyfea import models

# plasticity: any surface from Yield, any hardening from IsotropicHardening
mat = models.mechanics.inelastic.Plasticity(
    models.mechanics.elastic.Isotropic(E=210e3, v=0.3, is_plane_strain=False),
    models.mechanics.inelastic.yield_surfaces.VonMises(sigma_y=250.0),
    models.mechanics.inelastic.isotropic_hardening.Voce(Q=100.0, b=10.0),
)

# viscoelasticity: one g and one tau per Maxwell branch
mat = models.mechanics.inelastic.Maxwell(
    models.mechanics.elastic.Isotropic(E=210e3, v=0.3),
    g=[0.3, 0.2],
    tau=[1.0, 10.0],
)
```

{py:class}`~easyfea.models.mechanics.inelastic.Norton` and
{py:class}`~easyfea.models.mechanics.inelastic.Chaboche` follow the same pattern.

(howto-models-inelastic-own)=

### Write a behavior

Subclass {py:class}`~easyfea.models.mechanics.inelastic._Behavior` and write the
material at **one 3D point**, in `jax.numpy`:

- `Internals`: a `NamedTuple` of the internal variables, whose defaults are the virgin
  material.
- `stress(eps, z)`: the stress under the internal state `z`.
- `update(eps, z, dt)`: from the internal state at the last converged step, the stress
  and the new internal state.

Strains and stresses are `(6,)` Kelvin–Mandel vectors
$[xx,\, yy,\, zz,\, \sqrt{2}\,yz,\, \sqrt{2}\,xz,\, \sqrt{2}\,xy]$. EasyFEA lifts
`update` to every quadrature point, derives the consistent tangent by `jax.jacfwd`, and
handles plane strain and plane stress. An implicit update solves its residual with
{py:func}`~easyfea.models.mechanics.inelastic.newton`, which is differentiable through
its root, so there is no Jacobian to write:

```python
from typing import NamedTuple

import jax
from easyfea.models.mechanics.inelastic import (
    _Behavior, newton, compute_von_mises_stress, ZERO_TENSOR, ZERO_SCALAR,
)

class LinearHardening(_Behavior):
    """Von Mises plasticity with linear isotropic hardening."""

    class Internals(NamedTuple):
        eps_p: jax.Array = ZERO_TENSOR  # plastic strain
        p: jax.Array = ZERO_SCALAR      # accumulated plastic strain

    def __init__(self, elastic, sigma_y, H):
        super().__init__(elastic)
        self.sigma_y = sigma_y
        self.H = H

    def stress(self, eps, z):
        return self.C @ (eps - z.eps_p)  # C: the 3D stiffness, even in 2D

    def update(self, eps, z, dt):
        def f(sig, p):
            return compute_von_mises_stress(sig) - self.sigma_y - self.H * p

        def residual(new):
            sig = self.stress(eps, new)
            N = jax.grad(f)(sig, new.p)
            return LinearHardening.Internals(
                eps_p=new.eps_p - z.eps_p - (new.p - z.p) * N,
                p=f(sig, new.p) / self.sigma_y,
            )

        flows = f(self.stress(eps, z), z.p) > 0  # elsewhere, the internal state stays z
        new = newton(residual, z, flows)
        return self.stress(eps, new), new
```

This one matches {py:class}`~easyfea.models.mechanics.inelastic.Plasticity` with
{py:class}`~easyfea.models.mechanics.inelastic.yield_surfaces.VonMises` and
{py:class}`~easyfea.models.mechanics.inelastic.isotropic_hardening.Linear` to roundoff.

- **Check it at one point** with
  {py:class}`~easyfea.models.mechanics.inelastic.MaterialPoint`, no mesh and no solver:
  `MaterialPoint(LinearHardening(Isotropic(3, E=210e3, v=0.3), 250.0, 1e3)).run(strain={"xx": path})`,
  with a 3D elastic model.
- **Parameters** are plain attributes: after changing one, call `request_update()` to
  rebuild the kernel; modifying the elastic model does it for you.
- **External variables**, such as a temperature, are declared like the internal ones, as
  the fields of a `NamedTuple` `Externals`, and read as keywords by `update` and
  `stress`. They have no defaults: a reference value, such as the temperature at which
  there is no thermal strain, is a parameter. The simulation sets them with
  {py:func}`~easyfea.simulations._Simu.set_external` (see
  {ref}`sphx_glr_examples_mechanics_inelastic_thermo_elasticity.py`).
- **An internal state sized by the instance**, such as one strain per Maxwell branch:
  override
  {py:func}`~easyfea.models.mechanics.inelastic._Behavior.create_virgin_internals`.

```{seealso}
- {ref}`simulations-inelastic` — how the simulation drives a behavior
- {ref}`easyfea-examples-inelasticity`
```

______________________________________________________________________

(howto-models-beam)=

## Beam models

A {py:class}`~easyfea.models.mechanics.structural.beam.Isotropic` beam takes its neutral
line, a 2D mesh of its cross-section, `space_dim` (1 for a bar, 2 for a plane frame, 3
for a space frame) and its formulation, the beam element:
{py:class}`~easyfea.models.mechanics.structural.beam.EulerBernoulli` (default) or
{py:class}`~easyfea.models.mechanics.structural.beam.Timoshenko`. The beams of a
structure can differ:

```python
from easyfea import Mesher, models, simulations
from easyfea.geoms import Domain, Line

contour = Domain((0, 0), (13, 13))
section = contour.create_mesh_2d()
line = Line((0, 0), (120, 0), 12)

beam = models.mechanics.structural.beam.Isotropic(
    line,
    section,
    E=210e3,
    v=0.3,
    space_dim=2,
    formulation=models.mechanics.structural.beam.Timoshenko(),
)

list_beam = [beam]
mesh = Mesher().create_mesh_beams(list_beam)
simu = simulations.mechanics.structural.Beam(mesh, list_beam)
```

(howto-models-beam-own)=

### Write a formulation

Subclass `_BeamFormulation` and implement
`get_local_shape_functions(group_elem, space_dim, matrix_type)` and
`get_local_strain_matrix(group_elem, space_dim, matrix_type)`, the local N and B, valid
at any rule (rows `UNKNOWNS` and `STRAINS`, 0 on a strain the element lacks). The base
rotates them to global dofs and integrates K and M, so pass an instance to a beam as any
other formulation.

______________________________________________________________________

## Heat model

A {py:class}`~easyfea.models.scalar.Heat` model is defined by conductivity `k` and, for
transient problems, heat capacity `c`:

```python
from easyfea import models

# static (k only)
mat = models.scalar.Heat(k=1.0)

# transient (k + c)
mat_transient = models.scalar.Heat(k=1.0, c=500.0)
```

______________________________________________________________________

## Phase-field model

{py:class}`~easyfea.models.mechanics.fracture.phasefield.PhaseField` wraps an
{py:mod}`~easyfea.models.mechanics.elastic` model and adds the fracture parameters:

```python
from easyfea import models
from easyfea.models.mechanics.fracture import phasefield as pf

mat_elas = models.mechanics.elastic.Isotropic(E=210000, v=0.3)

mat = pf.PhaseField(
    material=mat_elas,
    split=pf.PhaseField.SplitType.BOURDIN,   # energy split
    regularization=pf.PhaseField.ReguType.AT2,
    Gc=0.07,   # critical energy release rate [J/m²]
    l0=0.01,   # half crack width [m]
)
```

______________________________________________________________________

## Form terms in a simulation

A form is a plain function of its trial and test (or test only), decorated with
`@bilinear.form` / `@linear.form`, and given to a simulation as a `Term`. A simulation
subclass extends its own physics by adding one in `get_list_term`:

```python
from easyfea.fem.operators import bilinear
from easyfea.simulations import Term


@bilinear.form
def mass(u, v, *, rho):
    return rho * u.dot(v)


class MyElastic(simulations.mechanics.Elastic):

    def get_list_term(self, x, problem_type=None):
        return super().get_list_term(x, problem_type) + [Term("M", mass, rho=1.0)]
```

`simu.get_field(problem_type)` gives the field of a problem type, to pass one as a
keyword named after the form's parameter. See {ref}`custom-simulation`.

______________________________________________________________________

(howto-models-heterogeneous)=

## Heterogeneous parameters

A model parameter is a scalar, an `(ne,)` array (one value per element) or an `(ne, nq)`
array (one value per quadrature point), `ne` and `nq` being those of the mesh's element
group. Both shapes plot as element values with `at_nodes=False`.

### Per element, from tags

```{eval-rst}
.. jupyter-execute::

    import numpy as np
    from easyfea import ElemType, viz, models
    from easyfea.geoms import Circle, Domain

    domain = Domain((0, 0), (1, 1), 1 / 20)
    inclusion = Circle((0.5, 0.5), 0.4, 1 / 20, is_filled=True)
    mesh = domain.create_mesh_2d([inclusion], ElemType.TRI6)  # tags S0 (matrix), S1 (inclusion)

    E = np.full(mesh.num_elements, 1.0)
    E[mesh.get_elements_tags(["S1"])] = 50.0
    material = models.mechanics.elastic.Isotropic(E, v=0.3)

    viz.matplotlib.plot(mesh, E, at_nodes=False, title="E (ne,)")
```

### Per quadrature point, from coordinates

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

### Mixed meshes: one model per group

When the mesh's main dimension has several element groups (e.g. QUAD8 + TRI6, HEXA27 +
PRISM18), an array fits one group only, and built-in simulations take a single model.
One way to do it, among others: build one model per group, then override `get_list_term`
to restrict one {py:class}`~easyfea.simulations.Term` to each group with `group_elem=`
(see {ref}`howto-new-simulation-extend`). Three points:

- the per-group dispatch happens in `get_list_term`, nowhere else;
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

        def get_list_term(self, x, problem_type=None):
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

Overriding `get_list_term` replaces the built-in terms: add back the ones you need
(mass, Rayleigh damping, ...), one per group. `simu.material` is the first group's
model, so post-processing that reads it is only right on that group.

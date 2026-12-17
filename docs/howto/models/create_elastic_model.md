(howto-create-elastic-model)=

# Create a linear elastic model

A **model** encapsulates the material parameters and physics of a simulation ({py:class}`~easyfea.simulations._Simu`) and is accessible in the {py:mod}`easyfea.models` namespace.

```{seealso}
- {ref}`What a model is <concepts-models>`
```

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

## {py:class}`~easyfea.models.mechanics.elastic.Isotropic`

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

## {py:class}`~easyfea.models.mechanics.elastic.TransverselyIsotropic`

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

## {py:class}`~easyfea.models.mechanics.elastic.Orthotropic`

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

## {py:class}`~easyfea.models.mechanics.elastic.Anisotropic`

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

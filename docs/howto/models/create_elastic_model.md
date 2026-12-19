(howto-create-elastic-model)=

# Create an elastic model

An elastic model stores the parameters of a linear elastic law and gives its stiffness
`C`. The laws live in {py:mod}`easyfea.models.mechanics.elastic`.

```{seealso}
- {ref}`concepts-model`
- {ref}`howto-choose-a-model`
```

The stress is $\boldsymbol{\sigma} = \Crm \, \boldsymbol{\varepsilon}$ in Kelvin-Mandel
notation, with $\sqrt{2}$ on the shear components:

- In 2D, $\Crm$ is $(3 \times 3)$ and the components are
  $[\sigma_{xx}, \sigma_{yy}, \sqrt{2}\,\sigma_{xy}]$.
- In 3D, $\Crm$ is $(6 \times 6)$ and the components are
  $[\sigma_{xx}, \sigma_{yy}, \sigma_{zz}, \sqrt{2}\,\sigma_{yz}, \sqrt{2}\,\sigma_{xz}, \sqrt{2}\,\sigma_{xy}]$.

In 3D, $\Crm$ is symmetric, written once here with its entries $C_{11}$ to $C_{66}$:

$$
\Crm =
\begin{pmatrix}
C_{11} & C_{12} & C_{13} & C_{14} & C_{15} & C_{16} \\
 & C_{22} & C_{23} & C_{24} & C_{25} & C_{26} \\
 & & C_{33} & C_{34} & C_{35} & C_{36} \\
 & & & C_{44} & C_{45} & C_{46} \\
 & & & & C_{55} & C_{56} \\
 & & & & & C_{66}
\end{pmatrix}
$$

Each law below prints `get_stiffness(3)`, its 3D $\Crm$ in the global frame, rounded,
for its example values.

## Frames

Each law is written in its material frame. `get_stiffness(dim)` returns it in the global
frame, turned by the axes of the law.

- `Isotropic` has no axes: its frame is the global one.
- `TransverselyIsotropic` takes `axis_l` and `axis_t`; its third axis is their cross
  product.
- `Orthotropic` takes `axis_1` and `axis_2`; its third axis is their cross product.
- `Anisotropic` takes its C already in the global frame. Rotate a C known in a material
  frame with {py:func}`~easyfea.models.mechanics.get_pmat` and
  {py:func}`~easyfea.models.mechanics.apply_pmat`:

```python
import numpy as np
from easyfea import models

ortho = models.mechanics.elastic.Orthotropic(
    E1=12000, E2=800, E3=500, G23=200, G13=300, G12=400, v23=0.3, v13=0.25, v12=0.4
)
P = models.mechanics.get_pmat(np.array([0.0, 1.0, 0.0]), np.array([-1.0, 0.0, 0.0]))
C = models.mechanics.apply_pmat(P, ortho.get_stiffness(3))
mat = models.mechanics.elastic.Anisotropic(C, use_voigt_notation=False)
```

The plane strain or plane stress reduction for a 2D mesh is set by `is_plane_strain` on
each law. A 3D mesh ignores it. The out-of-plane thickness of a 2D mesh is a keyword of
the simulation, `simulations.mechanics.Elastic(mesh, mat, thickness=h)`.

## {py:class}`~easyfea.models.mechanics.elastic.Isotropic`

Use it when the material has the same stiffness in every direction, as most metals do.

Its example values are $E = 210\,000$ and $v = 0.3$. Define the Lamé coefficients first:

$$
\lambda = \dfrac{E\,v}{(1 + v)(1 - 2v)} = 121\,154, \qquad
\mu = \dfrac{E}{2(1 + v)} = 80\,769
$$

Then the entries, in Kelvin-Mandel notation:

$$
C_{11} = C_{22} = C_{33} = \lambda + 2\mu = 282\,692
$$

$$
C_{12} = C_{13} = C_{23} = \lambda = 121\,154
$$

$$
C_{44} = C_{55} = C_{66} = 2\mu = 161\,538
$$

The shear entries carry $2\mu = (\sqrt{2})^2 \mu$, the Kelvin-Mandel factor. The other
entries are zero.

```{eval-rst}
.. jupyter-execute::

    import numpy as np

    from easyfea import models

    mat = models.mechanics.elastic.Isotropic(E=210000, v=0.3)
    print(np.round(mat.get_stiffness(3)))
```

```python
from easyfea import models

mat = models.mechanics.elastic.Isotropic(E=210000, v=0.3, is_plane_strain=True)
```

`E` is positive and `v` is in $]-1, 0.5[$. `is_plane_strain=True` (default) is the plane
strain on a 2D mesh, `False` the plane stress.

## {py:class}`~easyfea.models.mechanics.elastic.TransverselyIsotropic`

Use it when the material has one isotropic plane (T, R) and one longitudinal direction L,
as a unidirectional fibre composite does.

Its example values are $E_l = 12\,000$, $E_t = 800$, $G_l = 500$, $v_l = 0.3$ and
$v_t = 0.4$. Define the intermediate coefficients first:

$$
G_t = \dfrac{E_t}{2(1 + v_t)}
$$

$$
k_t = \dfrac{E_l E_t}{2(1 - v_t) E_l - 4 v_l^2 E_t}
$$

Then the entries, in Kelvin-Mandel notation:

$$
C_{11} = E_l + 4 v_l^2 k_t
$$

$$
C_{12} = C_{13} = 2 k_t v_l
$$

$$
C_{22} = C_{33} = k_t + G_t, \qquad C_{23} = k_t - G_t
$$

$$
C_{44} = 2 G_t, \qquad C_{55} = C_{66} = 2 G_l
$$

The shear entries carry the Kelvin-Mandel factor 2.

```{eval-rst}
.. jupyter-execute::

    import numpy as np

    from easyfea import models

    mat = models.mechanics.elastic.TransverselyIsotropic(
        El=12000, Et=800, Gl=500, vl=0.3, vt=0.4,
        axis_l=(1, 0, 0), axis_t=(0, 1, 0),
    )
    print(np.round(mat.get_stiffness(3)))
```

`El`, `Et` and `Gl` are positive, `vl` is in $]-1, 0.5[$ and `vt` is in $]-1, 1[$.

## {py:class}`~easyfea.models.mechanics.elastic.Orthotropic`

Use it when the material has three perpendicular planes of symmetry, as a rolled metal
sheet does.

Its example values are $E_1 = 12\,000$, $E_2 = 800$, $E_3 = 500$, $G_{23} = 200$,
$G_{13} = 300$, $G_{12} = 400$, $v_{23} = 0.3$, $v_{13} = 0.25$ and $v_{12} = 0.4$. Define
the determinant first:

$$
\Delta = -E_1 E_2 + E_1 E_3 v_{23}^2 + E_2^2 v_{12}^2 + 2 E_2 E_3 v_{12} v_{13} v_{23} + E_2 E_3 v_{13}^2
$$

Then the entries, in Kelvin-Mandel notation:

$$
C_{11} = \dfrac{E_1^2 (E_3 v_{23}^2 - E_2)}{\Delta}
$$

$$
C_{22} = \dfrac{E_2^2 (E_3 v_{13}^2 - E_1)}{\Delta}
$$

$$
C_{33} = \dfrac{E_2 E_3 (E_2 v_{12}^2 - E_1)}{\Delta}
$$

$$
C_{12} = -\dfrac{E_1 E_2 (E_2 v_{12} + E_3 v_{13} v_{23})}{\Delta}
$$

$$
C_{13} = -\dfrac{E_1 E_2 E_3 (v_{12} v_{23} + v_{13})}{\Delta}
$$

$$
C_{23} = -\dfrac{E_2 E_3 (E_1 v_{23} + E_2 v_{12} v_{13})}{\Delta}
$$

$$
C_{44} = 2 G_{23}, \qquad C_{55} = 2 G_{13}, \qquad C_{66} = 2 G_{12}
$$

The shear entries carry the Kelvin-Mandel factor 2.

```{eval-rst}
.. jupyter-execute::

    import numpy as np

    from easyfea import models

    mat = models.mechanics.elastic.Orthotropic(
        E1=12000, E2=800, E3=500,
        G23=200, G13=300, G12=400,
        v23=0.3, v13=0.25, v12=0.4,
        axis_1=(1, 0, 0), axis_2=(0, 1, 0),
    )
    print(np.round(mat.get_stiffness(3)))
```

The moduli are positive and each Poisson ratio is in $]-1, 0.5[$. The ratios must also
satisfy $|v_{23}| < \sqrt{E_2/E_3}$, $|v_{13}| < \sqrt{E_1/E_3}$ and
$|v_{12}| < \sqrt{E_1/E_2}$; a `ValueError` is raised when C is computed otherwise.

## {py:class}`~easyfea.models.mechanics.elastic.Anisotropic`

Use it for any other linear elastic law, such as a C measured or computed elsewhere. Give
C in the global frame: a (6, 6), or a (3, 3) in plane strain only.

The example is a cubic material, with $c_{11} = 168\,400$, $c_{12} = 121\,400$ and
$c_{44} = 75\,400$. Its entries are:

$$
C_{11} = C_{22} = C_{33} = c_{11}, \qquad C_{12} = C_{13} = C_{23} = c_{12}
$$

$$
C_{44} = C_{55} = C_{66} = 2 c_{44}
$$

The shear entries carry the Kelvin-Mandel factor 2.

```{eval-rst}
.. jupyter-execute::

    import numpy as np

    from easyfea import models

    c11, c12, c44 = 168400, 121400, 75400
    C = np.array(
        [
            [c11, c12, c12, 0, 0, 0],
            [c12, c11, c12, 0, 0, 0],
            [c12, c12, c11, 0, 0, 0],
            [0, 0, 0, 2 * c44, 0, 0],
            [0, 0, 0, 0, 2 * c44, 0],
            [0, 0, 0, 0, 0, 2 * c44],
        ]
    )
    mat = models.mechanics.elastic.Anisotropic(C, use_voigt_notation=False)
    print(np.round(mat.get_stiffness(3)))
```

`C` must be symmetric. `use_voigt_notation=True` reads it in Voigt notation instead. The
stiffness is changed afterwards with `mat.set_stiffness(C, use_voigt_notation)` and read
back with `mat.get_stiffness(dim)`.

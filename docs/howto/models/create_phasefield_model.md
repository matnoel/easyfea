(howto-create-phasefield-model)=

# Create a phase-field model

A phase-field model stores the fracture parameters of a phase-field simulation. It lives
in {py:mod}`easyfea.models.mechanics.fracture.phasefield`.

```{seealso}
- {ref}`concepts-model`
- {ref}`howto-choose-a-model`
- {ref}`howto-create-elastic-model`
- {py:class}`~easyfea.simulations.mechanics.fracture.PhaseField`
```

The core example builds the model with the Bourdin split and the AT2 regularization. The
elastic law goes to the simulation with the model.

```{eval-rst}
.. jupyter-execute::

    from easyfea import ElemType, models, simulations
    from easyfea.geoms import Rectangle
    from easyfea.models.mechanics.fracture import phasefield

    mesh = Rectangle((0, 0), (1, 0.2), 0.1).create_mesh_2d(
        [], ElemType.QUAD4, is_organised=True
    )

    mat_elas = models.mechanics.elastic.Isotropic(E=210000, v=0.3)
    pfm = phasefield.PhaseField(
        Gc=0.07,
        l0=0.01,
        split=phasefield.split.Bourdin(),
        regularization=phasefield.regularization.AT2(),
    )
    simu = simulations.mechanics.fracture.PhaseField(mesh, mat_elas, pfm)

    print(f"k = {pfm.k:.1e} J/m")
```

## Energy

The model damages the elastic energy with the damage $d$, a field equal to 0 in the
intact material and 1 in the broken one. The damaged energy density is:

$$
\psi = g(d)\,\psi^+ + \psi^-, \qquad g(d) = (1 - d)^2 + k_{\text{res}}
$$

where $\psi^+$ is the tensile part, degraded by $g$, and $\psi^-$ the compressive part,
not degraded. The residual $k_{\text{res}}$ is $10^{-12}$ by default.

## Regularization

The regularization gives the crack density $w(d)$ and the scale $c_w$ that makes the
crack energy dissipate correctly. The diffusion term of the damage is
$k = 2 G_c \ell_0 / c_w$, in J/m.

- {py:class}`~easyfea.models.mechanics.fracture.phasefield.regularization.AT1`:
  $w(d) = d$ and $c_w = 8/3$.
- {py:class}`~easyfea.models.mechanics.fracture.phasefield.regularization.AT2`:
  $w(d) = d^2$ and $c_w = 2$.

## Split

A split gives $\psi^+$ and $\psi^-$ from the strain $\boldsymbol{\varepsilon}$. Its
`compute(law, epsilon)` returns the stiffnesses $\boldsymbol{c}^+$ and
$\boldsymbol{c}^-$, with $\boldsymbol{c}^+ + \boldsymbol{c}^- = \boldsymbol{C}$, and
$\psi^\pm = \frac{1}{2}\,\boldsymbol{\varepsilon} : \boldsymbol{c}^\pm : \boldsymbol{\varepsilon}$.

- {py:class}`~easyfea.models.mechanics.fracture.phasefield.split.Bourdin`: the whole
  undamaged energy is tensile, $\psi^+ = \psi_0$ and $\psi^- = 0$. Any elastic law.
  [Bourdin 2000](https://doi.org/10.1016/S0022-5096%2899%2900028-9)
- {py:class}`~easyfea.models.mechanics.fracture.phasefield.split.Amor`: the volumetric
  part is split by the sign of the trace of $\boldsymbol{\varepsilon}$, and the
  deviatoric part stays tensile. Isotropic law only.
  [Amor 2009](https://doi.org/10.1016/j.jmps.2009.04.011)
- {py:class}`~easyfea.models.mechanics.fracture.phasefield.split.Miehe`: the spectral
  split of the strain, from its positive and negative eigenvalues. Isotropic law only.
  [Miehe 2010](https://doi.org/10.1016/j.cma.2010.04.011)
- {py:class}`~easyfea.models.mechanics.fracture.phasefield.split.MieheStress`: the
  spectral split of the stress
  $\boldsymbol{\sigma} = \boldsymbol{C} : \boldsymbol{\varepsilon}$. Isotropic law only.
- {py:class}`~easyfea.models.mechanics.fracture.phasefield.split.He`: the spectral split
  of the strain in the $\boldsymbol{C}^{1/2}$ metric. Any elastic law.
  [He and Shao 2019](https://doi.org/10.1115/1.4042217)
- {py:class}`~easyfea.models.mechanics.fracture.phasefield.split.Zhang`: a split of the
  stress with no potential, so $\sigma^\pm$ is not the derivative of $\psi^\pm$. Any
  elastic law. [Zhang 2020](https://doi.org/10.1016/j.cma.2019.112643)
- {py:class}`~easyfea.models.mechanics.fracture.phasefield.split.SpectralStrain`: the
  spectral split of the strain, with the cross terms in the tensile part by default. Any
  elastic law.
- {py:class}`~easyfea.models.mechanics.fracture.phasefield.split.SpectralStress`: the
  spectral split of the stress, with the cross terms in the tensile part by default. Any
  elastic law.

`SpectralStrain` and `SpectralStress` take `degrade_cross_terms=False` to put the cross
terms in the compressive part.

## Elastic law

The elastic law is not part of the phase-field model. The simulation holds it, with the
model, as in the core example. Any of the elastic laws of
{ref}`howto-create-elastic-model` works, as long as the split accepts it: the split
checks the law when the simulation is built.

```{warning}
{py:class}`~easyfea.models.mechanics.fracture.phasefield.split.Amor`, {py:class}`~easyfea.models.mechanics.fracture.phasefield.split.Miehe` and {py:class}`~easyfea.models.mechanics.fracture.phasefield.split.MieheStress` raise a `TypeError` for any law other than `Isotropic`.
```

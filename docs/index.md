# EasyFEA documentation

![EasyFEA banner](_static/EasyFEA_banner.jpg)

## 🧭 Overview

**EasyFEA** is a user‑friendly Python library that simplifies finite element analysis by
abstracting complex PDE formulations. It is flexible and supports a range of linear and
nonlinear simulations with minimal setup. You will find below the finite element
analysis that you can conduct using EasyFEA:

The simulations are demonstrated as example galleries, each page showing thumbnails of
its results: start with the {doc}`hello_world example <examples/hello_world>` and mesh
creation, then work through the simulations — linear elasticity and heat, beams, modal
analysis, nonlinear materials (hyperelasticity, contact, inelasticity, phase-field
fracture) — up to applications such as cardiac elasto-dynamics. Browse the
{doc}`examples <examples/index>` gallery to find a simulation.

[Parameter identification](https://gitlab.univ-eiffel.fr/collaboration-msme-fcba/spruce-params)
and
[stochastic phase-field simulations](https://gitlab.univ-eiffel.fr/collaboration-msme-fcba/spruce-stochastic)
are developed outside this gallery.

📸 Explore the interactive **{doc}`gallery <gallery/index>`** to visualize simulation
results.

For each simulation, users create a {py:class}`~easyfea.fem._mesh.Mesh` and a
{py:class}`~easyfea.models._IModel`. Once the simulation has been set up, defining the
boundary conditions, solving the problem and visualizing the results is straightforward.

The simplest and quickest introduction is available in the
{doc}`beginners_guide/hello_world` and as the
{doc}`hello_world example <examples/hello_world>`.

## ⚖️ License

Copyright (C) 2021-2024 Université Gustave Eiffel. Copyright (C) 2025-2026 Université
Gustave Eiffel, INRIA.

EasyFEA is distributed under the terms of the
[GNU General Public License v3.0 only](https://spdx.org/licenses/GPL-3.0-only.html), see
[LICENSE.txt](https://github.com/matnoel/EasyFEA/blob/main/LICENSE.txt) and
[CREDITS.md](https://github.com/matnoel/EasyFEA/blob/main/CREDITS.md) for more
information.

## 💻 Installation

Install with `pip install easyfea`, see {doc}`beginners_guide/install`.

## 🔤 Naming conventions

**EasyFEA** follows [PEP 8](https://peps.python.org/pep-0008/) (checked by `ruff`'s `N`
rules):

- `PascalCase` for classes ({py:class}`~easyfea.fem.Mesh`,
  {py:class}`~easyfea.simulations.mechanics.Elastic`) and `snake_case` for everything
  else: modules and packages ({py:mod}`easyfea.fem`, `viz.pyvista`), functions, methods,
  properties, arguments and variables.
- Methods are verbs (`compute_`, `assemble_`, `add_`, `save_`, `plot_`). A quantity that
  takes arguments is `get_` followed by words, never a symbol:
  `get_strain_matrix(matrix_type)`, not `get_b`.
- Counts are `num_*` (`num_elements`, `num_nodes`, `num_nodes_per_element`, `num_dofs`);
  a local keeps the short form (`ne`, `nn`, `nq`, `npe`, `dpn`).
- Booleans start with `is_` or `has_`. A container is prefixed `list_`, `dict_` or
  `tuple_` (`dict_dof_fields`).
- Constants and enum members are upper case ({py:attr}`~easyfea.fem.ElemType.TRI3`,
  `MatrixType.RIGI`, `SolverType.SCIPY`).
- Mathematical symbols keep their case (`C`, `S`, `J`, `K_e`, `Iy`, `Gc`).
- A suffix gives the layout of an array: `_e` per element, `_q` per quadrature point,
  `_e_q` per element and quadrature point (`B_e_q`), `_n` per node (`values_n`). A time
  level follows it: `_tn`, `_tnp1`.

In this library, objects can contain both **public** and **private** properties or
functions. **Private** names start with a double underscore, such as `__private_param`.
Names that start with a single underscore, such as `_my_function`, are accessible to
advanced users, but should be used with caution.

## ✍️ Citing EasyFEA

If you are using EasyFEA as part of your scientific research, please contribute to the
scientific visibility of the project by citing it as follows.

> Noel M., *EasyFEA: a user-friendly Python library that simplifies finite element
> analysis*, https://hal.science/hal-04571962

Bibtex:

```
@softwareversion{noel:hal-04571962v1,
  TITLE = {{EasyFEA: a user-friendly Python library that simplifies finite element analysis}},
  AUTHOR = {Noel, Matthieu},
  URL = {https://hal.science/hal-04571962},
  NOTE = {},
  INSTITUTION = {{Universit{\'e} Gustave Eiffel}},
  YEAR = {2024},
  MONTH = Apr,
  SWHID = {swh:1:dir:ffb0e56fe2ce8a344ed27df7baf8f5f1b58700b5;origin=https://github.com/matnoel/EasyFEA;visit=swh:1:snp:88527adbdb363d97ebaee858943a02d98fc5c23c;anchor=swh:1:rev:ee2a09258bfd7fd60886ad9334b0893f4989cf35},
  REPOSITORY = {https://github.com/matnoel/EasyFEA},
  LICENSE = {GNU General Public License v3.0},
  KEYWORDS = {Finite element analyses ; Computational Mechanics ; Numerical Simulation ; Phase field modeling of brittle fracture ; Linear elasticity ; Euler-Bernoulli beam ; DIC - Digital Image Correlation ; User friendly ; Object oriented programming ; Mesh Generation},
  HAL_ID = {hal-04571962},
  HAL_VERSION = {v1},
}
```

## 📘 Projects and Publications

### 📝 Scientific Publications

- Noel M. et al., *Parameter identification for phase-field modeling of brittle fracture
  in spruce wood* - Engineering Fracture Mechanics,
  https://doi.org/10.1016/j.engfracmech.2025.111304

### 🧪 Research Projects

- [Material parameters of a phase-field model used to simulate brittle fracture of spruce specimens.](https://gitlab.univ-eiffel.fr/collaboration-msme-fcba/spruce-params)
- [Stochastic phase-field modeling of spruce wood specimens under compression.](https://gitlab.univ-eiffel.fr/collaboration-msme-fcba/spruce-stochastic)

## 🤝 Contributing

**EasyFEA** is an emerging project with a strong commitment to growth and improvement.
Your input and ideas are invaluable to me. I welcome your comments and advice with open
arms, encouraging a culture of respect and kindness in our collaborative journey towards
improvement.

To learn more about contributing to EasyFEA, please consult the
[Contributing Guide](https://github.com/matnoel/EasyFEA/blob/main/CONTRIBUTING.md).

# Contents

```{eval-rst}
.. toctree::
    :maxdepth: 1

    gallery/index
    beginners_guide/index
    concepts/index
    howto/index
    examples/index
    api/easyfea
```

# Indices and tables

```{eval-rst}
* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
```

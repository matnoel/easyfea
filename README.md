![EasyFEA_banner](https://github.com/matnoel/EasyFEA/blob/main/docs/_static/EasyFEA_banner.jpg?raw=True)

<!-- Don't do this otherwise PyPi could lose access to the image -->

<!-- ![EasyFEA_banner](docs/_static/EasyFEA_banner.jpg?raw=True) -->

[![PyPI version](https://img.shields.io/pypi/v/easyfea.svg)](https://pypi.org/project/easyfea/)
[![Python Version](https://img.shields.io/badge/python-3.10--3.14-blue)](https://pypi.org/project/easyfea/)
[![Documentation Status](https://readthedocs.org/projects/easyfea/badge/?version=latest)](https://easyfea.readthedocs.io/en/latest/?badge=latest)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://github.com/matnoel/EasyFEA/blob/main/LICENSE.txt)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Tests](https://github.com/matnoel/EasyFEA/actions/workflows/tests.yaml/badge.svg)](https://github.com/matnoel/EasyFEA/actions/workflows/tests.yaml)
[![PyPI Downloads](https://img.shields.io/pypi/dm/easyfea)](https://pypistats.org/packages/easyfea)

## 🧭 Overview

**EasyFEA** is a user‑friendly Python library that simplifies finite element analysis by
abstracting complex PDE formulations. It is flexible and supports a range of linear and
nonlinear simulations with minimal setup. You will find below the finite element
analysis that you can conduct using EasyFEA:

1. [Mechanics simulations](https://easyfea.readthedocs.io/en/stable/examples/mechanics/index.html):
   - [Linear elastic](https://easyfea.readthedocs.io/en/stable/examples/mechanics/elastic/index.html):
     `static`/`dynamic`, mesh convergence.
   - [Homogenization](https://easyfea.readthedocs.io/en/stable/examples/mechanics/homogenization/index.html):
     effective tensor of 2D/3D RVEs.
   - [Modal analysis](https://easyfea.readthedocs.io/en/stable/examples/mechanics/modal/index.html):
     eigenfrequencies and mode shapes.
   - [Mesh optimization](https://easyfea.readthedocs.io/en/stable/examples/mechanics/mesh_optimization/index.html):
     quality / ZZ1 refinement.
   - [Contact](https://easyfea.readthedocs.io/en/stable/examples/mechanics/contact/index.html):
     frictionless penalty contact vs a rigid obstacle.
   - [Hyperelastic](https://easyfea.readthedocs.io/en/stable/examples/mechanics/hyperelastic/index.html):
     compressible/incompressible.
   - [Cardiac elasto-dynamics](https://easyfea.readthedocs.io/en/stable/examples/mechanics/cardiac/index.html):
     passive + active ventricle.
   - [Inelastic](https://easyfea.readthedocs.io/en/stable/examples/mechanics/inelastic/index.html):
     plasticity, viscoplasticity, viscoelasticity.
   - [Beams](https://easyfea.readthedocs.io/en/stable/examples/mechanics/structural/beam/index.html):
     Euler-Bernoulli and Timoshenko.
   - [Phase-field fracture](https://easyfea.readthedocs.io/en/stable/examples/mechanics/fracture/phasefield/index.html):
     quasi-static brittle fracture.
2. [Heat simulations](https://easyfea.readthedocs.io/en/stable/examples/scalar/heat/index.html):
   `static` and `transient`.
3. [DIC analyses](https://easyfea.readthedocs.io/en/stable/examples/inverse/dic/index.html).
4. [Custom simulations](https://easyfea.readthedocs.io/en/stable/examples/custom/index.html):
   hand-built weak forms, `linear` or `non-linear`.
5. [Meshes](https://easyfea.readthedocs.io/en/stable/examples/meshes/index.html):
   constructing `Mesh` objects in 2D and 3D.
6. [Machine learning](https://easyfea.readthedocs.io/en/stable/examples/machine_learning/index.html):
   k-means clustering with scikit-learn.
7. [Parameter identification](https://gitlab.univ-eiffel.fr/collaboration-msme-fcba/spruce-params).
8. [Stochastic phase-field simulations](https://gitlab.univ-eiffel.fr/collaboration-msme-fcba/spruce-stochastic).

📸 Explore the interactive
**[gallery](https://easyfea.readthedocs.io/en/stable/gallery/index.html)** to visualize
simulation results.

For each simulation, users create a **mesh** and a **model**. Once the simulation has
been set up, defining the boundary conditions, solving the problem, and visualizing the
results are straightforward.

The simplest and quickest introduction is shown below and is available in the
[Hello world](https://easyfea.readthedocs.io/en/stable/beginners_guide/hello_world.html).

```python
import matplotlib.pyplot as plt

from easyfea import models, simulations, viz, ElemType
from easyfea.geoms import Rectangle

# ----------------------------------------------
# Mesh
# ----------------------------------------------
L = 120  # mm
h = 13

domain = Rectangle((0, 0), (L, h), h / 3)
mesh = domain.create_mesh_2d([], ElemType.QUAD9, is_organised=True)

# ----------------------------------------------
# Simulation
# ----------------------------------------------
E = 210000  # MPa
v = 0.3
F = -800  # N

mat = models.mechanics.elastic.Isotropic(E, v, is_plane_strain=False)

simu = simulations.mechanics.Elastic(mesh, mat, thickness=h)

nodes_x0 = mesh.get_nodes_where(lambda x, y, z: x == 0)
nodes_xl = mesh.get_nodes_where(lambda x, y, z: x == L)

simu.add_dirichlet(nodes_x0, [0, 0], ["x", "y"])
simu.add_surface_load(nodes_xl, [F / h / h], ["y"])

simu.solve()

# ----------------------------------------------
# Results
# ----------------------------------------------
viz.matplotlib.plot_mesh(simu, deform_factor=10)
viz.matplotlib.plot_boundary_conditions(simu)
viz.matplotlib.plot(simu, "uy", plot_mesh=True)
viz.matplotlib.plot(simu, "Svm", plot_mesh=True, num_colors=11)

plt.show()
```

## ⚖️ License

Copyright (C) 2021-2024 Université Gustave Eiffel. Copyright (C) 2025-2026 Université
Gustave Eiffel, INRIA.

EasyFEA is distributed under the terms of the
[GNU General Public License v3.0 only](https://spdx.org/licenses/GPL-3.0-only.html), see
[LICENSE.txt](https://github.com/matnoel/EasyFEA/blob/main/LICENSE.txt) and
[CREDITS.md](https://github.com/matnoel/EasyFEA/blob/main/CREDITS.md) for more
information.

## 📚 Documentation

Refer to the [documentation](https://easyfea.readthedocs.io/en/stable/index.html) for
detailed installation and usage details.

## 💻 Installation

EasyFEA can be easily installed from [PyPI](https://pypi.org/project/EasyFEA/) using
pip, compatible with Python versions 3.10 through 3.14:

```
pip install easyfea
```

You can also install EasyFEA with the [source code](https://github.com/matnoel/EasyFEA)
using the `pip install .` command in the downloaded or cloned EasyFEA `folder`.

### 📦 Dependencies

EasyFEA uses several libraries, such as NumPy and Gmsh - as such, the following projects
are required dependencies of EasyFEA:

- [`numpy`](https://pypi.org/project/numpy/) - Fundamental package for scientific
  computing with Python.
- [`gmsh`](https://pypi.org/project/gmsh/) (>= 4.12) - Three-dimensional finite element
  mesh generator.
- [`scipy`](https://pypi.org/project/scipy/) - Fundamental package for scientific
  computing in Python.

### 🧪 Optional Dependencies

EasyFEA includes optional dependencies, grouped as pip extras, to plot results, read and
write files, or derive material laws automatically:

```
pip install easyfea[viz,io,jax]
```

- `viz`:
  - [`matplotlib`](https://pypi.org/project/matplotlib/) - Plotting package.
  - [`pyvista`](https://pypi.org/project/pyvista/) - Plotting package.
- `io`:
  - [`imageio`](https://pypi.org/project/imageio/) and
    [`imageio-ffmpeg`](https://pypi.org/project/imageio-ffmpeg/) - Library for reading
    and writing a wide range of image, video, scientific, and volumetric data formats.
  - [`meshio`](https://github.com/matnoel/meshio/tree/medit_higher_order_elements) - I/O
    for many mesh formats.
  - [`pygltflib`](https://pypi.org/project/pygltflib/) - Python library for reading,
    writing and managing 3D objects in the Khronos Group gltf and gltf2 formats.
  - [`usd-core`](https://pypi.org/project/usd-core/) - Pixar's Universal Scene
    Description.
- `jax`:
  - [`jax`](https://pypi.org/project/jax/) - Automatic differentiation, required by
    hyperelastic laws derived from their energy and by inelastic behaviors.
- `mpi`:
  - [`mpi4py`](https://pypi.org/project/mpi4py/) and
    [`petsc4py`](https://pypi.org/project/petsc4py/) - Python bindings for MPI and
    PETSc, to run in parallel with `mpirun`. `petsc4py` has no wheel: take both from
    conda-forge, see
    [how to install them](https://easyfea.readthedocs.io/en/stable/howto/parallel/install_with_mpi.html).

The following ones are installed separately, to reduce resolution time or perform DIC:

- [`pypardiso`](https://pypi.org/project/pypardiso/) (Intel MKL, x86 only) - Library for
  solving large systems of sparse linear equations.
- [`opencv-python`](https://pypi.org/project/opencv-python/) - Computer Vision package.

## 🔤 Naming conventions

**EasyFEA** follows [PEP 8](https://peps.python.org/pep-0008/) (checked by `ruff`'s `N`
rules):

- `PascalCase` for classes (`Mesh`, `Elastic`) and `snake_case` for everything else:
  modules and packages (`easyfea.fem`, `viz.pyvista`), functions, methods, properties,
  arguments and variables.
- Methods are verbs (`compute_`, `assemble_`, `add_`, `save_`, `plot_`). A quantity that
  takes arguments is `get_` followed by words, never a symbol:
  `get_strain_matrix(matrix_type)`, not `get_b`.
- Counts are `num_*` (`num_elements`, `num_nodes`, `num_nodes_per_element`, `num_dofs`);
  a local keeps the short form (`ne`, `nn`, `nq`, `npe`, `dpn`).
- Booleans start with `is_` or `has_`. A container is prefixed `list_`, `dict_` or
  `tuple_` (`dict_dof_fields`).
- Constants and enum members are upper case (`ElemType.TRI3`, `MatrixType.RIGI`,
  `SolverType.SCIPY`).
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

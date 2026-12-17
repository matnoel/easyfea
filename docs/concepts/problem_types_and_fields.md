(concepts-problem-types)=

# Problem types and fields

A simulation says what it solves: its unknowns, the names of their values, and their
components at a node. Here is what an elastic simulation declares, as a sketch without
its terms:

```python
from easyfea.simulations import ProblemType, _Simu


class MyElastic(_Simu):
    U = ProblemType("displacement")
    problem_types = (U,)
    dict_dofs_values_names = {U: ("displacement", "velocity", "accel")}

    def get_unknowns(self, problem_type=None):
        return ["x", "y", "z"][: self.mesh.dim]
```

- `U` is the unknown, a {py:class}`~easyfea.simulations.problem.ProblemType`.
- `problem_types` lists the unknowns. The first one is the default, so with a single
  unknown you never name it. With several, methods such as
  {py:meth}`~easyfea.simulations._Simu.add_dirichlet` take `problem_type=` to say which
  one they apply to.
- `dict_dofs_values_names` names the values of each unknown: the value, its rate, its
  acceleration. A static simulation only keeps the first. These are the results you read
  later, along with one result per component (`ux`, `vy`) and the norm
  (`displacement_norm`).
- {py:meth}`~easyfea.simulations._Simu.get_unknowns` returns the components at a node.
  They are the components you name in a boundary condition, and their count is the
  number of dofs per node.

An unknown, its components and the order of its interpolation make its field, returned
by {py:meth}`~easyfea.simulations._Simu.get_field`.

## The built-in simulations

| Simulation                                                            | Problem types              | Value names                         | Components                |
| --------------------------------------------------------------------- | -------------------------- | ----------------------------------- | ------------------------- |
| {py:class}`~easyfea.simulations.mechanics.Elastic`                    | `displacement`             | `displacement`, `velocity`, `accel` | `x`, `y` (, `z`)          |
| {py:class}`~easyfea.simulations.mechanics.structural.Beam`            | `displacement`             | `displacement`, `velocity`, `accel` | set by the beam structure |
| {py:class}`~easyfea.simulations.scalar.Heat`                          | `heat`                     | `heat`, `heat_rate`                 | `t`                       |
| {py:class}`~easyfea.simulations.mechanics.fracture.PhaseField`        | `displacement`, `damage`   | `displacement`; `damage`            | `x`, `y` (, `z`); `d`     |
| {py:class}`~easyfea.simulations.mechanics.IncompressibleHyperelastic` | `displacement`, `pressure` | `displacement`; `pressure`          | `x`, `y` (, `z`); `p`     |

## Several unknowns: together or in turn

When a simulation has several problem types, {py:meth}`~easyfea.simulations._Simu.solve`
solves them in turn by default, each as its own system:
{py:class}`~easyfea.simulations.mechanics.fracture.PhaseField` solves the displacement,
then the damage. Problem types whose equations couple are solved together, in one
system: {py:class}`~easyfea.simulations.mechanics.IncompressibleHyperelastic` solves the
displacement and the pressure at once.

```{seealso}
- {ref}`howto-add-boundary-conditions`
- {ref}`howto-get-results`
- {ref}`howto-subclass-a-simulation`
```

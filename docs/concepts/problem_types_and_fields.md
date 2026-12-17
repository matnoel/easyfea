(concepts-problem-types)=

# Problem types and fields

A simulation says what it solves: its unknowns, how their values are named, and their
components at a node. Everything else about an unknown hangs on that declaration.

## A simulation declares its problem types

Each unknown is a {py:class}`~easyfea.simulations.problem.ProblemType`, a name such as
`"displacement"`. A simulation lists them in
{py:attr}`~easyfea.simulations.mechanics.Elastic.problem_types`; the first one is the default,
{py:attr}`~easyfea.simulations.mechanics.Elastic.problem_type`, so with a single unknown you never
name it. With several, methods such as
{py:meth}`~easyfea.simulations._Simu.add_dirichlet` take `problem_type=` to say which
one they apply to.

## Each problem type names its values

{py:attr}`~easyfea.simulations.mechanics.Elastic.dict_dofs_values_names` gives each problem type the
names of its values, by role: the value, then its rate, then its acceleration, as far as
the simulation has them. Only the roles the time scheme integrates are kept: a static
simulation keeps the value alone. These names are the results you read later, along with
one result per component (`ux`, `vy`) and the norm (`displacement_norm`).

## Each problem type lists its components

{py:meth}`~easyfea.simulations._Simu.get_unknowns` returns the components of a problem
type at a node: `["x", "y"]` for a displacement in 2D, `["t"]` for a temperature. They
are the components you name in a boundary condition, and their count is the number of
dofs per node.

A problem type, its components and the order of its interpolation make its field,
returned by {py:meth}`~easyfea.simulations._Simu.get_field`.

## The built-in simulations

| Simulation                   | Problem types              | Value names                         | Components                |
| ---------------------------- | -------------------------- | ----------------------------------- | ------------------------- |
| `Elastic`                    | `displacement`             | `displacement`, `velocity`, `accel` | `x`, `y` (, `z`)          |
| `Beam`                       | `displacement`             | `displacement`, `velocity`, `accel` | set by the beam structure |
| `Heat`                       | `heat`                     | `heat`, `heat_rate`                 | `t`                       |
| `PhaseField`                 | `displacement`, `damage`   | `displacement`; `damage`            | `x`, `y` (, `z`); `d`     |
| `IncompressibleHyperelastic` | `displacement`, `pressure` | `displacement`; `pressure`          | `x`, `y` (, `z`); `p`     |

## Several unknowns: together or in turn

When a simulation has several problem types, {py:meth}`~easyfea.simulations._Simu.solve`
solves them in turn by default, each as its own system: `PhaseField` solves the
displacement, then the damage. Problem types whose equations couple are solved together,
in one system: `IncompressibleHyperelastic` solves the displacement and the pressure at
once.

```{seealso}
- {ref}`howto-add-boundary-conditions`
- {ref}`howto-get-results`
- {ref}`howto-subclass-a-simulation`
```

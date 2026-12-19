(howto-extend-a-simulation)=

# Extend an existing simulation

Add terms to a built-in simulation by subclassing it, instead of writing a new one from
scratch.

When a built-in simulation already covers most of your physics, subclass it and add
`Term` objects to {py:meth}`~easyfea.simulations._Simu.get_list_term`. The list is
rebuilt at every assembly, so a value that changes between steps is a parameter of the
subclass, read there. As in the cardiac examples'
[simu.py](https://github.com/matnoel/EasyFEA/blob/main/examples/mechanics/cardiac/simu.py),
a {py:class}`~easyfea.simulations.mechanics.Hyperelastic` plus a surface spring and a
follower pressure:

```python
from easyfea import MatrixType, simulations
from easyfea.simulations import Term, TrialValues
from easyfea.fem import Field, operators
from easyfea.utilities import _params

class Ventricle(simulations.mechanics.Hyperelastic):

    pressure = _params.ScalarParameter()   # a write marks the matrices outdated

    def __init__(self, mesh, material):
        super().__init__(mesh, material)
        self.pressure = 0.0   # a parameter has no default: reading it unset raises

    def get_list_term(
        self, x: TrialValues, field: Field | str | None = None
    ) -> list[Term]:
        # `dim=2` picks the surface groups, `tag` the subset within them;
        # `is_constant=True` builds the contribution once and reuses it while its arguments are unchanged
        epi = Term("K", operators.bilinear.mass_along_normal, dim=2, tag="epi", is_constant=True)
        # the iterate, by node, at the time scheme's evaluation point
        field_name = self._as_field_name(field)
        u_t, _, _ = self._get_trial_fields_at_t(field_name, x)
        return super().get_list_term(x, field_name) + [
            epi.with_scale(1e8),          # stiffness
            epi.with_scale(5e3, "C"),     # damping, from the same integration
            # `group_elem` and, since `tag` is set, `elements` come from the integration
            Term(
                "KR",
                operators.nonlinear.following_pressure,
                dim=2,
                tag="endo",
                u=u_t,
                pressure=self.pressure,
                matrix_type=MatrixType.MASS,
            ),
        ]

simu = Ventricle(mesh, material)
for t in times:
    simu.pressure = pressure_at(t)
    _ = simu.solve()
```

```{seealso}
Ready-made operators live in {py:mod}`easyfea.fem.operators` (`Bilinear`, `Linear`,
`NonLinear`): {ref}`howto-choose-an-operator`.
```

The contact example extends {py:class}`~easyfea.simulations.mechanics.Elastic` the same
way:

```python
from easyfea.solvers import Newton

class RigidContact(simulations.mechanics.Elastic):

    penalty = _params.ScalarParameter()

    def __init__(self, mesh, model, penalty):
        super().__init__(mesh, model)
        # contact makes the problem nonlinear: Newton-Raphson, so the `R` slot is used
        self.set_solver_nonlinear_strategy(Newton(abs_tol=1e-5, max_iter=50))
        self.penalty = penalty

    def get_list_term(
        self, x: TrialValues, field: Field | str | None = None
    ) -> list[Term]:
        field_name = self._as_field_name(field)
        u_t, _, _ = self._get_trial_fields_at_t(field_name, x)
        return super().get_list_term(x, field_name) + [
            Term("KR", self.__Contact, dim=self.mesh.dim - 1, u=u_t)
        ]

    def __contact(self, group_elem, u):
        gap_e_q, normal_e_q = self.__gap_and_normal(group_elem, u)
        return operators.nonlinear.penalty_contact(
            group_elem, self.penalty, gap_e_q, normal_e_q
        )
```

`__Contact` shows the shape to use when an operator's arguments depend on the element
group — a hyperelastic state, a contact projection: a named method
`(group_elem, ...) -> array`, or a tuple of arrays.

```{seealso}
- {ref}`howto-create-a-custom-simulation` for the other extension points
- {ref}`howto-subclass-a-simulation` for full control
```

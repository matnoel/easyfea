(howto-extend-a-simulation)=

# Extend an existing simulation

Extend a built in simulation in {py:mod}`easyfea.simulations` by subclassing it and
adding {py:class}`~easyfea.simulations.problem.Term` objects to `get_list_term`. The
list is rebuilt at every assembly, so a value that changes between steps is a parameter
of the subclass and is read there.

```{seealso}
- {ref}`howto-choose-an-operator`
- {ref}`easyfea-examples-cardiacelastodynamics`
- {ref}`easyfea-examples-contact`
```

______________________________________________________________________

## An inflated sphere octant

The example inflates a thick hollow sphere with an internal pressure. Only one octant is
meshed. It is symmetric on the three coordinate planes, so the normal displacement is
zero on each plane. The outer surface is free.

The material is neo Hookean and incompressible. At $J = 1$, `NeoHookean(K=mu/2)` has the
energy $W = \frac{\mu}{2}(I_1 - 3)$, with no bulk term. The pressure field of
{py:class}`~easyfea.simulations.mechanics.IncompressibleHyperelastic` enforces $J = 1$.

Let $r_i$ and $r_o$ be the inner and outer radii in the reference sphere, and $a$ the
inner radius after inflation. Incompressibility gives the deformed radius at a reference
radius $R$,

$$
r = \left(R^3 + a^3 - r_i^3\right)^{1/3}.
$$

Radial equilibrium then gives the pressure needed to reach $a$,

$$
p(a) = \mu \int_{r_i}^{r_o} \frac{2}{r}
\left(1 - \frac{R^6}{r^6}\right) \mathrm{d}R.
$$

The subclass adds this pressure as a follower load on the inner surface. A write to the
`pressure` parameter marks the matrices outdated. The list of terms is rebuilt at every
assembly, so the new value is read there. The mesh is HEXA27 for the displacement, so
its faces are QUAD9. {py:func}`~easyfea.fem.operators.nonlinear.following_pressure` is
called on those `dim=2` groups, restricted to the elements tagged `inner`. The stored
inner faces point out of the material, toward the centre, so the inflating pressure
enters the term with a minus sign.

```{eval-rst}
.. jupyter-execute::

    import numpy as np

    from easyfea import ElemType, MatrixType, models, simulations, viz
    from easyfea.fem import Field, operators
    from easyfea.geoms import Point, Points
    from easyfea.simulations import Term, TrialValues
    from easyfea.utilities import _params

    r_in, r_out, mu = 1.0, 2.0, 1.0
    mesh_size = (r_out - r_in) / 2

    profile = Points(
        [
            Point(0, 0, r=-r_in),
            Point(r_out, 0),
            Point(r_out, r_out, r=r_out),
            Point(0, r_out),
        ],
        mesh_size,
    ).get_contour()

    mesh = profile.create_mesh_revolution(
        [],
        (0, 0),
        (0, 1),
        angle=90,
        layers=[(r_out - r_in) // mesh_size],
        elem_type=ElemType.HEXA27,
        is_organised=True,
    )
    inner_nodes = mesh.get_nodes_where(
        lambda x, y, z: np.isclose(np.sqrt(x**2 + y**2 + z**2), r_in)
    )
    mesh.set_tag(inner_nodes, "inner")


    class InflatedSphere(simulations.mechanics.IncompressibleHyperelastic):
        pressure = _params.ScalarParameter()

        def __init__(self, mesh, material):
            super().__init__(mesh, material)
            self.pressure = 0.0

        def get_list_term(self, x: TrialValues, field: Field | str | None = None):
            field_name = self._as_field_name(field)
            terms = super().get_list_term(x, field_name)
            if field_name == self.P:
                return terms
            u_t, _, _ = self._get_trial_fields_at_t(self.U, x)
            return terms + [
                Term(
                    "KR",
                    operators.nonlinear.following_pressure,
                    dim=2,
                    tag="inner",
                    u=u_t,
                    pressure=-self.pressure,
                    matrix_type=MatrixType.MASS,
                )
            ]


    def exact_pressure(a):
        R = np.linspace(r_in, r_out, 200001)
        r = (R**3 + a**3 - r_in**3) ** (1 / 3)
        return np.trapezoid(2 * mu / r * (1 - R**6 / r**6), R)


    material = models.mechanics.hyperelastic.NeoHookean(K=mu / 2)
    nodes_x0 = mesh.get_nodes_where(lambda x, y, z: np.isclose(x, 0.0))
    nodes_y0 = mesh.get_nodes_where(lambda x, y, z: np.isclose(y, 0.0))
    nodes_z0 = mesh.get_nodes_where(lambda x, y, z: np.isclose(z, 0.0))

    simu = InflatedSphere(mesh, material)
    simu.add_dirichlet(nodes_x0, [0.0], ["x"])
    simu.add_dirichlet(nodes_y0, [0.0], ["y"])
    simu.add_dirichlet(nodes_z0, [0.0], ["z"])

    a_exact = 1.2
    p_exact = exact_pressure(a_exact)
    for step in range(1, 6):
        simu.pressure = p_exact * step / 5
        simu.solve()

    deformed = simu.mesh.coord + simu.get_result("displacement_matrix")
    a = np.linalg.norm(deformed[inner_nodes], axis=1).mean()
    error = abs(a - a_exact) / a_exact
    print(f"Relative error on the inner radius: {error:.3e}")

    plotter = viz.pyvista.plot(mesh, color="gray", alpha=0.3)
    viz.pyvista.plot(
        simu, "displacement_norm", deform_factor=1.0, plot_mesh=True, plotter=plotter
    )
    plotter.show(jupyter_backend="static")
```

The plot shows the reference octant as a transparent gray solid and the deformed octant,
coloured by the norm of the displacement after the last step.

______________________________________________________________________

## The same shape in the examples

{ref}`sphx_glr_examples_mechanics_hyperelastic_hyperelas7.py` is the inflated octant
above as a script.

The cardiac `MonoVentricle` simulation adds one follower pressure on the endocardium the
same way, on top of {py:class}`~easyfea.simulations.mechanics.Hyperelastic`. It is in
{ref}`easyfea-examples-cardiacelastodynamics`.

Some arguments depend on the element group. `RigidContact`, in
{ref}`easyfea-examples-contact`, extends
{py:class}`~easyfea.simulations.mechanics.Elastic` with penalty contact. Its term names
a method `(group_elem, u)` instead of an operator, because the gap and the normal are
computed from the quadrature points of the group it is called with. The method then
returns the arrays of {py:func}`~easyfea.fem.operators.nonlinear.penalty_contact` for
that group.

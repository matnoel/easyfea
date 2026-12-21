(howto-subclass-a-simulation)=

# Subclass {py:class}`~easyfea.simulations._Simu`

Subclass {py:class}`~easyfea.simulations._Simu` (in {py:mod}`easyfea.simulations`) when
a simulation needs its own class, for example when the assembly cannot be written as a
weak form given to {py:class}`~easyfea.simulations.Custom`. You declare its fields and
its terms, and {py:class}`~easyfea.simulations._Simu` assembles and solves the system.

```{seealso}
- {ref}`howto-create-a-custom-simulation`
- {ref}`howto-choose-an-operator`
- {ref}`concepts-simulation`
```

______________________________________________________________________

## The same Poisson

The example is the Poisson problem of {ref}`howto-create-a-custom-simulation`, the same
problem and the same mesh, with the weak form written there. Here the terms are returned
by `get_list_term` instead of given to `Custom`.

```{eval-rst}
.. jupyter-execute::

    import numpy as np

    from easyfea import ElemType, viz
    from easyfea.fem import MatrixType, operators
    from easyfea.geoms import Rectangle
    from easyfea.simulations import _Simu, Term, TrialValues


    def source(group_elem, matrix_type=MatrixType.MASS):
        coords = group_elem.get_quadrature_coordinates(matrix_type)
        x, y = coords[..., 0], coords[..., 1]
        f = np.sin(np.pi * x) * np.sin(np.pi * y)
        return operators.linear.v(group_elem, f)


    class Poisson(_Simu):
        U = "U"
        fields = (U,)
        dict_dofs_values_names = {U: ("U",)}

        def get_field_components(self, field=None) -> list[str]:
            return ["U"]

        def get_list_term(self, x: TrialValues, field=None) -> list[Term]:
            return [
                Term("K", operators.bilinear.grad_u_grad_v),
                Term("F", source),
            ]

        def get_results_at_nodes_and_elements(self, details=False):
            return ["U"], []


    mesh_size = 1 / 4
    rect = Rectangle((0, 0), (1, 1), mesh_size=mesh_size)
    mesh = rect.create_mesh_2d([], ElemType.TRI10, is_organised=True)
    boundary = mesh.get_nodes_tags(["L0", "L1", "L2", "L3"])
    simu = Poisson(mesh)
    simu.add_dirichlet(boundary, [0], ["U"])
    simu.solve()

    x, y, _ = mesh.coord.T
    u_exact = np.sin(np.pi * x) * np.sin(np.pi * y) / (2 * np.pi**2)
    error = np.linalg.norm(u_exact - simu.get_result("U")) / np.linalg.norm(u_exact)
    print(f"Relative error: {error:.3e}")

    viz.matplotlib.plot(simu, "U", plot_mesh=True)
```

It is the Poisson problem of {ref}`howto-create-a-custom-simulation`, so it prints the
same relative error as the `Custom` example on the same mesh. The plot shows the
solution `U` with {py:func}`viz.matplotlib.plot <easyfea.viz.matplotlib.plot>`.

{py:class}`~easyfea.simulations.scalar.Heat` has the same shape with one term more, a
`C` term
`Term("C", operators.bilinear.uv, coef=self.rho * model.c, num_dofs_per_node=1)` for its
parabolic capacity.

______________________________________________________________________

## The interface

The complete interface to implement (abstract unless marked optional;
{py:meth}`~easyfea.simulations._Simu.get_num_dofs_per_node` defaults to the number of
components):

```python
import numpy as np
from easyfea.simulations import _Simu, Term, TrialValues

class MySimulation(_Simu):

    U = "U"
    fields = (U,)  # the first is the default, `simu.field`
    dict_dofs_values_names = {U: ("u", "v", "a")}  # see below

    def __init__(self, mesh, folder="", verbosity=False, thickness=1.0):
        super().__init__(mesh, folder, verbosity, thickness)

    # --- problem definition ---

    def get_field_components(self, field=None) -> list[str]:
        ...  # get_num_dofs_per_node is their number

    # --- physics (see below for details) ---

    def get_list_term(self, x: TrialValues, field=None) -> list[Term]:
        ...

    # --- post-processing ---

    def get_results_at_nodes_and_elements(self, details=False):
        ...

    # --- optional: the dof-field results of `dict_dofs_values_names` by default, extend them ---

    def get_results_available(self) -> list[str]:
        return [*super().get_results_available(), "my_result"]

    def _get_result(self, result: str, at_nodes=True):
        if result == "my_result":
            ...
        return super()._get_result(result, at_nodes)

    # --- optional: no summary, no energy, zero displacement by default ---

    def get_results_iter_summary(self):
        ...

    def get_results_dict_energy(self) -> dict[str, float]:
        ...

    def get_results_displacement_matrix(self):
        ...
```

`fields` and `dict_dofs_values_names` are abstract properties of
{py:class}`~easyfea.simulations._Simu`. A class attribute implements them, and a
subclass missing either cannot be instantiated. `fields` lists the names of the fields
the simulation solves for. `dict_dofs_values_names` names, for each field, its values in
a saved iteration, by role: u, then v and a when the simulation has them.

`get_list_term` is the only method where you provide physics specific data. It returns
the list of {py:class}`~easyfea.simulations.problem.Term` objects, one per contribution
to $\Krm \urm + \Crm \vrm + \Mrm \arm = \Frm$, at the trial solution `x`.
{py:class}`~easyfea.simulations._Simu` assembles those contributions, applies the
boundary conditions and solves the system. The slot letters and the operators are in
{ref}`howto-choose-an-operator`.

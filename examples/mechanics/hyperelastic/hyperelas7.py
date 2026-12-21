# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
hyperelas7
==========

An inflated sphere octant: a thick hollow neo Hookean sphere, perfectly incompressible, loaded by an internal follower pressure and compared with the analytical inner radius.
"""

# sphinx_gallery_thumbnail_number = -1

import numpy as np

from easyfea import terminal, models, simulations, viz, ElemType, MatrixType
from easyfea.fem import Field, operators
from easyfea.geoms import Point, Points
from easyfea.simulations import Term, TrialValues
from easyfea.utilities import _params


class InflatedSphere(simulations.mechanics.IncompressibleHyperelastic):
    """Incompressible hyperelastic simulation with a follower pressure on the `inner` faces."""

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
        # the stored inner faces point out of the material, toward the centre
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


if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Configuration
    # ----------------------------------------------

    # geom
    r_in = 1.0
    r_out = 2.0

    # model
    mu = 1.0

    # load: the pressure that inflates the inner radius to a_exact
    a_exact = 1.2
    num_steps = 5

    def exact_pressure(a: float) -> float:
        # incompressibility: r^3 = R^3 + a^3 - r_in^3, then radial equilibrium
        R = np.linspace(r_in, r_out, 200001)
        r = (R**3 + a**3 - r_in**3) ** (1 / 3)
        return np.trapezoid(2 * mu / r * (1 - R**6 / r**6), R)

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------
    mesh_size = (r_out - r_in) / 2

    # one octant: a quarter of a ring, revolved by 90 degrees
    # the concave corner at the origin is the inner arc, the rounded one the outer arc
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

    # symmetry planes: no normal displacement
    nodes_x0 = mesh.get_nodes_where(lambda x, y, z: np.isclose(x, 0.0))
    nodes_y0 = mesh.get_nodes_where(lambda x, y, z: np.isclose(y, 0.0))
    nodes_z0 = mesh.get_nodes_where(lambda x, y, z: np.isclose(z, 0.0))

    # ----------------------------------------------
    # Simulation
    # ----------------------------------------------

    # no bulk term: the pressure field enforces J = 1
    mat = models.mechanics.hyperelastic.NeoHookean(K=mu / 2)

    simu = InflatedSphere(mesh, mat)

    simu.add_dirichlet(nodes_x0, [0.0], ["x"])
    simu.add_dirichlet(nodes_y0, [0.0], ["y"])
    simu.add_dirichlet(nodes_z0, [0.0], ["z"])

    p_exact = exact_pressure(a_exact)
    for step in range(1, num_steps + 1):
        simu.pressure = p_exact * step / num_steps
        simu.solve()
        simu.save_iter()

    # ----------------------------------------------
    # Results
    # ----------------------------------------------

    print(simu)

    deformed = simu.mesh.coord + simu.get_result("displacement_matrix")
    a = np.linalg.norm(deformed[inner_nodes], axis=1).mean()
    error = abs(a - a_exact) / a_exact
    print(f"Relative error on the inner radius: {error:.3e}")

    viz.pyvista.plot_boundary_conditions(simu).show()
    viz.pyvista.plot(simu, "pressure", 1, plot_mesh=True, at_nodes=False).show()
    viz.pyvista.plot(simu, "J", 1, plot_mesh=True, at_nodes=True, clim=(0, 1)).show()
    # the undeformed octant in transparent gray under the deformed one
    plotter = viz.pyvista.plot(mesh, color="gray", alpha=0.3)
    viz.pyvista.plot(
        simu,
        "displacement_norm",
        1,
        plot_mesh=True,
        plotter=plotter,
    ).show()

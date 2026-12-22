# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
simu
====

Ventricle simulations and Holzapfel-Ogden material for the cardiac benchmark.

``_Ventricle`` extends the hyperelastic simulation with surface springs (Robin boundary conditions); ``MonoVentricle`` / ``BiVentricle`` add one follower pressure per ventricle, and ``get_material`` builds the passive myocardium law with the active-stress direction.
"""

from functools import partial

from easyfea import terminal, models, simulations, MatrixType
from easyfea.fem import FeArray, Field, Mesh, normalize, operators
from easyfea.simulations import Term, TrialValues, time_schemes
from easyfea.utilities import _params, mpi

from mesh import _get_rule


def _holzapfel_ogden(C, T1, T2, *, C0, C1, C2, C3, C4, C5, C6, C7, K, Mu1, Mu2, ks):
    """The passive myocardium potential, at one material point.

    Module level, with its parameters bound by :func:`functools.partial`, so the law stays picklable.
    """
    import jax.numpy as jnp

    I1 = jnp.trace(C)
    I2 = (I1**2 - jnp.trace(C @ C)) / 2
    I3 = jnp.linalg.det(C)
    J1, J2, J = I1 * I3 ** (-1 / 3), I2 * I3 ** (-2 / 3), jnp.sqrt(I3)
    I4, I6, I8 = T1 @ C @ T1, T2 @ C @ T2, T1 @ C @ T2

    # the sigmoid: the fiber terms stiffen in tension and switch off in compression
    def chi(Ii):
        return 1 / (1 + jnp.exp(-ks * (Ii - 1)))

    return (
        C0 * (jnp.exp(C1 * (J1 - 3)) - 1)
        + C2 * chi(I4) * (jnp.exp(C3 * (I4 - 1) ** 2) - 1)
        + C4 * chi(I6) * (jnp.exp(C5 * (I6 - 1) ** 2) - 1)
        + C6 * (jnp.exp(C7 * I8**2) - 1)
        + K / 4 * (J**2 - 1 - 2 * jnp.log(J))
        + Mu1 * (J1 - 3)
        + Mu2 * (J2 - 3)
    )


def get_material(
    fibers_e_q: FeArray,
    sheets_e_q: FeArray,
    a: float,
    a_f: float,
    a_fs: float,
    a_s: float,
    eta: float = 100.0,
    use_jax: bool = False,
    *,
    b: float = 8.023,
    b_f: float = 16.026,
    b_fs: float = 11.436,
    b_s: float = 11.12,
    ks: float = 100.0,
) -> models.mechanics.hyperelastic._Hyperelastic:
    """Holzapfel-Ogden for passive myocardium, with the active-stress direction registered.

    ``use_jax=True`` derives the stress and tangent by automatic differentiation instead: same answer to ~1e-16, and faster on large meshes. Needs ``pip install easyfea[jax]``.

    Parameters
    ----------
    fibers_e_q, sheets_e_q : FeArray
        fiber and sheet directions at the quadrature points, ``(ne, nq, 3)``
    a, a_f, a_fs, a_s : float
        isotropic, fiber, fiber-sheet and sheet moduli, in Pa
    eta : float, optional
        Kelvin-Voigt viscosity, by default 100.0
    use_jax : bool, optional
        derive the stress and tangent by autodiff, by default False
    b, b_f, b_fs, b_s : float, optional
        exponential stiffening of the isotropic, fiber, fiber-sheet and sheet
        terms, by default 8.023, 16.026, 11.436 and 11.12
    ks : float, optional
        steepness of the sigmoid that switches the fiber terms off in compression,
        by default 100.0
    """
    C0, C1 = a / 2 / b, b
    C2, C3 = a_f / 2 / b_f, b_f
    C4, C5 = a_s / 2 / b_s, b_s
    C6, C7 = a_fs / 2 / b_fs, b_fs
    K, Mu1, Mu2 = 1e6, 0.0, 0.0

    # normalised once here, so both branches see the same directions
    T1 = normalize(fibers_e_q)
    T2 = normalize(sheets_e_q)

    if use_jax:
        from easyfea.models._autodiff import enable_x64

        # without this the exponentials overflow to NaN: jax defaults to float32
        enable_x64()

        W = partial(
            _holzapfel_ogden,
            C0=C0, C1=C1, C2=C2, C3=C3, C4=C4, C5=C5, C6=C6, C7=C7,
            K=K, Mu1=Mu1, Mu2=Mu2, ks=ks,
        )  # fmt: skip
        material = models.mechanics.hyperelastic.AutoDiff(W, (T1, T2))
    else:
        material = models.mechanics.hyperelastic.HolzapfelOgden(
            C0=C0, C1=C1, C2=C2, C3=C3, C4=C4, C5=C5, C6=C6, C7=C7,
            K=K, Mu1=Mu1, Mu2=Mu2, T1=T1, T2=T2, ks=ks,
        )  # fmt: skip

    material.eta = eta
    material.set_active_stress_vec(T1)

    return material


class _Ventricle(simulations.mechanics.Hyperelastic):
    """Cardiac benchmark simulation: midpoint hyperelastodynamics held by Robin springs; subclasses add the follower pressures.

    The springs `α·u + β·u̇ = 0` hold the heart in place without clamping it: isotropic on the basal surface (`top`), normal-direction on the epicardium (`epi`). Each is integrated once on the reference surface and scaled into `K` and `C`.

    `matrix_type` must be the one the fibers were sampled with: both integrate at the displacement's rule (`_get_rule`).
    """

    surface_tags = ("top", "epi")

    alpha_top = _params.PositiveScalarParameter()
    alpha_epi = _params.PositiveScalarParameter()
    beta_top = _params.PositiveScalarParameter()
    beta_epi = _params.PositiveScalarParameter()

    def __init__(
        self,
        mesh: Mesh,
        material: models.mechanics.hyperelastic._Hyperelastic,
        dt: float,
        matrix_type: MatrixType = MatrixType.RIGI,
        folder: str = "",
        alpha_top: float = 1e5,
        alpha_epi: float = 1e8,
        beta_top: float = 5e3,
        beta_epi: float = 5e3,
    ):
        super().__init__(mesh, material, folder=folder)
        self._warn_missing_tags()
        self.matrix_type = _get_rule(mesh, matrix_type)
        self.set_solver_hyperbolic_algorithm(dt, time_schemes.hyperbolic.Midpoint)
        self.rho = 1000
        self.alpha_top, self.alpha_epi = alpha_top, alpha_epi
        self.beta_top, self.beta_epi = beta_top, beta_epi

    def _warn_missing_tags(self) -> None:
        """Warn about a surface tag no group carries on any rank: `Term` then skips its term silently."""
        group_tags = {
            tag
            for group_elem in self.mesh.get_list_group_elem(self.mesh.dim - 1)
            for tag in group_elem.element_tags
        }
        for tag in self.surface_tags:
            if mpi.reduce_sum(int(tag in group_tags), self.mesh.comm) == 0:
                terminal.print_color(
                    f"{type(self).__name__}: no surface group has the {tag!r} tag, "
                    "its term is skipped.",
                    color="yellow",
                    end="\n",
                )

    def get_list_term(
        self, x: TrialValues, field: Field | str | None = None
    ) -> list[Term]:
        top = Term(
            "K",
            operators.bilinear.uv,
            dim=2,
            tag="top",
            num_dofs_per_node=3,
            is_constant=True,
        )
        epi = Term(
            "K",
            operators.bilinear.mass_along_normal,
            dim=2,
            tag="epi",
            is_constant=True,
        )
        return super().get_list_term(x, field) + [
            top.with_scale(self.alpha_top),
            top.with_scale(self.beta_top, "C"),
            epi.with_scale(self.alpha_epi),
            epi.with_scale(self.beta_epi, "C"),
        ]

    def _get_follower_pressure_term(
        self,
        x: TrialValues,
        field_name: str | None,
        tag: str,
        pressure: float,
    ) -> Term:
        """Follower pressure on `tag` at `x`: it tracks the deformed normal, so it is rebuilt at every Newton iteration."""
        u_t, _, _ = self._get_trial_fields_at_t(field_name, x)
        return Term(
            "KR",
            operators.nonlinear.following_pressure,
            dim=2,
            tag=tag,
            u=u_t,
            # OCC normals point into the cavity on `endo`: minus to push the wall out
            pressure=-pressure,
            matrix_type=MatrixType.MASS,
        )


class MonoVentricle(_Ventricle):
    """Monoventricular benchmark: one follower pressure on `endo`."""

    surface_tags = (*_Ventricle.surface_tags, "endo")

    pressure = _params.ScalarParameter()

    def __init__(
        self,
        mesh: Mesh,
        material: models.mechanics.hyperelastic._Hyperelastic,
        dt: float,
        matrix_type: MatrixType = MatrixType.RIGI,
        folder: str = "",
        alpha_top: float = 1e5,
        alpha_epi: float = 1e8,
        beta_top: float = 5e3,
        beta_epi: float = 5e3,
    ):
        super().__init__(
            mesh,
            material,
            dt,
            matrix_type,
            folder,
            alpha_top,
            alpha_epi,
            beta_top,
            beta_epi,
        )
        self.pressure = 0.0

    def get_list_term(
        self, x: TrialValues, field: Field | str | None = None
    ) -> list[Term]:
        field_name = self._as_field_name(field)
        return super().get_list_term(x, field_name) + [
            self._get_follower_pressure_term(
                x,
                field_name,
                "endo",
                self.pressure,
            )
        ]


class BiVentricle(_Ventricle):
    """Biventricular benchmark: one follower pressure per ventricle, on `endo_lv` and `endo_rv`."""

    surface_tags = (*_Ventricle.surface_tags, "endo_lv", "endo_rv")

    pressure_lv = _params.ScalarParameter()
    pressure_rv = _params.ScalarParameter()

    def __init__(
        self,
        mesh: Mesh,
        material: models.mechanics.hyperelastic._Hyperelastic,
        dt: float,
        matrix_type: MatrixType = MatrixType.RIGI,
        folder: str = "",
        alpha_top: float = 1e6,
        alpha_epi: float = 1e8,
        beta_top: float = 5e3,
        beta_epi: float = 5e3,
    ):
        super().__init__(
            mesh,
            material,
            dt,
            matrix_type,
            folder,
            alpha_top,
            alpha_epi,
            beta_top,
            beta_epi,
        )
        self.pressure_lv = 0.0
        self.pressure_rv = 0.0

    def get_list_term(
        self, x: TrialValues, field: Field | str | None = None
    ) -> list[Term]:
        field_name = self._as_field_name(field)
        return super().get_list_term(x, field_name) + [
            self._get_follower_pressure_term(
                x,
                field_name,
                "endo_lv",
                self.pressure_lv,
            ),
            self._get_follower_pressure_term(
                x,
                field_name,
                "endo_rv",
                self.pressure_rv,
            ),
        ]

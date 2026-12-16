# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Elastic laws."""

from abc import ABC, abstractmethod
from functools import cached_property
from typing import TYPE_CHECKING

# utilities
import numpy as np

# others
from ....geoms import as_coords
from ..._utils import _IModel, _format_parameter, create_heterogeneous_array
from ....fem import _kelvin_mandel
from .. import _pmat
from ....formulations.mechanics import PlaneStrain, PlaneStress, _Plane
from ....utilities import _params, _types
from ....utilities._observers import Event, Observable, _IObserver
from ....fem._fearray import tensor_prod, FeArray

if TYPE_CHECKING:
    from ....fem import Kinematics

# ----------------------------------------------
# Elasticity
# ----------------------------------------------


class _Elastic(_IModel, _IObserver, ABC):
    """Linearized elastic material: a law gives its material-frame Kelvin–Mandel C, the base rotates it, the formulation reduces it to 2D, and the base inverts and caches."""

    def __init__(self, formulation: PlaneStrain | PlaneStress | None):
        if formulation is None:
            formulation = PlaneStrain()
        self.formulation = formulation

    formulation: _Plane = _params.ObservedParameter(_Plane)
    """what a 2D mesh leaves out of the 3D body, ignored in 3D"""

    @property
    def thickness(self) -> float:  # type: ignore[override]
        """the formulation's thickness, read-only (until simu-container)"""
        return self.formulation.thickness

    def _update(self, observable: Observable, event: Event) -> None:
        if event is Event.FORMULATION_MODIFIED:
            self.request_update()
        else:
            self._raise_unhandled(event)

    @abstractmethod
    def _get_material_c(self) -> _types.FloatArray:
        """Kelvin–Mandel C in the material frame, (…, 6, 6); Anisotropic may give a 2D-only (…, 3, 3)."""

    # Model
    @staticmethod
    def list_available_laws():
        laws = [Isotropic, TransverselyIsotropic, Orthotropic, Anisotropic]
        return laws

    @cached_property
    def __is_2d_only(self) -> bool:
        """C is a 2D-only (…, 3, 3) matrix."""
        return np.shape(self._get_material_c())[-2:] == (3, 3)

    @cached_property
    def __c3(self) -> _types.FloatArray | None:
        """3D stiffness in the global frame, None for a 2D-only C."""
        if self.__is_2d_only:
            return None
        P = _pmat.get_pmat(*self._get_axes())
        return _pmat.apply_pmat(P, np.asarray(self._get_material_c(), dtype=float))

    @cached_property
    def __c2(self) -> _types.FloatArray:
        """2D stiffness: the formulation's reduction of the 3D one, the (3, 3) C itself if 2D only."""
        C3 = self.__c3
        if C3 is None:
            if isinstance(self.formulation, PlaneStress):
                raise ValueError(
                    "A (3, 3) C is 2D only, with no plane stress: give a (6, 6) C."
                )
            return np.asarray(self._get_material_c(), dtype=float)
        return np.asarray(self.formulation.reduce_stiffness(C3), dtype=float)

    @cached_property
    def __s2(self) -> _types.FloatArray:
        """2D compliance."""
        C3 = self.__c3
        if C3 is None:
            return np.linalg.inv(self.__c2)
        S3 = np.linalg.inv(C3)
        return np.asarray(self.formulation.reduce_compliance(S3), dtype=float)

    @cached_property
    def __s3(self) -> _types.FloatArray:
        """3D compliance."""
        return np.linalg.inv(self.get_stiffness(3))

    @staticmethod
    def __compute_sqrt_pair(C: _types.FloatArray):
        # C is symmetric positive definite: eigh gives the principal square root, over every leading axis at once
        lam, Q = np.linalg.eigh(C)
        assert lam.min() > 0, "C must be positive definite"
        sqrt_lam = np.sqrt(lam)[..., np.newaxis, :]
        Qt = np.swapaxes(Q, -2, -1)
        return (Q * sqrt_lam) @ Qt, (Q / sqrt_lam) @ Qt

    @cached_property
    def __sqrt2(self) -> tuple[_types.FloatArray, _types.FloatArray]:
        """(sqrt C, sqrt S) in 2D."""
        return self.__compute_sqrt_pair(self.get_stiffness(2))

    @cached_property
    def __sqrt3(self) -> tuple[_types.FloatArray, _types.FloatArray]:
        """(sqrt C, sqrt S) in 3D."""
        return self.__compute_sqrt_pair(self.get_stiffness(3))

    def __check_dim(self, dim: int) -> None:
        if dim not in (2, 3):
            raise ValueError("dim must be 2 or 3.")

    def get_stiffness(self, dim: int) -> _types.FloatArray:
        """Stiffness in Kelvin–Mandel notation, global frame: ``σ = C : ε``. The 3D matrix for ``dim == 3``, the formulation's reduction for ``dim == 2``."""
        self.__check_dim(dim)
        if dim == 3:
            C3 = self.__c3
            if C3 is None:
                raise ValueError(
                    "A (3, 3) C is 2D only: it has no 3D stiffness, give a (6, 6) C."
                )
            return C3.copy()
        return self.__c2.copy()

    def get_compliance(self, dim: int) -> _types.FloatArray:
        """Compliance in Kelvin–Mandel notation, global frame: ``ε = S : σ``. The 3D matrix for ``dim == 3``, the formulation's reduction for ``dim == 2``."""
        self.__check_dim(dim)
        return (self.__s2 if dim == 2 else self.__s3).copy()

    @property
    def is_heterogeneous(self) -> bool:
        return np.ndim(self._get_material_c()) > 2

    def compute_sigma(self, kinematics: "Kinematics") -> FeArray:
        """Stress ``σ = C : ε`` in Kelvin-Mandel form, shape (ne, nq, 3 or 6)."""
        epsilon_e_q = kinematics.compute_epsilon()
        ne, nq, num_strains = epsilon_e_q.shape
        C_e_q = FeArray.broadcast(
            self.get_stiffness(kinematics.dim),
            ne,
            nq,
            tensor_shape=(num_strains, num_strains),
        )
        return C_e_q @ epsilon_e_q

    @property
    def has_sigma3d(self) -> bool:
        """σzz is defined in 2D: false only for a 2D-only C, which is plane strain."""
        return not self.__is_2d_only

    @property
    def has_epsilon3d(self) -> bool:
        """εzz is defined in 2D: always."""
        return True

    def compute_sigma_3d(self, kinematics: "Kinematics") -> FeArray:
        """Stress (ne, nq, 6) in Kelvin-Mandel form; plane strain ``C3 : ε6``; ``ValueError`` unless ``has_sigma3d``."""
        dim = kinematics.dim
        if dim == 3 or isinstance(self.formulation, PlaneStress):
            return _kelvin_mandel.expand_vector(self.compute_sigma(kinematics), dim)
        epsilon_e_q = kinematics.compute_epsilon_3d()
        ne, nq, _ = epsilon_e_q.shape
        C_e_q = FeArray.broadcast(self.get_stiffness(3), ne, nq, tensor_shape=(6, 6))
        return C_e_q @ epsilon_e_q

    def compute_epsilon_3d(self, kinematics: "Kinematics") -> FeArray:
        """Strain (ne, nq, 6) in Kelvin-Mandel form; plane stress ``S3 : σ6``, so εzz (and γyz, γxz if monoclinic) ≠ 0."""
        if kinematics.dim == 3 or not isinstance(self.formulation, PlaneStress):
            return kinematics.compute_epsilon_3d()
        sigma_e_q = self.compute_sigma_3d(kinematics)
        ne, nq, _ = sigma_e_q.shape
        S3 = self.get_compliance(3)
        S_e_q = FeArray.broadcast(S3, ne, nq, tensor_shape=(6, 6))
        return S_e_q @ sigma_e_q

    def compute_psi(self, kinematics: "Kinematics") -> FeArray:
        """Elastic energy density ``ψ = 1/2 σ : ε``, shape (ne, nq)."""
        epsilon_e_q = kinematics.compute_epsilon()
        sigma_e_q = self.compute_sigma(kinematics)
        return 0.5 * sigma_e_q @ epsilon_e_q

    @abstractmethod
    def compute_walpole_decomposition(
        self,
    ) -> tuple[_types.FloatArray, _types.FloatArray]:
        """Walpole's decomposition in Kelvin Mandel notation such that:\n
        C = sum(ci * Ei).\n
        returns ci, Ei"""
        return np.array([]), np.array([])

    def get_sqrt_stiffness_compliance(
        self, dim: int
    ) -> tuple[_types.FloatArray, _types.FloatArray]:
        """Returns the matrix square root of C and S in ``dim``, for a C of any shape (..., d, d)."""
        self.__check_dim(dim)
        sqrtC, sqrtS = self.__sqrt2 if dim == 2 else self.__sqrt3
        return sqrtC.copy(), sqrtS.copy()

    def _get_axes(self) -> tuple[_types.FloatArray, _types.FloatArray]:
        """The 2 first axes of the material frame, (…, 3) each."""
        return np.array([1.0, 0, 0]), np.array([0, 1.0, 0])

    def _get_unit_axes(self) -> list[FeArray.FeArrayALike]:
        """The 3 unit frame axes: (3,) each, or (ne, nq, 3) FeArrays, (ne, 3) held at one point."""
        axis_1, axis_2 = _pmat.normalise_axes(*self._get_axes())
        axes = [axis_1, axis_2, np.cross(axis_1, axis_2)]
        if axes[0].ndim == 1:
            return axes
        return [FeArray.asfearray(a if a.ndim == 3 else a[:, np.newaxis]) for a in axes]

    def _compute_walpole(
        self, ci: list, Ei: list
    ) -> tuple[_types.FloatArray, _types.FloatArray]:
        """(k, …) moduli and (k, …, 6, 6) tensors at the frame's points; asserts ``Σ cᵢ Eᵢ`` is the 3D C when the moduli are uniform."""
        lead = np.shape(self._get_axes()[0])[:-1]
        ci_ = np.stack(np.broadcast_arrays(*ci))
        Ei_ = np.stack([np.asarray(E).reshape(*lead, 6, 6) for E in Ei])
        if ci_.ndim == 1:
            C = self.get_stiffness(3)
            diff_C = C - np.tensordot(ci_, Ei_, axes=1)
            test_C = np.linalg.norm(diff_C, axis=(-2, -1)) / np.linalg.norm(
                C, axis=(-2, -1)
            )
            assert np.max(test_C) < 1e-12
        return ci_, Ei_


# ----------------------------------------------
# Isotropic
# ----------------------------------------------


class Isotropic(_Elastic):
    """Isotropic Linearized Elastic material."""

    E: float = _params.PositiveParameter()
    """Young's modulus"""

    v: float = _params.IntervalooParameter(inf=-1, sup=0.5)
    """Poisson's ratio (-1<v<0.5)"""

    def __init__(
        self,
        E=210000.0,
        v=0.3,
        *,
        formulation: PlaneStrain | PlaneStress | None = None,
    ):
        """Creates an Isotropic Linearized Elastic material.

        Parameters
        ----------
        E : float|np.ndarray, optional
            Young's modulus
        v : float|np.ndarray, optional
            Poisson's ratio ]-1;0.5]
        formulation : PlaneStrain | PlaneStress, optional
            2D hypothesis, ignored in 3D, by default a new ``PlaneStrain()``
        """
        _Elastic.__init__(self, formulation)

        self.E = E
        self.v = v

    def get_lambda(self):
        """First Lamé coefficient (3D)."""
        E = self.E
        v = self.v

        return E * v / ((1 + v) * (1 - 2 * v))

    def get_mu(self):
        """Shear coefficient"""

        E = self.E
        v = self.v

        mu = E / (2 * (1 + v))

        return mu

    def get_bulk(self):
        """Bulk modulus (3D)."""

        mu = self.get_mu()
        lmbda = self.get_lambda()

        bulk = lmbda + 2 * mu / 3

        return bulk

    def _get_material_c(self) -> _types.FloatArray:
        lmbda = self.get_lambda()
        mu = self.get_mu()
        return create_heterogeneous_array(
            [
                [lmbda + 2 * mu, lmbda, lmbda, 0, 0, 0],
                [lmbda, lmbda + 2 * mu, lmbda, 0, 0, 0],
                [lmbda, lmbda, lmbda + 2 * mu, 0, 0, 0],
                [0, 0, 0, 2 * mu, 0, 0],
                [0, 0, 0, 0, 2 * mu, 0],
                [0, 0, 0, 0, 0, 2 * mu],
            ]
        )

    def compute_walpole_decomposition(
        self,
    ) -> tuple[_types.FloatArray, _types.FloatArray]:
        c2 = self.get_mu()
        c1 = self.get_lambda() + 2 / 3 * c2

        Ivect = np.array([1, 1, 1, 0, 0, 0])
        Isym = np.eye(6)

        E1 = 1 / 3 * tensor_prod(Ivect, Ivect)
        E2 = Isym - E1

        return self._compute_walpole([c1, c2], [3 * E1, 2 * E2])


# ----------------------------------------------
# Transversely isotropic
# ----------------------------------------------


class TransverselyIsotropic(_Elastic):
    """Transversely Isotropic Linearized Elastic material."""

    El: float = _params.PositiveParameter()
    """Longitudinal Young's modulus."""

    Et: float = _params.PositiveParameter()
    """Transverse Young's modulus."""

    Gl: float = _params.PositiveParameter()
    """Longitudinal shear modulus."""

    vl: float = _params.IntervalooParameter(inf=-1, sup=0.5)
    """Longitudinal Poisson's ratio (-1<vl<0.5)."""

    vt: float = _params.IntervalooParameter(inf=-1, sup=1)
    """Transverse Poisson ratio (-1<vt<1)"""

    def __init__(
        self,
        El: float,
        Et: float,
        Gl: float,
        vl: float,
        vt: float,
        axis_l: _types.Coords = (1, 0, 0),
        axis_t: _types.Coords = (0, 1, 0),
        *,
        formulation: PlaneStrain | PlaneStress | None = None,
    ):
        """Creates an Transversely Isotropic Linearized Elastic material.\n
        More details Torquato 2002 13.3.2 (iii) http://link.springer.com/10.1007/978-1-4757-6355-3

        Parameters
        ----------
        El : float
            Longitudinal Young's modulus
        Et : float
            Transverse Young's modulus (T, R) plane
        Gl : float
            Longitudinal shear modulus
        vl : float
            Longitudinal Poisson ratio
        vt : float
            Transverse Poisson ratio (T, R) plane
        axis_l : _types.Coords, optional
            Longitudinal axis, by default np.array([1,0,0])
        axis_t : _types.Coords, optional
            Transverse axis, by default np.array([0,1,0])
        formulation : PlaneStrain | PlaneStress, optional
            2D hypothesis, ignored in 3D, by default a new ``PlaneStrain()``
        """
        _Elastic.__init__(self, formulation)
        self.axis_l = as_coords(axis_l)
        self.axis_t = as_coords(axis_t)

        self.El = El
        self.Et = Et
        self.Gl = Gl
        self.vl = vl
        self.vt = vt

    @property
    def Gt(self) -> float | _types.FloatArray:
        """Transverse shear modulus."""

        Et = self.Et
        vt = self.vt

        Gt = Et / (2 * (1 + vt))

        return Gt

    @property
    def kt(self) -> float | _types.FloatArray:
        # Torquato 2002 13.3.2 (iii)
        El = self.El
        Et = self.Et
        vtt = self.vt
        vtl = self.vl
        kt = El * Et / ((2 * (1 - vtt) * El) - (4 * vtl**2 * Et))

        return kt

    axis_l: _types.FloatArray = _params.VectorParameter()
    """Longitudinal axis, (…, 3)."""

    axis_t: _types.FloatArray = _params.VectorParameter()
    """Transverse axis, (…, 3)."""

    def _get_axes(self) -> tuple[_types.FloatArray, _types.FloatArray]:
        return self.axis_l, self.axis_t

    def _get_material_c(self) -> _types.FloatArray:
        # axes (l, t, r) = (1, 2, 3)
        El = self.El
        vl = self.vl
        Gl = self.Gl
        Gt = self.Gt
        kt = self.kt
        return create_heterogeneous_array(
            [
                [El + 4 * vl**2 * kt, 2 * kt * vl, 2 * kt * vl, 0, 0, 0],
                [2 * kt * vl, kt + Gt, kt - Gt, 0, 0, 0],
                [2 * kt * vl, kt - Gt, kt + Gt, 0, 0, 0],
                [0, 0, 0, 2 * Gt, 0, 0],
                [0, 0, 0, 0, 2 * Gl, 0],
                [0, 0, 0, 0, 0, 2 * Gl],
            ]
        )

    def compute_walpole_decomposition(
        self,
    ) -> tuple[_types.FloatArray, _types.FloatArray]:
        El = self.El
        Gl = self.Gl
        vl = self.vl
        kt = self.kt
        Gt = self.Gt

        c1 = El + 4 * vl**2 * kt
        c2 = 2 * kt
        c3 = 2 * _kelvin_mandel.R2 * kt * vl
        c4 = 2 * Gt
        c5 = 2 * Gl

        n = self._get_unit_axes()[0]
        p = tensor_prod(n, n)
        q = np.eye(3) - p

        E1 = _kelvin_mandel.tensor_to_kelvin(tensor_prod(p, p))
        E2 = _kelvin_mandel.tensor_to_kelvin(1 / 2 * tensor_prod(q, q))
        E3 = _kelvin_mandel.tensor_to_kelvin(
            1 / _kelvin_mandel.R2 * (tensor_prod(p, q) + tensor_prod(q, p))
        )
        E4 = _kelvin_mandel.tensor_to_kelvin(
            tensor_prod(q, q, True) - 1 / 2 * tensor_prod(q, q)
        )
        E5 = np.eye(6) - E1 - E2 - E4

        return self._compute_walpole([c1, c2, c3, c4, c5], [E1, E2, E3, E4, E5])


# ----------------------------------------------
# Orthotropic
# ----------------------------------------------


class Orthotropic(_Elastic):
    """Orthotropic Linearized Elastic material."""

    E1: float = _params.PositiveParameter()
    """Young's modulus along axis_1."""

    E2: float = _params.PositiveParameter()
    """Young's modulus along axis_2."""

    E3: float = _params.PositiveParameter()
    """Young's modulus along axis_3."""

    G23: float = _params.PositiveParameter()
    """Shear modulus in the 2-3 plane."""

    G13: float = _params.PositiveParameter()
    """Shear modulus in the 1-3 plane."""

    G12: float = _params.PositiveParameter()
    """Shear modulus in the 1-2 plane."""

    v23: float = _params.IntervalooParameter(inf=-1, sup=0.5)
    """Poisson's ratio for transverse strain along the axis_3 when stressed along the axis_2."""

    v13: float = _params.IntervalooParameter(inf=-1, sup=0.5)
    """Poisson's ratio for transverse strain along the axis_3 when stressed along the axis_1."""

    v12: float = _params.IntervalooParameter(inf=-1, sup=0.5)
    """Poisson's ratio for transverse strain along the axis_2 when stressed along the axis_1."""

    def __init__(
        self,
        E1: float,
        E2: float,
        E3: float,
        G23: float,
        G13: float,
        G12: float,
        v23: float,
        v13: float,
        v12: float,
        axis_1: _types.Coords = (1, 0, 0),
        axis_2: _types.Coords = (0, 1, 0),
        *,
        formulation: PlaneStrain | PlaneStress | None = None,
    ):
        """Creates Orthotropic Linearized Elastic material.\n
        More details https://www.lusas.com/user_area/faqs/orthotropic.html#:~:text=The%20inverse%20of%20the%20compliance,of%20both%20matrices%20are%20positive

        Parameters
        ----------
        E1 : float
            Young's modulus along axis_1.
        E2 : float
            Young's modulus along axis_2.
        E3 : float
            Young's modulus along axis_3.
        G23 : float
            Shear modulus in the 2-3 plane.
        G13 : float
            Shear modulus in the 1-3 plane.
        G12 : float
            Shear modulus in the 1-2 plane.
        v23 : float
            Poisson's ratio for transverse strain along the axis_3 when stressed along the axis_2.
        v13 : float
            Poisson's ratio for transverse strain along the axis_3 when stressed along the axis_1.
        v12 : float
            Poisson's ratio for transverse strain along the axis_2 when stressed along the axis_1.
        axis_1 : _types.Coords, optional
            Axis 1, by default np.array([1,0,0])
        axis_2 : _types.Coords, optional
            Axis 2, by default np.array([0,1,0])
        formulation : PlaneStrain | PlaneStress, optional
            2D hypothesis, ignored in 3D, by default a new ``PlaneStrain()``
        """
        _Elastic.__init__(self, formulation)
        self.axis_1 = as_coords(axis_1)
        self.axis_2 = as_coords(axis_2)

        self.E1 = E1
        self.E2 = E2
        self.E3 = E3
        self.G23 = G23
        self.G13 = G13
        self.G12 = G12
        self.v23 = v23
        self.v13 = v13
        self.v12 = v12

    axis_1: _types.FloatArray = _params.VectorParameter()
    """Axis 1, (…, 3)."""

    axis_2: _types.FloatArray = _params.VectorParameter()
    """Axis 2, (…, 3)."""

    def _get_axes(self) -> tuple[_types.FloatArray, _types.FloatArray]:
        return self.axis_1, self.axis_2

    def _get_material_c(self) -> _types.FloatArray:
        E1, E2, E3, v23, v13, v12 = (
            self.E1,
            self.E2,
            self.E3,
            self.v23,
            self.v13,
            self.v12,
        )

        bounds = {
            "|v23| < sqrt(E2 / E3)": np.abs(v23) < np.sqrt(E2 / E3),
            "|v13| < sqrt(E1 / E3)": np.abs(v13) < np.sqrt(E1 / E3),
            "|v12| < sqrt(E1 / E2)": np.abs(v12) < np.sqrt(E1 / E2),
        }
        for bound, holds in bounds.items():
            if not np.all(holds):
                raise ValueError(f"Orthotropic moduli must satisfy {bound}.")

        d = (
            -E1 * E2
            + E1 * E3 * v23**2
            + E2**2 * v12**2
            + 2 * E2 * E3 * v12 * v13 * v23
            + E2 * E3 * v13**2
        )
        c11 = E1**2 * (-E2 + E3 * v23**2) / d
        c22 = E2**2 * (-E1 + E3 * v13**2) / d
        c33 = E2 * E3 * (-E1 + E2 * v12**2) / d
        c23 = -E2 * E3 * (E1 * v23 + E2 * v12 * v13) / d
        c13 = -E1 * E2 * E3 * (v12 * v23 + v13) / d
        c12 = -E1 * E2 * (E2 * v12 + E3 * v13 * v23) / d

        # axes (1, 2, 3)
        return create_heterogeneous_array(
            [
                [c11, c12, c13, 0, 0, 0],
                [c12, c22, c23, 0, 0, 0],
                [c13, c23, c33, 0, 0, 0],
                [0, 0, 0, 2 * self.G23, 0, 0],
                [0, 0, 0, 0, 2 * self.G13, 0],
                [0, 0, 0, 0, 0, 2 * self.G12],
            ]
        )

    def compute_walpole_decomposition(
        self,
    ) -> tuple[_types.FloatArray, _types.FloatArray]:
        # see section 3.6: https://doi.org/10.1007/s10659-012-9396-z

        a, b, c = self._get_unit_axes()

        def tensor_prods(v1, v2, v3, v4):
            return tensor_prod(tensor_prod(v1, v2), tensor_prod(v3, v4))

        def vec_sym_tensor_prod(v1, v2):
            # (ai bj + bi aj)(ak bl + bk al) / 2
            p = tensor_prod(v1, v2) + tensor_prod(v2, v1)
            return tensor_prod(p, p) / 2

        E11 = _kelvin_mandel.tensor_to_kelvin(tensor_prods(a, a, a, a))
        E22 = _kelvin_mandel.tensor_to_kelvin(tensor_prods(b, b, b, b))
        E33 = _kelvin_mandel.tensor_to_kelvin(tensor_prods(c, c, c, c))

        E44 = _kelvin_mandel.tensor_to_kelvin(vec_sym_tensor_prod(b, c))  # 23
        E55 = _kelvin_mandel.tensor_to_kelvin(vec_sym_tensor_prod(a, c))  # 13
        E66 = _kelvin_mandel.tensor_to_kelvin(vec_sym_tensor_prod(a, b))  # 12

        E23 = _kelvin_mandel.tensor_to_kelvin(
            tensor_prods(b, b, c, c) + tensor_prods(c, c, b, b)
        )
        E13 = _kelvin_mandel.tensor_to_kelvin(
            tensor_prods(a, a, c, c) + tensor_prods(c, c, a, a)
        )
        E12 = _kelvin_mandel.tensor_to_kelvin(
            tensor_prods(a, a, b, b) + tensor_prods(b, b, a, a)
        )

        C = self._get_material_c()
        ij = [(0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (1, 2), (0, 2), (0, 1)]
        ci = [C[..., i, j] for i, j in ij]
        Ei = [E11, E22, E33, E44, E55, E66, E23, E13, E12]
        return self._compute_walpole(ci, Ei)


# ----------------------------------------------
# Anisotropic
# ----------------------------------------------


class Anisotropic(_Elastic):
    """Anisotropic Linearized Elastic material, its C given in the global frame."""

    def __str__(self) -> str:
        text = super().__str__()
        text += f"\nC = {_format_parameter(self._get_material_c())}"
        return text

    def __init__(
        self,
        C: _types.FloatArray,
        use_voigt_notation: bool,
        *,
        formulation: PlaneStrain | PlaneStress | None = None,
    ):
        """Creates an Anisotropic Linearized Elastic material.

        Parameters
        ----------
        C : _types.FloatArray
            stiffness in the global frame, (…, 6, 6), or (…, 3, 3) in 2D only; rotate it first with ``get_pmat``/``apply_pmat``
        use_voigt_notation : bool
            C is in Voigt notation, else Kelvin–Mandel
        formulation : PlaneStrain | PlaneStress, optional
            2D hypothesis, ignored in 3D, by default a new ``PlaneStrain()``; a (3, 3) C is 2D only, plane strain only
        """
        _Elastic.__init__(self, formulation)
        self.set_c(C, use_voigt_notation)

    def set_c(self, C: _types.FloatArray, use_voigt_notation=True):
        """Sets the stiffness C in the global frame, in Voigt or Kelvin–Mandel notation."""
        C = np.asarray(C, dtype=float)
        if C.shape[-2:] not in ((3, 3), (6, 6)) or C.ndim > 4:
            raise ValueError(
                "C must be a (3, 3) or (6, 6), (ne, …) or (ne, nq, …) matrix."
            )
        if np.abs(C - np.swapaxes(C, -2, -1)).max() > 1e-12 * np.abs(C).max():
            raise ValueError("C must be symmetric.")
        self.__C = _kelvin_mandel.from_voigt(C) if use_voigt_notation else C.copy()
        self.request_update()

    def _get_material_c(self) -> _types.FloatArray:
        return self.__C

    def compute_walpole_decomposition(
        self,
    ) -> tuple[_types.FloatArray, _types.FloatArray]:
        raise NotImplementedError(
            "A general anisotropic C has no Walpole decomposition."
        )

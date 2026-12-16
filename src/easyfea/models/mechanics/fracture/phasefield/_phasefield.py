# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

from enum import Enum
from functools import partialmethod
from typing import TYPE_CHECKING

# utilities
import numpy as np


# fem
if TYPE_CHECKING:
    from .....fem import Kinematics
from .....fem import FeArray
from .....fem._kelvin_mandel import IDX, INDEX, expand_vector
from .....utilities import _params, _types
from .....utilities._observers import Event, Observable, _IObserver

# others
from ...._utils import (
    _IModel,
)

from . import split as splits

# ----------------------------------------------
# Elasticity
# ----------------------------------------------
from ...elastic._laws import Isotropic, _Elastic

# ----------------------------------------------
# Phase field
# ----------------------------------------------


class PhaseField(_IModel, _IObserver):
    """PhaseField class."""

    class ReguType(str, Enum):
        """Regularization Models."""

        AT1 = "AT1"
        AT2 = "AT2"

        def __str__(self) -> str:
            return self.name

    @staticmethod
    def get_regularizations() -> list[ReguType]:
        """Returns regularizations available"""
        return list(PhaseField.ReguType)

    class SplitType(str, Enum):
        """Split Models."""

        # Isotropic
        BOURDIN = "BOURDIN"  # [Bourdin 2000] DOI : 10.1016/S0022-5096(99)00028-9
        AMOR = "AMOR"  # [Amor 2009] DOI : 10.1016/j.jmps.2009.04.011
        MIEHE = "MIEHE"  # [Miehe 2010] DOI : 10.1016/j.cma.2010.04.011

        # Anisotropic
        HE = "HE"  # [He Shao 2019] DOI : 10.1115/1.4042217
        STRESS = "STRESS"  # Miehe in stress
        ZHANG = "ZHANG"  # [Zhang 2020] DOI : 10.1016/j.cma.2019.112643

        # spectral decomposition in strain
        ANISOT_STRAIN = "ANISOT_STRAIN"
        ANISOT_STRAIN_NO_CROSS = "ANISOT_STRAIN_NO_CROSS"

        # spectral decomposition in stress
        ANISOT_STRESS = "ANISOT_STRESS"
        ANISOT_STRESS_NO_CROSS = "ANISOT_STRESS_NO_CROSS"

        def __str__(self) -> str:
            return self.value

    @staticmethod
    def get_splits() -> list[SplitType]:
        """Returns splits available"""
        return list(PhaseField.SplitType)

    __SPLITS_ISOT = [SplitType.AMOR, SplitType.MIEHE, SplitType.STRESS]

    _SPLITS = {
        SplitType.BOURDIN: splits.Bourdin,
        SplitType.AMOR: splits.Amor,
        SplitType.MIEHE: splits.Miehe,
        SplitType.STRESS: splits.MieheStress,
        SplitType.HE: splits.He,
        SplitType.ZHANG: splits.Zhang,
        SplitType.ANISOT_STRAIN: splits.SpectralStrain,
        SplitType.ANISOT_STRAIN_NO_CROSS: lambda: splits.SpectralStrain(False),
        SplitType.ANISOT_STRESS: splits.SpectralStress,
        SplitType.ANISOT_STRESS_NO_CROSS: lambda: splits.SpectralStress(False),
    }

    def _get_split(self) -> splits._Split:
        """The split class of this model's ``SplitType``."""
        return self._SPLITS[self.split]()

    class SolverType(str, Enum):
        """Solver used to manage crack irreversibility."""

        HISTORY = "HISTORY"
        HISTORY_DAMAGE = "HISTORY_DAMAGE"
        BOUND_CONSTRAIN = "BOUND_CONSTRAIN"

        def __str__(self) -> str:
            return self.value

    @staticmethod
    def get_solvers() -> list[SolverType]:
        """Returns available solvers used to manage crack irreversibility"""
        return list(PhaseField.SolverType)

    def __check_split(self, value):
        splits = self.get_splits()
        assert value in splits, f"Must be included in {splits}"
        if not isinstance(self.material, Isotropic):
            # check that if the material is not a isotropic material you cant pick a isotoprpic split
            error = f"The split {value} are only implemented for ElasIsot material"
            assert value not in PhaseField.__SPLITS_ISOT, error

    split: SplitType = _params.InstanceParameter([partialmethod(__check_split)])
    """split used to decompose the elastic energy density"""

    regularization: ReguType = _params.ParameterInValues(list(ReguType))
    """crack regularization model"""

    Gc: float = _params.PositiveParameter()
    """critical energy release rate"""

    l0: float = _params.PositiveScalarParameter()
    """half crack width"""

    solver: SolverType = _params.ParameterInValues(list(SolverType))
    """solver used to manage crack irreversibility"""

    def __check_a(self, array: np.ndarray | None):
        if array is None:
            return
        error = "Must be a (2, 2) or (3, 3) array"
        assert isinstance(array, np.ndarray)
        assert array.shape[-2:] in ((2, 2), (3, 3)), error

    A = _params.InstanceParameter([partialmethod(__check_a)])
    """matrix characterizing the weak anisotropy in the crack surface density function, None for the identity in the mesh's dimension"""

    def __init__(
        self,
        material: _Elastic,
        split: SplitType,
        regularization: ReguType,
        Gc: float | _types.FloatArray,
        l0: float,
        solver=SolverType.HISTORY,
        A: _types.FloatArray | None = None,
    ):
        """Creates a phase-field model.

        Parameters
        ----------
        material : _Elas
            Elastic material (ElasIsot, ElasIsotTrans, ElasAnisot)
        split : SplitType
            split used to decompose the elastic energy density (see PhaseField_Model.get_splits())
        regularization : RegularizationType
            AT1 or AT2 crack regularization model
        Gc : float | np.ndarray
            critical energy release rate in J.m^-2
        l0 : float | np.ndarray
            half crack width
        solver : SolverType, optional
            solver used to manage crack irreversibility, by default HISTORY (see SolverType)
        A : _types.FloatArray, optional
            matrix characterizing the weak anisotropy in the crack surface density function, by default the identity in the mesh's dimension.
        """

        assert isinstance(material, _Elastic), (
            "Must be a displacement model (ElasIsot, ElasIsotTrans, ElasAnisot)"
        )
        # Material object cannot be changed by another _Elas object
        self.__material = material
        material._add_observer(self)

        self.split = split

        self.regularization = regularization

        self.Gc = Gc

        self.l0 = l0

        self.solver = solver

        self.A = A  # type: ignore

    def _update(self, observable: Observable, event: Event) -> None:
        if event is Event.MODEL_MODIFIED:
            self.request_update()
        else:
            self._raise_unhandled(event)

    def __str__(self) -> str:
        return f"{self.__material}\n\n{super().__str__()}"

    @property
    def is_heterogeneous(self) -> bool:
        return isinstance(self.Gc, np.ndarray)

    @property
    def k(self) -> float | _types.FloatArray:
        """get diffusion therm"""

        Gc = self.Gc
        l0 = self.l0

        # J/m
        if self.regularization == self.ReguType.AT1:
            k = 3 / 4 * Gc * l0
        elif self.regularization == self.ReguType.AT2:
            k = Gc * l0
        else:
            raise TypeError("regu error")

        return k

    def get_reaction(self, psip_e_q: _types.FloatArray) -> FeArray.FeArrayALike:
        """Returns reaction therm"""

        Gc = FeArray.broadcast_coef(self.Gc, *psip_e_q.shape[:2])
        l0 = self.l0

        # J/m3
        if self.regularization == self.ReguType.AT1:
            r = 2 * psip_e_q
        elif self.regularization == self.ReguType.AT2:
            r = 2 * psip_e_q + (Gc / l0)
        else:
            raise TypeError("regu error")

        return r

    def get_source(self, psip_e_q: _types.FloatArray) -> FeArray.FeArrayALike:
        """Returns source therm"""

        Gc = FeArray.broadcast_coef(self.Gc, *psip_e_q.shape[:2])
        l0 = self.l0

        # J/m3
        if self.regularization == self.ReguType.AT1:
            f = 2 * psip_e_q - ((3 * Gc) / (8 * l0))
            abs_f = np.abs(f)
            f = (f + abs_f) / 2
        elif self.regularization == self.ReguType.AT2:
            f = 2 * psip_e_q
        else:
            raise TypeError("regu error")

        return f

    def get_degradation(
        self,
        kinematics: "Kinematics",
        d_n: _types.FloatArray,
        k_res=1e-12,
    ) -> FeArray.FeArrayALike:
        """Returns degradation function"""

        group_elem = kinematics.group_elem
        matrix_type = kinematics.matrix_type

        d_e_q = group_elem.interpolate_at_quadrature_points(d_n, matrix_type)

        if self.regularization in self.get_regularizations():
            g_e_q: _types.FloatArray = (1 - d_e_q) ** 2 + k_res
        else:
            raise Exception("Not implemented.")

        assert group_elem.num_elements == g_e_q.shape[0]
        assert (
            group_elem.get_quadrature(matrix_type).num_quadrature_points
            == g_e_q.shape[1]
        )

        return g_e_q

    @property
    def material(self) -> _Elastic:
        """elastic material"""
        return self.__material

    @property
    def c_w(self):
        """scaling parameter for accurate dissipation of crack energy"""
        if self.regularization == self.ReguType.AT1:
            c_w = 8 / 3
        elif self.regularization == self.ReguType.AT2:
            c_w = 2
        else:
            raise TypeError("regu error")
        return c_w

    def _get_split_response(self, kinematics: "Kinematics") -> splits.SplitResponse:
        """The split response at the kinematics: on a 2D mesh the private in-plane path keeps the 9.0.0 numbers, otherwise the stiffness the staggered scheme freezes."""
        split_ = self._get_split()
        e_e_q = kinematics.compute_epsilon()
        if kinematics.dim == 2 and isinstance(split_, splits._InPlaneSplit):
            return split_._compute_in_plane(self.material, e_e_q)
        return split_.compute_frozen(self.material, e_e_q)

    def compute_psi(self, kinematics: "Kinematics") -> tuple[FeArray, FeArray]:
        """Undegraded elastic energy densities ``(ψ⁺, ψ⁻)`` with ``ψ± = 1/2 σ± : ε``, shape (ne, nq)."""
        response = self._get_split_response(kinematics)
        return response.psip, response.psim

    def compute_sigma(
        self, kinematics: "Kinematics", d: _types.FloatArray
    ) -> FeArray.FeArrayALike:
        """Damaged stress ``σ = g(d)·σ⁺ + σ⁻`` for the nodal damage `d`, shape (ne, nq, 3 or 6)."""
        sigmap_e_q, sigmam_e_q = self._split_sigma(kinematics)
        g_e_q = self.get_degradation(kinematics, d)
        return g_e_q * sigmap_e_q + sigmam_e_q

    def compute_c(
        self, kinematics: "Kinematics", d: _types.FloatArray
    ) -> FeArray.FeArrayALike:
        """Damaged stiffness ``c = g(d)·cP + cM`` for the nodal damage `d`, shape (ne, nq, 3 or 6, 3 or 6)."""
        cP_e_q, cM_e_q = self._split_c(kinematics)
        g_e_q = self.get_degradation(kinematics, d)
        return g_e_q * cP_e_q + cM_e_q

    @property
    def __z_is_symmetry_axis(self) -> bool:
        """z is normal to a symmetry plane of C3: in-plane ε and εzz never shear the thickness."""
        C3 = self.__material.get_stiffness(3)
        shears = [INDEX["yz"], INDEX["xz"]]
        coupling = C3[..., shears, :][..., [*IDX[2], INDEX["zz"]]]
        return bool(np.all(np.abs(coupling) <= 1e-12 * np.abs(C3).max()))

    @property
    def has_sigma3d(self) -> bool:
        """σzz is defined: plane strain only for Bourdin, Miehe, Zhang (z a symmetry axis) and Stress (ν ≥ 0)."""
        material = self.__material
        if not material.is_plane_strain:
            return True
        if not material.has_sigma3d:
            return False
        if self.split == self.SplitType.ZHANG:
            return self.__z_is_symmetry_axis
        if self.split == self.SplitType.STRESS and isinstance(material, Isotropic):
            return bool(np.all(np.asarray(material.v) >= 0))
        return self.split in [self.SplitType.BOURDIN, self.SplitType.MIEHE]

    @property
    def has_epsilon3d(self) -> bool:
        """εzz is defined: plane stress only for Bourdin and Zhang (z a symmetry axis)."""
        if self.__material.is_plane_strain:
            return True
        if self.split == self.SplitType.ZHANG:
            return self.__z_is_symmetry_axis
        return self.split == self.SplitType.BOURDIN

    def compute_sigma_3d(
        self, kinematics: "Kinematics", d: _types.FloatArray
    ) -> FeArray:
        """Damaged stress (ne, nq, 6) in Kelvin-Mandel form, in-plane ``compute_sigma``; ``ValueError`` unless ``has_sigma3d``."""
        if not self.has_sigma3d:
            raise ValueError(f"The {self.split} split has no σzz under plane strain.")
        material = self.__material
        dim = kinematics.dim
        if dim == 3 or not material.is_plane_strain:
            return expand_vector(self.compute_sigma(kinematics, d), dim)

        g_e_q = self.get_degradation(kinematics, d)
        if self.split == self.SplitType.BOURDIN:
            return g_e_q * material.compute_sigma_3d(kinematics)

        sigma_e_q = self.compute_sigma(kinematics, d)
        ne, nq, num_strains = sigma_e_q.shape

        def degrade(x):
            return g_e_q * np.maximum(x, 0) + np.minimum(x, 0)

        if self.split == self.SplitType.ZHANG:
            sigma_zz = degrade(material.compute_sigma_3d(kinematics)[..., INDEX["zz"]])
        else:
            assert isinstance(material, Isotropic)
            lamb = FeArray.broadcast_coef(material.get_lambda(), ne, nq)
            if self.split == self.SplitType.MIEHE:
                epsilon_e_q = kinematics.compute_epsilon()
                sigma_zz = lamb * degrade(epsilon_e_q[..., 0] + epsilon_e_q[..., 1])
            else:  # Stress: g·ε⁺ + ε⁻, whose zz is 0 for ν ≥ 0
                S_e_q = FeArray.broadcast(
                    material.get_compliance(dim),
                    ne,
                    nq,
                    tensor_shape=(num_strains, num_strains),
                )
                epsilon_e_q = S_e_q @ sigma_e_q
                sigma_zz = lamb * (epsilon_e_q[..., 0] + epsilon_e_q[..., 1])

        sigma6_e_q = expand_vector(sigma_e_q, dim)
        sigma6_e_q[..., INDEX["zz"]] = sigma_zz
        return sigma6_e_q

    def compute_epsilon_3d(self, kinematics: "Kinematics") -> FeArray:
        """Strain (ne, nq, 6) in Kelvin-Mandel form; plane stress εzz elastic, independent of damage; ``ValueError`` unless ``has_epsilon3d``."""
        if not self.has_epsilon3d:
            raise ValueError(f"The {self.split} split has no εzz under plane stress.")
        if kinematics.dim == 2 and not self.__material.is_plane_strain:
            return self.__material.compute_epsilon_3d(kinematics)
        return kinematics.compute_epsilon_3d()

    def _split_sigma(
        self, kinematics: "Kinematics"
    ) -> tuple[FeArray.FeArrayALike, FeArray.FeArrayALike]:
        """Undegraded stresses ``(σ⁺, σ⁻)``, shape (ne, nq, 3 or 6)."""
        response = self._get_split_response(kinematics)
        return response.sp, response.sm

    def _split_c(
        self, kinematics: "Kinematics", verif=False
    ) -> tuple[FeArray.FeArrayALike, FeArray.FeArrayALike]:
        """Undegraded split stiffnesses ``(cP, cM)``, shape (ne, nq, 3 or 6, 3 or 6)."""
        response = self._get_split_response(kinematics)
        return response.cp, response.cm

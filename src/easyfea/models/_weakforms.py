# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Module containing the WeakForms class used to assemble arbitrary finite element matrices."""

from ..fem import _Field, BiLinearForm, LinearForm

from ._utils import _IModel


class WeakForms(_IModel):
    r"""Class responsible for computing the finite element matrices used in the system :math:`\Krm \, \mathrm{u} + \Crm \, \vrm + \Mrm \, \arm = \Frm`."""

    def __init__(
        self,
        field: _Field,
        compute_k: BiLinearForm,
        compute_c: BiLinearForm | None = None,
        compute_m: BiLinearForm | None = None,
        compute_f: LinearForm | None = None,
    ):
        r"""Creates a weak form manager responsible for computing the finite element matrices used in the system :math:`\Krm \, \mathrm{u} + \Crm \, \vrm + \Mrm \, \arm = \Frm`.

        Parameters
        ----------
        field : _Field
            Finite element field u
        compute_k : BiLinearForm
            Function used to build stiffness matrix K
        compute_c : BiLinearForm | None, optional
            Function used to build damping matrix C, by default None
        compute_m : BiLinearForm | None, optional
            Function used to build mass matrix M, by default None
        compute_f : LinearForm | None, optional
            Function used to build force vector F, by default None
        """

        self.__field = field

        self.__compute_k = compute_k
        self.__compute_c = compute_c
        self.__compute_m = compute_m
        self.__compute_f = compute_f

    @property
    def field(self) -> _Field:
        """Finite element field."""
        return self.__field

    @property
    def compute_k(self) -> BiLinearForm | None:
        r"""Function used to build stiffness matrix :math:`\Krm`."""
        return self.__compute_k

    @property
    def compute_c(self) -> BiLinearForm | None:
        r"""Function used to build stiffness matrix :math:`\Crm`."""
        return self.__compute_c

    @property
    def compute_m(self) -> BiLinearForm | None:
        r"""Function used to build stiffness matrix :math:`\Mrm`."""
        return self.__compute_m

    @property
    def compute_f(self) -> LinearForm | None:
        r"""Function used to build force vector :math:`\Frm`."""
        return self.__compute_f

    @property
    def dim(self) -> int:
        return self.__field.num_dofs_per_node

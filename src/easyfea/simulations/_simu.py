# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import os
from abc import ABC, abstractmethod
import inspect
import pickle
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime
from typing import Any, Callable, Iterator, overload
import numpy as np
from scipy import sparse
import textwrap

from ..__about__ import __version__

# utilities
from ..utilities import paths, terminal, Tic, _params, _types
from ..utilities._cache import (
    CACH_NAME,
    clear_cached_computed_values,
)
from ..utilities._observers import Event, Observable, _IObserver
from ..utilities import mpi

# fem
from ..fem import (
    ElemType,
    Mesh,
    load_mesh,
    _GroupElem,
    FeArray,
    Field,
    _FieldOnGroupElem,
    BoundaryCondition,
    LagrangeCondition,
    MatrixType,
)
from ..fem._function_space import _FunctionSpace
from ..fem.operators._utils import compute_einsum

# materials
from ..models import _IModel

# simu
from . import _iterations
from ._state import ROLES, Role, _SimuState, _as_field_names
from .problem._terms import (
    _MATRICES,
    Term,
    integrate_terms,
    _get_slot_blocks,
    _Contribution,
)
from .problem._dof_layout import DofLayout, _get_field_size
from .problem._problem import Problem
from .time_schemes import _TimeScheme, Elliptic, Parabolic, hyperbolic
from ..solvers import (
    SolverType,
    ResolType,
    Backend,
    NonlinearStrategy,
)
from ..solvers._backends import (
    CAN_USE_PYPARDISO,
    get_backend,
    _get_petsc,
    _has_petsc_package,
)


TrialValues = dict[str, _types.FloatArray]
"""Each field's trial value, in the role the time scheme solves for (``solves_for``: `u`, `v` or `a`): the solve's iterate for the solved fields, the committed value for the others."""


# ----------------------------------------------
# _Simu
# ----------------------------------------------
class _Simu(_IObserver, _params.Updatable, ABC):
    r"""
    The following classes inherit from the parent class _Simu:
        - ``simulations.mechanics.Elastic``
        - ``simulations.mechanics.Hyperelastic``
        - ``simulations.mechanics.IncompressibleHyperelastic``
        - ``simulations.mechanics.Inelastic``
        - ``simulations.mechanics.fracture.PhaseField``
        - ``simulations.mechanics.structural.Beam``
        - ``simulations.scalar.Heat``
        - ``simulations.Custom``

    To create new simulation classes, you can take inspiration from existing implementations.\n
    Make sure to follow this interface.\n
    The Heat class is relatively simple and can serve as a good starting point.\n
    See ``simulations/scalar/_heat.py`` for more details.

    To use the interface/inheritance, 3 methods and the abstract properties ``fields`` and ``dict_dofs_values_names`` need to be defined; a class attribute implements a property.

    Models:
    -------

        A simulation declares the models it owns as ``_params.ObservedParameter`` class attributes and assigns them before calling ``super().__init__``: the attribute names the model, the simulation observes it, and its parameters belong to the instance rather than to the class. ::

            class MySimulation(_Simu):

                heat_model = _params.ObservedParameter(models.scalar.Heat)

                def __init__(
                    self,
                    mesh,
                    heat_model,
                    folder="",
                    verbosity=False,
                    thickness=1.0,
                ):
                    self.heat_model = heat_model
                    super().__init__(mesh, folder, verbosity, thickness)

        ``str(simu)`` prints each model under its attribute name and the parameter walk follows each one, so ``simu.heat_model.k = ...`` marks the simulation outdated. A subclass may declare several models (a heat model and an elastic material sharing one thickness) or none (a Poisson problem). No single ``model`` attribute holds them all.

    Thickness:
    ----------

        The out-of-plane thickness is the simulation's, ``simu.thickness``: the value given to the constructor on a 2D mesh, 1.0 otherwise (ignored on a 1D or 3D mesh). ``integrate_terms`` scales every 2D contribution by it once, so a planar solid or heat simulation passes ``thickness`` to ``super().__init__`` and nothing else.

    General:
    --------

        - fields = (U,)

        The names of the fields the simulation solves for, the first being its default ``field``.

        - def get_field_components(self, field=None) -> list[str]:

        The components of each field, one per degree of freedom (dof) of a node: ``get_num_dofs_per_node`` is their number.

    Solve:
    ------

        - def get_list_term(self, x: TrialValues, field=None) -> list[Term]:

        These functions describe the matrix system :math:`\Krm \, \mathrm{u} + \Crm \, \vrm + \Mrm \, \arm = \Frm`, which `_Simu` then assembles.

    Iterations:
    -----------

        - dict_dofs_values_names = {U: ("displacement", "velocity", "accel")}

        The names of each field's dofs values in a saved iteration, by role: u, then v and a when the simulation has them. `save_iter` stores the roles the algorithm integrates (elliptic u, parabolic u and v, hyperbolic u, v and a), `set_iter` restores them, a role not saved as zero. The names are the keys of `_get_dict_results`.

        - def _compute_trial_internals(self) -> dict[_GroupElem, dict[str, FeArray]]:

        - _external_names

        Optional, none by default: the internal variables per group the current solution reaches, and the names of the external variables `set_external` accepts. `_commit_internal_and_external_states` makes the trial internal variables and the external variables set the committed ones of `_state` at the end of a converged `Solve`; `save_iter` stores the committed ones, `set_iter` restores copies.

    Results:
    --------

        - def get_results_at_nodes_and_elements(self, details=False) -> tuple[list[str], list[str]]:

        The results displayed in paraview.

        - def get_results_available(self) -> list[str]:

        - def _get_result(self, result: str, at_nodes=True) -> float | _types.FloatArray:

        Optional: by default the dof-field results — each name of ``dict_dofs_values_names`` the time scheme integrates, then ``<name>_norm`` and ``<role><component>`` (``ux``, ``vy``) when a node carries several dofs — and ``displacement_matrix``. A subclass extends them, ``[*super().get_results_available(), ...]``, and ends `_get_result` with ``return super()._get_result(result, at_nodes)``. `_get_result` reads the current state only: the base `get_result` checks the name and reads a past iteration inside `_iter_visit`.

        - def get_results_iter_summary(self) -> tuple[list[int], list[tuple[str, _types.FloatArray]]]:

        - def get_results_dict_energy(self) -> dict[str, float]:

        - def get_results_displacement_matrix(self) -> _types.FloatArray:

        Optional: no summary, no energy and a zero displacement by default.
    """

    __index_mesh: int
    __mesh: Mesh
    __list_results: list[_iterations.Entry]
    __state: _SimuState
    __dict_rank_meshes: dict[int, list[Mesh]]
    """By mesh index, every rank's mesh of a run saved over the ranks, read serially; never pickled."""
    __dict_problem: dict[tuple[str, ...], Problem] = {}
    """By fields, their `Problem`; replaced, never written in place."""
    _resolution: ResolType | None = None
    """overrides the resolution, R2 with Lagrange conditions else R1; for tests"""

    # ----------------------------------------------
    # Abstract method
    # ----------------------------------------------

    @property
    @abstractmethod
    def fields(self) -> tuple[str, ...]:
        """the names of the fields the simulation solves for, the first being its default; a library simulation declares them as a class attribute, so that they are known before any instance"""

    @property
    def field(self) -> str:
        """the name of the simulation's default field, the first of ``fields``"""
        return self.fields[0]

    @property
    @abstractmethod
    def dict_dofs_values_names(self) -> dict[str, tuple[str, ...]]:
        """each field's dofs values as named in a saved iteration, by role: u, then v and a when the simulation has them"""

    def _get_monolithic_problems(self) -> list[tuple[str, ...]]:
        """Problems solved as one system each, in solve order: one per field by default, several fields side by side ``[u | p]`` when their equations couple."""
        return [(field_name,) for field_name in self.fields]

    def __get_monolithic_field_names(
        self, field_name: str | tuple[str, ...] | None = None
    ) -> tuple[str, ...]:
        """The fields of the monolithic problem holding `field_name` (default the simulation's), or those given as a tuple."""
        if field_name is None:
            field_name = self.field
        problems = self._get_monolithic_problems()
        for field_names in problems:
            if field_name == field_names or field_name in field_names:
                return field_names
        raise ValueError(f"{field_name} is not a field of this simulation {problems}.")

    def __get_problem(self, field_name: str | tuple[str, ...] | None = None) -> Problem:
        """The `Problem` of the monolithic problem holding `field_name` (default the simulation's), or of exactly the fields given as a tuple; kept until the mesh changes or it gains or loses a nonlinear strategy."""
        field_names = (
            field_name
            if isinstance(field_name, tuple)
            else self.__get_monolithic_field_names(field_name)
        )
        is_nonlinear = field_names in self.__dict_strategy
        problem = self.__dict_problem.get(field_names)
        if problem is None or problem.is_nonlinear != is_nonlinear:
            if problem is not None:
                problem.free()
            problem = Problem(self, field_names, is_nonlinear)
            self.__dict_problem = {**self.__dict_problem, field_names: problem}
        return problem

    @abstractmethod
    def get_field_components(self, field: Field | str | None = None) -> list[str]:
        """The field's components at a node (``["x", "y"]``, ``["t"]``), one per dof of a node."""

    def get_num_dofs_per_node(self, field: Field | str | None = None) -> int:
        """Returns the number of degrees of freedom per node: one per component."""
        field_name = self._as_field_name(field)
        return len(self.get_field_components(field_name))

    @overload
    def _as_field_name(self, field: Field | str | None) -> str: ...

    @overload
    def _as_field_name(
        self, field: Field | str | tuple[str, ...] | None
    ) -> str | tuple[str, ...]: ...

    def _as_field_name(
        self, field: Field | str | tuple[str, ...] | None
    ) -> str | tuple[str, ...]:
        """The name of `field`, the default field's for None; a tuple of names as given. A `Field` must be the simulation's: one differing from `get_field(field.name)` raises `ValueError`."""
        if field is None:
            return self.field
        if isinstance(field, Field):
            expected = self.get_field(field.name)
            if field != expected:
                raise ValueError(
                    f"{field} is not this simulation's field: it solves for {expected}."
                )
            return field.name
        return field

    def get_field(self, field: Field | str | None = None) -> Field:
        """The field (the simulation's field by default): its components per node, and the order of the mesh's space for it (None when isoparametric)."""
        field_name = self._as_field_name(field)
        space = self._get_function_space(field_name)
        dim = self.mesh.dim
        is_isoparametric = all(
            space_group is mesh_group
            for mesh_group, space_group in zip(
                self.mesh.get_list_group_elem(dim), space.get_list_group_elem(dim)
            )
        )
        order = None if is_isoparametric else space.order
        return Field(
            field_name,
            self.get_num_dofs_per_node(field_name),
            order=order,
        )

    def _evaluate(
        self,
        function: Callable[[_FieldOnGroupElem], FeArray],
        field: Field | None = None,
        *,
        matrix_type: MatrixType = MatrixType.RIGI,
        return_mean_values: bool = True,
    ) -> _types.FloatArray:
        """Evaluate ``fn`` of a solved field at the quadrature points of every main-dimension group.

        ``fn`` takes the private field on a group elem, bound to the field's current
        solution, and returns a ``(ne, nq, ...)`` FeArray. Results are
        concatenated in the mesh groups' order: ``(ne, ...)`` averaged over the
        quadrature points, or ``(ne, nq, ...)`` with
        ``return_mean_values=False``. ``field`` defaults to the default problem
        type's field; ``matrix_type`` is the integration rule the field is
        sampled at.
        """
        if field is None:
            field = self.get_field()
        field_name = field.name
        dpn = self.get_num_dofs_per_node(field_name)
        space = self._get_function_space(field_name)
        # one value per node id, zero at the nodes carrying no dof
        dofs_values = space.get_node_values(self._get_u(field_name), dpn)
        values_e = [
            _FieldOnGroupElem(space_group, dpn, matrix_type).evaluate_at_elements(
                function, dofs_values, return_mean_values
            )
            for space_group in space.get_list_group_elem(self.mesh.dim)
        ]
        return np.concatenate(values_e, axis=0)

    def _evaluate_at_nodes(
        self,
        function: Callable[[_FieldOnGroupElem], FeArray],
        field: Field | None = None,
        *,
        matrix_type: MatrixType = MatrixType.RIGI,
    ) -> _types.FloatArray:
        """Evaluate ``fn`` of a solved field at the nodes: its element means, transferred by the mesh's ``get_node_values``.

        ``fn`` takes the private field on a group elem of
        :meth:`_evaluate`, which also takes
        ``matrix_type``; ``field`` defaults to the simulation's field.
        """
        values_e = self._evaluate(
            function,
            field,
            matrix_type=matrix_type,
            return_mean_values=True,
        )
        return self.mesh.get_node_values(values_e)

    def _get_function_space(self, field_name: str | None = None) -> _FunctionSpace:
        """Function space of the field, held by the mesh."""
        if field_name is None:
            field_name = self.field
        return self.mesh._get_function_space(field_name)

    def _get_list_group_elem(self, field_name: str | None = None) -> list[_GroupElem]:
        """Groups of elements of the field's function space (`self.field` by default)."""
        return self._get_function_space(field_name).get_list_group_elem()

    def _get_node_values(
        self,
        field_name: str | None = None,
        values: _types.FloatArray | None = None,
    ) -> _types.FloatArray:
        """`values` of the field (its current values by default) indexed by node id, the layout `Kinematics` reads."""
        if field_name is None:
            field_name = self.field
        if values is None:
            values = self._get_u(field_name)
        return self._get_function_space(field_name).get_node_values(
            values, self.get_num_dofs_per_node(field_name)
        )

    def compute_energy(
        self,
        slot: str,
        x: _types.FloatArray,
        field: Field | str | None = None,
        dofs: _types.IntArray | None = None,
    ) -> float:
        """The field's part of the energy `1/2 xᵀ X x`, X its block of `slot` (`"K"` strain, `"M"` kinetic), over its owned `dofs`; collective on `mesh.comm`."""
        field_name = self._as_field_name(field)
        if slot not in ("K", "C", "M"):
            raise ValueError(f"slot must be 'K', 'C' or 'M', not {slot!r}.")
        problem = self.__get_problem(field_name)
        field_slice = problem.dof_layout.slices[field_name]
        if dofs is None:
            dofs = self.get_dofs(field_name)
        # the other fields of the problem at zero: X x is the field's block times x
        x_problem = np.zeros(problem.dof_layout.num_dofs)
        x_problem[field_slice] = x
        fields = tuple(x_problem if s == slot else None for s in _MATRICES)
        product = problem.get_product(fields)[field_slice]
        energy = 0.5 * x[dofs] @ product[dofs]
        return mpi.reduce_sum(energy, self.mesh.comm)

    def __get_reaction(
        self, problem: Problem, field_name: str, slots: str | None
    ) -> tuple[_types.FloatArray, _types.BoolArray]:
        """The field's part of the internal force over the slots (default the scheme's), and its owned mask."""
        if problem.is_nonlinear:
            raise NotImplementedError
        if slots is None:
            roles = self.time_scheme.roles
            slots = "K" + "C" * ("v" in roles) + "M" * ("a" in roles)
        fields = tuple(
            self.__state.get_dofs_values(role, problem.field_names)
            if slot in slots
            else None
            for role, slot in zip(ROLES, _MATRICES)
        )
        reaction = problem.get_product(fields)
        is_owned = problem.dof_layout.get_owned_mask()
        reaction[~is_owned] = 0.0
        # a ghost row from its owner
        problem.system._scatter_forward(reaction, self.mesh.comm)
        field_slice = problem.dof_layout.slices[field_name]
        return reaction[field_slice], is_owned[field_slice]

    def compute_reaction(
        self,
        dofs: _types.IntArray | None = None,
        field: Field | str | None = None,
        slots: str | None = None,
    ) -> np.ndarray:
        """The field's part of the internal force `K u + C v + M a` at `dofs`, over the scheme's slots or the given `slots` (e.g. `"K"`), `F` not subtracted; under MPI the rank's rows."""
        field_name = self._as_field_name(field)
        problem = self.__get_problem(field_name)
        reaction, _ = self.__get_reaction(problem, field_name, slots)
        if dofs is None:
            return reaction
        return reaction[dofs]

    def compute_resultant(
        self,
        dofs: _types.IntArray,
        field: Field | str | None = None,
        slots: str | None = None,
    ) -> float:
        """Sum of the field's part of :meth:`compute_reaction` over `dofs`, each dof once over the ranks; collective on `mesh.comm`."""
        field_name = self._as_field_name(field)
        problem = self.__get_problem(field_name)
        reaction, is_owned = self.__get_reaction(problem, field_name, slots)
        dofs = np.asarray(dofs, dtype=int)
        resultant = float(np.sum(reaction[dofs[is_owned[dofs]]]))
        return mpi.reduce_sum(resultant, self.mesh.comm)

    def __get_solver_lb_ub(
        self, field_name: str | tuple[str, ...]
    ) -> tuple[_types.FloatArray, _types.FloatArray]:
        """:py:meth:`get_lb_ub` of each field of the problem, end to end."""
        bounds = [
            self.get_lb_ub(field_name) for field_name in _as_field_names(field_name)
        ]
        lb = np.concatenate([lb for lb, _ in bounds])
        ub = np.concatenate([ub for _, ub in bounds])
        return lb, ub

    @abstractmethod
    def get_list_term(
        self, x: TrialValues, field: Field | str | None = None
    ) -> list[Term]:
        r"""Returns the operator terms building this simulation's local matrix system at the trial solution `x` (the field's part on a coupled simulation).

        A simulation describes itself as a list rather than a group loop::

            def get_list_term(self, x, field=None):
                return [Term("K", operators.bilinear.grad_u_grad_v, coef=self.model.k)]

        Subclasses compose with ``super().get_list_term(x, field) + [...]``, the only way to extend assembly. Return ``[]`` when another problem's term fills this equation's rows.
        """
        return []

    # Iterations

    def save_iter(self, iter: dict[str, Any] | None = None) -> None:
        """Saves the current state as a new iteration, in memory or in `folder`, with the entries of `iter` (never mutated) as scalars; an array among them raises."""
        extras = {} if iter is None else iter
        arrays = [k for k, v in extras.items() if isinstance(v, np.ndarray)]
        assert not arrays, (
            f"save_iter stores no user arrays ({arrays}): declare them as the simulation's dof fields, internal or external variables"
        )
        state = self.__state
        saved = state.with_saved(
            self.dict_dofs_values_names, self.time_scheme.roles, self._external_names
        )
        scalars = {**extras, "index_mesh": self.__index_mesh, **state.dict_iter_record}
        comm = self.mesh.comm
        _iterations.append(
            self.__list_results,
            saved,
            scalars,
            self.folder,
            comm,
        )
        self.__is_mesh_saved = True

    def _get_dict_results(self, iter: int = -1) -> dict:
        """Return the iteration dict at index ``iter``, under flat keys (dof field names, ``internal/<elem_type>/<name>``, ``external/<name>``, scalars), loading from disk if pickled. Pure read — no mutation of simulation state (use :meth:`set_iter` for that); collective on a partitioned mesh."""
        return self.__get_results(*self.__read(iter))

    def _get_results_scalars(self, iter: int = -1) -> dict[str, Any]:
        """The scalars of the saved iteration `iter`, from memory; on rank 0 only under MPI."""
        return _iterations.get_scalars(self.__list_results, iter, None)

    def set_iter(self, iter: int = -1) -> dict:
        """Sets the simulation to the saved iteration `iter` (the last by default), dropping every problem's contributions, and returns its entries, as `_get_dict_results`; collective on a partitioned mesh."""
        saved, scalars = self.__read(iter)
        index_mesh = scalars["index_mesh"]
        if index_mesh != self.__index_mesh:
            self.__update_mesh(index_mesh)
            self.__index_mesh = index_mesh
        self.__is_mesh_saved = True
        record = {
            name: scalars.get(name, v)
            for name, v in self.__state.dict_iter_record.items()
        }
        self.__state = saved.with_restored(record)
        self.request_update()
        return self.__get_results(saved, scalars)

    def __get_results(
        self, saved: _SimuState, scalars: dict[str, Any]
    ) -> dict[str, Any]:
        """`saved` and `scalars` under the flat keys of `_get_dict_results`."""
        tuple_roles = tuple(saved.dict_dofs_values)
        return {
            **saved.get_results(self.dict_dofs_values_names, tuple_roles),
            **scalars,
        }

    def __read(self, iter: int) -> tuple[_SimuState, dict[str, Any]]:
        """A copy of the state saved at `iter`, on the rank's mesh of its index, and its scalars; assembled from every rank's when saved over the ranks and read serially."""
        entries = self.__list_results
        scalars = _iterations.get_scalars(entries, iter, self.mesh.comm)
        index = scalars["index_mesh"]
        mesh = self.__get_mesh(index)
        if mesh.is_partitioned or _iterations.get_ranks(entries, iter) is None:
            saved = _iterations.get_local(
                entries,
                iter,
                self.folder,
                mesh.comm,
                self.__get_sizes(mesh),
            )
        else:
            states = _iterations.get_rank_states(entries, iter, self.folder)
            rank_meshes = self.__get_rank_meshes(iter, index)
            saved = _SimuState.with_assembled(
                list(zip(states, rank_meshes)),
                mesh,
                self.__get_dict_num_dofs_per_node(),
            )
        return saved, scalars

    def __get_rank_meshes(self, iter: int, index: int) -> list[Mesh]:
        """Every rank's mesh of index `index`, over which the iteration `iter` was saved; read once."""
        if index not in self.__dict_rank_meshes:
            path = paths.join("Meshes", f"mesh{index}.pickle")
            rank_paths = _iterations.get_rank_paths(
                self.__list_results, iter, self.folder, path
            )
            self.__dict_rank_meshes[index] = [load_mesh(p) for p in rank_paths]
        return self.__dict_rank_meshes[index]

    def __get_dict_num_dofs_per_node(self) -> dict[str, int]:
        """The components per node of each field of the simulation."""
        return {
            field_name: self.get_num_dofs_per_node(field_name)
            for field_name in self.fields
        }

    def __get_sizes(self, mesh: Mesh) -> _iterations.Sizes:
        """The rows a saved state holds on `mesh`."""
        list_group_elem = mesh.get_list_group_elem(mesh.dim)
        list_space_group_elem = mesh._get_function_space(
            self.field
        ).get_list_group_elem(mesh.dim)
        return _iterations.Sizes(
            {
                field_name: mesh._get_function_space(field_name).num_nodes
                * self.get_num_dofs_per_node(field_name)
                for field_name in self.fields
            },
            {
                group_elem.elem_type: group_elem.num_elements
                for group_elem in (*list_group_elem, *list_space_group_elem)
            },
            mesh._get_function_space().num_nodes,
        )

    def __get_mesh(self, index: int) -> Mesh:
        """The mesh of index `index`, loaded from `folder` once saved, shared by the ranks as the current one."""
        if index == self.__index_mesh:
            return self.__mesh
        mesh = self.__list_mesh[index]
        if isinstance(mesh, str):
            mesh = load_mesh(paths.join(self.folder, mesh))
            mesh.is_partitioned = self.mesh.is_partitioned
        return mesh

    def __write_mesh(self) -> None:
        """Writes the current mesh to ``folder/Meshes/``, a rank's partition to ``folder/Rank{r}/Meshes/``, once per mesh index, where the iterations saved on it find it; nothing without a folder."""
        if self.folder == "" or not self.__list_mesh:
            return
        index = self.__index_mesh
        if isinstance(self.__list_mesh[index], str):
            return
        comm = self.mesh.comm
        root = "" if comm is None else f"Rank{comm.Get_rank()}"
        path = paths.join(root, "Meshes", f"mesh{index}.pickle")
        self.mesh._dump(paths.join(self.folder, path, mkdir=True))
        self.__list_mesh[index] = path

    @contextmanager
    def _iter_visit(self) -> Iterator[None]:
        """Binds every attribute back on exit, so that a `set_iter` inside only reads; exact as long as nothing is written in place. Runs with an empty problem set: those built inside are dropped unfreed, the live solvers never freed."""
        live = dict(self.__dict__)
        self.__dict_problem = {}
        try:
            yield
        finally:
            self.__dict__.clear()
            self.__dict__.update(live)

    # Results

    def get_results_available(self) -> list[str]:
        """Returns a list of available results in the simulation: the dof-field results and ``displacement_matrix``; a subclass extends it."""
        return [*self.__get_dof_results(), "displacement_matrix"]

    def __get_dof_results(self) -> dict[str, tuple[str, Role, str | None]]:
        """Each dof-field result → (field_name, role, component): component None for the field, ``"_norm"`` for its norm."""
        results: dict[str, tuple[str, Role, str | None]] = {}
        for field_name, names in self.dict_dofs_values_names.items():
            components = self.get_field_components(field_name)
            for role, name in zip(ROLES, names):
                if role not in self.time_scheme.roles:
                    continue
                results[name] = (field_name, role, None)
                if len(components) > 1:
                    results[f"{name}_norm"] = (field_name, role, "_norm")
                    for component in components:
                        results[
                            self._get_component_name(field_name, role, component)
                        ] = (field_name, role, component)
        return results

    def _get_component_name(self, field_name: str, role: Role, component: str) -> str:
        """Name of a component result: today's ``<role><component>`` (``ux``, ``vy``)."""
        return f"{role}{component}"

    def get_result(
        self, result: str, at_nodes: bool = True, iter: int | None = None
    ) -> _types.FloatArray | float:
        """Returns the result. Use get_results_available() to know the available results; at ``iter``, read with the simulation put back where it was.

        Examples
        --------
        For elastic simulation.

        >>> simu.get_results_available()   # list valid option strings

        Von Mises stress ():

        >>> svm = simu.get_result("Svm", at_nodes=False)  # shape (ne,)

        Node-interpolated von Mises stress:

        >>> svm = simu.get_result("Svm")  # shape (nn,)

        Result at a specific past iteration:

        >>> u5 = simu.get_result("displacement_norm", iter=5)
        """
        if iter is not None:
            with self._iter_visit():
                self.set_iter(iter)
                return self.get_result(result, at_nodes)

        available = self.get_results_available()
        if result not in available:
            raise ValueError(
                f"'{result}' is not a result of {type(self).__name__}: {available}."
            )

        return self._get_result(result, at_nodes)

    def _get_result(
        self, result: str, at_nodes: bool = True
    ) -> _types.FloatArray | float:
        """The available `result` of the current state, at nodes or elements: here the dof-field results and ``displacement_matrix``, a subclass handling its own first."""
        dof_results = self.__get_dof_results()
        if result == "displacement_matrix":
            values = self.get_results_displacement_matrix()
        elif result in dof_results:
            field_name, role, component = dof_results[result]
            components = self.get_field_components(field_name)
            values = self._get_function_space(field_name).get_mesh_values(
                self.__state.get_dofs_values(role, field_name),
                len(components),
            )
            if component is None:
                values = values.ravel()
            elif component == "_norm":
                values = np.linalg.norm(values, axis=1)
            else:
                values = values[:, components.index(component)]
        else:
            raise NotImplementedError(
                f"{type(self).__name__} lists '{result}' but does not compute it."
            )
        return self._get_results_from_nodes(values, at_nodes)

    def get_results_iter_summary(
        self,
    ) -> tuple[list[int], list[tuple[str, _types.FloatArray]]]:
        """Returns the values to be displayed in plot_iter_summary, none by default."""
        return [], []

    def get_results_dict_energy(self) -> dict[str, float]:
        """Returns a dictionary containing the names and values of the calculated energies, none by default."""
        return {}

    def get_results_displacement_matrix(self) -> _types.FloatArray:
        """Returns displacements as a matrix [dx, dy, dz] (nn,3), zero by default."""
        nn = self.mesh.num_nodes
        return np.zeros((nn, 3))

    @abstractmethod
    def get_results_at_nodes_and_elements(
        self, details=False
    ) -> tuple[list[str], list[str]]:
        """The results exported at nodes and at elements (paraview, gmsh): two lists of result names."""

    # ----------------------------------------------
    # core functions
    # ----------------------------------------------

    def _check_dofs(self, field_name: str, components: list) -> None:
        """Checks whether the specified components are available for the problem."""
        dofs = self.get_field_components(field_name)
        for d in components:
            assert d in dofs, f"{d} is not in {dofs}"

    def __check_field_name(self, field_name: str) -> None:
        """Checks whether this type of problem is available through the simulation."""
        assert field_name in self.fields, (
            f"This type of problem is not available in this simulation ({self.fields})"
        )

    def __str__(self) -> str:
        """Returns a string representation of the simulation; "" off rank 0. Collective on a partitioned mesh, whose summary sums over the ranks: every rank must call it."""

        mesh_text = str(self.mesh)  # type: ignore
        if mpi.RANK != 0:
            return ""

        text = terminal.print_section("Mesh", False)
        text += "\n" + mesh_text

        for name, value in vars(self).items():
            if isinstance(value, _IModel):
                text += terminal.print_section(name, False)
                text += "\n" + str(value)

        text += "\n\nsolver:"

        if self.solver == SolverType.PETSC:
            problems = self._get_monolithic_problems()
            for field_names in problems:
                ksp_type, pc_type, solver_type = self._get_solver_petsc4py_options(
                    field_names
                )
                if len(field_names) > 1 or len(problems) > 1:
                    names = ", ".join(field_names)
                    text += f"\n({names}) {ksp_type}, {pc_type}, {solver_type}"
                else:
                    text += f" {ksp_type}, {pc_type}, {solver_type}"
        else:
            text += str(self.solver)

        results = self.get_results_iteration_summary()
        if results and not self.is_gathered:
            warning = "Warning: values of rank 0's partition, ghosts included. For the whole mesh: simu._gather() or Save(..., gather=True)."
            results = warning + "\n" + textwrap.dedent(results)

        # a section left unspecified by the simulation is dropped
        for title, summary in (
            ("Boundary Conditions", self.get_results_bc_summary()),
            ("Results", results),
        ):
            if summary:
                text += terminal.print_section(title, False)
                text += "\n" + textwrap.dedent(summary)

        text += terminal.print_section("TicTac", False)

        if Tic.get_n_tic() > 0:
            text += Tic.get_summary(False)

        return text

    def __init__(
        self,
        mesh: Mesh,
        folder: str = "",
        verbosity: bool = True,
        thickness: float = 1.0,
    ):
        """Creates a simulation.

        Parameters
        ----------
        mesh : Mesh
            The mesh used.
        folder: str, optional
            save folder, by default "".
        verbosity : bool, optional
            If True, the simulation can write in the terminal. Defaults to True.
        thickness : float, optional
            out-of-plane thickness (strictly positive) the integrals are multiplied by on a 2D mesh, ignored otherwise, by default 1.0.
        """

        if verbosity:
            terminal.print_section("Simulation")

        self._thickness = thickness

        self.__last_index_mesh: int = -1
        """Current mesh index in self.__list_mesh"""
        self.__list_mesh: list[str | Mesh] = []
        """Each mesh index's mesh, or its file in `folder` once written."""

        self.folder = folder

        self.__list_results = []
        """Saved iterations, see :data:`_iterations.Entry`."""
        self.__state = _SimuState.create_initial({}, {})
        self.__dict_rank_meshes = {}

        self.mesh = mesh

        self.rho = 1.0

        self._verbosity: bool = verbosity
        """The simulation can write in the terminal"""

        self.__time_scheme: _TimeScheme = Elliptic()

        self.__dict_strategy: dict[tuple[str, ...], NonlinearStrategy] = {}
        """Nonlinear strategy of each nonlinear monolithic problem; one absent is linear."""

        # Solver used
        self.__dict_solver: dict[tuple[str, ...], SolverType] = {}
        """Solver of a monolithic problem overriding `solver`; kept across mesh changes."""
        if mpi.SIZE > 1:
            if _get_petsc() is None:
                raise ModuleNotFoundError(
                    "You must install petsc4py in order to run a simulation in parallel."
                )
            self.solver = SolverType.PETSC
        elif CAN_USE_PYPARDISO:
            self.solver = SolverType.PYPARDISO
        elif _get_petsc() is not None:
            self.solver = SolverType.PETSC
        else:
            self.solver = SolverType.SCIPY

        # petsc4py options; unset fields get their defaults on first read.
        self.__dict_solver_petsc4py_options: dict[
            tuple[str, ...], tuple[str, str, str]
        ] = {}

        self.reset_bc()

        # simulation will look for mesh modifications
        mesh._add_observer(self)

    rho = _params.PositiveParameter()
    """mass density"""

    def __get_mass_moments(self) -> _types.FloatArray:
        """Mass, then its first moment along x, y, z. Collective on `mesh.comm`."""
        moments = self.mesh._sum_on_owned_elements_e(
            [
                group_elem._get_moments(self.rho)
                for group_elem in self.mesh.get_list_group_elem()
            ]
        )
        return moments * self.thickness

    @property
    def mass(self) -> float | None:
        """Mass of the simulated body. Collective on `mesh.comm`."""
        if self.mesh.dim == 1:
            return None
        return float(self.__get_mass_moments()[0])

    @property
    def center(self) -> _types.FloatArray | None:
        """Center of mass / barycenter / inertia center. Collective on `mesh.comm`."""

        if self.mesh.dim == 1:
            return None

        moments = self.__get_mass_moments()
        return moments[1:] / moments[0]

    # ----------------------------------------------
    # Solutions
    # ----------------------------------------------

    @property
    def folder(self) -> str:
        return self.__folder

    @folder.setter
    def folder(self, value: str) -> None:
        assert isinstance(value, str)
        if value != "" and not paths.exists(value):
            os.makedirs(value, exist_ok=True)
        self.__folder = value
        self.__write_mesh()

    @property
    def num_iterations(self) -> int:
        """Number of saved iterations."""
        return len(self.__list_results)

    def _get_sampled_iterations(
        self, num_samples: int | None = None
    ) -> _types.IntArray:
        """The saved iterations to show or export: at most `num_samples`, evenly spread, the first and last included; every one when None."""
        num_iterations = self.num_iterations
        if num_samples is None:
            num_samples = num_iterations
        return _iterations.get_sampled(num_iterations, num_samples)

    def _get_u(self, field_names: str | tuple[str, ...]) -> _types.FloatArray:
        """A copy of the dof values of `field_names`, end to end."""
        return self.__state.get_dofs_values("u", field_names)

    def _get_v(self, field_names: str | tuple[str, ...]) -> _types.FloatArray:
        """A copy of the speeds of `field_names`, end to end."""
        return self.__state.get_dofs_values("v", field_names)

    def _get_a(self, field_names: str | tuple[str, ...]) -> _types.FloatArray:
        """A copy of the accelerations of `field_names`, end to end."""
        return self.__state.get_dofs_values("a", field_names)

    def _get_committed_load(
        self, field_names: str | tuple[str, ...]
    ) -> _types.FloatArray | None:
        """The external load the dof values of `field_names` were solved under, end to end; None if one is unknown (no step yet, or its values set since)."""
        return self.__state.get_solved_load(field_names)

    # This method is overloaded in PhaseFieldSimu
    def get_lb_ub(
        self, field: Field | str
    ) -> tuple[_types.FloatArray, _types.FloatArray]:
        """Returns the lower bound and upper bound."""
        return np.array([]), np.array([])

    # Properties
    @property
    def time_scheme(self) -> _TimeScheme:
        """The time scheme solves use, set by the `Solver_Set_*_Algorithm` methods."""
        return self.__time_scheme

    @property
    def in_dim(self) -> int:
        list_dpn = [
            min(self.get_num_dofs_per_node(field_name), 3) for field_name in self.fields
        ]
        in_dim = np.max([self.mesh.in_dim, *list_dpn])
        return in_dim

    @property
    def mesh(self) -> Mesh:
        """simulation's mesh. Edited in place (`translate`, `coord`) once an iteration is saved on it, it becomes a new mesh index when `folder` is set, the saved iterations keeping the geometry they were saved on; without a folder, they see the edit."""
        return self.__mesh

    @mesh.setter
    def mesh(self, mesh: Mesh):
        if isinstance(mesh, Mesh):
            # For all old meshes, delete the matrices
            list_mesh: list[Mesh] = self.__list_mesh
            [m._reset_matrix() for m in list_mesh if isinstance(m, Mesh)]  # type: ignore [func-returns-value]

            # set mesh
            self.__last_index_mesh += 1
            self.__index_mesh = self.__last_index_mesh
            self.__list_mesh.append(mesh)
            self.__mesh = mesh
            self.__is_mesh_saved = False

            self.__forget_mesh()
            mesh._add_observer(self)

            self.reset_bc()
            sizes = {
                field_name: _get_field_size(self, field_name)
                for field_name in self.fields
            }
            self.__state = _SimuState.create_initial(
                sizes, self.__state.dict_iter_record
            )
            self.__write_mesh()

    @property
    def num_meshes(self) -> int:
        return len(self.__list_mesh)

    @property
    def is_gathered(self) -> bool:
        """Whether the simulation holds the complete global mesh."""
        return not self.mesh.is_partitioned

    def _gather(self):
        """Gives rank 0 the whole mesh and the current state placed by global id: u, v, a of each field, the internal and nodal external variables, the heterogeneous parameters and the iterations kept in memory; rank 0 becomes a serial simulation, the other ranks keep their partition. Collective."""
        # rank 0 already whole: every rank leaves together
        if mpi.SIZE == 1 or mpi.bcast(self.is_gathered, mpi.COMM):
            return

        # rank 0 turns serial: its solvers on the world comm are freed while every rank is here
        self.__free_solvers()

        comm = self.mesh.comm
        self.__assemble(lambda get: mpi.gather(get(self), comm))

    def _assemble_ranks(self, simus: list["_Simu"]) -> None:
        """Turns this simulation whole from `simus`, every rank's of a run saved over the ranks, itself rank 0's."""
        self.__assemble(lambda get: [get(simu) for simu in simus])

    def __assemble(
        self, collect: Callable[[Callable[["_Simu"], Any]], list | None]
    ) -> None:
        """Turns the simulation whole, serial, from every rank's: `collect(get)` lists `get(simu)` of every rank's simulation on rank 0, None on the others, which keep their partition. One item at a time, collective as `collect` is."""
        list_rank_items = [
            collect(lambda simu: simu.__get_mesh_item(i))
            for i in range(self.num_meshes)
        ]
        states = collect(lambda simu: simu.__state)
        parameters = collect(lambda simu: simu.__get_element_parameters())
        if states is not None and parameters is not None:
            self.__dict_rank_meshes = {
                i: [self.__load_mesh_of_item(item) for item in rank_items]
                for i, rank_items in enumerate(list_rank_items)
                if rank_items is not None
            }
            for i, rank_meshes in self.__dict_rank_meshes.items():
                parts = [mesh._get_owned_part() for mesh in rank_meshes]
                mesh = Mesh._get_assembled(parts, self.mesh.verbosity)
                mesh._reset_matrix()
                self.__list_mesh[i] = mesh
            self.__mesh = self.__list_mesh[self.__index_mesh]
            self.reset_bc()
            self.__forget_mesh()

            rank_meshes = self.__dict_rank_meshes[self.__index_mesh]
            placed = _SimuState.with_assembled(
                list(zip(states, rank_meshes)),
                self.mesh,
                self.__get_dict_num_dofs_per_node(),
            )
            self.__state = replace(
                placed.with_restored(self.__state.dict_iter_record),
                dict_next_externals=placed.dict_next_externals,
            )
            self.request_update()

            for p, (owner, name) in enumerate(self.__get_parameters()):
                values = [rank_values[p] for rank_values in parameters]
                if all(value is not None for value in values):
                    value = _Simu.__place_per_element(values, rank_meshes, self.mesh)
                    setattr(owner, name, value)

        # one by one, each a message of its own
        entries = self.__list_results
        for index in _iterations.get_memory_indices(entries):
            states = collect(
                lambda simu: _iterations.get_memory(simu.__list_results, index)
            )
            if states is not None:
                index_mesh = _iterations.get_scalars(entries, index, None)["index_mesh"]
                rank_meshes = self.__dict_rank_meshes[index_mesh]
                whole = _SimuState.with_assembled(
                    list(zip(states, rank_meshes)),
                    self.__get_mesh(index_mesh),
                    self.__get_dict_num_dofs_per_node(),
                )
                _iterations.set_whole(entries, index, whole)

    def __get_mesh_item(self, index: int) -> "str | tuple":
        """The mesh of index `index`: its file in `folder` once written, else its data (`Mesh._get_data`)."""
        item = self.__list_mesh[index]
        return item if isinstance(item, str) else item._get_data()

    def __load_mesh_of_item(self, item: "str | tuple") -> Mesh:
        """The mesh `__get_mesh_item` gave, detached."""
        if isinstance(item, str):
            return load_mesh(paths.join(self.folder, item))
        return Mesh._from_data(item)

    def __get_element_parameters(self) -> list[np.ndarray | None]:
        """Each parameter's value when one per element of the mesh, None otherwise; raises on one per node."""
        mesh = self.mesh
        values: list[np.ndarray | None] = []
        for owner, name in self.__get_parameters():
            value = vars(owner)[name]
            if np.ndim(value) > 0 and len(value) == mesh.num_elements:
                values.append(np.asarray(value))
            elif np.ndim(value) > 0 and len(value) == mesh.num_nodes:
                raise NotImplementedError(
                    f"{type(owner).__name__}.{name} has one value per node: _gather places per-element parameters only."
                )
            else:
                values.append(None)
        return values

    def __get_parameters(self) -> list[tuple[object, str]]:
        """The parameters of the simulation and of every model it reaches through attributes, as (owner, name)."""
        owners: list[object] = [self]
        for owner in owners:
            for value in vars(owner).values():
                if isinstance(value, _IModel) and all(value is not o for o in owners):
                    owners.append(value)
        parameters: list[tuple[object, str]] = []
        for owner in owners:
            for name in vars(owner):
                attribute = inspect.getattr_static(type(owner), name, None)
                if isinstance(attribute, _params.ObservedParameter):
                    continue
                if isinstance(attribute, _params._Parameter):
                    parameters.append((owner, name))
        return parameters

    _thickness: float = _params.StrictlyPositiveScalarParameter()

    @property
    def thickness(self) -> float:
        """Out-of-plane thickness the integrals are multiplied by: the given value on a 2D mesh, 1.0 otherwise (ignored on a 1D or 3D mesh). Operators integrate over the element's own dimension, so every 2D contribution is scaled by this once, in :func:`~easyfea.simulations.problem._terms.integrate_terms`."""
        return self._thickness if self.mesh.dim == 2 else 1.0

    @thickness.setter
    def thickness(self, value: float) -> None:
        self._thickness = value

    def __update_mesh(self, index: int) -> None:
        """Updates the mesh for the specified iteration.

        Parameters
        ----------
        index : int
            The mesh index in self.__list_mesh.
        """

        mesh = self.__get_mesh(index)
        mesh._add_observer(self)

        self.__mesh = mesh
        self.__forget_mesh()

    def _update(self, observable: Observable, event: Event) -> None:
        if event is Event.MODEL_MODIFIED:
            self.request_update()
        elif event is Event.MESH_MODIFIED:
            self.__forget_mesh()
            if observable is self.__mesh:
                self.__fork_mesh()
        else:
            self._raise_unhandled(event)

    def __fork_mesh(self) -> None:
        """After an edit of the current mesh, written to `folder`: a new mesh index if an iteration is saved on its index, whose file keeps the geometry before the edit, else the file rewritten; the state carried over."""
        if self.folder == "":
            return
        if self.__is_mesh_saved:
            self.__last_index_mesh += 1
            self.__index_mesh = self.__last_index_mesh
            self.__list_mesh.append(self.__mesh)
            self.__is_mesh_saved = False
        else:
            self.__list_mesh[self.__index_mesh] = self.__mesh
        self.__write_mesh()

    def __free_solvers(
        self, list_field_names: list[tuple[str, ...]] | None = None
    ) -> None:
        """Destroys the solvers kept by the systems of `list_field_names`, every one by default. Collective."""
        for problem in self.__dict_problem.values():
            if list_field_names is None or problem.field_names in list_field_names:
                problem.free()

    def __forget_mesh(self) -> None:
        """Forgets what the mesh's connectivity built: the cached values and every `Problem`, its solver freed. Never in `request_update`, which fires on every Newton iteration. Collective."""
        clear_cached_computed_values(self)
        self.__free_solvers()
        self.__dict_problem = {}

    def request_update(
        self, field: Field | str | tuple[str, ...] | None = None
    ) -> None:
        """Drops the contributions of every problem sharing a field with `field`, of every problem by default: its next reader rebuilds them."""
        field_name = None if field is None else self._as_field_name(field)
        field_names = None
        if field_name is not None:
            field_names = set(_as_field_names(field_name))
        for problem in self.__dict_problem.values():
            if field_names is None or not field_names.isdisjoint(problem.field_names):
                problem.request_update()

    @property
    def needs_update(self) -> bool:
        """Whether the contributions of a problem of the simulation are stale."""
        problems = [self.__dict_problem.get(f) for f in self._get_monolithic_problems()]
        return any(problem is None or problem.needs_update for problem in problems)

    # ----------------------------------------------
    # Solver
    # ----------------------------------------------

    def _get_list_contribution(
        self, field_names: tuple[str, ...], x: TrialValues
    ) -> list[_Contribution]:
        """The contributions of every field's terms at `x`; raises on a block coupling to a field outside `field_names`, or on one no term fills."""
        assembled = ", ".join(field_names)

        tic = Tic()

        terms = {
            field_name: self.get_list_term(x, field_name) for field_name in field_names
        }
        filled = set()
        for _, slot, rows, cols in _get_slot_blocks(terms):
            if slot in _MATRICES and cols not in field_names:
                raise ValueError(
                    f"{rows}'s equation couples to {cols}: assemble ({assembled}, {cols})."
                )
            if rows not in field_names:
                raise ValueError(
                    f"A term fills {rows}'s equation: assemble ({assembled}, {rows})."
                )
            filled.add(rows)
        for field_name in field_names:
            if field_name not in filled:
                raise ValueError(
                    f"No term fills {field_name}'s equation: assemble ({', '.join(self.__get_monolithic_field_names(field_name))})."
                )

        list_contribution: list[_Contribution] = []
        for field_name in field_names:
            list_contribution += integrate_terms(self, terms[field_name], field_name)

        tic.tac("Matrix", f"Contributions ({assembled}).", self._verbosity)

        return list_contribution

    def __as_field_names_of_one_problem(
        self, fields: tuple[Field | str, ...], method: str, first: str = ""
    ) -> tuple[str, ...]:
        """The names of `fields`, given one by one to `method`, each once, all solved in one problem."""
        for field in fields:
            if isinstance(field, tuple):
                names = ", ".join(map(str, field))
                raise TypeError(
                    f"{method} takes the fields one by one: write {method}({first}{names})."
                )
        field_names = tuple(self._as_field_name(field) for field in fields)
        if len(set(field_names)) < len(field_names):
            raise ValueError(f"A field is given twice in {field_names}.")
        if field_names:
            problem = self.__get_monolithic_field_names(field_names[0])
            list_other_names = [name for name in field_names if name not in problem]
            if list_other_names:
                raise ValueError(
                    f"{', '.join(list_other_names)} and {', '.join(problem)} are solved in two problems: pass them one problem at a time."
                )
        return field_names

    def assemble(
        self, *fields: Field | str
    ) -> tuple[
        sparse.csr_matrix, sparse.csr_matrix, sparse.csr_matrix, _types.FloatArray
    ]:
        r"""K, C, M (csr, one pattern) and F (1-D, the terms' load) of :math:`\Krm \, \mathrm{u} + \Crm \, \vrm + \Mrm \, \arm = \Frm`, no Lagrange rows; built on each call, never read by a solve.

        No field: the default problem. Fields of one problem: their block, e.g. ``assemble(U)`` gives K_uu, C_uu, M_uu, F_u with p present; a block of the coupled system, not a system of its own."""
        field_names = self.__as_field_names_of_one_problem(fields, "assemble")
        problem = self.__get_problem(field_names[0] if field_names else None)

        assembly = problem.assembly
        list_contribution = problem.get_contributions()
        K, C, M = (assembly.get_operator(list_contribution, slot) for slot in _MATRICES)
        F = assembly.get_load(list_contribution)
        if not field_names or field_names == problem.field_names:
            return K, C, M, F
        slices = problem.dof_layout.slices
        dofs = np.concatenate(
            [np.arange(slices[name].start, slices[name].stop) for name in field_names]
        )
        return (
            K[dofs][:, dofs],
            C[dofs][:, dofs],
            M[dofs][:, dofs],
            F[dofs],
        )

    @property
    def solver(self) -> str:
        """Solver used to solve the simulation."""
        return self.__solver

    @solver.setter
    def solver(self, value: str):
        solvers = list(SolverType)
        if value not in solvers:
            terminal.print_error(
                f"The solver {value} cannot be used. The solver must be in {solvers}"
            )
        else:
            self.__check_distributed(value)
            self.__solver = value
            self.__free_solvers(
                [
                    problem.field_names
                    for problem in self.__dict_problem.values()
                    if self.__get_solver(problem.field_names) != SolverType.PETSC
                ]
            )

    def _set_solver(
        self,
        solver_type: SolverType | None,
        field_name: str | tuple[str, ...],
    ) -> None:
        """Sets the solver of one monolithic problem, `None` = back to `solver`; frees its kept PETSc solver on leaving petsc."""
        field_names = _as_field_names(field_name)
        if solver_type is None:
            self.__dict_solver.pop(field_names, None)
        else:
            self.__check_distributed(solver_type)
            self.__dict_solver[field_names] = SolverType(solver_type)
        if self.__get_solver(field_names) != SolverType.PETSC:
            self.__free_solvers([field_names])

    @staticmethod
    def __check_distributed(solver_type: str) -> None:
        if mpi.SIZE > 1 and solver_type != SolverType.PETSC:
            raise ValueError(
                f"Only petsc solves a system distributed over the ranks, not {solver_type}."
            )

    def __get_solver(self, field_name: str | tuple[str, ...]) -> SolverType:
        """Solver of one monolithic problem: its own, else `solver`."""
        return SolverType(
            self.__dict_solver.get(_as_field_names(field_name), self.solver)
        )

    def __getstate__(self) -> dict:
        # PETSc objects do not pickle, and a problem is bound to its simulation: a copy rebuilds its own; computed values and rank meshes are rebuilt on demand
        state = {
            **self.__dict__,
            "_Simu__dict_problem": {},
            "_Simu__dict_rank_meshes": {},
        }
        state.pop(CACH_NAME, None)
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        # the pickled mesh and models carry no observers
        self.__mesh._add_observer(self)
        for name in vars(self):
            attribute = inspect.getattr_static(type(self), name, None)
            if isinstance(attribute, _params.ObservedParameter):
                getattr(self, name)._add_observer(self)

    def _set_solver_time_scheme(self, time_scheme: _TimeScheme) -> None:
        """Sets the time scheme of the next solves, any `_TimeScheme`."""
        if not isinstance(time_scheme, _TimeScheme):
            raise TypeError(f"{time_scheme!r} is not a _TimeScheme.")
        if self.is_nonlinear:
            self.__check_solves_for_u(time_scheme)
        self.__time_scheme = time_scheme

    @staticmethod
    def __check_solves_for_u(time_scheme: _TimeScheme) -> None:
        """Asserts `time_scheme` solves for u, as a nonlinear strategy needs."""
        assert time_scheme.solves_for == "u", (
            f"{type(time_scheme).__name__} solves for {time_scheme.solves_for}: only for linear simulations."
        )

    def set_solver_elliptic_algorithm(self) -> None:
        r"""Sets the algorithm's resolution properties for an elliptic problem.

        Used to solve :math:`\Krm \, \mathrm{u} = \Frm`.

        Examples
        --------
        >>> simu.set_solver_elliptic_algorithm()
        >>> u = simu.solve()
        """
        self._set_solver_time_scheme(Elliptic())

    def set_solver_parabolic_algorithm(self, dt: float, alpha=1 / 2) -> None:
        r"""Sets the algorithm's resolution properties for a parabolic problem.

        Used to solve :math:`\Krm \, u^{n+1} + \Crm \, \vrm^{n+1} = F^{n+1}` with:

        :math:`\mathrm{u}^{n+1} = \mathrm{u}^n + \dt \, \vrm^{n+\alpha}`

        Parameters
        ----------
        dt : float
            The time increment.

        alpha : float, optional
            The alpha criterion in ]0, 1], by default 1/2\n
            - 1 -> Backward Euler
            - 1/2 -> midpoint

        Examples
        --------
        Transient heat equation with Crank-Nicolson (α=0.5):

        >>> simu.set_solver_parabolic_algorithm(dt=0.01, alpha=0.5)
        >>> simu.add_dirichlet(nodes, [100.0], ["t"])
        >>> for t in times:
        ...     simu.solve()
        ...     simu.save_iter()
        """
        self._set_solver_time_scheme(Parabolic(dt, alpha))

    def set_solver_hyperbolic_algorithm(
        self,
        dt: float,
        scheme: type[hyperbolic._Hyperbolic] = hyperbolic.Newmark,
        **params: float,
    ) -> None:
        r"""Sets the algorithm's resolution properties for a Hyperbolic problem.

        Used to solve :math:`\Krm \, \mathrm{u} + \Crm \, \vrm + \Mrm \, \arm = \Frm`.

        Parameters
        ----------
        dt : float
            The time increment.
        scheme : type[hyperbolic._Hyperbolic], optional
            A scheme of `time_schemes.hyperbolic`, by default `Newmark`.
        **params
            The scheme's parameters, e.g. `beta`, `gamma` of `Newmark` or `alpha` of `HHT`.

        Examples
        --------
        Newmark average acceleration (unconditionally stable, default):

        >>> simu.set_solver_hyperbolic_algorithm(dt=0.001)  # beta=0.25, gamma=0.5
        >>> simu.solve()

        HHT-α (Hilber-Hughes-Taylor, numerical damping with α=1/6, β and γ derived from α):

        >>> from easyfea.simulations import time_schemes
        >>> simu.set_solver_hyperbolic_algorithm(0.001, time_schemes.hyperbolic.HHT, alpha=1 / 6)

        Midpoint rule (second-order, unconditionally stable):

        >>> simu.set_solver_hyperbolic_algorithm(0.001, time_schemes.hyperbolic.Midpoint)
        """
        if not (
            isinstance(scheme, type) and issubclass(scheme, hyperbolic._Hyperbolic)
        ):
            raise TypeError(
                f"scheme must be a time_schemes.hyperbolic one, not {scheme}."
            )
        self._set_solver_time_scheme(scheme(dt, **params))

    def _get_trial_fields_at_t(
        self, field_name: str | None = None, x: TrialValues | None = None
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
        r"""The simulation's wrapper around :meth:`time_scheme.evaluate_t <easyfea.simulations.time_schemes._TimeScheme.evaluate_t>`: :math:`(\mathrm{u}_t, \vrm_t, \arm_t)` of `field_name`.

        Of the trial solution `x` (default the committed one), evaluated at the time scheme's own evaluation point, as node values (the layout `Kinematics` reads); None for a role the scheme does not integrate."""

        if field_name is None:
            field_name = self.field
        if x is None:
            x = self._get_committed_trial_values()

        state = self.__state
        u_t, v_t, a_t = self.time_scheme.evaluate_t(
            x[field_name],
            *(state.get_dofs_values(role, field_name) for role in ROLES),
        )
        return (
            self._get_node_values(field_name, u_t),
            None if v_t is None else self._get_node_values(field_name, v_t),
            None if a_t is None else self._get_node_values(field_name, a_t),
        )

    def _get_committed_trial_values(self) -> TrialValues:
        """Each field's committed value in the role the time scheme solves for: `u_n`, `v_n` or `a_n`."""
        return {
            field_name: self._get_committed_unknown(field_name)
            for field_name in self.fields
        }

    def set_solver_nonlinear_strategy(
        self,
        strategy: NonlinearStrategy | None,
        *fields: Field | str,
    ) -> None:
        """Solves the problem of `fields` (default every problem) with `strategy`, e.g. :class:`solvers.Newton`; `None` = linear again. The fields are exactly one problem: on `IncompressibleHyperelastic`, pass U, P."""
        field_names = self.__as_field_names_of_one_problem(
            fields, "set_solver_nonlinear_strategy", first="strategy, "
        )
        if strategy is not None:
            if not callable(strategy):
                raise TypeError(f"{strategy!r} is not a nonlinear strategy.")
            self.__check_solves_for_u(self.time_scheme)
        list_field_names = self._get_monolithic_problems()
        if field_names:
            problem = self.__get_monolithic_field_names(field_names[0])
            list_missing_names = [name for name in problem if name not in field_names]
            if list_missing_names:
                raise ValueError(
                    f"{', '.join(field_names)} is solved with {', '.join(list_missing_names)}: pass {', '.join(problem)}."
                )
            list_field_names = [problem]
        dict_strategy = {
            k: v for k, v in self.__dict_strategy.items() if k not in list_field_names
        }
        if strategy is not None:
            dict_strategy.update(dict.fromkeys(list_field_names, strategy))
            self._iter_record(
                num_newton_iterations=None, time_iter=None, list_residual_norms=None
            )
        self.__dict_strategy = dict_strategy

    def _get_solver_nonlinear_strategy(
        self, field_name: str | tuple[str, ...] | None = None
    ) -> NonlinearStrategy | None:
        """Nonlinear strategy of the monolithic problem holding `field_name` (default the simulation's), None when linear."""
        return self.__dict_strategy.get(self.__get_monolithic_field_names(field_name))

    @property
    def is_nonlinear(self) -> bool:
        """Whether a problem of the simulation is solved by a nonlinear strategy."""
        return any(
            field_names in self.__dict_strategy
            for field_names in self._get_monolithic_problems()
        )

    def solve(self, x0: TrialValues | None = None) -> _types.FloatArray:
        """Solves each monolithic problem in turn for the current boundary conditions and returns the default field's solution; a nonlinear one starts from `x0`'s fields, `u_n` for the others."""

        if x0 is not None:
            if not set(x0) <= set(self.fields):
                raise ValueError(
                    f"{set(x0) - set(self.fields)} are not fields of this simulation."
                )
            for field_names in self._get_monolithic_problems():
                if self._get_solver_nonlinear_strategy(field_names) is None and not set(
                    field_names
                ).isdisjoint(x0):
                    raise ValueError(
                        f"{', '.join(field_names)} is linear: solved directly, it takes no x0."
                    )
        for field_names in self._get_monolithic_problems():
            self._solve_field_names(field_names, x0)

        self._commit_internal_and_external_states()

        return self._get_u(self.field)

    @property
    def _state(self) -> _SimuState:
        """The simulation's state on its mesh: dof values, loads, internal and external variables and record."""
        return self.__state

    @property
    def _external_names(self) -> tuple[str, ...]:
        """Names of the external variables the simulation reads; none by default."""
        return ()

    @property
    def external(self) -> dict[str, _types.FloatArray]:
        """The nodal external variables the next solves see, by name; set them with :meth:`set_external`."""
        return {name: v.copy() for name, v in self.__state.dict_next_externals.items()}

    def set_external(self, **values: float | _types.FloatArray) -> None:
        """Sets external variables for the next solves, each a scalar or a ``(nn,)`` nodal field on this mesh, e.g. ``T=heat.heat``; results show them once solved."""
        nn = self.mesh.num_nodes
        for name, v in values.items():
            assert name in self._external_names, (
                f"{type(self).__name__} reads no '{name}'"
            )
            v = np.asarray(v, dtype=float)
            v = np.full(nn, float(v)) if v.ndim == 0 else v.copy()
            assert v.shape == (nn,), f"'{name}' must be a scalar or a (nn,) array"
            self.__state = self.__state.with_next_externals(**{name: v})

    def _iter_record(self, **entries: Any) -> None:
        """Replaces the entries `save_iter` stores with the next iteration (a loop's convergence); `set_iter` restores those of its iteration."""
        self.__state = self.__state.with_iter_record(**entries)

    def _compute_trial_internals(self) -> dict[_GroupElem, dict[str, FeArray]]:
        """Internal variables per group reached from the committed ones by the current state; none by default."""
        return {}

    def _commit_internal_and_external_states(self) -> None:
        """Makes the trial internal variables and the external variables set the committed ones, at the end of a converged solve."""
        internals = {
            group_elem.elem_type: fields
            for group_elem, fields in self._compute_trial_internals().items()
        }
        self.__state = self.__state.with_committed_state(
            internals, self._external_names
        )

    def _set_dofs_values(
        self,
        field_names: str | tuple[str, ...],
        u: _types.FloatArray,
        v: _types.FloatArray | None = None,
        a: _types.FloatArray | None = None,
        load: _types.FloatArray | None = None,
    ) -> None:
        """Sets the dof values of `field_names`, end to end in one vector, and the external load they were solved under (unknown if None); every problem sharing no field with them goes stale."""
        field_names = _as_field_names(field_names)
        for field_name in field_names:
            self.__check_field_name(field_name)
        slices = DofLayout(self, field_names).slices
        self.__state = self.__state.with_solved_dofs_values(
            slices,
            u,
            v,
            a,
            load,
        )

        solved = set(field_names)
        for problem in self.__dict_problem.values():
            if solved.isdisjoint(problem.field_names):
                problem.request_update()

    def _solve_field_names(
        self,
        field_name: str | tuple[str, ...],
        x0: TrialValues | None = None,
    ) -> _types.FloatArray:
        """Solves the monolithic problem holding `field_name`, nonlinear from `x0` (checked by :meth:`Solve`); called by :meth:`Solve`."""

        if mpi.SIZE > 1 and self.is_gathered:
            raise RuntimeError(
                "Under MPI, Solve needs a partitioned mesh: mesh under mpirun, or load one saved partitioned, and solve before `_gather`."
            )

        problem = self.__get_problem(field_name)
        problem.check_monolithic()

        backend = self.__get_backend(problem)
        # collective: before the solve, which may raise on one rank only
        problem.warn_orphan_conditions()
        if problem.is_nonlinear:
            x = self.__solve_nonlinear(problem, backend, x0)
        else:
            x = problem.solve(backend)

        if len(problem.field_names) > 1:
            problem.shift_pinned(x)

        solutions = self.time_scheme.evaluate_tnp1(
            x,
            *(
                self.__state.get_dofs_values(role, problem.field_names)
                for role in ROLES
            ),
        )

        self._set_dofs_values(
            problem.field_names, *solutions, load=problem._assembled_load
        )

        return solutions[0]

    def __solve_nonlinear(
        self,
        problem: Problem,
        backend: Backend,
        x0: TrialValues | None,
    ) -> _types.FloatArray:
        """The problem's strategy from `x0`'s fields, `u_n` for the others; its norms and time recorded for the next saved iteration."""
        strategy = self._get_solver_nonlinear_strategy(problem.field_names)
        assert strategy is not None
        x0 = x0 or {}
        start = problem.dof_layout.concatenate(
            lambda field_name: (
                x0[field_name] if field_name in x0 else self._get_u(field_name)
            )
        )
        name = ", ".join(problem.field_names)
        if mpi.RANK == 0:
            terminal.print_section(f"{name} problem at iteration {self.num_iterations}")
        tic = Tic()
        x, norms = strategy(problem, backend, start)
        time_iter = tic.tac(f"Resolution {name}", "Newton iterations", False)
        self._iter_record(
            num_newton_iterations=len(norms),
            time_iter=time_iter,
            list_residual_norms=norms,
        )
        return x

    def __get_backend(self, problem: Problem) -> Backend:
        """The backend of the problem's solver type, options and bounds; guess `u_n` for a linear solve, 0 for Newton's increment."""
        field_names = problem.field_names
        solver_type = self.__get_solver(field_names)
        options = None
        if solver_type == SolverType.PETSC:
            options = self._get_solver_petsc4py_options(field_names)
        lb, ub = self.__get_solver_lb_ub(field_names)
        nonlinear = problem.is_nonlinear
        if nonlinear and np.size(lb) + np.size(ub) > 0:
            raise NotImplementedError(
                f"The solver's bounds hold the solution, a nonlinear strategy solves for its increment: solve this problem linearly, set_solver_nonlinear_strategy(None, {', '.join(field_names)})."
            )
        return get_backend(
            solver_type,
            options,
            lb,
            ub,
            None if nonlinear else self._get_committed_unknown(field_names),
        )

    def _get_committed_unknown(
        self, field_name: str | tuple[str, ...]
    ) -> _types.FloatArray:
        """The committed value of what the time scheme solves for, `u_n`, `v_n` or `a_n`."""
        return self.__state.get_dofs_values(self.time_scheme.solves_for, field_name)

    def _get_solver_load(
        self, field_name: str | tuple[str, ...] | None = None
    ) -> _types.FloatArray:
        """External load of the monolithic problem holding `field_name`, Neumann + the terms' F, at the end of the step, of the problem's size."""
        return self.__get_problem(field_name).get_load()

    def _assemble_solver_system(
        self,
        field_name: str | tuple[str, ...] | None = None,
        x: TrialValues | None = None,
    ) -> tuple[sparse.csr_matrix, _types.FloatArray]:
        """A and b before Dirichlet and Lagrange rows of the monolithic problem holding `field_name` or of the fields given: linear, the kept A (the object the solve uses, never write into it) and b, `x` refused; nonlinear, K_t and R with the problem's fields at the trial solution `x` (default committed), the others committed, never kept."""
        problem = self.__get_problem(field_name)
        return problem.assemble_system(
            None if x is None else problem.dof_layout.concatenate(x.__getitem__)
        )

    def _set_solver_petsc4py_options(
        self,
        ksp_type: str = "cg",
        pc_type: str = "gamg",
        solver_type: str = "petsc",
        field_name: str | tuple[str, ...] | None = None,
    ) -> None:
        """Configure PETSc KSP solver options for the linear system Ax = b.

        The constructor auto-selects defaults based on the field and mesh dimension
        (see ``__init__``). Call this method to override those defaults.

        Rebuilds the kept PETSc solver, so ``PETSc.Options()`` set since are read again.

        Parameters
        ----------
        ksp_type : str, optional
            Krylov subspace method, by default ``"cg"``.
            Choose based on matrix symmetry:

            - SPD (symmetric positive definite): ``"cg"``, ``"groppcg"``
            - Symmetric indefinite (Lagrange/saddle-point): ``"minres"``, ``"symmlq"``
            - General / non-symmetric: ``"gmres"``, ``"fgmres"``, ``"lgmres"``, ``"bcgs"``
            - Direct solve (no KSP iterations): ``"preonly"``
            - Smoother / specialised: ``"chebyshev"`` (requires spectral bounds, best as MG smoother)

            https://petsc.org/release/manualpages/KSP/KSPType/
        pc_type : str, optional
            Preconditioner type, by default ``"gamg"``.

            +----------------+---------------------+--------------------------------------------------+
            | pc_type        | Context             | Notes                                            |
            +================+=====================+==================================================+
            | ``"gamg"``     | serial + MPI        | PETSc AMG, no extra pkg                          |
            | ``"hypre"``    | serial + MPI        | BoomerAMG, requires hypre                        |
            | ``"asm"``      | serial + MPI        | overlapping Schwarz                              |
            | ``"bjacobi"``  | serial + MPI        | block Jacobi (ILU/block)                         |
            | ``"ilu"``      | serial only         | incomplete LU; use bjacobi/asm in MPI            |
            | ``"icc"``      | serial only         | incomplete Cholesky, SPD; use bjacobi/asm in MPI |
            | ``"lu"``       | see solver_type     | direct LU factorization                          |
            | ``"cholesky"`` | see solver_type     | direct Cholesky, SPD only                        |
            | ``"sor"``      | serial only         | SOR / Gauss-Seidel                               |
            | ``"jacobi"``   | serial + MPI        | diagonal scaling                                 |
            | ``"none"``     | serial + MPI        | no preconditioning                               |
            +----------------+---------------------+--------------------------------------------------+

            https://petsc.org/release/manualpages/PC/PCType/
        solver_type : str, optional
            Backend for direct-factorization PC (``"lu"`` / ``"cholesky"``),
            by default ``"petsc"``. Ignored when pc_type is not a factorization type.

            +--------------------+---------------+-------------------------------+
            | solver_type        | Context       | Notes                         |
            +====================+===============+===============================+
            | ``"petsc"``        | serial only   | built-in, seqaij only         |
            | ``"superlu_dist"`` | serial + MPI  | most common parallel direct   |
            | ``"mumps"``        | serial + MPI  | alternative to superlu_dist   |
            | ``"mkl_pardiso"``  | serial + MPI  | Intel, fast on Intel CPUs     |
            | ``"superlu"``      | serial only   |                               |
            | ``"umfpack"``      | serial only   |                               |
            | ``"cholmod"``      | serial only   | SPD only                      |
            +--------------------+---------------+-------------------------------+

            https://petsc.org/release/manual/ksp/#using-external-linear-solvers
        field_name : str | tuple[str, ...], optional
            Field name, or monolithic problem of several fields, to configure. ``None`` applies to all of them.

        Raises
        ------
        ValueError
            - Unknown ksp_type, pc_type, or solver_type.
            - ``pc_type="lu"/"cholesky"`` with ``ksp_type`` other than ``"preonly"``
              (direct factorization PCs require no KSP iterations).
            - External solver_type paired with a non-factorization pc_type.
            - ``pc_type="sor"`` in MPI context (serial-only PC).
            - ``pc_type="lu"/"cholesky"`` with ``solver_type="petsc"`` in MPI context
              (seqaij only — use ``solver_type="mumps"`` or ``"superlu_dist"``).
            - Requested external package not available in the current PETSc build.
        """

        # ── Valid value sets ──────────────────────────────────────────────────
        # fmt: off
        _valid_ksp = {
            "cg", "groppcg", "pipecg",                     # SPD
            "minres", "symmlq",                             # symmetric indefinite
            "gmres", "fgmres", "lgmres", "bcgs", "bicg",   # non-symmetric
            "cgne", "cgls", "richardson", "chebyshev",     # specialised (chebyshev: MG smoother)
            "preonly",                                      # direct (no KSP iterations)
        }
        _valid_pc = {
            "gamg", "hypre", "ml",                         # algebraic multigrid
            "asm", "gasm", "bjacobi",                      # domain decomposition
            "ilu", "icc",                                   # incomplete factorization
            "lu", "cholesky",                              # direct (backend = solver_type)
            "sor",                                         # SOR / Gauss-Seidel (serial only)
            "jacobi", "none",                              # basic
            "ksp", "fieldsplit",                           # composite
        }
        _valid_solver = {
            "petsc",                                       # built-in (seqaij only)
            "mumps", "superlu_dist", "mkl_pardiso",        # parallel direct
            "superlu", "umfpack", "cholmod",               # serial direct
        }
        # fmt: on

        # ── Input validation ──────────────────────────────────────────────────
        if ksp_type not in _valid_ksp:
            raise ValueError(
                f"Unknown ksp_type '{ksp_type}'. Valid options: {sorted(_valid_ksp)}\n"
                "See https://petsc.org/release/manualpages/KSP/KSPType/"
            )
        if pc_type not in _valid_pc:
            raise ValueError(
                f"Unknown pc_type '{pc_type}'. Valid options: {sorted(_valid_pc)}\n"
                "See https://petsc.org/release/manualpages/PC/PCType/"
            )
        if solver_type not in _valid_solver:
            raise ValueError(
                f"Unknown solver_type '{solver_type}'. Valid options: {sorted(_valid_solver)}\n"
                "See https://petsc.org/release/manual/ksp/#using-external-linear-solvers"
            )

        # Direct-factorization PCs must use preonly (no KSP iterations).
        _direct_pc = {"lu", "cholesky"}
        if pc_type in _direct_pc and ksp_type != "preonly":
            raise ValueError(
                f"pc_type='{pc_type}' is a direct factorization and requires ksp_type='preonly' "
                f"(no KSP iterations). Got ksp_type='{ksp_type}'.\n"
                "See https://petsc.org/release/overview/linear_solve_table/#direct-solvers."
            )

        # External direct-solver backends only apply to factorization PCs.
        if solver_type != "petsc" and pc_type not in _direct_pc:
            raise ValueError(
                f"solver_type='{solver_type}' is a direct-solver backend and requires "
                f"pc_type in {sorted(_direct_pc)}, got pc_type='{pc_type}'."
            )

        # ── MPI compatibility ─────────────────────────────────────────────────
        if mpi.SIZE > 1:
            # PCSOR is sequential: does not support mpiaij.
            if pc_type == "sor":
                raise ValueError(
                    "pc_type='sor' is sequential and cannot be used in MPI context. "
                    "Use pc_type='bjacobi' or 'asm' instead."
                )
            # PETSc built-in LU/Cholesky only supports seqaij, not mpiaij.
            if pc_type in _direct_pc and solver_type == "petsc":
                raise ValueError(
                    f"solver_type='petsc' with pc_type='{pc_type}' only supports sequential "
                    "matrices (seqaij) and cannot be used in MPI context. "
                    "Use a parallel direct solver: solver_type='mumps' or 'superlu_dist'."
                )

        # ── External package availability ─────────────────────────────────────
        _external_pc = {"hypre", "ml"}
        if (solver_type != "petsc" or pc_type in _external_pc) and _get_petsc():
            if solver_type != "petsc" and not _has_petsc_package(solver_type):
                raise ValueError(
                    f"solver_type='{solver_type}' is not available in this PETSc build. "
                    "Check your PETSc installation or use solver_type='petsc'."
                )
            if pc_type in _external_pc and not _has_petsc_package(pc_type):
                raise ValueError(
                    f"pc_type='{pc_type}' requires the '{pc_type}' package but it is not "
                    "available in this PETSc build. "
                    "Try pc_type='gamg' (built-in AMG) instead."
                )

        # ── Store ─────────────────────────────────────────────────────────────
        list_field_names = (
            list(
                dict.fromkeys(
                    [(field_name,) for field_name in self.fields]
                    + self._get_monolithic_problems()
                )
            )
            if field_name is None
            else [_as_field_names(field_name)]
        )
        self.__free_solvers(list_field_names)
        for field_names in list_field_names:
            self.__dict_solver_petsc4py_options[field_names] = (
                ksp_type,
                pc_type,
                solver_type,
            )

    def _get_solver_petsc4py_options(
        self, field_name: str | tuple[str, ...] | None = None
    ) -> tuple[str, str, str]:
        """Returns (ksp_type, pc_type, solver_type) petsc4py options for the given (or default) field, or monolithic problem."""

        field_names = _as_field_names(self.field if field_name is None else field_name)

        if field_names not in self.__dict_solver_petsc4py_options:
            self._set_solver_petsc4py_options(
                *self.__get_default_petsc4py_options(field_names),
                field_name=field_names,
            )

        return self.__dict_solver_petsc4py_options[field_names]

    def __get_default_petsc4py_options(
        self, field_names: tuple[str, ...]
    ) -> tuple[str, str, str]:
        """Best available (ksp_type, pc_type, solver_type) for the monolithic problem.

        - One scalar field (symmetric positive definite): cg + gamg, built in.
        - A vector field or several fields, possibly a saddle point (Lagrange
          multipliers, a zero diagonal block): the first available direct LU,
          those that pivot first.

        ======  ==========================================
        serial  mumps, superlu, petsc
        MPI     mumps, superlu_dist, else cg + gamg
        ======  ==========================================
        """
        is_scalar = (
            len(field_names) == 1 and self.get_num_dofs_per_node(field_names[0]) == 1
        )
        if is_scalar:
            return "cg", "gamg", "petsc"

        # mumps and superlu pivot; superlu_dist's static pivoting stops on a zero
        # diagonal; petsc's own LU does not pivot and is serial only
        serial = mpi.SIZE == 1
        packages = ("mumps", "superlu") if serial else ("mumps", "superlu_dist")
        for package in packages:
            if _has_petsc_package(package):
                return "preonly", "lu", package
        return ("preonly", "lu", "petsc") if serial else ("cg", "gamg", "petsc")

    def get_dofs(self, field: Field | str | None = None) -> _types.IntArray:
        """The field's owned dofs."""
        field_name = self._as_field_name(field)
        return np.flatnonzero(DofLayout(self, (field_name,)).get_owned_mask())

    # ----------------------------------------------
    # Boundary conditions
    # ----------------------------------------------

    def reset_bc(self) -> None:
        """Initializes Dirichlet, Neumann and Lagrange boundary conditions"""
        # DIRICHLET
        self.__list_bc_dirichlet: list[BoundaryCondition] = []
        """Dirichlet conditions list[BoundaryCondition]"""
        # NEUMANN
        self.__list_bc_neumann: list[BoundaryCondition] = []
        """Neumann conditions list[BoundaryCondition]"""
        # LAGRANGE
        self.__list_bc_lagrange: list[LagrangeCondition] = []
        """Lagrange conditions list[BoundaryCondition]"""
        self.__list_bc_display: list[BoundaryCondition | LagrangeCondition] = []
        """Boundary conditions for display list[BoundaryCondition]"""

    @property
    def list_bc_dirichlet(self) -> list[BoundaryCondition]:
        """Returns a copy of the Dirichlet conditions."""
        return self.__list_bc_dirichlet.copy()

    @property
    def list_bc_neumann(self) -> list[BoundaryCondition]:
        """Returns a copy of the Neumann conditions."""
        return self.__list_bc_neumann.copy()

    @property
    def list_bc_lagrange(self) -> list[LagrangeCondition]:
        """Returns a copy of the Lagrange conditions."""
        return self.__list_bc_lagrange.copy()

    def _add_bc_lagrange(self, new_bc: LagrangeCondition):
        """Adds Lagrange conditions."""
        assert isinstance(new_bc, LagrangeCondition)
        self.__list_bc_lagrange.append(new_bc)

    @property
    def list_bc_display(self) -> list[BoundaryCondition | LagrangeCondition]:
        """Returns a copy of the boundary conditions for display."""
        return self.__list_bc_display.copy()

    def get_bc_vector_dirichlet(
        self, field: Field | str | None = None
    ) -> _types.FloatArray:
        """The field's part of the Dirichlet values, as a vector."""
        field_name = self._as_field_name(field)
        dofs = self.get_bc_dofs_dirichlet(field_name)
        dofs_values = self.get_bc_values_dirichlet(field_name)
        size = _get_field_size(self, field_name)
        csr_vector = sparse.csr_matrix(
            (dofs_values, (dofs, np.zeros_like(dofs))), shape=(size, 1)
        )
        vector = csr_vector.toarray().ravel()
        return vector

    def get_bc_vector_neumann(
        self, field: Field | str | None = None
    ) -> _types.FloatArray:
        """The field's part of the Neumann values, as a vector."""
        field_name = self._as_field_name(field)
        dofs = self.get_bc_dofs_neumann(field_name)
        dofs_values = self.get_bc_values_neumann(field_name)
        size = _get_field_size(self, field_name)
        csr_vector = sparse.csr_matrix(
            (dofs_values, (dofs, np.zeros_like(dofs))), shape=(size, 1)
        )
        vector = csr_vector.toarray().ravel()
        return vector

    def get_bc_dofs_dirichlet(
        self, field: Field | str | None = None
    ) -> _types.IntArray:
        """The field's Dirichlet dofs."""
        field_name = self._as_field_name(field)
        return BoundaryCondition.get_dofs(field_name, self.__list_bc_dirichlet)

    def get_bc_values_dirichlet(
        self, field: Field | str | None = None
    ) -> _types.FloatArray:
        """The field's Dirichlet values."""
        field_name = self._as_field_name(field)
        return BoundaryCondition.get_values(field_name, self.__list_bc_dirichlet)

    def get_bc_dofs_neumann(self, field: Field | str | None = None) -> _types.IntArray:
        """The field's Neumann dofs."""
        field_name = self._as_field_name(field)
        return BoundaryCondition.get_dofs(field_name, self.__list_bc_neumann)

    def get_bc_values_neumann(
        self, field: Field | str | None = None
    ) -> _types.FloatArray:
        """The field's Neumann values."""
        field_name = self._as_field_name(field)
        return BoundaryCondition.get_values(field_name, self.__list_bc_neumann)

    def get_known_and_unknown_dofs(
        self, field: Field | str | None = None
    ) -> tuple[_types.IntArray, _types.IntArray]:
        """The field's part of the known and unknown dofs; a field free up to a constant is pinned at its first dof. Collective on `mesh.comm`."""
        field_name = self._as_field_name(field)
        tic = Tic()

        problem = self.__get_problem(field_name)
        is_unknown = problem.get_unknown_mask()[problem.dof_layout.slices[field_name]]
        dofs_known = np.flatnonzero(~is_unknown)
        dofs_unknown = np.flatnonzero(is_unknown)

        tic.tac("Solver", f"Get dofs ({field_name})", self._verbosity)

        return dofs_known, dofs_unknown

    def get_nodes_dofs(
        self,
        nodes: _types.IntArray,
        components: list[str],
        field: Field | str | None = None,
    ) -> _types.IntArray:
        """Returns degrees of freedom associated with the nodes, based on the field and components.

        Parameters
        ----------
        nodes : _types.IntArray
            nodes.
        components : list
            components (e.g ["x","y","rz"])
        field : Field or str, optional
            The field, the simulation's default one if not specified.

        Returns
        -------
        _types.IntArray
            Degrees of freedom.
        """

        field_name = self._as_field_name(field)
        if len(nodes) == 0:
            return np.array([], dtype=int)

        if field_name is None:
            field_name = self.field

        self.__check_field_name(field_name)

        available_components = self.get_field_components(field_name)
        component_indices = BoundaryCondition._get_components(
            available_components, components
        )

        return self._get_function_space(field_name).get_dofs(
            nodes, len(available_components), component_indices
        )

    def __evaluate_bc(
        self, coord: _types.FloatArray, values, option="nodes"
    ) -> _types.FloatArray:
        """Evaluates values at nodes or quadrature points."""

        assert option in ["nodes", "quadrature"], "Must be in ['nodes','quadrature']"
        if option == "nodes":
            values_eval = np.zeros(coord.shape[0])
        elif option == "quadrature":
            values_eval = np.zeros((coord.shape[0], coord.shape[1]))
        else:
            raise TypeError("option error")

        if callable(values):
            # Evaluate function at coordinates
            if option == "nodes":
                values_eval[:] = values(coord[:, 0], coord[:, 1], coord[:, 2])
            elif option == "quadrature":
                values_eval[:, :] = values(
                    coord[:, :, 0], coord[:, :, 1], coord[:, :, 2]
                )
            else:
                raise TypeError("option error")

        else:
            if option == "nodes":
                values_eval[:] = values
            elif option == "quadrature":
                values_eval[:, :] = values
            else:
                raise TypeError("option error")

        return values_eval

    @staticmethod
    def __get_bc_values_on(value: Any, kept: _types.BoolArray) -> Any:
        """The values of a per-node array on the ``kept`` nodes (a function or a constant as is); another size raises."""
        if callable(value) or np.size(value) == 1:
            return value
        if np.size(value) != kept.size:
            raise ValueError(
                f"{np.size(value)} values for {kept.size} nodes: pass a function of (x, y, z)."
            )
        return np.asarray(value)[kept]

    def __check_bc_inputs(self, nodes, values, components) -> bool:
        """Validates inputs shared by all add_* boundary condition methods.

        Returns False when inputs are empty (caller should return early).
        Raises AssertionError when len(values) != len(components).
        """
        if len(nodes) == 0 or len(values) == 0:
            return False
        assert len(values) == len(components), (
            f"len(values)={len(values)} must equal len(components)={len(components)}."
        )
        return True

    def add_dirichlet(
        self,
        nodes: _types.IntArray,
        values: list,
        components: list[str],
        field: Field | str | None = None,
        description="",
    ) -> None:
        """Adds Dirichlet's boundary conditions.

        Parameters
        ----------
        nodes : _types.IntArray
            nodes
        values : list
            list of values that can contains floats, arrays or functions or functions.\n
            e.g [10, lambda x,y,z: 10*x - 20*y + x*z, _types.FloatArray]\n
            The functions use the x, y and z nodes coordinates.\n
            Please note that the functions must take 3 input parameters in the order x, y, z, whether the problem is 1D, 2D or 3D.
        components : list[str]
            components where values will be applied (e.g ['y', 'x'])
        field : Field or str, optional
            The field, the simulation's default one if not specified.
        description : str, optional
            Description of the condition, by default "".

        Examples
        --------
        Fix all displacement DOFs to zero on the left wall (elastic simulation):

        >>> simu.add_dirichlet(nodes, [0, 0], ["x", "y"])

        Impose temperature 100°C on the top boundary (heat simulation):

        >>> simu.add_dirichlet(nodes, [100.0], ["t"])

        Spatially varying temperature (uses node coordinates):

        >>> simu.add_dirichlet(nodes, [lambda x, y, z: 100 * x], ["t"])
        """

        field_name = self._as_field_name(field)
        if not self.__check_bc_inputs(nodes, values, components):
            return

        if field_name is None:
            field_name = self.field

        self.__check_field_name(field_name)

        assert len(nodes) > 0, "Empty node list"
        nodes = np.asarray(nodes)

        # the selected nodes carrying a DOF, in their order (Np,); which of the given nodes are kept (nNodes,)
        space = self._get_function_space(field_name)
        space_nodes = space.get_dof_nodes(nodes)
        kept = np.isin(nodes, space_nodes)
        if space_nodes.size == 0:
            raise ValueError(f"No selected node carries a {field_name} DOF.")
        coordo_n = space.coord[space_nodes]

        # initialize the value vector for each node
        dofs_values_dir = np.zeros((space_nodes.size, len(components)))

        for d, _ in enumerate(components):
            value = self.__get_bc_values_on(values[d], kept)
            eval_n = self.__evaluate_bc(coordo_n, value, option="nodes")
            dofs_values_dir[:, d] = eval_n.ravel()

        dofs_values = dofs_values_dir.ravel()

        dofs = self.get_nodes_dofs(space_nodes, components, field_name)

        self.__add_bc_dirichlet(
            field_name,
            space_nodes,
            dofs_values,
            dofs,
            components,
            description,
        )

    def add_point_load(
        self,
        nodes: _types.IntArray,
        values: list,
        components: list[str],
        field: Field | str | None = None,
        description="",
    ) -> None:
        """Adds Neumann's boundary conditions.

        Parameters
        ----------
        nodes : _types.IntArray
            nodes
        values : list
            list of values that can contains floats, arrays or functions or functions.\n
            e.g [10, lambda x,y,z: 10*x - 20*y + x*z, _types.FloatArray]\n
            The functions use the x, y and z nodes coordinates.\n
            Please note that the functions must take 3 input parameters in the order x, y, z, whether the problem is 1D, 2D or 3D.
        components : list[str]
            components where values will be applied (e.g ['y', 'x'])
        field : Field or str, optional
            The field, the simulation's default one if not specified.
        description : str, optional
            Description of the condition, by default "".

        Examples
        --------
        Concentrated force of -500 N in y at the beam tip (beam simulation):

        >>> nodes = mesh.get_nodes_point((L, h/2))
        >>> simu.add_point_load(nodes, [-500], ["y"])
        """

        field_name = self._as_field_name(field)
        if not self.__check_bc_inputs(nodes, values, components):
            return

        if field_name is None:
            field_name = self.field

        self.__check_field_name(field_name)

        dofs_values, dofs, nodes = self.__compute_bc_point_load(
            field_name, nodes, values, components
        )

        self._add_bc_neumann(
            field_name, nodes, dofs_values, dofs, components, description
        )

    def add_line_load(
        self,
        nodes: _types.IntArray,
        values: list,
        components: list[str],
        field: Field | str | None = None,
        description="",
    ) -> None:
        """Adds a linear load.

        Parameters
        ----------
        nodes : _types.IntArray
            nodes
        values : list
            list of values that can contain floats, arrays or functions or lambda functions.\n
            e.g = [10, lambda x,y,z: 10*x - 20*y + x*z, _types.FloatArray] \n
            functions use x, y and z integration points coordinates (x,y,z are in this case arrays of dim (e,problem)) \n
            Please note that the functions must take 3 input parameters in the order x, y, z, whether the problem is 1D, 2D or 3D.
        components : list[str]
            components where values will be applied (e.g ['y', 'x'])
        field : Field or str, optional
            The field, the simulation's default one if not specified.
        description : str, optional
            Description of the condition, by default "".

        Examples
        --------
        Distributed load of -1000 N/m along y (elastic simulation):

        >>> simu.add_line_load(nodes, [-1000], ["y"])

        Spatially varying load (uses integration-point coordinates):

        >>> simu.add_line_load(nodes, [lambda x, y, z: -500 * (1 + x)], ["y"])
        """

        field_name = self._as_field_name(field)
        if not self.__check_bc_inputs(nodes, values, components):
            return

        if field_name is None:
            field_name = self.field

        self.__check_field_name(field_name)

        dofs_values, dofs, nodes = self.__compute_bc_line_load(
            field_name, nodes, values, components
        )

        self._add_bc_neumann(
            field_name, nodes, dofs_values, dofs, components, description
        )

    def add_surface_load(
        self,
        nodes: _types.IntArray,
        values: list,
        components: list[str],
        field: Field | str | None = None,
        description="",
    ) -> None:
        """Adds a surface load.

        Parameters
        ----------
        nodes : _types.IntArray
            nodes
        values : list
            list of values that can contain floats, arrays or functions or lambda functions.\n
            e.g = [10, lambda x,y,z: 10*x - 20*y + x*z, _types.FloatArray] \n
            functions use x, y and z integration points coordinates (x,y,z are in this case arrays of dim (e,problem)) \n
            Please note that the functions must take 3 input parameters in the order x, y, z, whether the problem is 1D, 2D or 3D.
        components : list[str]
            components where values will be applied (e.g ['y', 'x'])
        field : Field or str, optional
            The field, the simulation's default one if not specified.
        description : str, optional
            Description of the condition, by default "".

        Examples
        --------
        Uniform pressure of -800 Pa along x:

        >>> simu.add_surface_load(nodes, [-800], ["x"])
        """

        field_name = self._as_field_name(field)
        if not self.__check_bc_inputs(nodes, values, components):
            return

        if field_name is None:
            field_name = self.field

        self.__check_field_name(field_name)

        dim = self.mesh.dim

        if dim == 2:
            dofs_values, dofs, nodes = self.__compute_bc_line_load(
                field_name, nodes, values, components
            )
            # multiplied by thickness
            dofs_values *= self.thickness
        elif dim == 3:
            dofs_values, dofs, nodes = self.__compute_bc_surface_load(
                field_name, nodes, values, components
            )
        else:
            raise NotImplementedError("Unknown configuration.")

        self._add_bc_neumann(
            field_name, nodes, dofs_values, dofs, components, description
        )

    def add_pressure_load(
        self,
        nodes: _types.IntArray,
        magnitude: float,
        field: Field | str | None = None,
        description="",
    ) -> None:
        """Adds a pressure.

        Parameters
        ----------
        nodes : _types.IntArray
            nodes. (must belong to the edge of the mesh.)
        magnitude : float
            pressure magnitude
        field : Field or str, optional
            The field, the simulation's default one if not specified.
        description : str, optional
            Description of the condition, by default "".

        Examples
        --------
        Normal inward/outward pressure of 1 MPa on a cylinder surface (elastic simulation):

        >>> simu.add_pressure_load(cylinder_nodes, magnitude=1e6)
        """

        field_name = self._as_field_name(field)
        if len(nodes) == 0 or magnitude == 0:
            return

        if field_name is None:
            field_name = self.field

        self.__check_field_name(field_name)

        if self.mesh.dim == 1:
            terminal.print_error("Cant apply pressure on 1D mesh.")
            return

        if len(self.get_field_components(field_name)) == 0:
            terminal.print_error("Cant apply pressure on scalar problems.")
            return

        dofs_values, dofs, nodes = self.__compute_bc_pressure_load(
            field_name, nodes, magnitude
        )

        components = self.get_field_components(field_name)[: self.mesh.in_dim]

        self._add_bc_neumann(
            field_name, nodes, dofs_values, dofs, components, description
        )

    def add_volume_load(
        self,
        nodes: _types.IntArray,
        values: list,
        components: list[str],
        field: Field | str | None = None,
        description="",
    ) -> None:
        """Adds a volumetric load.

        Parameters
        ----------
        nodes : _types.IntArray
            nodes
        values : list
            list of values that can contain floats, arrays or functions or lambda functions.\n
            e.g = [10, lambda x,y,z: 10*x - 20*y + x*z, _types.FloatArray] \n
            functions use x, y and z integration points coordinates (x,y,z are in this case arrays of dim (e,problem)) \n
            Please note that the functions must take 3 input parameters in the order x, y, z, whether the problem is 1D, 2D or 3D.
        components : list[str]
            components where values will be applied (e.g ['y', 'x'])
        field : Field or str, optional
            The field, the simulation's default one if not specified.
        description : str, optional
            Description of the condition, by default "".

        Examples
        --------
        Gravity in -y direction, ρ = 7800 kg/m³ (elastic simulation):

        >>> simu.add_volume_load(mesh.nodes, [-7800 * 9.81], ["y"])
        """

        field_name = self._as_field_name(field)
        if not self.__check_bc_inputs(nodes, values, components):
            return

        if field_name is None:
            field_name = self.field

        self.__check_field_name(field_name)

        dim = self.mesh.dim

        if dim == 2:
            dofs_values, dofs, nodes = self.__compute_bc_surface_load(
                field_name, nodes, values, components
            )
            # multiplied by thickness
            dofs_values = dofs_values * self.thickness
        elif dim == 3:
            dofs_values, dofs, nodes = self.__compute_bc_volume_load(
                field_name, nodes, values, components
            )
        else:
            raise NotImplementedError("Unknown configuration.")

        self._add_bc_neumann(
            field_name, nodes, dofs_values, dofs, components, description
        )

    def __compute_bc_point_load(
        self,
        field_name: str,
        nodes: _types.IntArray,
        values: list,
        components: list,
    ) -> tuple[_types.FloatArray, _types.IntArray, _types.IntArray]:
        """Adds a point load shared between the selected nodes carrying a DOF.
        return dofs_values, dofs, those nodes"""

        nodes = np.asarray(nodes)
        space = self._get_function_space(field_name)
        space_nodes = space.get_dof_nodes(nodes)
        if space_nodes.size == 0:
            raise ValueError(f"No selected node carries a {field_name} DOF.")
        kept = np.isin(nodes, space_nodes)
        coord_n = space.coord[space_nodes]

        # initialize the value vector for each node (nn, num_dofs)
        values_n_d = np.zeros((space_nodes.size, len(components)))

        for i in range(len(components)):
            value = self.__get_bc_values_on(values[i], kept)
            eval_n = self.__evaluate_bc(coord_n, value, option="nodes")
            eval_n /= space_nodes.size
            values_n_d[:, i] = eval_n.ravel()

        dofs_values = values_n_d.ravel()

        dofs = self.get_nodes_dofs(space_nodes, components, field_name)

        return dofs_values, dofs, space_nodes

    @staticmethod
    def __get_bc_elements(
        group_elem: "_GroupElem", space_group: "_GroupElem", nodes: _types.IntArray
    ) -> _types.IntArray:
        """Elements whose nodes the selection holds, on the group with the fewest: a space's selection misses a TRI6's mid nodes under P1, a geometry's a TRI3's added nodes under P2."""
        group = min(
            group_elem, space_group, key=lambda group: group.num_nodes_per_element
        )
        return group.get_elements_nodes(nodes, exclusively=True)

    def __compute_bc_integration_dim(
        self,
        dim: int,
        field_name: str,
        nodes: _types.IntArray,
        values: list,
        components: list[str],
    ) -> tuple[_types.FloatArray, _types.IntArray, _types.IntArray]:
        """Integrates on the elements of the specified dimension, with the field's space (TRI3 → TRI6 under P2).
        return dofs_values, dofs, nodes_used_by_elements"""

        list_dofs_values: list = [np.array([])]
        list_dofs: list = [np.array([], dtype=int)]
        list_nodes_used: list = [np.array([], dtype=int)]
        # nodes != Nodes dont remove
        nn = self.mesh.num_nodes

        space = self._get_function_space(field_name)

        # For each group element
        for group_elem, space_group in zip(
            self.mesh.get_list_group_elem(dim), space.get_list_group_elem(dim)
        ):
            elements = self.__get_bc_elements(group_elem, space_group, nodes)
            if elements.shape[0] == 0:
                continue
            connect = group_elem.connect[elements]
            space_nodes = space_group.connect[elements]
            ne = elements.shape[0]
            list_nodes_used.append(space_nodes.ravel())

            # Get the coordinates of the quadrature points if you need to devaluate the function
            matrix_type = MatrixType.MASS
            coord_e_q = space_group.get_quadrature_coordinates(matrix_type, elements)

            N_q = space_group.get_shape_functions(matrix_type)
            wj_e_q = space_group.get_weighted_jacobian(matrix_type)[elements]

            # initialize the matrix of values for each point used by the elements and each quadrature point (ne*npe, dir)
            dofs_values_u = np.zeros(
                (ne * space_group.num_nodes_per_element, len(components))
            )
            # initialize the dofs vector
            dofs_u = np.zeros_like(dofs_values_u, dtype=int)

            # Integrated for all components
            for u, component in enumerate(components):
                if isinstance(values[u], (int, float)) or callable(values[u]):
                    # evaluate on quadrature points (ne, nq)
                    eval_e_q = self.__evaluate_bc(
                        coord_e_q, values[u], option="quadrature"
                    )
                    # integrate the elements (ne, nq, npe)
                    values_e_q = compute_einsum("ep,ep,pin->epn", wj_e_q, eval_e_q, N_q)

                else:
                    # evaluate on nodes
                    eval_n = np.zeros(nn, dtype=float)
                    # the nodes off the geometry are interpolated below
                    on_geometry = np.asarray(nodes) < nn
                    eval_n[np.asarray(nodes)[on_geometry]] = self.__get_bc_values_on(
                        values[u], on_geometry
                    )
                    eval_e = eval_n[connect]  # (ne, npe)
                    if space_group is not group_elem:
                        # the node values interpolated at the space's nodes (ne, npe space)
                        xi = space_group.get_local_coords()
                        N = group_elem._eval_functions(
                            group_elem._get_shape_functions(), xi
                        )[:, 0]
                        eval_e = eval_e @ N.T
                    # integrate the elements (ne, nq, npe)
                    values_e_q = compute_einsum("ep,en,pin->epn", wj_e_q, eval_e, N_q)

                # set calculated (sum on integration points) values and dofs
                dofs_values_u[:, u] = np.sum(values_e_q, axis=1).ravel()
                dofs_u[:, u] = self.get_nodes_dofs(
                    space_nodes.ravel(), [component], field_name
                )

            list_dofs_values.append(dofs_values_u.ravel())
            list_dofs.append(dofs_u.ravel())

        dofs_values = np.concatenate(list_dofs_values)
        dofs = np.concatenate(list_dofs).astype(int)
        nodes_used_by_elements = np.concatenate(list_nodes_used).astype(int)

        return dofs_values, dofs, nodes_used_by_elements

    def __compute_bc_line_load(
        self,
        field_name: str,
        nodes: _types.IntArray,
        values: list,
        components: list,
    ) -> tuple[_types.FloatArray, _types.IntArray, _types.IntArray]:
        """Adds a linear load.\n
        returns dofs_values, dofs, nodes"""

        self._check_dofs(field_name, components)

        dofs_values, dofs, nodes = self.__compute_bc_integration_dim(
            dim=1,
            field_name=field_name,
            nodes=nodes,
            values=values,
            components=components,
        )

        return dofs_values, dofs, nodes

    def __compute_bc_surface_load(
        self,
        field_name: str,
        nodes: _types.IntArray,
        values: list,
        components: list,
    ) -> tuple[_types.FloatArray, _types.IntArray, _types.IntArray]:
        """Apply a surface force.\n
        returns dofs_values, dofs, nodes"""

        self._check_dofs(field_name, components)

        dofs_values, dofs, nodes = self.__compute_bc_integration_dim(
            dim=2,
            field_name=field_name,
            nodes=nodes,
            values=values,
            components=components,
        )

        return dofs_values, dofs, nodes

    def __compute_bc_volume_load(
        self,
        field_name: str,
        nodes: _types.IntArray,
        values: list,
        components: list,
    ) -> tuple[_types.FloatArray, _types.IntArray, _types.IntArray]:
        """Adds a volumetric load.\n
        returns dofs_values, dofs, nodes"""

        self._check_dofs(field_name, components)

        dofs_values, dofs, nodes = self.__compute_bc_integration_dim(
            dim=3,
            field_name=field_name,
            nodes=nodes,
            values=values,
            components=components,
        )

        return dofs_values, dofs, nodes

    def __compute_bc_pressure_load(
        self, field_name: str, nodes: _types.IntArray, magnitude: float
    ) -> tuple[_types.FloatArray, _types.IntArray, _types.IntArray]:
        """Adds a pressure load.\n
        returns dofs_values, dofs, nodes"""

        # here we need to get the normal vector

        mesh = self.mesh
        dim = mesh.dim
        in_dim = mesh.in_dim

        if dim == 2:
            # will use 1D elements
            magnitude *= self.thickness

        # issue #29 revealed an error in this function.
        # Both methods below yield similar (though not identical) results.

        # -------------------
        # Method 1
        # -------------------
        # the normals live on the geometry's nodes of the selected elements
        space = self._get_function_space(field_name)
        geometry_nodes = np.unique(
            np.concatenate(
                [
                    group_elem.connect[
                        self.__get_bc_elements(group_elem, space_group, nodes)
                    ].ravel()
                    for group_elem, space_group in zip(
                        mesh.get_list_group_elem(dim - 1),
                        space.get_list_group_elem(dim - 1),
                    )
                ]
            )
        )
        components = self.get_field_components(field_name)[:in_dim]
        if geometry_nodes.size == 0:
            return np.array([]), np.array([], dtype=int), np.array([], dtype=int)
        normals, nodes = mesh.get_normals(geometry_nodes)

        values = [val * magnitude for val in normals[:, :in_dim].T]

        dofs_values, dofs, nodes = self.__compute_bc_integration_dim(
            dim - 1,
            field_name=field_name,
            nodes=nodes,
            values=values,
            components=components,
        )

        return dofs_values, dofs, nodes

        # # -------------------
        # # Method 2:
        # # -------------------

        # components = self.get_field_components(field_name)[:in_dim]
        # dofs_values = np.array([], dtype=float)
        # dofs = np.array([], dtype=int)
        # Nodes = np.array([], dtype=int)  # Nodes used by the elements
        # # nodes != Nodes dont remove

        # # For each group element
        # for group_elem in self.mesh.get_list_group_elem(dim - 1):
        #     # Retrieve elements that exclusively use nodes
        #     elements = group_elem.get_elements_nodes(nodes, exclusively=True)
        #     if elements.shape[0] == 0:
        #         continue
        #     connect = group_elem.connect[elements]
        #     Nodes = np.append(Nodes, np.reshape(connect, -1))

        #     matrix_type = MatrixType.MASS
        #     N_q = group_elem.get_shape_functions(matrix_type)
        #     wj_e_q = group_elem.get_weighted_jacobian(matrix_type)[elements]

        #     # evaluate normals on quadrature points (ne, nq, in_dim)
        #     normals_e_q = group_elem.get_normals(matrix_type)[elements, :, :in_dim]
        #     # integrate the elements (ne, nq, npe, in_dim)
        #     values_e_q = magnitude * np.einsum(
        #         "ep,epd,pin->epnd", wj_e_q, normals_e_q, N_q, optimize="optimal"
        #     )

        #     # sum over integration points (ne, npe, in_dim)
        #     values_e = np.sum(values_e_q, axis=1)
        #     # append dofs values
        #     dofs_values = np.append(dofs_values, np.ravel(values_e))

        #     # append new dofs
        #     new_dofs = self.get_nodes_dofs(connect.ravel(), components, field_name)
        #     dofs = np.append(dofs, new_dofs.ravel())

        # return dofs_values, dofs, Nodes

    def _add_bc_neumann(
        self,
        field_name: str,
        nodes: _types.IntArray,
        dofs_values: _types.FloatArray,
        dofs: _types.IntArray,
        components: list[str],
        description="",
    ) -> None:
        """Adds Neumann's boundary conditions.\n
        If a neumann condition is already applied to the dof, the condition will not be taken into account for the dof.
        """

        # selected nodes on this rank, but no complete element of the selection
        if len(dofs) == 0:
            if mpi.SIZE > 1:
                return
            raise ValueError(f"No {field_name} element lies in the selection.")

        tic = Tic()

        self._check_dofs(field_name, components)

        new_bc = BoundaryCondition(
            field_name, nodes, dofs, components, dofs_values, f"Neumann {description}"
        )
        self.__list_bc_neumann.append(new_bc)

        tic.tac("Boundary Conditions", "Add Neumann condition ", self._verbosity)

    def __add_bc_dirichlet(
        self,
        field_name: str,
        nodes: _types.IntArray,
        dofs_values: _types.FloatArray,
        dofs: _types.IntArray,
        components: list,
        description="",
    ) -> None:
        """Adds Dirichlet's boundary conditions.\n
        If a Dirichlet's dof is entered more than once, the conditions are added together.
        """

        tic = Tic()

        self.__check_field_name(field_name)

        new_bc = BoundaryCondition(
            field_name,
            nodes,
            dofs,
            components,
            dofs_values,
            f"Dirichlet {description}",
        )

        self.__list_bc_dirichlet.append(new_bc)

        tic.tac("Boundary Conditions", "Add Dirichlet condition", self._verbosity)

    # Functions to create links between degrees of freedom

    def _add_bc_display(
        self,
        nodes: _types.IntArray,
        components: list[str],
        description: str,
        field_name: str = None,
    ) -> None:
        """Adds a display condition."""

        if field_name is None:
            field_name = self.field

        self.__check_field_name(field_name)

        dofs = self.get_nodes_dofs(nodes, components, field_name)

        dofs_values = np.array([0] * len(dofs))

        new_bc = BoundaryCondition(
            field_name, nodes, dofs, components, dofs_values, description
        )
        self.__list_bc_display.append(new_bc)

    # ----------------------------------------------
    # Results
    # ----------------------------------------------

    def _check_results_available(self, result: str) -> bool:
        """Check that the result is available"""
        available_results = self.get_results_available()
        if result in available_results:
            return True
        else:
            terminal.print_error(
                f"\nFor a {self.field} problem result must be in : \n {available_results}"
            )
            return False

    def set_results_iteration_summary(self, text: str, remove: bool = False) -> None:
        """Sets and print the iteration's summary."""
        end = "\r" if remove else "\n"
        terminal.print_color(text, end=end)

    def get_results_iteration_summary(self) -> str:
        """Returns the iteration's summary, empty when the simulation specifies none."""
        return ""

    def set_results_bc_summary(self) -> None:
        """Sets the simulation loading summary."""

    def get_results_bc_summary(self) -> str:
        """Returns the simulation loading summary, empty when the simulation specifies none."""
        return ""

    def _get_results_from_nodes(
        self, values_n: _types.FloatArray, at_nodes: bool
    ) -> _types.FloatArray:
        """Node values ``(nn, ...)`` or raveled, at nodes (`at_nodes`) or averaged over each element's nodes."""
        mesh = self.mesh
        nn = mesh.num_nodes
        if values_n.size % nn != 0:
            raise ValueError(f"{values_n.size} values cannot be at the {nn} nodes.")
        is1d = values_n.ndim == 1
        values_n = values_n.reshape(nn, -1)

        if at_nodes:
            return values_n.ravel() if is1d else values_n

        # element order matches get_list_group_elem(dim) / get_node_values
        values_e = np.concatenate(
            [
                np.mean(values_n[group_elem.connect], axis=1)
                for group_elem in mesh.get_list_group_elem(mesh.dim)
            ]
        )
        return values_e.ravel() if is1d else values_e

    def _get_results_from_elements(
        self, values_e: _types.FloatArray, at_nodes: bool
    ) -> _types.FloatArray:
        """Element values ``(ne, ...)`` or raveled, on elements or averaged at nodes (`at_nodes`); at nodes collective on a partitioned mesh, the ghost rows their owners'."""
        mesh = self.mesh
        ne = mesh.num_elements
        if values_e.size % ne != 0:
            raise ValueError(f"{values_e.size} values cannot be on the {ne} elements.")
        is1d = values_e.ndim == 1
        values_e = values_e.reshape(ne, -1)

        if not at_nodes:
            return values_e.ravel() if is1d else values_e

        # exact on the owned rows only
        values_n = mesh.get_node_values(values_e)
        mpi._scatter_forward(values_n, mesh._get_function_space()._get_exchange())
        return values_n.ravel() if is1d else values_n

    def save(
        self,
        folder: str,
        filename: str = "simulation",
        gather=False,
        additional_infos: str = "",
    ) -> str | None:
        """Saves the simulation as 'filename.pickle' and its summary in the folder; on a partitioned mesh, each rank its partition in 'Rank{r}/', the iterations kept in memory written to it as `save_iter` would. Collective unless `gather`."""

        if gather:
            self._gather()
            if mpi.RANK != 0:
                return None

        comm = self.mesh.comm
        root = folder if comm is None else paths.join(folder, f"Rank{comm.Get_rank()}")
        path_simu = paths.join(root, f"{filename}.pickle", mkdir=True)

        # meshes read from the folder they were saved in, before it changes
        list_mesh = []
        for i in range(self.num_meshes):
            path = paths.join(root, "Meshes", f"mesh{i}.pickle", mkdir=True)
            self.__get_mesh(i)._dump(path)
            list_mesh.append(os.path.relpath(path, folder))
        self.__list_mesh = list_mesh
        self.folder = folder

        # the rank's rows of the iterations kept in memory, in the same files as save_iter's
        if comm is not None:
            is_root = comm.Get_rank() == 0
            # an earlier serial save would read first, one over more ranks as this one's
            if is_root and paths.exists(
                old := paths.join(folder, f"{filename}.pickle")
            ):
                os.remove(old)
            stale = comm.Get_size()
            while is_root and paths.exists(
                old := paths.join(folder, f"Rank{stale}", f"{filename}.pickle")
            ):
                os.remove(old)
                stale += 1
            _iterations.write_memory(self.__list_results, folder, comm)

        def dump() -> None:
            with open(path_simu, "wb") as file:
                pickle.dump(self, file)

        if comm is None:
            dump()
        else:
            # every rank's file written before any rank loads one
            _iterations._run_on_all_ranks(comm, dump)

        # Save simulation summary
        path_summary = paths.join(folder, "summary.txt", mkdir=True)
        summary = f"Simulation completed on: {datetime.now()}\n"
        summary += f"version: {__version__}"
        if mpi.SIZE > 1:
            summary += f"\nNproc: {mpi.SIZE}"
        summary += str(self)
        if str(additional_infos) != "":
            summary += terminal.print_section("Additional information", False)
            summary += "\n" + str(additional_infos)

        if mpi.RANK == 0:
            with open(path_summary, "w", encoding="utf8") as file:
                file.write(summary)

            path = folder.replace(paths.EASYFEA_DIR, "")
            terminal.print_color(f"Saved simulation and summary in:\n{path}\n", "green")

        return path_simu

    @staticmethod
    def __place_per_element(
        values: list[np.ndarray], rank_meshes: list[Mesh], whole_mesh: Mesh
    ) -> np.ndarray:
        """One value per element of `whole_mesh`, its main groups end to end, from every rank's on its mesh: the rows each rank owns placed at their global ids."""
        parts: dict[ElemType, list[tuple[_types.IntArray, np.ndarray]]] = {}
        for value, mesh in zip(values, rank_meshes):
            list_group_elem = mesh.get_list_group_elem()
            splits = np.cumsum(
                [group_elem.num_elements for group_elem in list_group_elem]
            )[:-1]
            for group_elem, part in zip(list_group_elem, np.split(value, splits)):
                owned = mpi._get_owned(group_elem._element_owners, group_elem.rank)
                rows = (group_elem._global_elements[owned], part[owned])
                parts.setdefault(group_elem.elem_type, []).append(rows)
        return np.concatenate(
            [
                mpi._place_rows(parts[group_elem.elem_type], group_elem.num_elements)
                for group_elem in whole_mesh.get_list_group_elem()
            ]
        )


def load_simu(folder: str, filename: str = "simulation", gather=False) -> _Simu:
    """Loads the simulation from the specified folder; under MPI a simulation saved over as many ranks, each rank its partition, to resume it.

    Parameters
    ----------
    folder : str
        simulation's folder.
    filename : str, optional
        The simualtion's name, by default "simulation".
    gather : bool, optional
        Gather simu on root rank, by default False.

    Returns
    -------
    _Simu
        The loaded simulation.
    """

    path_simu = paths.join(folder, f"{filename}.pickle")
    ranks = 0
    while paths.exists(paths.join(folder, f"Rank{ranks}", f"{filename}.pickle")):
        ranks += 1
    if mpi.SIZE > 1:
        if ranks != mpi.SIZE:
            raise ValueError(
                f"{folder} holds a simulation saved over {ranks or 1} rank(s): load it on as many, not {mpi.SIZE}."
            )
        path_simu = paths.join(folder, f"Rank{mpi.RANK}", f"{filename}.pickle")
    elif ranks > 0 and not paths.exists(path_simu):
        rank_paths = [
            paths.join(folder, f"Rank{r}", f"{filename}.pickle") for r in range(ranks)
        ]
        simus = [__load_pickle(path, folder) for path in rank_paths]
        if any(simu is None for simu in simus):
            return None  # type: ignore [return-value]
        simus[0]._assemble_ranks(simus)
        return simus[0]
    assert paths.exists(path_simu), f"The file {path_simu} cannot be found."

    if mpi.SIZE > 1:
        simu = _iterations._run_on_all_ranks(
            mpi.COMM, __load_checked, path_simu, folder
        )
    else:
        simu = __load_pickle(path_simu, folder)
    if simu is None:
        return None  # type: ignore [return-value]
    # the same partition on the same ranks: shared again
    simu.mesh.is_partitioned = mpi.SIZE > 1

    if gather:
        simu._gather()
    return simu


def __load_checked(path: str, folder: str) -> _Simu:
    """:func:`__load_pickle`, raising when the file is empty."""
    simu = __load_pickle(path, folder)
    if simu is None:
        raise ValueError(f"{path} is empty or corrupted.")
    return simu


def __load_pickle(path: str, folder: str) -> _Simu:
    """The simulation pickled to `path`, saved in `folder`; None when the file is empty."""
    try:
        with open(path, "rb") as file:
            simu: _Simu = pickle.load(file)
    except EOFError:
        terminal.print_error(f"The file:\n{path}\nis empty or corrupted.")
        return None  # type: ignore [return-value]
    simu.folder = folder
    return simu

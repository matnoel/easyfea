# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
mesh
====

Mesh, fibers and sheets of the cardiac benchmarks (https://www.sciencedirect.com/science/article/pii/S0045782524007394), built here from OCC solids with no external data:

- the truncated ellipsoid of the monoventricular benchmark, with analytic fibers (cardiac_benchmark_toolkit, https://github.com/Reidmen/cardiac_benchmark_toolkit);
- the biventricle of the biventricular benchmark, with fibers from Laplace problems (Bayer et al. 2012).
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple

import gmsh
import numpy as np

from easyfea import simulations, viz, Mesh, ElemType, MatrixType, Mesher

from easyfea.utilities import mpi
from easyfea.utilities._types import FloatArray, IntArray

from easyfea.fem import (
    operators,
    norm,
    normalize,
    tensor_prod,
    trace,
    transpose,
    FeArray,
    Field,
)

__U = simulations.mechanics.Hyperelastic.U


class _Ellipsoid(NamedTuple):
    """Ellipsoid of `radii` along `x, y, z` at `center`."""

    center: tuple[float, float, float]
    radii: tuple[float, float, float]

    def distance(self, coord: FloatArray) -> FloatArray:
        """Signed distance (to first order) of the points `coord (n, 3)`, negative inside."""
        centered = coord - self.center
        level = np.sum((centered / self.radii) ** 2, axis=-1) - 1
        grad = 2 * np.linalg.norm(centered / np.square(self.radii), axis=-1)
        return level / np.maximum(grad, 1e-12)

    def add(self, factory, seam_up: bool = False) -> tuple[int, int]:
        """OCC solid: a unit sphere dilated by the radii (OCC has no ellipsoid), its seam in `y = 0` at `z < 0`, or `z > 0` if `seam_up`. Returns its `(dim, tag)`."""
        entity = (3, factory.addSphere(*self.center, 1.0))
        # poles on the x axis (the apexes), seam in y = 0: on z, the pole lands mid-wall
        factory.rotate([entity], *self.center, 0, 1, 0, np.pi / 2)
        factory.dilate([entity], *self.center, *self.radii)
        if seam_up:
            factory.rotate([entity], *self.center, 1, 0, 0, np.pi)
        return entity


@dataclass(frozen=True)
class _EllipsoidGeometry:
    """Truncated ellipsoid of the monoventricular benchmark (cardiac_benchmark_toolkit), long axis `x`, apex at `x < 0`. The base is the cone through the endo and epi points at `cos(mu) = COS_BASE_*` on each ellipse `(r_long cos(mu), r_short sin(mu))`."""

    ENDO: _Ellipsoid = _Ellipsoid((0.0, 0.0, 0.0), (0.09, 0.025, 0.025))
    EPI: _Ellipsoid = _Ellipsoid((0.0, 0.0, 0.0), (0.097, 0.035, 0.035))
    COS_BASE_ENDO: float = 5 / 17
    COS_BASE_EPI: float = 5 / 20


__ELLIPSOID = _EllipsoidGeometry()


@dataclass(frozen=True)
class _BiventricleGeometry:
    """The four ellipsoids of the biventricular benchmark, long axis `x`, base at `x = 0`, wall at `x > 0`. Fitted on the benchmark meshes (residual < 3e-6 m)."""

    LV_ENDO: _Ellipsoid = _Ellipsoid((0.0, 0.0, 0.0), (0.069, 0.025, 0.025))
    LV_EPI: _Ellipsoid = _Ellipsoid((0.0, 0.0, 0.0), (0.080, 0.039, 0.039))
    RV_ENDO: _Ellipsoid = _Ellipsoid((0.0, 0.0, 0.02108), (0.070, 0.033, 0.054))
    RV_EPI: _Ellipsoid = _Ellipsoid((0.0, 0.0, 0.02), (0.075, 0.038, 0.059))


__BIVENTRICLE = _BiventricleGeometry()


__Distance = Callable[[FloatArray], FloatArray]
"""Distance `(n,)`, signed or not, of the points `(n, 3)` to a surface."""


def __set_surface_tags(
    mesh: Mesh,
    dict_distances: dict[str, __Distance],
    tol: float = 1e-6,
) -> None:
    """Tags the triangles of the mesh's 2D group whose nodes all lie within `tol` of a surface, for each `name: distance` of `dict_distances`. A triangle goes to the first name that takes it. Under MPI, a rank holding no node of a surface keeps its name, empty."""
    group_elem = mesh.get_list_group_elem(2)[0]
    tagged = np.zeros(group_elem.num_elements, dtype=bool)
    for name, distance in dict_distances.items():
        nodes = group_elem.nodes[np.abs(distance(group_elem.coord)) < tol]
        if nodes.size == 0:
            group_elem.set_tag(nodes, name)  # keeps the name, empty
            continue
        elements = group_elem.get_elements_nodes(nodes=nodes, exclusively=True)
        elements = elements[~tagged[elements]]
        tagged[elements] = True
        group_elem.set_tag(nodes, name, elements)


def __solve_laplace(
    mesh: Mesh,
    nodes_zero: IntArray,
    nodes_one: IntArray,
    field_name: str = "u",
) -> FloatArray:
    """Nodal solution of `-div(grad u) = 0` with `u = 0` on `nodes_zero` and `u = 1` on `nodes_one`.

    Solved with MUMPS: the default iterative solver is not accurate enough for the fibers.
    """
    simu = simulations.Custom(
        mesh,
        [Field(field_name, 1)],
        [simulations.Term("K", operators.bilinear.grad_u_grad_v)],
    )
    simu._set_solver_petsc4py_options("preonly", "lu", "mumps")
    simu.add_dirichlet(nodes_zero, [0.0], [field_name])
    simu.add_dirichlet(nodes_one, [1.0], [field_name])
    return simu.solve()


def _get_rule(mesh: Mesh, matrix_type: MatrixType) -> MatrixType:
    """Rule the displacement integrates `matrix_type` at on the volume group (rigi, P2 on TETRA4: TETRA10's 4 points), valid on the geometry too: fibres sampled at it land on the term's points."""
    space = mesh._get_function_space(__U)
    return space.get_rule(space.get_list_group_elem(3)[0], matrix_type)


def __plot_normals(mesh: Mesh, *tags: str) -> None:
    """Normals of the surfaces `tags` from the triangle winding, the ones `following_pressure` takes."""
    plotter = viz.pyvista.plot(mesh, alpha=0.1)
    for tag in tags:
        normals, nodes = mesh.get_normals(mesh.get_nodes_tags(tag))
        viz.pyvista.plot_arrows(mesh, nodes, normals, plotter=plotter)
    plotter.show()


def __plot_fibers(
    mesh: Mesh,
    fibers_e_q: FeArray,
    sheets_e_q: FeArray,
    matrix_type: MatrixType,
) -> None:
    """Arrows of the fibre (red) and sheet (blue) directions at the quadrature points."""
    coord = mesh.group_elem.get_quadrature_coordinates(matrix_type).reshape(-1, 3)
    plotter = viz.pyvista.plot(mesh, color="gray", alpha=0.1)
    coef = mesh.get_mesh_size().mean() * 0.5
    plotter.add_arrows(
        coord,
        fibers_e_q.reshape(-1, 3),
        coef,
        color="r",
        label="fibers",
    )
    plotter.add_arrows(
        coord,
        sheets_e_q.reshape(-1, 3),
        coef,
        color="b",
        label="sheets",
    )
    plotter.show_grid()
    plotter.add_legend()
    plotter.show()


# ----------------------------------------------
# Ellipsoid
# ----------------------------------------------


def __create_ellipsoid_mesh(
    mesh_size: float,
    elem_type: ElemType = ElemType.TETRA4,
    geom: _EllipsoidGeometry = __ELLIPSOID,
) -> Mesh:
    """Truncated ellipsoid of `elem_type` (TETRA4 or TETRA10) from OCC solids: the epicardial ellipsoid minus the endocardial one, intersected with the base cone, in 4 quarters. The size grows linearly along `x` from `mesh_size / 2` at the apex to `mesh_size` at the base. Tags `endo`, `epi` and `top` (the base); the cut planes `y = 0` / `z = 0` stay unnamed."""
    mesher = Mesher(False, False)
    factory = mesher._factory

    wall, _ = factory.cut([geom.EPI.add(factory)], [geom.ENDO.add(factory)])

    # base points (x, r), r the distance to the long axis x
    (x_endo, r_endo), (x_epi, r_epi) = (
        (r_long * c, r_short * np.sqrt(1 - c**2))
        for (r_long, r_short, _), c in (
            (geom.ENDO.radii, geom.COS_BASE_ENDO),
            (geom.EPI.radii, geom.COS_BASE_EPI),
        )
    )
    # base cone: swept around x by the line base_endo -> base_epi, opening towards the apex
    slope = (r_epi - r_endo) / (x_epi - x_endo)  # dr/dx < 0
    x_tip = x_endo - r_endo / slope
    x_apex = -geom.EPI.radii[0]
    length = x_tip - 2 * x_apex
    cone = factory.addCone(x_tip, 0, 0, -length, 0, 0, 0, -slope * length)
    wall, _ = factory.intersect(wall, [(3, cone)])

    # 4 quarters split by the planes y = 0 and z = 0: the base edge is then exact in these planes, where the benchmark particles lie, and each apex is a vertex
    size = -2 * x_apex
    planes = [(2, factory.addRectangle(-size, -size, 0, 2 * size, 2 * size))]
    planes += factory.copy(planes)
    factory.rotate(planes[1:], 0, 0, 0, 1, 0, 0, np.pi / 2)
    factory.fragment(wall, planes)
    # the plane parts outside the wall
    factory.remove(factory.getEntities(2), recursive=True)

    mesher._set_physical_groups()

    # mesh size: mesh_size / 2 at the apex, mesh_size at the base
    field = gmsh.model.mesh.field.add("MathEval")
    gmsh.model.mesh.field.setString(
        field,
        "F",
        f"{mesh_size / 2} * (1 + (x + {-x_apex}) / {x_endo - x_apex})",
    )
    gmsh.model.mesh.field.setAsBackgroundMesh(field)
    for option in ("ExtendFromBoundary", "FromPoints", "FromCurvature"):
        gmsh.option.setNumber(f"Mesh.MeshSize{option}", 0)

    mesher._generate_mesh(3, elem_type)
    mesh = mesher._get_mesh()

    def get_distance_to_base(coord: FloatArray) -> FloatArray:
        # (x, r) to the line swept into the base cone
        x, r = coord[:, 0], np.hypot(coord[:, 1], coord[:, 2])
        return (r - r_endo - slope * (x - x_endo)) / np.hypot(1, slope)

    __set_surface_tags(
        mesh,
        {
            "endo": geom.ENDO.distance,
            "epi": geom.EPI.distance,
            "top": get_distance_to_base,
        },
    )

    return mesh


def __get_ellipsoid_fibers(
    mesh: Mesh,
    matrix_type: MatrixType,
    alpha_endo: float = -60.0,
    alpha_epi: float = 60.0,
    geom: _EllipsoidGeometry = __ELLIPSOID,
) -> tuple[FeArray, FeArray]:
    """Fibers and sheets of the ellipsoid at the quadrature points (cardiac_benchmark_toolkit).

    `mesh` needs the tags `endo` and `epi`.
    The helix angle turns the circumferential direction towards the meridian, from `alpha_endo` to `alpha_epi`, in degrees.
    """
    rule = _get_rule(mesh, matrix_type)
    group_elem = mesh.group_elem

    # transmural distance: 0 on the endocardium, 1 on the epicardium
    endo, epi = (mesh.get_nodes_tags(tag, field=__U) for tag in ("endo", "epi"))
    td_n = __solve_laplace(mesh, endo, epi)
    td = group_elem.interpolate_at_quadrature_points(td_n, rule)
    coord = group_elem.get_quadrature_coordinates(rule)
    x, y, z = coord[..., 0], coord[..., 1], coord[..., 2]

    # radii of the ellipsoid through the point
    r_long, r_short = (
        r_endo + (r_epi - r_endo) * td
        for r_endo, r_epi in zip(geom.ENDO.radii[:2], geom.EPI.radii[:2])
    )
    meridian = normalize(
        np.stack(
            [
                -(r_long**2) * (y**2 + z**2),
                r_short**2 * x * y,
                r_short**2 * x * z,
            ],
            axis=-1,
        )
    )
    circumferential = normalize(np.stack([np.zeros_like(x), -z, y], axis=-1))

    alpha = np.deg2rad(alpha_endo + (alpha_epi - alpha_endo) * td)[..., None]
    fibers = np.sin(alpha) * meridian + np.cos(alpha) * circumferential
    sheets = np.cross(fibers, np.cross(meridian, circumferential))

    return FeArray.asfearray(fibers), FeArray.asfearray(sheets)


def get_ellipsoid_mesh(
    mesh_size: float = 0.03,
    matrix_type: MatrixType = MatrixType.RIGI,
    elem_type: ElemType = ElemType.TETRA4,
    order: int = 1,
    plot_mesh: bool = False,
    plot_tags: bool = False,
    plot_normals: bool = False,
    plot_fibers: bool = False,
) -> tuple[Mesh, FeArray, FeArray]:
    """Ellipsoid meshed at `mesh_size` in `elem_type` (TETRA4: the benchmark's straight tetrahedra, TETRA10: curved walls) with its tags, the displacement on the Lagrange elements of `order` (2 on TETRA4: the benchmark's P2, non-isoparametric), and the fibers/sheets at the rule it integrates `matrix_type` at."""

    mesh = __create_ellipsoid_mesh(mesh_size, elem_type)

    if plot_mesh:
        viz.pyvista.plot_mesh(mesh).show()

    if plot_tags:
        viz.pyvista.plot_tags(mesh, use_color_cycler=True).show()

    if plot_normals:
        __plot_normals(mesh, "endo")

    mesh = mesh._with_function_space(__U, order)

    matrix_type = _get_rule(mesh, matrix_type)
    fibers_e_q, sheets_e_q = __get_ellipsoid_fibers(mesh, matrix_type)

    if plot_fibers:
        __plot_fibers(mesh, fibers_e_q, sheets_e_q, matrix_type)

    return mesh, fibers_e_q, sheets_e_q


# ----------------------------------------------
# Biventricle
# ----------------------------------------------


def __create_biventricular_mesh(
    mesh_size: float,
    elem_type: ElemType = ElemType.TETRA4,
    geom: _BiventricleGeometry = __BIVENTRICLE,
) -> Mesh:
    """Biventricle of `elem_type` (TETRA4 or TETRA10) from OCC solids: `(LV_EPI + RV_EPI) - LV_ENDO - (RV_ENDO - LV_EPI)`, kept at `x >= 0`.

    Tags `top`, `endo_lv`, `endo_rv` (with the septum) and `epi`, see :func:`__set_biventricular_tags`.
    """
    mesher = Mesher(False, False)
    factory = mesher._factory

    def add(ellipsoid: _Ellipsoid) -> tuple[int, int]:
        # seam up: the epicardia touch at z < 0, and OCC fails to fuse two surfaces
        # tangent on a seam
        return ellipsoid.add(factory, seam_up=True)

    outer, _ = factory.fuse([add(geom.LV_EPI)], [add(geom.RV_EPI)])
    # the RV cavity stops at the LV epicardium: the septum
    rv_cavity, _ = factory.cut([add(geom.RV_ENDO)], [add(geom.LV_EPI)])
    wall, _ = factory.cut(outer, [add(geom.LV_ENDO), *rv_cavity])
    size = 2 * max(
        max(radii) + max(np.abs(center)) for center, radii in vars(geom).values()
    )
    box = factory.addBox(0, -size, -size, size, 2 * size, 2 * size)
    factory.intersect(wall, [(3, box)])

    mesher._set_physical_groups()
    mesher.set_mesh_size(mesh_size)
    mesher._generate_mesh(3, elem_type)
    mesh = mesher._get_mesh()

    __set_biventricular_tags(mesh, geom)

    return mesh


def __set_biventricular_tags(
    mesh: Mesh, geom: _BiventricleGeometry = __BIVENTRICLE, tol: float = 1e-6
) -> None:
    """Tags `top`, `endo_lv`, `endo_rv` and `epi` from the distances to the base plane and the ellipsoids.

    The septum (the LV epicardium inside the RV cavity) is part of `endo_rv`.
    """

    def get_distance_to_endo_rv(coord: FloatArray) -> FloatArray:
        in_rv_cavity = geom.RV_ENDO.distance(coord) < tol
        septum = np.where(in_rv_cavity, np.abs(geom.LV_EPI.distance(coord)), np.inf)
        return np.minimum(np.abs(geom.RV_ENDO.distance(coord)), septum)

    def get_distance_to_epi(coord: FloatArray) -> FloatArray:
        out_rv_cavity = geom.RV_ENDO.distance(coord) > -tol
        lv_epi = np.where(out_rv_cavity, np.abs(geom.LV_EPI.distance(coord)), np.inf)
        return np.minimum(np.abs(geom.RV_EPI.distance(coord)), lv_epi)

    __set_surface_tags(
        mesh,
        {
            "top": lambda coord: coord[:, 0],
            "endo_lv": geom.LV_ENDO.distance,
            "endo_rv": get_distance_to_endo_rv,
            "epi": get_distance_to_epi,
        },
        tol,
    )


def __rotate(frame: FeArray, axis: FeArray, angle: FeArray) -> FeArray:
    """Rotates the columns of `frame` by `angle` (rad) about the unit `axis`."""
    cos, sin = np.cos(angle)[..., None, None], np.sin(angle)[..., None, None]
    axis_x_frame = FeArray.asfearray(np.cross(axis[..., None], frame, axis=-2))
    return (
        cos * frame + sin * axis_x_frame + (1 - cos) * tensor_prod(axis, axis @ frame)
    )


def __get_frame(k: FeArray, g: FeArray, alpha: FeArray) -> FeArray:
    """Frame `(e0, e1, e2)` with `e1` along `k` and `e2` along `g`, rotated by `alpha` (rad) about `e2`."""
    e1 = normalize(k)
    e2 = normalize(g - e1.dot(g)[..., None] * e1)
    e0 = FeArray.asfearray(np.cross(e1, e2))
    return __rotate(np.stack([e0, e1, e2], axis=-1), e2, alpha)


__FLIPS = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
"""Sign flips giving the 4 equivalent frames (two axes flipped)."""


def __bislerp(frame_a: FeArray, frame_b: FeArray, t: FeArray) -> FeArray:
    """Rotates `frame_a` towards `frame_b` by the fraction `t`, from its closest equivalent frame."""
    dots = (frame_a * frame_b).sum(axis=-2)  # diagonal of a.T @ b
    flips = FeArray.asfearray(__FLIPS[np.argmax(dots @ __FLIPS.T, axis=-1)])
    frame_a = frame_a * flips[..., None, :]
    # rotation from a to b: its angle and axis
    R = frame_b @ transpose(frame_a)
    sin_axis = np.stack(
        [
            R[..., 2, 1] - R[..., 1, 2],
            R[..., 0, 2] - R[..., 2, 0],
            R[..., 1, 0] - R[..., 0, 1],
        ],
        axis=-1,
    )  # 2 sin(angle) axis
    angle = np.arctan2(norm(sin_axis, axis=-1) / 2, (trace(R) - 1) / 2)
    return __rotate(frame_a, normalize(sin_axis), t * angle)


def __get_biventricular_fibers(
    mesh: Mesh,
    matrix_type: MatrixType,
    alpha_endo: float = 60.0,
    alpha_epi: float = -60.0,
) -> tuple[FeArray, FeArray]:
    """Fibers and sheets of a biventricle at the quadrature points (Bayer et al. 2012, https://doi.org/10.1007/s10439-012-0593-5).

    `mesh` needs the tags `top`, `endo_lv`, `endo_rv` and `epi`, with the base at `x = 0`.
    The helix angle turns the frame about the transmural direction, from `alpha_endo` (LV endocardium) to `alpha_epi` (RV endocardium and epicardium), in degrees: its sign is the opposite of the ellipsoid's for the same fiber.
    The points are the displacement's; the Laplace problems are solved in P2.
    """
    rule = _get_rule(mesh, matrix_type)
    # P2 whatever the displacement's order: in P1, a tetrahedron of a wall one element
    # thick can have all its nodes where phi = 0, and then grad phi = 0
    phi = "phi"
    mesh = mesh._with_function_space(phi, 2)
    space = mesh._get_function_space(phi)
    group_elem = space.get_list_group_elem(3)[0]

    def get_nodes(*tags: str) -> IntArray:
        return mesh.get_nodes_tags(*tags, field=phi)

    def solve(nodes_zero: IntArray, nodes_one: IntArray) -> tuple[FeArray, FeArray]:
        """The Laplace solution and its gradient at the points."""
        u_n = __solve_laplace(mesh, nodes_zero, nodes_one, phi)
        u_e_q = group_elem.interpolate_at_quadrature_points(u_n, rule)
        return u_e_q, group_elem.get_gradient(u_n, rule)[..., 0, :]

    # apex: the epicardial node furthest from the base, on the rank(s) holding it
    epi = get_nodes("epi")
    x_epi = space.get_mesh().coord[epi, 0]
    apex = epi[x_epi == mpi.reduce_max(x_epi.max(initial=-np.inf), mesh.comm)]

    phi_lv, grad_lv = solve(get_nodes("epi", "endo_rv"), get_nodes("endo_lv"))
    phi_rv, grad_rv = solve(get_nodes("epi", "endo_lv"), get_nodes("endo_rv"))
    phi_epi, grad_epi = solve(get_nodes("endo_lv", "endo_rv"), get_nodes("epi"))
    _, grad_psi = solve(apex, get_nodes("top"))
    for name, grad in (
        ("phi_lv", grad_lv),
        ("phi_rv", grad_rv),
        ("phi_epi", grad_epi),
        ("psi", grad_psi),
    ):
        num_zeros = np.sum(norm(grad, axis=-1) == 0)
        if num_zeros > 0:
            raise ValueError(f"grad {name} vanishes at {num_zeros} quadrature points.")

    with np.errstate(invalid="ignore", divide="ignore"):
        w = np.where(phi_lv + phi_rv > 0, phi_rv / (phi_lv + phi_rv), 0.5)
    w, t = np.clip(w, 0, 1), np.clip(phi_epi, 0, 1)

    # alpha_endo in the LV, -alpha_endo in the RV
    alpha_endo_e_q = np.deg2rad(alpha_endo * (1 - 2 * w))
    alpha_wall_e_q = np.deg2rad(alpha_endo * (1 - t) + alpha_epi * t)
    frame_lv = __get_frame(grad_psi, -grad_lv, alpha_endo_e_q)
    frame_rv = __get_frame(grad_psi, grad_rv, alpha_endo_e_q)
    frame_epi = __get_frame(grad_psi, grad_epi, alpha_wall_e_q)
    frame = __bislerp(__bislerp(frame_lv, frame_rv, w), frame_epi, t)

    return frame[..., 0], frame[..., 1]


def get_biventricular_mesh(
    mesh_size: float = 0.01,
    matrix_type: MatrixType = MatrixType.RIGI,
    elem_type: ElemType = ElemType.TETRA4,
    order: int = 1,
    plot_mesh: bool = False,
    plot_tags: bool = False,
    plot_normals: bool = False,
    plot_fibers: bool = False,
) -> tuple[Mesh, FeArray, FeArray]:
    """Biventricle meshed at `mesh_size` in `elem_type` (TETRA4: the benchmark's straight tetrahedra, TETRA10: curved walls) with its tags, the displacement on the Lagrange elements of `order` (2 on TETRA4: the benchmark's P2, non-isoparametric), and the fibers/sheets at the rule it integrates `matrix_type` at."""

    mesh = __create_biventricular_mesh(mesh_size, elem_type)

    if plot_mesh:
        viz.pyvista.plot_mesh(mesh).show()

    if plot_tags:
        viz.pyvista.plot_tags(mesh, use_color_cycler=True).show()

    if plot_normals:
        __plot_normals(mesh, "endo_lv", "endo_rv")

    mesh = mesh._with_function_space(__U, order)

    matrix_type = _get_rule(mesh, matrix_type)
    fibers_e_q, sheets_e_q = __get_biventricular_fibers(mesh, matrix_type)

    if plot_fibers:
        __plot_fibers(mesh, fibers_e_q, sheets_e_q, matrix_type)

    return mesh, fibers_e_q, sheets_e_q

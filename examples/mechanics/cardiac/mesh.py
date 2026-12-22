# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
mesh
====

Mesh, fibers and sheets for the cardiac benchmark.

Reproduces *Benchmark 1: monoventricular mechanics* (§3) of the cardiac elastodynamics benchmark, Comput. Methods Appl. Mech. Engrg.: https://www.sciencedirect.com/science/article/pii/S0045782524007394

The ellipsoid is meshed here at any size (:func:`get_ellipsoid_mesh`) from OCC solids, and its fibers/sheets are built analytically (truncated-ellipsoid geometry + transmural Laplace problem), so it needs no external data. The geometry is the benchmark's; the fiber expressions are ported from the ``cardiac_benchmark_toolkit`` (https://github.com/Reidmen/cardiac_benchmark_toolkit).
"""

import os
from collections.abc import Callable
from dataclasses import dataclass

import gmsh
import numpy as np

try:
    import h5py
except ModuleNotFoundError as err:
    raise Exception("h5py must be installed!") from err
import meshio

from easyfea import paths, simulations, viz, Mesh, ElemType, MatrixType, Mesher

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

DATA_DIR = paths.join(paths.dirname(), "data")

U = simulations.mechanics.Hyperelastic.U


@dataclass(frozen=True)
class EllipsoidGeometry:
    """Truncated-ellipsoid geometry + fibre-angle parameters of the cardiac-mechanics benchmark, from cardiac_benchmark_toolkit (`data.DEFAULTS` and `mesh_generation.py`). Long axis `x`, apex at `x = -R_LONG_*`. The base is the cone swept around `x` by the segment joining the endo and epi base points, at `cos(mu) = COS_BASE_*` on each ellipse `(R_LONG cos(mu), R_SHORT sin(mu))`."""

    R_SHORT_ENDO: float = 0.025  # endocardial short-axis radius [m]
    R_SHORT_EPI: float = 0.035  # epicardial  short-axis radius [m]
    R_LONG_ENDO: float = 0.09  # endocardial long-axis  radius [m]
    R_LONG_EPI: float = 0.097  # epicardial  long-axis  radius [m]
    COS_BASE_ENDO: float = 5 / 17  # endocardial base point
    COS_BASE_EPI: float = 5 / 20  # epicardial  base point
    ALPHA_ENDO: float = -60.0  # fibre helix angle on endocardium [deg]
    ALPHA_EPI: float = +60.0  # fibre helix angle on epicardium  [deg]


ELLIPSOID = EllipsoidGeometry()

Ellipsoid = tuple[tuple[float, float, float], tuple[float, float, float]]
"""`(center, radii)` of an ellipsoid, the radii along `x, y, z`."""


@dataclass(frozen=True)
class BiventricleGeometry:
    """The four ellipsoids of the biventricular benchmark, long axis `x`, base at `x = 0`, wall at `x > 0`. Fitted on the benchmark meshes (residual < 3e-6 m)."""

    LV_ENDO: Ellipsoid = ((0.0, 0.0, 0.0), (0.069, 0.025, 0.025))
    LV_EPI: Ellipsoid = ((0.0, 0.0, 0.0), (0.080, 0.039, 0.039))
    RV_ENDO: Ellipsoid = ((0.0, 0.0, 0.02108), (0.070, 0.033, 0.054))
    RV_EPI: Ellipsoid = ((0.0, 0.0, 0.02), (0.075, 0.038, 0.059))


BIVENTRICLE = BiventricleGeometry()


def _solve_laplace(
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


def _compute_fiber_directions(
    coord: FloatArray,
    td: FloatArray,
    geom: EllipsoidGeometry = ELLIPSOID,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Analytic fibre / sheet / sheet-normal triad at each node, vectorised over all nodes. Ported from the per-point `FiberExpression` / `SheetNormalExpression` / `SheetExpression` of cardiac_benchmark_toolkit; the local (e_u, e_v) frame comes from the derivative of the prolate-spheroidal parametrisation, the fibre is that frame rotated by the transmural-interpolated helix angle, the sheet-normal is `e_u x e_v`, and the sheet is `f0 x n0`.

    Works for any leading shape: pass nodal coordinates `(nn, 3)` with `td (nn,)`, or quadrature-point coordinates `(ne, nq, 3)` with `td (ne, nq)`.

    Parameters
    ----------
    coord : (..., 3) array — evaluation-point coordinates (nodes or quadrature points).
    td : (...) array — transmural distance in [0, 1] (0 = endo, 1 = epi), broadcasting with `coord[..., 0]`.

    Returns
    -------
    (f0, s0, n0) — each a `(..., 3)` unit-vector field (fibre, sheet, sheet-normal)."""

    x, y, z = coord[..., 0], coord[..., 1], coord[..., 2]

    # transmural interpolation of the ellipsoid radii
    r_s = geom.R_SHORT_ENDO + (geom.R_SHORT_EPI - geom.R_SHORT_ENDO) * td
    r_l = geom.R_LONG_ENDO + (geom.R_LONG_EPI - geom.R_LONG_ENDO) * td

    # prolate-spheroidal-like angles (u, v) from the Cartesian coordinates
    u = np.arctan2(np.sqrt(y * y + z * z) / r_s, x / r_l)
    v = np.where(u < 1e-7, 0.0, np.pi - np.arctan2(z, -y))

    cos_u, sin_u = np.cos(u), np.sin(u)
    cos_v, sin_v = np.cos(v), np.sin(v)

    # columns e_u, e_v of the derivative matrix D(e_t, e_u, e_v); e_t (first column) is unused
    e_u = np.stack([-r_l * sin_u, r_s * cos_u * cos_v, r_s * cos_u * sin_v], axis=-1)
    e_v = np.stack(
        [np.zeros_like(u), -r_s * sin_u * sin_v, r_s * sin_u * cos_v], axis=-1
    )
    e_u /= np.linalg.norm(e_u, axis=-1, keepdims=True)
    e_v /= np.linalg.norm(e_v, axis=-1, keepdims=True)

    # rotate (e_u, e_v) by the transmural-interpolated helix angle to get the fibre
    alpha = (geom.ALPHA_ENDO + (geom.ALPHA_EPI - geom.ALPHA_ENDO) * td) * np.pi / 180
    f0 = np.sin(alpha)[..., None] * e_u + np.cos(alpha)[..., None] * e_v

    n0 = np.cross(e_u, e_v)
    n0 /= np.linalg.norm(n0, axis=-1, keepdims=True)

    s0 = np.cross(f0, n0)
    s0 /= np.linalg.norm(s0, axis=-1, keepdims=True)

    return f0, s0, n0


def _get_rule(mesh: Mesh, matrix_type: MatrixType) -> MatrixType:
    """Rule the displacement integrates `matrix_type` at on the volume group (rigi, P2 on TETRA4: TETRA10's 4 points), valid on the geometry too: fibres sampled at it land on the term's points."""
    space = mesh._get_function_space(U)
    return space.get_rule(space.get_list_group_elem(3)[0], matrix_type)


def _plot_fibers(
    mesh: Mesh,
    fibers_e_q: FeArray,
    sheets_e_q: FeArray,
    matrix_type: MatrixType,
) -> None:
    """Arrows of the fibre (red) and sheet (blue) directions at the quadrature points."""
    coord = np.asarray(mesh.group_elem.get_quadrature_coordinates(matrix_type)).reshape(
        -1, 3
    )
    plotter = viz.pyvista.plot(mesh, color="gray", alpha=0.1)
    coef = mesh.get_mesh_size().mean() * 0.5
    plotter.add_arrows(
        coord,
        np.asarray(fibers_e_q).reshape(-1, 3),
        coef,
        color="r",
        label="fibers",
    )
    plotter.add_arrows(
        coord,
        np.asarray(sheets_e_q).reshape(-1, 3),
        coef,
        color="b",
        label="sheets",
    )
    plotter.show_grid()
    plotter.add_legend()
    plotter.show()


def _get_fibers_analytic(
    mesh: Mesh,
    endo_nodes: IntArray,
    epi_nodes: IntArray,
    matrix_type: MatrixType,
) -> tuple[FeArray, FeArray]:
    """Analytic source: solve the transmural distance, interpolate it to the quadrature points, then evaluate the analytic triad directly at the quadrature-point coordinates. The frame is exact and orthonormal at every quadrature point, so no node->Gauss interpolation of the vectors and no Gram-Schmidt are needed."""
    # transmural distance: 0 on the endocardium, 1 on the epicardium
    td_n = _solve_laplace(mesh, endo_nodes, epi_nodes)

    coord_e_q = np.asarray(
        mesh.group_elem.get_quadrature_coordinates(matrix_type)
    )  # (ne, nq, 3)
    td_e_q = np.asarray(
        mesh.group_elem.interpolate_at_quadrature_points(td_n, matrix_type)
    )  # (ne, nq)

    fibers_e_q, sheets_e_q, _ = _compute_fiber_directions(coord_e_q, td_e_q)

    return FeArray(fibers_e_q), FeArray(sheets_e_q)


def _get_ellipsoid_base_points(
    geom: EllipsoidGeometry = ELLIPSOID,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """`(x, r)` of the endo and epi base points, `r` being the distance to the long axis `x`."""
    return tuple(  # type: ignore [return-value]
        (r_long * c, r_short * np.sqrt(1 - c**2))
        for r_long, r_short, c in (
            (geom.R_LONG_ENDO, geom.R_SHORT_ENDO, geom.COS_BASE_ENDO),
            (geom.R_LONG_EPI, geom.R_SHORT_EPI, geom.COS_BASE_EPI),
        )
    )


def _add_ellipsoid(
    mesher: Mesher,
    center: tuple[float, float, float],
    radii: tuple[float, float, float],
) -> tuple[int, int]:
    """OCC ellipsoid of `radii` along `x, y, z` at `center`: a unit sphere dilated by the radii (OCC has no ellipsoid solid). Returns its `(dim, tag)`."""
    factory = mesher._factory
    tag = factory.addSphere(*center, 1.0)
    # poles on the x axis (the apexes), seam in y = 0: on z, the pole lands mid-wall
    factory.rotate([(3, tag)], *center, 0, 1, 0, np.pi / 2)
    factory.dilate([(3, tag)], *center, *radii)
    return (3, tag)


Distance = Callable[[FloatArray], FloatArray]
"""Distance `(n,)` of the points `(n, 3)` to a surface."""


def _get_ellipsoid_distance(coord: FloatArray, ellipsoid: Ellipsoid) -> FloatArray:
    """Signed distance (to first order) of the points `coord (n, 3)` to `ellipsoid`, negative inside."""
    center, radii = ellipsoid
    centered = coord - np.asarray(center)
    level = np.sum((centered / radii) ** 2, axis=-1) - 1
    grad = 2 * np.linalg.norm(centered / np.square(radii), axis=-1)
    return level / np.maximum(grad, 1e-12)


def _set_surface_tags(
    mesh: Mesh,
    dict_distances: dict[str, Distance],
    tol: float = 1e-6,
) -> None:
    """Tags the triangles of the mesh's 2D group whose nodes all lie within `tol` of a surface, for each `name: distance` of `dict_distances`. A triangle goes to the first name that takes it. Under MPI, a rank holding no node of a surface keeps its name, empty."""
    group_elem = mesh.get_list_group_elem(2)[0]
    tagged = np.zeros(group_elem.num_elements, dtype=bool)
    for name, distance in dict_distances.items():
        nodes = group_elem.nodes[distance(group_elem.coord) < tol]
        elements = group_elem.get_elements_nodes(nodes=nodes, exclusively=True)
        elements = elements[~tagged[elements]]
        tagged[elements] = True
        group_elem.set_tag(nodes, name, elements)


def _create_ellipsoid_mesh(
    mesh_size: float, geom: EllipsoidGeometry = ELLIPSOID
) -> Mesh:
    """TETRA4 truncated ellipsoid from OCC solids: the epicardial ellipsoid minus the endocardial one, intersected with the base cone, in 4 quarters. The size grows linearly along `x` from `mesh_size / 2` at the apex to `mesh_size` at the base. Tags `endo`, `epi` and `top` (the base), set on the mesh from the node coordinates by :func:`_set_surface_tags`; the cut planes `y = 0` / `z = 0` stay unnamed."""
    mesher = Mesher(False, False)
    factory = mesher._factory

    epi = _add_ellipsoid(
        mesher,
        (0, 0, 0),
        (geom.R_LONG_EPI, geom.R_SHORT_EPI, geom.R_SHORT_EPI),
    )
    endo = _add_ellipsoid(
        mesher,
        (0, 0, 0),
        (geom.R_LONG_ENDO, geom.R_SHORT_ENDO, geom.R_SHORT_ENDO),
    )
    wall, _ = factory.cut([epi], [endo])

    # base cone: swept around x by the line base_endo -> base_epi, opening towards the apex
    (x_endo, r_endo), (x_epi, r_epi) = _get_ellipsoid_base_points(geom)
    slope = (r_epi - r_endo) / (x_epi - x_endo)  # dr/dx < 0
    x_tip = x_endo - r_endo / slope
    length = x_tip + 2 * geom.R_LONG_EPI
    cone = factory.addCone(x_tip, 0, 0, -length, 0, 0, 0, -slope * length)
    wall, _ = factory.intersect(wall, [(3, cone)])

    # 4 quarters split by the planes y = 0 and z = 0: the base edge is then exact in these planes, where the benchmark particles lie, and each apex is a vertex
    size = 2 * geom.R_LONG_EPI
    planes = [(2, factory.addRectangle(-size, -size, 0, 2 * size, 2 * size))]
    planes += factory.copy(planes)
    factory.rotate(planes[1:], 0, 0, 0, 1, 0, 0, np.pi / 2)
    factory.fragment(wall, planes)
    # the plane parts outside the wall
    factory.remove(factory.getEntities(2), recursive=True)

    mesher._set_physical_groups()

    # mesh size: mesh_size / 2 at the apex, mesh_size at the base
    field = gmsh.model.mesh.field.add("MathEval")
    x_apex = -geom.R_LONG_EPI
    gmsh.model.mesh.field.setString(
        field,
        "F",
        f"{mesh_size / 2} * (1 + (x + {-x_apex}) / {x_endo - x_apex})",
    )
    gmsh.model.mesh.field.setAsBackgroundMesh(field)
    for option in ("ExtendFromBoundary", "FromPoints", "FromCurvature"):
        gmsh.option.setNumber(f"Mesh.MeshSize{option}", 0)

    mesher._generate_mesh(3, ElemType.TETRA4)
    mesh = mesher._get_mesh()

    def get_distance_to_ellipsoid(r_long: float, r_short: float) -> Distance:
        ellipsoid = ((0.0, 0.0, 0.0), (r_long, r_short, r_short))
        return lambda coord: np.abs(_get_ellipsoid_distance(coord, ellipsoid))

    def get_distance_to_base(coord: FloatArray) -> FloatArray:
        # (x, r) to the line swept into the base cone
        x, r = coord[:, 0], np.hypot(coord[:, 1], coord[:, 2])
        return np.abs(r - r_endo - slope * (x - x_endo)) / np.hypot(1, slope)

    _set_surface_tags(
        mesh,
        {
            "endo": get_distance_to_ellipsoid(geom.R_LONG_ENDO, geom.R_SHORT_ENDO),
            "epi": get_distance_to_ellipsoid(geom.R_LONG_EPI, geom.R_SHORT_EPI),
            "top": get_distance_to_base,
        },
    )

    return mesh


def get_ellipsoid_mesh(
    mesh_size: float = 0.03,
    matrix_type: MatrixType = MatrixType.RIGI,
    order: int = 1,
    plot_mesh: bool = False,
    plot_tags: bool = False,
    plot_normals: bool = False,
    plot_fibers: bool = False,
) -> tuple[Mesh, FeArray, FeArray]:
    """TETRA4 ellipsoid meshed at `mesh_size` (:func:`_create_ellipsoid_mesh`) with its tags, the displacement on the Lagrange elements of `order` (2: TETRA10 over the TETRA4 geometry), and the analytic fibers/sheets at the rule it integrates `matrix_type` at."""

    # Mesh -------------------------

    mesh = _create_ellipsoid_mesh(mesh_size)

    if plot_mesh:
        viz.pyvista.plot_mesh(mesh).show()

    assert mesh.elem_type == ElemType.TETRA4

    if plot_tags:
        viz.pyvista.plot_tags(mesh, use_color_cycler=True).show()

    if plot_normals:
        # the endocardial normals from the triangle winding, the ones `following_pressure` takes
        plotter = viz.pyvista.plot(mesh, alpha=0.1)
        normals, nodes = mesh.get_normals(mesh.get_nodes_tags("endo"))
        viz.pyvista.plot_arrows(mesh, nodes, normals, plotter=plotter)
        plotter.show()

    mesh = mesh._with_function_space(U, order)

    # fiber + sheet on the quadrature points -------------------------
    matrix_type = _get_rule(mesh, matrix_type)
    fibers_e_q, sheets_e_q = _get_fibers_analytic(
        mesh,
        mesh.get_nodes_tags("endo", field=U),
        mesh.get_nodes_tags("epi", field=U),
        matrix_type,
    )

    # f _|_ s at every quadrature point, by construction
    assert np.all(np.abs(fibers_e_q @ sheets_e_q) < 1e-12)

    if plot_fibers:
        _plot_fibers(mesh, fibers_e_q, sheets_e_q, matrix_type)

    return mesh, fibers_e_q, sheets_e_q


def _rotate(frame: FeArray, axis: FeArray, angle: FeArray) -> FeArray:
    """Rotates the columns of `frame` by `angle` (rad) about the unit `axis`."""
    cos, sin = np.cos(angle)[..., None, None], np.sin(angle)[..., None, None]
    axis_x_frame = FeArray.asfearray(np.cross(axis[..., None], frame, axis=-2))
    return (
        cos * frame + sin * axis_x_frame + (1 - cos) * tensor_prod(axis, axis @ frame)
    )


def _get_frame(k: FeArray, g: FeArray, alpha: FeArray) -> FeArray:
    """Frame `(e0, e1, e2)` with `e1` along `k` and `e2` along `g`, rotated by `alpha` (rad) about `e2`."""
    e1 = normalize(k)
    e2 = normalize(g - e1.dot(g)[..., None] * e1)
    e0 = FeArray.asfearray(np.cross(e1, e2))
    return _rotate(np.stack([e0, e1, e2], axis=-1), e2, alpha)


_FLIPS = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
"""Sign flips giving the 4 equivalent frames (two axes flipped)."""


def _bislerp(frame_a: FeArray, frame_b: FeArray, t: FeArray) -> FeArray:
    """Rotates `frame_a` towards `frame_b` by the fraction `t`, from its closest equivalent frame."""
    dots = (frame_a * frame_b).sum(axis=-2)  # diagonal of a.T @ b
    flips = FeArray.asfearray(_FLIPS[np.argmax(dots @ _FLIPS.T, axis=-1)])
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
    return _rotate(frame_a, normalize(sin_axis), t * angle)


def _get_biventricular_fibers(
    mesh: Mesh,
    matrix_type: MatrixType,
    alpha_endo: float = 60.0,
    alpha_epi: float = -60.0,
) -> tuple[FeArray, FeArray]:
    """Fibers and sheets of a biventricle at the quadrature points (Bayer et al. 2012, https://doi.org/10.1007/s10439-012-0593-5).

    `mesh` needs the tags `top`, `endo_lv`, `endo_rv` and `epi`, with the base at `x = 0`.
    The helix angle goes from `alpha_endo` (LV endocardium) to `alpha_epi` (RV endocardium and epicardium), in degrees.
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
        u_n = _solve_laplace(mesh, nodes_zero, nodes_one, phi)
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
    frame_lv = _get_frame(grad_psi, -grad_lv, alpha_endo_e_q)
    frame_rv = _get_frame(grad_psi, grad_rv, alpha_endo_e_q)
    frame_epi = _get_frame(grad_psi, grad_epi, alpha_wall_e_q)
    frame = _bislerp(_bislerp(frame_lv, frame_rv, w), frame_epi, t)

    return frame[..., 0], frame[..., 1]


def _dolfin_xdmf_to_meshio(xdmf_file: str) -> meshio.Mesh:
    """Convert a dolfin-written XDMF biventricular mesh to meshio."""

    h5_file = os.path.splitext(xdmf_file)[0] + ".h5"
    with h5py.File(h5_file, "r") as h5:
        points = h5["/Mesh/mesh/geometry"][:]
        tetra = h5["/Mesh/mesh/topology"][:]
        tri = h5["/MeshFunction/0/mesh/topology"][:]
        tri_tags = h5["/MeshFunction/0/values"][:].ravel().astype(np.int32)

    # keep only the marked boundary facets (drop interior facets, tag 0)
    keep = tri_tags != 0
    tri, tri_tags = tri[keep], tri_tags[keep]

    vol_tags = np.zeros(len(tetra), dtype=np.int32)
    cells = [("triangle", tri), ("tetra", tetra)]
    cell_data = {
        "gmsh:physical": [tri_tags, vol_tags],
        "gmsh:geometrical": [tri_tags, vol_tags],
    }

    return meshio.Mesh(points, cells, cell_data=cell_data)


def _create_biventricular_mesh(
    mesh_size: float, geom: BiventricleGeometry = BIVENTRICLE
) -> Mesh:
    """TETRA4 biventricle from OCC solids: `(LV_EPI + RV_EPI) - LV_ENDO - (RV_ENDO - LV_EPI)`, kept at `x >= 0`.

    Tags `top`, `endo_lv`, `endo_rv` (with the septum) and `epi`, see :func:`_set_biventricular_tags`.
    """
    mesher = Mesher(False, False)
    factory = mesher._factory

    def add(ellipsoid: Ellipsoid) -> tuple[int, int]:
        center, radii = ellipsoid
        entity = _add_ellipsoid(mesher, center, radii)
        # seam on the z > 0 side: RV_EPI touches LV_EPI at the bottom (z < 0), and OCC
        # fails to fuse two surfaces tangent on a seam
        factory.rotate([entity], *center, 1, 0, 0, np.pi)
        return entity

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
    mesher._generate_mesh(3, ElemType.TETRA4)
    mesh = mesher._get_mesh()

    _set_biventricular_tags(mesh, geom)

    return mesh


def _set_biventricular_tags(
    mesh: Mesh, geom: BiventricleGeometry = BIVENTRICLE, tol: float = 1e-6
) -> None:
    """Tags `top`, `endo_lv`, `endo_rv` and `epi` from the distances to the base plane and the ellipsoids.

    The septum (the LV epicardium inside the RV cavity) is part of `endo_rv`.
    """

    def distance(ellipsoid: Ellipsoid) -> Distance:
        return lambda coord: np.abs(_get_ellipsoid_distance(coord, ellipsoid))

    def in_rv_cavity(coord: FloatArray) -> FloatArray:
        return _get_ellipsoid_distance(coord, geom.RV_ENDO) < tol

    def out_rv_cavity(coord: FloatArray) -> FloatArray:
        return _get_ellipsoid_distance(coord, geom.RV_ENDO) > -tol

    def get_distance_to_endo_rv(coord: FloatArray) -> FloatArray:
        septum = np.where(in_rv_cavity(coord), distance(geom.LV_EPI)(coord), np.inf)
        return np.minimum(distance(geom.RV_ENDO)(coord), septum)

    def get_distance_to_epi(coord: FloatArray) -> FloatArray:
        lv_epi = np.where(out_rv_cavity(coord), distance(geom.LV_EPI)(coord), np.inf)
        return np.minimum(distance(geom.RV_EPI)(coord), lv_epi)

    _set_surface_tags(
        mesh,
        {
            "top": lambda coord: np.abs(coord[:, 0]),
            "endo_lv": distance(geom.LV_ENDO),
            "endo_rv": get_distance_to_endo_rv,
            "epi": get_distance_to_epi,
        },
        tol,
    )


def get_biventricular_mesh(
    mesh_size: float = 0.01,
    matrix_type: MatrixType = MatrixType.RIGI,
    order: int = 1,
    plot_mesh: bool = False,
    plot_tags: bool = False,
    plot_fibers: bool = False,
) -> tuple[Mesh, FeArray, FeArray]:
    """TETRA4 biventricle meshed at `mesh_size` with its tags, the displacement on the Lagrange elements of `order`, and the fibers/sheets at the rule it integrates `matrix_type` at."""

    mesh = _create_biventricular_mesh(mesh_size)

    if plot_mesh:
        viz.pyvista.plot_mesh(mesh).show()

    if plot_tags:
        viz.pyvista.plot_tags(mesh, use_color_cycler=True).show()

    mesh = mesh._with_function_space(U, order)

    matrix_type = _get_rule(mesh, matrix_type)
    fibers_e_q, sheets_e_q = _get_biventricular_fibers(mesh, matrix_type)

    if plot_fibers:
        _plot_fibers(mesh, fibers_e_q, sheets_e_q, matrix_type)

    return mesh, fibers_e_q, sheets_e_q

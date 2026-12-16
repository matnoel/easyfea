# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
mesh
====

Mesh, fibers and sheets for the cardiac benchmark.

Reproduces *Benchmark 1: monoventricular mechanics* (§3) of the cardiac elastodynamics benchmark, Comput. Methods Appl. Mech. Engrg.: https://www.sciencedirect.com/science/article/pii/S0045782524007394

Two fiber sources are supported (see :func:`get_ellipsoid_mesh`). ``"analytic"`` builds the fibers/sheets directly here (truncated-ellipsoid geometry + transmural Laplace problem) and needs no external data. ``"vtu"`` reads the ``mesh.msh`` / ``fiber.vtu`` / ``sheet.vtu`` files under ``data/``, generated with the ``cardiac_benchmark_toolkit`` (https://github.com/Reidmen/cardiac_benchmark_toolkit) — via the fork https://github.com/matnoel/cardiac_benchmark_toolkit (``morefem`` branch), which adds the export of the sheet field.
"""

from pathlib import Path
import os
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.spatial import KDTree

try:
    import h5py
except ModuleNotFoundError as err:
    raise Exception("h5py must be installed!") from err
import meshio

from easyfea import paths, models, simulations, viz, ElemType, MatrixType, Mesher
from easyfea.utilities._types import FloatArray, IntArray
from easyfea.utilities.mpi import COMM, RANK, SIZE
from easyfea.fem import FeArray, Mesh, norm

RESULTS_DIR = paths.join(paths.dirname(), "results")

DATA_DIR = paths.join(paths.dirname(), "data")


@dataclass(frozen=True)
class EllipsoidGeometry:
    """Truncated-ellipsoid geometry + fibre-angle parameters of the cardiac-mechanics benchmark. Ported from cardiac_benchmark_toolkit.data.DEFAULTS so EasyFEA can build the fibre/sheet fields analytically, without the FEniCS-generated `fiber.vtu` / `sheet.vtu`."""

    R_SHORT_ENDO: float = 0.025  # endocardial short-axis radius [m]
    R_SHORT_EPI: float = 0.035  # epicardial  short-axis radius [m]
    R_LONG_ENDO: float = 0.09  # endocardial long-axis  radius [m]
    R_LONG_EPI: float = 0.097  # epicardial  long-axis  radius [m]
    ALPHA_ENDO: float = -60.0  # fibre helix angle on endocardium [deg]
    ALPHA_EPI: float = +60.0  # fibre helix angle on epicardium  [deg]


ELLIPSOID = EllipsoidGeometry()


def _compute_transmural_distance(
    mesh: Mesh,
    endo_nodes: IntArray,
    epi_nodes: IntArray,
) -> FloatArray:
    """Solve the transmural Laplace problem `-div(grad t) = 0` with `t = 0` on the endocardium and `t = 1` on the epicardium. Returns the nodal field `t in [0, 1]` (shape `(nn,)`), the normalised wall coordinate that drives the fibre rotation. Posed as a steady heat-conduction problem (`k = 1`, `c = 0`, no source), so it reduces to the same Laplace operator as `transmural_distance_problem` in cardiac_benchmark_toolkit."""
    heat_model = models.scalar.Heat(k=1.0, c=0.0)
    simu = simulations.scalar.Heat(mesh, heat_model)
    simu.add_dirichlet(endo_nodes, [0.0], ["t"])
    simu.add_dirichlet(epi_nodes, [1.0], ["t"])
    return simu.solve()  # (nn,)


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
    space = mesh._get_function_space(simulations.mechanics.Hyperelastic.U)
    return space.get_rule(space.get_list_group_elem(3)[0], matrix_type)


def _orthonormalize_fibers(
    fibers_e_q: FeArray, sheets_e_q: FeArray
) -> tuple[FeArray, FeArray]:
    """Re-normalise the interpolated fibre (needed for higher-order elements where N_q bends its magnitude), then project it out of the sheet."""
    fibers_e_q = fibers_e_q / norm(fibers_e_q, axis=-1)
    sheets_e_q -= (
        (fibers_e_q @ sheets_e_q) / norm(fibers_e_q, axis=-1) ** 2 * fibers_e_q
    )
    return fibers_e_q, sheets_e_q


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


def _get_fibers_from_vtu(
    mesh: Mesh,
    folder: str,
    matrix_type: MatrixType,
) -> tuple[FeArray, FeArray]:
    """`fiber.vtu` / `sheet.vtu` source: read the FEniCS-generated nodal `f0` / `s0` on the mesh's nodes (`mesh.global_nodes` under MPI), interpolate them to the quadrature points, then Gram-Schmidt to restore `f _|_ s` (interpolation through the shape functions bends the alignment)."""
    nodes = mesh.global_nodes

    fiber_file = paths.join(folder, "fiber.vtu")
    fibers_n = meshio.vtu.read(fiber_file).point_data["f0"][nodes]
    sheet_file = paths.join(folder, "sheet.vtu")
    sheets_n = meshio.vtu.read(sheet_file).point_data["s0"][nodes]

    fibers_e_q = mesh.group_elem.interpolate_at_quadrature_points(fibers_n, matrix_type)
    sheets_e_q = mesh.group_elem.interpolate_at_quadrature_points(sheets_n, matrix_type)

    return _orthonormalize_fibers(fibers_e_q, sheets_e_q)


def _get_fibers_analytic(
    mesh: Mesh,
    endo_nodes: IntArray,
    epi_nodes: IntArray,
    matrix_type: MatrixType,
) -> tuple[FeArray, FeArray]:
    """Analytic source: solve the transmural distance, interpolate it to the quadrature points, then evaluate the analytic triad directly at the quadrature-point coordinates. The frame is exact and orthonormal at every quadrature point, so no node->Gauss interpolation of the vectors and no Gram-Schmidt are needed."""
    td_n = _compute_transmural_distance(mesh, endo_nodes, epi_nodes)

    coord_e_q = np.asarray(
        mesh.group_elem.get_quadrature_coordinates(matrix_type)
    )  # (ne, nq, 3)
    td_e_q = np.asarray(
        mesh.group_elem.interpolate_at_quadrature_points(td_n, matrix_type)
    )  # (ne, nq)

    fibers_e_q, sheets_e_q, _ = _compute_fiber_directions(coord_e_q, td_e_q)

    return FeArray(fibers_e_q), FeArray(sheets_e_q)


def get_ellipsoid_mesh(
    folder: str,
    matrix_type: MatrixType = MatrixType.RIGI,
    fiber_source: Literal["vtu", "analytic"] = "vtu",
    order: int = 1,
    plot_mesh: bool = False,
    plot_tags: bool = False,
    plot_fibers: bool = False,
) -> tuple[Mesh, FeArray, FeArray]:
    """TETRA4 ellipsoid with its tags, the displacement on the Lagrange elements of `order` (2: TETRA10 over the TETRA4 geometry), and the fibers/sheets at the rule it integrates `matrix_type` at."""

    # Mesh -------------------------

    mesh = Mesher().create_mesh_from_file(paths.join(folder, "mesh.msh"))

    if plot_mesh:
        viz.pyvista.plot_mesh(mesh).show()

    assert mesh.elem_type == ElemType.TETRA4

    # tags 3d
    group_elem_3d = mesh.get_list_group_elem(3)[0]
    group_elem_3d.set_tag(mesh.get_nodes_tags(["V1", "V2", "V3", "V4"]), "volume")
    # tags 2d
    group_elem_2d = mesh.get_list_group_elem(2)[0]
    group_elem_2d.set_tag(mesh.get_nodes_tags(["S15", "S32", "S49", "S66"]), "epi")
    group_elem_2d.set_tag(mesh.get_nodes_tags(["S22", "S39", "S56", "S73"]), "endo")
    group_elem_2d.set_tag(mesh.get_nodes_tags(["S19", "S36", "S53", "S70"]), "top")

    if plot_tags:
        viz.pyvista.plot_tags(mesh, use_color_cycler=True).show()

    mesh = mesh._with_function_space(simulations.mechanics.Hyperelastic.U, order)

    # fiber + sheet on the quadrature points -------------------------
    matrix_type = _get_rule(mesh, matrix_type)
    if fiber_source == "vtu":
        fibers_e_q, sheets_e_q = _get_fibers_from_vtu(mesh, folder, matrix_type)
    elif fiber_source == "analytic":
        fibers_e_q, sheets_e_q = _get_fibers_analytic(
            mesh,
            mesh.get_nodes_tags(
                "endo", problem_type=simulations.mechanics.Hyperelastic.U
            ),
            mesh.get_nodes_tags(
                "epi", problem_type=simulations.mechanics.Hyperelastic.U
            ),
            matrix_type,
        )
    else:
        raise ValueError(
            f"Unknown fiberSource '{fiber_source}' (expected 'vtu' or 'analytic')."
        )

    # f _|_ s at every quadrature point (analytic: by construction; vtu: after Gram-Schmidt)
    assert np.all(np.abs(fibers_e_q @ sheets_e_q) < 1e-12)

    if plot_fibers:
        _plot_fibers(mesh, fibers_e_q, sheets_e_q, matrix_type)

    return mesh, fibers_e_q, sheets_e_q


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


def get_biventricular_mesh(
    folder: str,
    matrix_type: MatrixType = MatrixType.RIGI,
    plot_mesh: bool = False,
    plot_tags: bool = False,
    plot_fibers: bool = False,
) -> tuple[Mesh, FeArray, FeArray]:
    """Load the biventricular EasyFEA mesh, building a cached gmsh ``.msh`` from the dolfin XDMF on first use.

    On the first call the dolfin ``<name>.xdmf`` (+ ``.h5``) produced by the cardiac_benchmark_toolkit is converted once to a portable ``<name>.msh`` via :func:`_dolfin_xdmf_to_meshio`; later calls just import the ``.msh``. Surface tags come back as ``S10/S20/S30/S40`` (endo/epi/base — map them with ``mesh.set_tag`` as needed).
    """
    assert paths.exists(folder)
    name = Path(folder).name

    save_folder = paths.join(RESULTS_DIR, name)

    xdmf_file = paths.join(folder, "mesh.xdmf")
    gmsh_file = paths.join(save_folder, "mesh.msh", mkdir=True)
    data_file = paths.join(folder, "data.vtk")
    fiber_file = paths.join(save_folder, "fiber_n.pickle")
    sheet_file = paths.join(save_folder, "sheet_n.pickle")

    if RANK == 0:
        if not all(paths.exists(f) for f in (gmsh_file, fiber_file, sheet_file)):
            print(f"Building gmsh mesh from dolfin XDMF: {gmsh_file}")
            meshio_mesh = _dolfin_xdmf_to_meshio(xdmf_file)
            meshio.write(gmsh_file, meshio_mesh, file_format="gmsh22")

            data_vtk = viz.pyvista.pv.read(data_file)

            # idx: (nn,), maps vtk-index to mesh-node
            _, idx = KDTree(data_vtk.points).query(meshio_mesh.points)
            fiber_n = data_vtk["f0"][idx]
            sheet_n = data_vtk["s0"][idx]
            simulations.save_pickle(fiber_n, save_folder, "fiber_n")
            simulations.save_pickle(sheet_n, save_folder, "sheet_n")
    if SIZE > 1:
        COMM.Barrier()

    mesh = Mesher().create_mesh_from_file(gmsh_file)

    if plot_mesh:
        viz.pyvista.plot_mesh(mesh).show()

    # set tags

    if plot_tags:
        # loop used to construct tag_converter
        for group_elem in mesh.dict_group_elem.values():
            elem_tags = group_elem.element_tags
            print(elem_tags)
            for tag in elem_tags:
                pltr = viz.pyvista.plot(group_elem, alpha=0.1)
                viz.pyvista.plot_elements(
                    group_elem,
                    group_elem.get_nodes_tag(tag),
                    dim_elem=2,
                    plotter=pltr,
                )
                pltr.add_title(tag)
                pltr.show()

    tag_converter = {
        "S10": "top",
        "S20": "endo_lv",
        "S30": "endo_rv",
        "S40": "epi",
        "V0": "V0",
    }
    for tag1, tag2 in tag_converter.items():
        nodes = mesh.get_nodes_tags(tag1)
        if nodes.size == 0:
            continue
        mesh.set_tag(nodes, tag2)

    # get fibers
    nodes = mesh.global_nodes
    fiber_n = simulations.load_pickle(save_folder, "fiber_n")[nodes]
    sheet_n = simulations.load_pickle(save_folder, "sheet_n")[nodes]

    fibers_e_q = mesh.group_elem.interpolate_at_quadrature_points(fiber_n, matrix_type)
    sheets_e_q = mesh.group_elem.interpolate_at_quadrature_points(sheet_n, matrix_type)

    fibers_e_q, sheets_e_q = _orthonormalize_fibers(fibers_e_q, sheets_e_q)

    if plot_fibers:
        _plot_fibers(mesh, fibers_e_q, sheets_e_q, matrix_type)

    return mesh, fibers_e_q, sheets_e_q

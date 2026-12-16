# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
import pyvista as pv

from easyfea import ElemType, io
from easyfea.utilities import mpi

from tests import _ranks
from tests._checks import rel_error
from tests.io._checks import read_paraview_steps


@pytest.mark.mpi(serial=True)
def test_save_simu(request, tmp_path, subtests):
    if mpi.SIZE > 1:
        with subtests.test("pieces over the ranks give back the serial fields"):
            # the owned cells, their points by GlobalPointIds, hold the serial fields once;
            # a point in several pieces carries one value
            folder = mpi.bcast(str(tmp_path), mpi.COMM)
            simu = _ranks.elastic()
            simu.save_iter()
            comm = simu.mesh.comm
            pvd_file = io.paraview.save_simu(simu, folder, results=["Svm"])
            serial = _ranks.serial_run("solve", "elastic")
            comm.Barrier()
            if comm.Get_rank() != 0:
                return

            u = serial["displacement"].reshape(-1, 2)
            svm_n = serial["Svm"]
            cells_serial = {
                tuple(sorted(c)): e for e, c in enumerate(serial["connect"])
            }
            pieces = sorted(Path(pvd_file).parent.glob("Rank*/solution_0.vtu"))
            assert len(pieces) == comm.Get_size()
            svm = np.full(len(cells_serial), np.nan)
            for piece in pieces:
                grid = pv.read(piece)
                gids = grid.point_data["GlobalPointIds"].astype(int)
                np.testing.assert_allclose(
                    grid.points[:, :2], serial["nodes"][gids, :2]
                )
                displacement = grid.point_data["displacement"][:, :2]
                assert rel_error(displacement, u[gids], np.abs(u).max()) < 1e-6
                assert (
                    rel_error(grid.point_data["Svm"], svm_n[gids], svm_n.max()) < 1e-6
                )
                owned = grid.cell_data["vtkGhostType"] == 0
                for c in np.flatnonzero(owned):
                    e = cells_serial[tuple(sorted(gids[grid.get_cell(c).point_ids]))]
                    assert np.isnan(svm[e]), "an owned cell in two pieces"
                    svm[e] = grid.cell_data["Svm"][c]
            assert rel_error(svm, serial["Svm_e"]) < 1e-6
        return

    bar_simu = request.getfixturevalue("bar_simu")
    pressure_simu = request.getfixturevalue("pressure_simu")
    pvd_file = io.paraview.save_simu(
        bar_simu, str(tmp_path / "bar"), results=["ux"], element_fields=["Exx"]
    )
    steps = read_paraview_steps(pvd_file)

    with subtests.test("round trips node and element fields every iteration"):
        assert pvd_file == str(tmp_path / "bar" / "Paraview" / "simulation.pvd")
        assert len(steps) == bar_simu.num_iterations
        for i, vtu in enumerate(steps):
            bar_simu.set_iter(i)
            np.testing.assert_allclose(vtu.point_data["ux"], bar_simu.get_result("ux"))
            np.testing.assert_allclose(
                vtu.cell_data["Exx"], bar_simu.get_result("Exx", at_nodes=False)
            )

    with subtests.test("keeps the default fields alongside requested ones"):
        assert set(steps[-1].point_data.keys()) == {"displacement", "ux"}
        assert set(steps[-1].cell_data.keys()) == {"Svm", "stress", "Exx"}

    with subtests.test("writes a 2D tensor with its 6 components in VTK order"):
        pvd_tensor = io.paraview.save_simu(
            bar_simu, str(tmp_path / "tensor"), element_fields=["strain"]
        )

        strain = read_paraview_steps(pvd_tensor)[-1].cell_data["strain"]

        assert strain.shape == (bar_simu.mesh.num_elements, 6)
        for i, name in enumerate(("Exx", "Eyy", "Ezz", "Exy", "Eyz", "Exz")):
            zero = name in ("Eyz", "Exz")
            expected = 0.0 if zero else bar_simu.get_result(name, False)
            np.testing.assert_allclose(strain[:, i], expected, atol=1e-15)
        assert np.abs(strain[:, 2]).min() > 0

    with subtests.test(
        "samples at most num_samples iterations, first and last included"
    ):
        pvd_samples = io.paraview.save_simu(
            bar_simu, str(tmp_path / "samples"), num_samples=2, results=["ux"]
        )

        sampled = read_paraview_steps(pvd_samples)

        assert len(sampled) == 2
        for vtu, i in zip(sampled, [0, bar_simu.num_iterations - 1]):
            bar_simu.set_iter(i)
            np.testing.assert_allclose(vtu.point_data["ux"], bar_simu.get_result("ux"))
        # the time steps are the iteration indices
        data_sets = ET.parse(pvd_samples).getroot().iter("DataSet")
        timesteps = [int(d.attrib["timestep"]) for d in data_sets]
        assert timesteps == [0, bar_simu.num_iterations - 1]

    with subtests.test("raises naming an unavailable field"):
        with pytest.raises(ValueError, match="notAField"):
            io.paraview.save_simu(bar_simu, str(tmp_path), results=["notAField"])
        with pytest.raises(ValueError, match="notAField"):
            io.paraview.save_simu(bar_simu, str(tmp_path), element_fields=["notAField"])

    with subtests.test("exports the pressure on the cells of a compact space"):
        pvd_pressure = io.paraview.save_simu(pressure_simu, str(tmp_path / "pressure"))

        vtu = read_paraview_steps(pvd_pressure)[0]

        assert vtu.point_data["pressure"].shape == (pressure_simu.mesh.num_nodes,)
        np.testing.assert_allclose(
            vtu.point_data["pressure"], pressure_simu.get_result("pressure")
        )
        assert np.isfinite(vtu.cell_data["piola_kirchhoff"]).all()


def test__save_mesh(construct_mesh, tmp_path):
    mesh = construct_mesh(ElemType.TRI3, num_cells=(2, 1))
    node_values = [mesh.coord[:, 0] * i for i in range(3)]
    element_values = [np.arange(mesh.num_elements) * float(i) for i in range(3)]

    io.paraview._save_mesh(
        mesh,
        str(tmp_path),
        3,
        {"x": node_values},
        {"e": element_values},
    )

    steps = read_paraview_steps(str(tmp_path / "Paraview" / "simulation.pvd"))
    assert len(steps) == 3
    for vtu, values_n, values_e in zip(steps, node_values, element_values):
        np.testing.assert_allclose(vtu.points, mesh.coord)
        np.testing.assert_allclose(vtu.point_data["x"], values_n)
        np.testing.assert_allclose(vtu.cell_data["e"], values_e)


def test_compute_offset():
    assert io.paraview.compute_offset(0, 3, 4) == 16
    assert io.paraview.compute_offset(10, 3, 8) == 38

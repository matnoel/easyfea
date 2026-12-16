# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""DIC: the analysis of an image pair on a mesh, and its exact rigid-translation recovery."""

from importlib.util import find_spec

import numpy as np
import pytest

from easyfea import ElemType
from easyfea.geoms import Domain
from easyfea.inverse.dic import DIC, load_dic
from easyfea.utilities import Event, mpi

from tests._checks import rel_error

from .conftest import MESH_SIZE, N, TOL, UX, UY


@pytest.mark.mpi(serial=True)
def test_DIC(images, subtests):
    if mpi.SIZE > 1:
        with subtests.test("refuses a mesh shared by the ranks"):
            domain = Domain((0, 0), (20, 10), 2)
            mesh = domain.create_mesh_2d([], ElemType.TRI3, is_organised=True)
            image = np.zeros((11, 21))

            with pytest.raises(ValueError, match="DIC is serial"):
                DIC(mesh, image)
        return

    with subtests.test("rejects a 3d mesh"):
        domain = Domain((8, 8), (56, 56), MESH_SIZE)
        mesh = domain.create_mesh_extrusion(
            [],
            [0, 0, 8],
            [1],
            ElemType.HEXA8,
        )

        with pytest.raises(AssertionError, match="2D"):
            DIC(mesh, images[0])


def test_DIC_mesh(mesh, dic, images, subtests):
    with subtests.test("is the given mesh"):
        analysis = DIC(mesh, images[0])
        assert analysis.mesh is mesh

    with subtests.test("rejects modifications to the mesh"):
        with pytest.raises(Exception, match="modifications to the mesh"):
            dic.mesh.translate(dx=1)


def test_DIC_ldic(dic):
    assert dic.ldic == 8 * MESH_SIZE


def test_DIC__get_ldic(dic, subtests):
    with subtests.test("scales the mean element size"):
        assert dic._get_ldic(2.0) == 2 * MESH_SIZE

    with subtests.test("rejects 0"):
        with pytest.raises(AssertionError):
            dic._get_ldic(0.0)


def test_DIC_get_scaled_mesh(dic):
    scaled = dic.get_scaled_mesh(0.5)
    scaled.translate(dx=1)  # free of the DIC, so no error

    assert rel_error(scaled.coord[:, :2] - [1, 0], 0.5 * dic.mesh.coord[:, :2]) < 1e-15
    assert dic.mesh.coord[:, 0].min() == 8


def test_DIC__img_ref(dic, images, subtests):
    with subtests.test("is a copy of the reference image"):
        img_ref = dic._img_ref
        img_ref[:] = 0

        assert np.array_equal(dic._img_ref, images[0])

    with subtests.test("rejects what is not an array"):
        with pytest.raises(AssertionError, match="numpy"):
            dic._img_ref = [[0.0]]


def test_DIC_shape(dic):
    assert dic.shape == (N, N)


def test_DIC__lr(dic, subtests):
    M_dic = dic._M_dic.toarray()

    dic._lr = 16.0

    with subtests.test("sets alpha"):
        assert dic.alpha == (16.0 / dic.ldic) ** 2

    with subtests.test("sets the regularized operator"):
        w = dic._get_weights()
        expected = M_dic / (w @ M_dic @ w) + dic.alpha * dic._R / (w @ dic._R @ w)
        assert rel_error(dic._M_reg.toarray(), expected) < 1e-12

    with subtests.test("rejects a negative lr"):
        with pytest.raises(AssertionError, match="lr"):
            dic._lr = -1.0


def test_DIC_alpha(dic):
    assert dic.alpha == 0.0


def test_DIC__update(dic):
    with pytest.raises(NotImplementedError, match="DIC.*SIMULATION_MODIFIED"):
        dic._update(dic.mesh, Event.SIMULATION_MODIFIED)


def test_DIC__get_coords():
    img = np.zeros((2, 3))

    coords = DIC._get_coords(img)

    assert coords.tolist() == [
        [0, 0, 0],
        [1, 0, 0],
        [2, 0, 0],
        [0, 1, 0],
        [1, 1, 0],
        [2, 1, 0],
    ]


def test_DIC_roi(dic, images):
    """An element holds its pixels on [min, max) along each axis."""
    coords = DIC._get_coords(images[0])
    inside = (coords[:, :2] >= 8).all(1) & (coords[:, :2] < 56).all(1)

    assert np.array_equal(dic.roi, inside)


def test_DIC_roi_matrix(dic):
    assert np.array_equal(dic.roi_matrix, dic.roi.reshape(N, N))
    assert dic.roi_matrix[8:56, 8:56].all() and dic.roi_matrix.sum() == 48**2


def test_DIC__get_weights(dic):
    x, y = dic.mesh.coord[:, 0], dic.mesh.coord[:, 1]

    w = dic._get_weights()

    expected = np.cos(2 * np.pi * x / dic.ldic) * np.sin(2 * np.pi * y / dic.ldic)
    assert np.array_equal(w, expected.repeat(2))


def test_DIC__compute_l_m(dic, images, uniform):
    """For a uniform nodal field, L·u is the image gradient along u summed over the roi."""
    f = images[0]

    dic._compute_l_m(f)

    grad_y, grad_x = np.gradient(f)
    u = uniform(dic.mesh, 1.0, 0.0)
    assert rel_error(u @ dic._L, np.where(dic.roi, grad_x.ravel(), 0)) < 1e-12
    M = dic._M_dic.toarray()
    assert rel_error(M, M.T) < 1e-15


def test_DIC_compute_pixel_displacement(dic, uniform, subtests):
    with subtests.test("of a uniform field is uniform"):
        ux_p, uy_p = dic.compute_pixel_displacement(uniform(dic.mesh, UX, UY))

        assert rel_error(ux_p[dic.roi], UX) < 1e-12
        assert rel_error(uy_p[dic.roi], UY) < 1e-12
        assert np.all(ux_p[~dic.roi] == 0)

    with subtests.test("rejects a wrong size"):
        with pytest.raises(AssertionError, match="wrong size"):
            dic.compute_pixel_displacement(np.zeros(3))


def test_DIC_compute_dic_residual(dic, images, uniform):
    """Only the spline interpolation of g is left."""
    f, g = images

    r = dic.compute_dic_residual(uniform(dic.mesh, UX, UY), g)

    assert r.shape == (N, N)
    assert np.abs(r[dic.roi_matrix]).max() < 1e-2 * np.abs(f - g).max()
    assert (
        rel_error(dic.compute_dic_residual(0 * uniform(dic.mesh, 1, 1), g), f - g)
        < 1e-12
    )


def test_DIC_solve(make_dic, dic, images, uniform, subtests):
    """A rigid field has no Laplacian, so the regularization leaves it alone."""
    g = images[1]

    for lr in (0.0, 16.0):
        with subtests.test("recovers the rigid translation", lr=lr):
            analysis = make_dic(lr)

            u = analysis.solve(
                g, np.zeros(analysis.mesh.num_nodes * 2), verbosity=False
            )

            assert rel_error(u, uniform(analysis.mesh, UX, UY)) < TOL

    with subtests.test("from zero without opencv"):
        if find_spec("cv2") is not None:
            pytest.skip("starts from the optical flow")

        u = dic.solve(g, verbosity=False)

        assert rel_error(u, uniform(dic.mesh, UX, UY)) < TOL

    with subtests.test("rejects identical images"):
        with pytest.raises(AssertionError, match="identical"):
            dic.solve(images[0], verbosity=False)

    with subtests.test("rejects a wrong u0"):
        with pytest.raises(AssertionError, match="u0"):
            dic.solve(g, np.zeros(3), verbosity=False)

    with subtests.test("rejects a wrong image shape"):
        with pytest.raises(AssertionError, match="shape"):
            dic.solve(g[1:], verbosity=False)
        with pytest.raises(AssertionError, match="shape"):
            dic.solve(g, img_ref=g[1:], verbosity=False)

    with subtests.test("raises when it does not converge"):
        with pytest.raises(Exception, match="did not converge"):
            dic.solve(g, np.zeros(dic.mesh.num_nodes * 2), iter_max=2, verbosity=False)


def test_DIC__get_displacement_from_images(dic, images, uniform):
    pytest.importorskip("cv2")
    f, g = images

    u0 = dic._get_displacement_from_images(f, g)

    assert rel_error(u0, uniform(dic.mesh, UX, UY)) < 0.5


def test_DIC_save(dic, images, uniform, tmp_path):
    g = images[1]

    dic.save(str(tmp_path))

    u = dic.solve(g, np.zeros(dic.mesh.num_nodes * 2), verbosity=False)
    assert rel_error(u, uniform(dic.mesh, UX, UY)) < TOL


def test_load_dic(make_dic, images, uniform, tmp_path, subtests):
    with subtests.test("restores a usable analysis"):
        dic = make_dic(16.0)
        g = images[1]
        dic.save(str(tmp_path), "run")

        loaded = load_dic(str(tmp_path), "run")

        assert loaded._lr == 16.0 and np.array_equal(loaded.roi, dic.roi)
        u = loaded.solve(g, np.zeros(loaded.mesh.num_nodes * 2), verbosity=False)
        assert rel_error(u, uniform(loaded.mesh, UX, UY)) < TOL

    with subtests.test("rejects a missing file"):
        with pytest.raises(Exception, match="does not exist"):
            load_dic(str(tmp_path))


def test_DIC_get_circle(disk, subtests):
    with subtests.test("finds a dark disk"):
        XC, YC, radius = DIC.get_circle(disk(30, 20, 8), threshold=100)

        assert (XC, YC) == (30, 20)
        assert radius == 8

    with subtests.test("looks only within the boundary"):
        img = np.minimum(disk(15, 15, 5), disk(45, 45, 6))

        XC, YC, radius = DIC.get_circle(
            img, threshold=100, boundary=((30, 63), (30, 63)), radius_coef=2.0
        )

        assert (XC, YC, radius) == (45, 45, 12)

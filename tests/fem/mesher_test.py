# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

from types import SimpleNamespace

import gmsh
import numpy as np
import pytest

from easyfea.fem import ElemType, Mesher
from easyfea.geoms import (
    Circle,
    CircleArc,
    Contour,
    Line,
    Point,
    Points,
    Rectangle,
)

from tests._checks import rel_error
from tests.fem._checks import gmsh_mass, nodes_at, partition_of

LOOPS = {
    "Rectangle": (lambda: Rectangle((0, 0), (2, 1)), 2.0),
    "rotated Rectangle": (
        lambda: Rectangle.from_axes((0, 0), 2, 1, (1, 1), (-1, 1)),
        2.0,
    ),
    "Circle": (lambda: Circle((0, 0), 2), np.pi),
    "Points": (lambda: Points([(0, 0), (1, 0), (0, 1)]), 0.5),
    "Contour": (lambda: Points([(0, 0), (1, 0), (0, 1)]).get_contour(), 0.5),
}

EDGES = {
    "Line": (lambda: Line((0, 0), (3, 4)), 1, 5.0),
    "minor CircleArc": (lambda: CircleArc((1, 0), (0, 1), (0, 0)), 1, np.pi / 2),
    "major CircleArc": (
        lambda: CircleArc((1, 0), (0, 1), (0, 0), coef=-1),
        1,
        3 * np.pi / 2,
    ),
    "Points": (lambda: Points([(0, 0), (1, 0), (2, 0)]), 1, 2.0),
}

FACE_CENTERS = [
    [Point(0.5, 0, 0.5)],
    [Point(1, 0.5, 0.5)],
    [Point(0.5, 1, 0.5)],
    [Point(0, 0.5, 0.5)],
]

CRACKS_2D = {
    "Line": lambda is_open_arg: Line(
        Point(0, 0.5, is_open=True), (0.5, 0.5), 0.1, is_open=is_open_arg
    ),
    "Points": lambda is_open_arg: Points(
        [Point(0, 0.5, is_open=True), (0.3, 0.5), (0.5, 0.6)], 0.1, is_open=is_open_arg
    ),
    "CircleArc": lambda is_open_arg: CircleArc(
        Point(0, 0.5, is_open=True),
        (0.5, 0.5),
        P=(0.25, 0.6),
        mesh_size=0.1,
        is_open=is_open_arg,
    ),
}

REFINES = {
    "Rectangle": lambda folder: Rectangle((0, 0), (0.5, 0.5), 0.05),
    "Circle": lambda folder: Circle((0, 0), 1, 0.05),
    "pos": lambda folder: Mesher().create_pos_file(
        np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=float),
        np.full(4, 0.05),
        folder,
    ),
}


def test_Mesher(capsys, subtests):
    with subtests.test("prints its section only when verbose"):
        Mesher()
        assert capsys.readouterr().out == ""

        Mesher(verbosity=True)
        assert "Init GMSH interface" in capsys.readouterr().out
    with subtests.test("silences gmsh by default"):
        Mesher()
        assert gmsh.option.getNumber("General.Verbosity") == 0


def test_Mesher__init_gmsh(reset_gmsh, subtests):
    for factory in ["occ", "geo"]:
        with subtests.test("picks the factory", factory=factory):
            reset_gmsh()
            mesher = Mesher()
            mesher._init_gmsh(factory)
            assert mesher._factory is getattr(gmsh.model, factory)
            assert mesher._geoms == [] and not mesher._is_meshed
    with subtests.test("rejects an unknown factory"):
        with pytest.raises(Exception, match="factory"):
            Mesher()._init_gmsh("brep")


def test_Mesher__synchronize(reset_gmsh, subtests):
    for factory in ["occ", "geo"]:
        with subtests.test("exposes the entities to the model", factory=factory):
            reset_gmsh()
            mesher = Mesher()
            mesher._init_gmsh(factory)
            mesher._factory.addPoint(0, 0, 0)
            assert gmsh.model.getEntities(0) == []

            mesher._synchronize()
            mesher._synchronize()

            assert len(gmsh.model.getEntities(0)) == 1


def test_Mesher_get_entities():
    entities = Mesher.get_entities([1], [2, 3], [4], [5])

    assert entities == [(0, 1), (1, 2), (1, 3), (2, 4), (3, 5)], "tag by dimension"


def test_Mesher__create_loop_from_geom(reset_gmsh, subtests):
    for name, (make, area) in LOOPS.items():
        with subtests.test("bounds the geom area", geom=name):
            reset_gmsh()
            mesher = Mesher()

            loop, lines, points = mesher._create_loop_from_geom(make())

            assert len(lines) == len(points)
            surface = mesher._create_surface_from_loops([loop])
            assert rel_error(gmsh_mass(2, [surface]), area) < 1e-9
    with subtests.test("rejects a curve"):
        with pytest.raises(TypeError, match="loop"):
            Mesher()._create_loop_from_geom(Line((0, 0), (1, 0)))


def test_Mesher__create_lines(reset_gmsh, generate_mesh, subtests):
    for name, (make, num_lines, length) in EDGES.items():
        with subtests.test("spans the edge", edge=name):
            reset_gmsh()
            edge = make()
            mesher = Mesher()

            lines = mesher._create_lines(edge, edge.p1, edge.p2)

            assert len(lines) == num_lines
            assert rel_error(gmsh_mass(1, lines), length) < 1e-9
    for name, coef, angle in [("minor", 1, np.pi / 2), ("major", -1, 3 * np.pi / 2)]:
        with subtests.test("geo arcs stay on the circle", arc=name):
            reset_gmsh()
            arc = CircleArc((1, 0), (0, 1), (0, 0), mesh_size=0.1, coef=coef)
            mesher = Mesher()
            mesher._init_gmsh("geo")
            p1 = mesher._factory.addPoint(1, 0, 0, 0.1)
            p2 = mesher._factory.addPoint(0, 1, 0, 0.1)

            mesher._create_lines(arc, p1, p2)
            mesh = generate_mesh(mesher, 1, ElemType.SEG2)

            # geo keeps the arc center, as a point entity of its own
            nodes = mesh.get_list_group_elem(1)[0].nodes
            assert rel_error(np.linalg.norm(mesh.coord[nodes], axis=1), 1.0) < 1e-9
            assert mesh.num_elements > 10
            # the polygon inscribed in the arc, so a few 1e-4 short of r·angle
            assert rel_error(mesh.length, angle) < 1e-3
    with subtests.test("rejects a surface"):
        with pytest.raises(TypeError, match="contour edge"):
            Mesher()._create_lines(Rectangle((0, 0), (1, 1)), 1, 2)


def test_Mesher__create_contour():
    contour = Contour(
        [
            Line(Point(0, 0, is_open=True), (1, 0), is_open=True),
            Line((1, 0), (0, 1)),
            Line((0, 1), (0, 0)),
        ]
    )
    mesher = Mesher()

    loop, lines, points, open_lines, open_points = mesher._create_contour(contour)

    assert len(lines) == len(points) == 3
    assert open_lines == lines[:1] and open_points == points[:1], "its open edges"
    area = gmsh_mass(2, [mesher._create_surface_from_loops([loop])])
    assert rel_error(area, 0.5) < 1e-9


def test_Mesher__create_circle():
    mesher = Mesher()

    _, lines, points = mesher._create_circle(Circle((1, 1), 2))

    assert len(lines) == len(points) == 4
    assert rel_error(gmsh_mass(1, lines), 2 * np.pi) < 1e-9
    assert len(gmsh.model.getEntities(0)) == 4, "the center is dropped"


def test_Mesher__create_surface_from_loops():
    mesher = Mesher()
    outer = mesher._create_loop_from_geom(Rectangle((0, 0), (2, 2)))[0]
    hole = mesher._create_circle(Circle((1, 1), 1))[0]

    surface = mesher._create_surface_from_loops([outer, hole])

    assert rel_error(gmsh_mass(2, [surface]), 4 - np.pi / 4) < 1e-9, "cuts the hole"


def test_Mesher__create_surfaces(reset_gmsh, subtests):
    for is_filled in [False, True]:
        with subtests.test("holes or fills the inclusions", is_filled=is_filled):
            reset_gmsh()
            mesher = Mesher()
            inclusion = Circle((1, 1), 1, is_filled=is_filled)
            domain = Rectangle((0, 0), (2, 2))

            surfaces, lines, points = mesher._create_surfaces(domain, [inclusion])

            assert len(surfaces) == (2 if is_filled else 1)
            assert len(lines) == len(points) == 4
            area = 4.0 if is_filled else 4 - np.pi / 4
            assert rel_error(gmsh_mass(2, surfaces), area) < 1e-9
    with subtests.test("requires a geom"):
        with pytest.raises(AssertionError):
            Mesher()._create_surfaces("contour")


def test_Mesher__organize_surfaces(reset_gmsh, generate_mesh, subtests):
    for elem_type, ne in [(ElemType.TRI3, 18), (ElemType.QUAD4, 9)]:
        with subtests.test("counts the elements", elem_type=str(elem_type)):
            reset_gmsh()
            mesher = Mesher()
            surfaces, _, _ = mesher._create_surfaces(Rectangle((0, 0), (1, 1)))

            mesher._organize_surfaces(surfaces, elem_type, True, [3, 3, 3, 3])

            assert generate_mesh(mesher, 2, elem_type).num_elements == ne


def test_Mesher__add_additional_surfaces(reset_gmsh, subtests):
    for is_filled in [False, True]:
        with subtests.test("cuts or splits the entities", is_filled=is_filled):
            reset_gmsh()
            mesher = Mesher()
            mesher._create_surfaces(Rectangle((0, 0), (2, 2)))
            inner = Rectangle((0.5, 0.5), (1, 1), is_filled=is_filled)

            mesher._add_additional_surfaces(2, [inner])

            surfaces = [tag for _, tag in mesher._factory.getEntities(2)]
            assert len(surfaces) == (2 if is_filled else 1)
            assert rel_error(gmsh_mass(2, surfaces), 4.0 if is_filled else 3.75) < 1e-9
    with subtests.test("needs a surface dimension"):
        with pytest.raises(AssertionError):
            Mesher()._add_additional_surfaces(1, [])


def test_Mesher__organize_all_surfaces(reset_gmsh, generate_mesh, subtests):
    for elem_type in ElemType.get_list_elem_type(2):
        with subtests.test("meshes a structured grid", elem_type=str(elem_type)):
            reset_gmsh()
            mesher = Mesher()
            mesher._create_surfaces(Rectangle((0, 0), (1, 1), 1 / 2))

            mesher._organize_all_surfaces(elem_type, True, 1 / 2)

            coef = 1 if elem_type.topology == "QUAD" else 2
            assert generate_mesh(mesher, 2, elem_type).num_elements == 4 * coef
    with subtests.test("lets an edge size itself"):
        reset_gmsh()
        contour = Contour(
            [
                Line((0, 0), (1, 0), 1),
                Line((1, 0), (1, 1), 1 / 4),
                Line((1, 1), (0, 1), 1 / 4),
                Line((0, 1), (0, 0), 1 / 4),
            ]
        )
        mesher = Mesher()
        mesher._create_surfaces(contour)

        mesher._organize_all_surfaces(ElemType.QUAD4, True, 1 / 2)

        # opposite sides share their coarsest count
        assert generate_mesh(mesher, 2, ElemType.QUAD4).num_elements == 1 * 4
    with subtests.test("recombines quads unorganised"):
        reset_gmsh()
        mesher = Mesher()
        mesher._create_surfaces(Circle((0, 0), 2, 0.2))

        mesher._organize_all_surfaces(ElemType.QUAD4, False, 0.2)

        assert generate_mesh(mesher, 2, ElemType.QUAD4).elem_type == ElemType.QUAD4


def test_Mesher__get_geoms_from_curves():
    edge = Line((0, 0), (1, 0), 1 / 4)
    contour = Contour([edge, Line((1, 0), (0, 1)), Line((0, 1), (0, 0))])
    mesher = Mesher()
    assert mesher._get_geoms_from_curves() == {}

    _, lines, _ = mesher._create_surfaces(contour)

    dict_geom = mesher._get_geoms_from_curves()
    assert dict_geom[lines[0]] is edge
    assert all(dict_geom[line] is contour for line in lines[1:])


def test_Mesher__get_cyclic_boundary_order(reset_gmsh, subtests):
    with subtests.test("walks around the loop"):
        mesher = Mesher()
        _, (l1, l2, l3, l4), _ = mesher._create_loop_from_geom(
            Rectangle((0, 0), (1, 1))
        )
        mesher._synchronize()

        assert mesher._get_cyclic_boundary_order([l1, l3, l4, l2]) == [l1, l2, l3, l4]
        assert mesher._get_cyclic_boundary_order([l3, l1]) == [l3, l1]
    with subtests.test("is none on disjoint loops"):
        reset_gmsh()
        mesher = Mesher()
        lines1 = mesher._create_loop_from_geom(Rectangle((0, 0), (1, 1)))[1]
        lines2 = mesher._create_loop_from_geom(Rectangle((2, 0), (3, 1)))[1]
        mesher._synchronize()

        assert mesher._get_cyclic_boundary_order(lines1[:2] + lines2[:2]) is None


def test_Mesher__add_additional_lines(reset_gmsh, generate_mesh, subtests):
    with subtests.test("embeds the line"):
        line = Line((0.5, 0), (0.5, 1))
        mesher = Mesher()
        mesher._create_surfaces(Rectangle((0, 0), (1, 1), 1 / 4))

        mesher._add_additional_lines(2, [line])
        mesh = generate_mesh(mesher, 2, ElemType.TRI3)

        assert rel_error(mesh.area, 1.0) < 1e-9
        assert mesh.get_nodes_line(line).size >= 5
    with subtests.test("needs a curve dimension"):
        reset_gmsh()
        with pytest.raises(AssertionError):
            Mesher()._add_additional_lines(0, [])


def test_Mesher__add_additional_points(reset_gmsh, generate_mesh, subtests):
    with subtests.test("puts a node on each point"):
        mesher = Mesher()
        mesher._create_surfaces(Rectangle((0, 0), (1, 1), 1 / 2))

        mesher._add_additional_points(2, [Point(0.3, 0.4)], 1 / 2)
        mesh = generate_mesh(mesher, 2, ElemType.TRI3)

        assert nodes_at(mesh, (0.3, 0.4, 0)).size == 1
    with subtests.test("rejects a non-point"):
        reset_gmsh()
        mesher = Mesher()
        mesher._create_surfaces(Rectangle((0, 0), (1, 1)))
        with pytest.raises(Exception, match="list of point"):
            mesher._add_additional_points(2, [(0.3, 0.4)])


def test_Mesher__create_spline_from_points():
    mesher = Mesher()

    spline, ends = mesher._create_spline_from_points(Points([(0, 0), (1, 0), (2, 0)]))

    assert rel_error(gmsh_mass(1, [spline]), 2.0) < 1e-9
    assert len(ends) == 2 and len(gmsh.model.getEntities(0)) == 2, "keeps only its ends"


def test_Mesher__set_physical_groups(reset_gmsh, subtests):
    lines = {"L0", "L1", "L2", "L3", "S0"}
    for set_points in [True, False]:
        with subtests.test("names each entity", set_points=set_points):
            reset_gmsh()
            mesher = Mesher()
            mesher._set_physical_groups()
            assert gmsh.model.getPhysicalGroups() == []
            mesher._create_surfaces(Rectangle((0, 0), (1, 1)))

            mesher._set_physical_groups(set_points=set_points)

            groups = gmsh.model.getPhysicalGroups()
            names = {gmsh.model.getPhysicalName(*group) for group in groups}
            assert names == (lines | {"P0", "P1", "P2", "P3"} if set_points else lines)


def test_Mesher__extrude(reset_gmsh, generate_mesh, subtests):
    with subtests.test("sweeps the surface"):
        mesher = Mesher()
        surfaces, _, _ = mesher._create_surfaces(Rectangle((0, 0), (2, 1)))

        entities = mesher._extrude(surfaces, (0, 0, 3))

        volumes = [tag for dim, tag in entities if dim == 3]
        assert rel_error(gmsh_mass(3, volumes), 6.0) < 1e-9
    with subtests.test("stacks the layers"):
        reset_gmsh()
        mesher = Mesher()
        surfaces, _, _ = mesher._create_surfaces(Rectangle((0, 0), (2, 1), 1))
        mesher._organize_all_surfaces(ElemType.HEXA8, True, 1)

        mesher._extrude(surfaces, (0, 0, 1), ElemType.HEXA8, 3)

        assert generate_mesh(mesher, 3, ElemType.HEXA8).num_elements == 2 * 3


def test_Mesher__revolve(reset_gmsh, generate_mesh, subtests):
    for angle in [90, 360]:
        with subtests.test("follows Pappus: θ/2 (r2² - r1²) h", angle=angle):
            reset_gmsh()
            mesher = Mesher()
            surfaces, _, _ = mesher._create_surfaces(Rectangle((1, 0), (2, 1)))

            entities = mesher._revolve(surfaces, (0, 0), (0, 1), angle)

            volumes = [tag for dim, tag in entities if dim == 3]
            assert rel_error(gmsh_mass(3, volumes), np.radians(angle) / 2 * 3) < 1e-9
    with subtests.test("chords the hexahedra: n/2 sin(θ/n) (r2² - r1²) h"):
        reset_gmsh()
        mesher = Mesher()
        surfaces, _, _ = mesher._create_surfaces(Rectangle((1, 0), (2, 1), 1))
        mesher._organize_all_surfaces(ElemType.HEXA8, True, 1)

        mesher._revolve(surfaces, (0, 0), (0, 1), 90, ElemType.HEXA8, [6])
        mesh = generate_mesh(mesher, 3, ElemType.HEXA8)

        assert mesh.num_elements == 6
        assert rel_error(mesh.volume, 6 / 2 * np.sin(np.pi / 12) * 3) < 1e-9


def test_Mesher__create_linking_surfaces(reset_gmsh, generate_mesh, subtests):
    with subtests.test("needs matching contours"):
        with pytest.raises(AssertionError, match="same number"):
            Mesher()._create_linking_surfaces(
                [1, 2], [1, 2], [3], [3], [], ElemType.HEXA8
            )
    # `_link_contours` runs the plain case, without points to pass through
    with subtests.test("closes a unit cube through points"):
        reset_gmsh()
        bottom = Points([(0, 0), (1, 0), (1, 1), (0, 1)], 1 / 2).get_contour()
        top = Points([(0, 0), (1, 0), (1, 1), (0, 1)], 1 / 2).get_contour()
        top.translate(dz=1)
        mesher = Mesher()
        loop1, lines1, points1 = mesher._create_loop_from_geom(bottom)
        loop2, lines2, points2 = mesher._create_loop_from_geom(top)
        links = [mesher._factory.addLine(p, q) for p, q in zip(points1, points2)]
        caps = [mesher._factory.addSurfaceFilling(loop) for loop in (loop1, loop2)]

        sides = mesher._create_linking_surfaces(
            lines1, points1, lines2, points2, links, ElemType.TETRA4, 2, FACE_CENTERS
        )
        mesher._factory.addVolume([mesher._factory.addSurfaceLoop(caps + sides)])
        mesh = generate_mesh(mesher, 3, ElemType.TETRA4)

        assert len(sides) == 4
        assert rel_error(mesh.volume, 1.0) < 1e-9


def test_Mesher__link_contours(reset_gmsh, generate_mesh, capsys, subtests):
    for elem_type, ne in [(ElemType.TETRA4, None), (ElemType.HEXA8, 8)]:
        with subtests.test("fills a unit cube", elem_type=str(elem_type)):
            reset_gmsh()
            bottom = Points([(0, 0), (1, 0), (1, 1), (0, 1)], 1 / 2).get_contour()
            top = Points([(0, 0), (1, 0), (1, 1), (0, 1)], 1 / 2).get_contour()
            top.translate(dz=1)
            mesher = Mesher()

            entities = mesher._link_contours(bottom, top, elem_type, n_layers=2)
            mesh = generate_mesh(mesher, 3, elem_type)

            assert sum(dim == 3 for dim, _ in entities) == 1
            assert rel_error(mesh.volume, 1.0) < 1e-9
            if ne is not None:
                assert mesh.num_elements == ne
    with subtests.test("warns off organising a triangle"):
        reset_gmsh()
        bottom = Points([(0, 0), (1, 0), (0, 1)], 1 / 2).get_contour()
        top = bottom.copy()
        top.translate(dz=1)
        mesher = Mesher()

        mesher._link_contours(bottom, top, ElemType.TETRA4)
        mesh = generate_mesh(mesher, 3, ElemType.TETRA4)

        assert "3 or 4 corners" in capsys.readouterr().out
        assert rel_error(mesh.volume, 0.5) < 1e-9


def test_Mesher_create_mesh_from_file(tmp_path, reset_gmsh, subtests):
    path = str(tmp_path / "square.msh")
    with subtests.test("names the entities and scales"):
        mesher = Mesher()
        mesher._create_surfaces(Rectangle((0, 0), (1, 2), 1 / 2))
        mesher._generate_mesh(2, ElemType.TRI3, path=path)
        gmsh.finalize()

        mesh = Mesher().create_mesh_from_file(path, mesh_order=2, coef=2)

        assert mesh.elem_type == ElemType.TRI6
        assert rel_error(mesh.area, 8.0) < 1e-9
        tags = (
            set(mesh.get_list_group_elem(0)[0].node_tags)
            | set(mesh.get_list_group_elem(1)[0].node_tags)
            | set(mesh.group_elem.node_tags)
        )
        assert {"S1", "L1", "L4", "P1"} <= tags
    with subtests.test("keeps its physical groups"):
        reset_gmsh()
        Rectangle((0, 0), (1, 2), 1 / 2).create_mesh_2d(path=path)

        mesh = Mesher().create_mesh_from_file(
            path, set_physical_groups_from_entities=False
        )

        assert set(mesh.group_elem.node_tags) == {"S0"}
        assert rel_error(mesh.area, 2.0) < 1e-9


def test_Mesher_create_mesh_from_part(box_step, capsys, subtests):
    with subtests.test("meshes the STEP volume"):
        mesh = Mesher().create_mesh_from_part(box_step, 3, mesh_size=0.5)

        assert mesh.elem_type == ElemType.TETRA4
        assert rel_error(mesh.volume, 6.0) < 1e-9
    with subtests.test("falls back to tetrahedra"):
        mesh = Mesher().create_mesh_from_part(box_step, 3, 1.0, ElemType.HEXA8)

        assert mesh.elem_type == ElemType.TETRA4
        assert "TETRA4" in capsys.readouterr().out


def test_Mesher__set_cracks_physical_groups(reset_gmsh, subtests):
    with subtests.test("without cracks is empty"):
        assert Mesher()._set_cracks_physical_groups([], []) == (None,) * 4
    with subtests.test("rejects a surface"):
        with pytest.raises(TypeError, match="crack"):
            Mesher()._set_cracks_physical_groups([Circle((0, 0), 1)], [])
    for name, make_crack in CRACKS_2D.items():
        with subtests.test("opens only open cracks", crack=name):
            reset_gmsh()
            contour = Rectangle((0, 0), (1, 1), 0.1)

            closed = Mesher().create_mesh_2d(contour, cracks=[make_crack(False)])
            opened = Mesher().create_mesh_2d(contour, cracks=[make_crack(True)])

            assert rel_error(closed.area, 1.0) < 1e-9
            assert rel_error(opened.area, 1.0) < 1e-9
            assert opened.num_nodes > closed.num_nodes
    with subtests.test("opens a crack surface"):
        reset_gmsh()
        contour = Rectangle((0, 0), (1, 1), 0.25)
        crack = Contour(
            [
                Line(Point(0, 0.5, 0, is_open=True), Point(0.5, 0.5, 0)),
                Line(Point(0.5, 0.5, 0), Point(0.5, 0.5, 1)),
                Line(Point(0.5, 0.5, 1), Point(0, 0.5, 1, is_open=True)),
                Line(
                    Point(0, 0.5, 1, is_open=True),
                    Point(0, 0.5, 0, is_open=True),
                    is_open=True,
                ),
            ],
            is_open=True,
        )

        mesh = Mesher().create_mesh_extrusion(
            contour, [], (0, 0, 1), [4], cracks=[crack]
        )
        plain = Mesher().create_mesh_extrusion(contour, [], (0, 0, 1), [4])

        assert rel_error(mesh.volume, 1.0) < 1e-9
        assert mesh.num_nodes > plain.num_nodes


def test_Mesher_create_mesh_1d(reset_gmsh, subtests):
    for elem_type in ElemType.get_list_elem_type(1):
        with subtests.test("meshes each curve", elem_type=str(elem_type)):
            reset_gmsh()
            contour = Points([(0, 0), (1, 0), (1, 1)], 0.25).get_contour()
            arc = CircleArc((2, 0), (3, 0), P=(2.5, 0.5), mesh_size=0.1)

            mesh = Mesher().create_mesh_1d([contour, arc], elem_type, [Point(0.4, 0)])

            assert mesh.elem_type == elem_type
            assert nodes_at(mesh, (0.4, 0, 0)).size == 1
            assert rel_error(mesh.length, 2 + np.sqrt(2) + np.pi / 2) < 1e-3
    with subtests.test("rejects a surface"):
        with pytest.raises(Exception, match="Line, CircleArc, Points or Contour"):
            Mesher().create_mesh_1d([Circle((0, 0), 1)])


def test_Mesher_create_mesh_beams():
    beams = [
        SimpleNamespace(line=Line((0, 0), (1, 0), 0.25), name="left"),
        SimpleNamespace(line=Line((1, 0), (1, 1), 0.25), name="right"),
    ]

    mesh = Mesher().create_mesh_beams(beams)

    for beam in beams:
        assert np.array_equal(
            mesh.get_nodes_tags(beam.name), mesh.get_nodes_line(beam.line)
        ), "tags each beam by name"
    assert rel_error(mesh.length, 2.0) < 1e-12


def test_Mesher_create_mesh_2d(reset_gmsh, subtests):
    for elem_type in ElemType.get_list_elem_type(2):
        with subtests.test("keeps the area", elem_type=str(elem_type)):
            reset_gmsh()
            contour = Rectangle((0, 0), (2, 1), 1 / 4)
            hole = Rectangle((0.25, 0.25), (0.5, 0.5))
            surface = Rectangle((1, 0.25), (1.5, 0.75))
            line = Line((1.75, 0), (1.75, 1))
            point = Point(0.75, 0.75)

            mesh = Mesher().create_mesh_2d(
                contour,
                [hole],
                elem_type,
                additional_surfaces=[surface],
                additional_lines=[line],
                additional_points=[point],
            )

            # quads may leave a few triangles around the embedded line and point
            group_elems = mesh.get_list_group_elem(2)
            assert group_elems[0].elem_type == elem_type
            area = sum(group_elem.area for group_elem in group_elems)
            assert rel_error(area, 2 - 1 / 16 - 1 / 4) < 1e-9
            assert nodes_at(mesh, (0.75, 0.75, 0)).size == 1
    with subtests.test("meshes a rotated rectangle as any contour"):
        reset_gmsh()
        rectangle = Rectangle.from_axes((0, 0), 2, 1, (1, 1), (-1, 1), 0.5)

        mesh = Mesher().create_mesh_2d(rectangle, [], ElemType.QUAD4, is_organised=True)

        assert rel_error(mesh.area, 2) < 1e-9
        assert mesh.num_elements == 8
    with subtests.test("rejects a volume element"):
        with pytest.raises(Exception, match="Must be in"):
            Mesher().create_mesh_2d(
                Rectangle((0, 0), (1, 1)),
                elem_type=ElemType.TETRA4,
            )
    with subtests.test("carries the geoms of a failed mesh"):
        contour = Points([(0, 0, 0), (1, 0, 0), (1, 1, 1), (0, 1, 0)])

        with pytest.raises(Exception, match="gmsh could not mesh") as error:
            Mesher().create_mesh_2d(contour)

        assert error.value.geoms == [contour]


def test_Mesher_create_mesh_extrusion(reset_gmsh, subtests):
    for elem_type in ElemType.get_list_elem_type(3):
        with subtests.test("keeps the volume", elem_type=str(elem_type)):
            reset_gmsh()
            # fine enough that every triangle recombines: a coarse one left a prism
            # among the hexas on Windows (PyPI gmsh)
            contour = Rectangle((0, 0), (2, 1), 1 / 4)
            inclusion = Rectangle((0.25, 0.25), (0.75, 0.75), 1 / 8, is_filled=True)
            refine = Circle((1.5, 0.5), 0.5, 1 / 8)

            mesh = Mesher().create_mesh_extrusion(
                contour,
                [inclusion],
                (0, 0, 2),
                [2],
                elem_type,
                refine_geoms=[refine],
            )

            assert mesh.elem_type == elem_type
            assert rel_error(mesh.volume, 4.0) < 1e-9


def test_Mesher_create_mesh_revolution(reset_gmsh, subtests):
    # polygonal Pappus, n/2 sin(θ/n) (r2² - r1²) h, exact for straight-sided elements
    exact = 6 / 2 * np.sin(np.pi / 12) * 3
    for elem_type in ElemType.get_list_elem_type(3):
        with subtests.test("chords the ring", elem_type=str(elem_type)):
            reset_gmsh()
            contour = Rectangle((1, 0), (2, 1), 1 / 2)

            mesh = Mesher().create_mesh_revolution(
                contour,
                [],
                (0, 0),
                (0, 1),
                90,
                [6],
                elem_type,
                is_organised=True,
            )

            assert mesh.elem_type == elem_type
            # curved higher-order elements land between the chords and the arc
            assert exact - 1e-9 <= mesh.volume <= 3 * np.pi / 4 + 1e-9


def test_Mesher_create_pos_file(tmp_path, subtests):
    with subtests.test("writes a scalar view"):
        coord = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float)

        path = Mesher().create_pos_file(coord, np.ones(3), str(tmp_path), "size")

        assert path.endswith("size.pos")
        with open(path, encoding="utf-8") as file:
            assert "scalar points" in file.read()
    with subtests.test("needs 3D coordinates"):
        with pytest.raises(AssertionError, match="dimension"):
            Mesher().create_pos_file(np.zeros((3, 2)), np.ones(3), str(tmp_path))


def test_Mesher_set_mesh_size(generate_mesh):
    mesher = Mesher()
    mesher._create_surfaces(Rectangle((0, 0), (1, 1)))

    mesher.set_mesh_size(1 / 4)
    mesh = generate_mesh(mesher, 2, ElemType.TRI3)

    assert mesh.get_nodes_line(Line((0, 0), (1, 0))).size == 5, "divides each side"


def test_Mesher__refine_mesh(tmp_path, reset_gmsh, refined_ne, capsys, subtests):
    for name, make_refine in REFINES.items():
        with subtests.test("refines the background", refine_geom=name):
            reset_gmsh()
            refine_geom = make_refine(str(tmp_path))
            assert refined_ne([refine_geom]) > 2 * refined_ne([])
    with subtests.test("skips what it cannot read"):
        reset_gmsh()
        text = tmp_path / "size.txt"
        text.write_text("", encoding="utf-8")

        ne = refined_ne([None, str(tmp_path / "missing.pos"), str(text)])

        out = capsys.readouterr().out
        assert "does not exist" in out and "Must provide a .pos" in out
        assert ne == refined_ne([])
    with subtests.test("rejects an unknown type"):
        with pytest.raises(TypeError, match="refine_geoms"):
            refined_ne([1.0])
    with subtests.test("rejects a rotated rectangle"):
        reset_gmsh()
        rotated = Rectangle.from_axes((0, 0), 0.5, 0.5, (1, 1), (-1, 1), 0.05)
        with pytest.raises(ValueError, match="rotated"):
            refined_ne([rotated])


def test_Mesher__set_mesh_order(reset_gmsh, subtests):
    for elem_type in ElemType.get_list_elem_type(1) + ElemType.get_list_elem_type(2):
        with subtests.test("raises the element order", elem_type=str(elem_type)):
            reset_gmsh()
            mesher = Mesher()
            dim = 1 if elem_type in ElemType.get_list_elem_type(1) else 2
            if dim == 1:
                line = Line((0, 0), (1, 0), 1 / 2)
                mesher._create_lines(line, line.p1, line.p2)
            else:
                mesher._create_surfaces(Rectangle((0, 0), (1, 1), 1 / 2))
                mesher._organize_all_surfaces(elem_type, False, 1 / 2)
            mesher._synchronize()
            gmsh.model.mesh.generate(dim)

            Mesher._set_mesh_order(elem_type)

            assert mesher._get_mesh().elem_type == elem_type


def test_Mesher__set_mesh_algorithm(reset_gmsh, subtests):
    for elem_type, option, value in [
        (ElemType.TRI3, "Mesh.Algorithm", 6),
        (ElemType.TETRA4, "Mesh.Algorithm3D", 1),
    ]:
        with subtests.test("sets the dimension algorithm", elem_type=str(elem_type)):
            reset_gmsh()
            Mesher()._set_mesh_algorithm(elem_type)
            assert gmsh.option.getNumber(option) == value
    with subtests.test("rejects a point"):
        with pytest.raises(ValueError):
            Mesher()._set_mesh_algorithm(ElemType.POINT)


def test_Mesher__raise_mesh_error(reset_gmsh, subtests):
    for message in ["bad loop", ""]:
        with subtests.test("names the geoms", message=message):
            reset_gmsh()
            mesher = Mesher()
            domain = Rectangle((0, 0), (1, 1))
            mesher._create_surfaces(domain)

            with pytest.raises(Exception) as error:
                mesher._raise_mesh_error(ValueError(message))

            assert error.value.geoms == [domain]
            assert domain.name in str(error.value)
            assert (message or "ValueError") in str(error.value)
    with subtests.test("finalizes gmsh so the next mesh is whole"):
        reset_gmsh()
        mesher = Mesher()
        mesher._create_surfaces(Rectangle((0, 0), (1, 1)))

        with pytest.raises(Exception):
            mesher._raise_mesh_error(ValueError("bad loop"))

        assert not gmsh.isInitialized()
        mesh = Rectangle((0, 0), (1, 1), 1 / 2).create_mesh_2d([], ElemType.TRI3)
        assert rel_error(mesh.area, 1.0) < 1e-12


def test_Mesher__generate_mesh(tmp_path):
    path = tmp_path / "out" / "square.msh"
    mesher = Mesher()
    mesher._create_surfaces(Rectangle((0, 0), (1, 1), 1 / 2))

    mesher._generate_mesh(2, ElemType.TRI3, path=str(path))

    assert path.exists() and mesher._is_meshed, "writes the mesh"


def test_Mesher__get_mesh():
    mesher = Mesher()
    mesher._create_surfaces(Rectangle((0, 0), (1, 1), 1 / 2))
    mesher._generate_mesh(2, ElemType.TRI3)

    mesh = mesher._get_mesh(coef=3)

    assert rel_error(mesh.area, 9.0) < 1e-12, "scales the coordinates"
    assert not gmsh.isInitialized()


def test_Mesher__get_meshes(reset_gmsh, subtests):
    """`_get_meshes` builds every rank's piece in one process."""
    num_processes, size = 3, 10.0
    for elem_type in [ElemType.TRI3, ElemType.TETRA4]:
        dim = 2 if elem_type in ElemType.get_list_elem_type(2) else 3
        mesh_size = 1.0 if dim == 2 else 2.0
        runs = []
        for num in (1, num_processes, num_processes):
            mesher = Mesher()
            mesher._create_surfaces(Rectangle((0, 0), (size, size), mesh_size))
            mesher._organize_all_surfaces(elem_type, True, mesh_size)
            if dim == 3:
                surfaces = [entity[1] for entity in mesher._factory.getEntities(2)]
                mesher._extrude(surfaces, (0, 0, 2 * mesh_size), elem_type, [2])
            mesher._set_physical_groups()
            mesher._generate_mesh(dim, elem_type)
            runs.append(mesher._get_meshes(num))
        (whole,), pieces, again = runs
        data = [partition_of(piece) for piece in pieces]
        label = {"elem_type": str(elem_type)}

        with subtests.test("owned elements partition the mesh", **label):
            owned = [set(p.elements.tolist()) for p in data]
            assert sum(len(elements) for elements in owned) == len(set().union(*owned))
            assert set().union(*owned) == set(range(whole.group_elem.num_elements))
        with subtests.test("owned nodes partition the mesh", **label):
            owned = [set(p.nodes.tolist()) for p in data]
            assert sum(len(nodes) for nodes in owned) == len(set().union(*owned))
            assert set().union(*owned) == set(range(whole.num_nodes))
        with subtests.test("pieces are their partition in local ids", **label):
            for piece in pieces:
                global_nodes = piece.global_nodes
                assert np.array_equal(piece.coord, whole.coord[global_nodes])
                for group_elem in piece.dict_group_elem.values():
                    whole_group = whole.dict_group_elem[group_elem.elem_type]
                    connect = whole_group.connect[group_elem._global_elements]
                    assert np.array_equal(global_nodes[group_elem.connect], connect)
        with subtests.test("pieces use every node", **label):
            for piece in pieces:
                used = np.zeros(piece.num_nodes, dtype=bool)
                for group_elem in piece.dict_group_elem.values():
                    used[group_elem.connect.ravel()] = True
                assert used.all()
        with subtests.test("ghost elements are owned elsewhere", **label):
            owned = [set(p.elements.tolist()) for p in data]
            for rank, partition in enumerate(data):
                others = set().union(
                    *(owned[r] for r in range(num_processes) if r != rank)
                )
                assert set(partition.ghosts.tolist()) <= others
        with subtests.test("holds owned plus ghost elements", **label):
            for piece, partition in zip(pieces, data):
                ne = partition.elements.size + partition.ghosts.size
                assert piece.group_elem.num_elements == ne
                assert partition.elements.size > 0
        with subtests.test("is reproducible", **label):
            for partition, other in zip(data, [partition_of(m) for m in again]):
                for ids, other_ids in zip(partition, other):
                    assert np.array_equal(np.sort(ids), np.sort(other_ids))
        with subtests.test("pieces are detached", **label):
            for rank, piece in enumerate(pieces):
                assert not piece.is_partitioned and piece.comm is None
                assert piece.group_elem.rank == rank
    with subtests.test("needs a partition"):
        reset_gmsh()
        mesher = Mesher()
        mesher._create_surfaces(Rectangle((0, 0), (1, 1)))
        mesher._generate_mesh(2, ElemType.TRI3)

        with pytest.raises(AssertionError, match="num_processes"):
            mesher._get_meshes(0)

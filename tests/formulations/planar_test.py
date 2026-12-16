# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

from easyfea.formulations import Planar
from easyfea.formulations.mechanics import PlaneStrain, PlaneStress


def test_a_plane_strain_and_a_plane_stress_are_planar():
    assert isinstance(PlaneStrain(), Planar)
    assert isinstance(PlaneStress(), Planar)

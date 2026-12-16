# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import pytest

from easyfea.models.mechanics import elastic


@pytest.fixture
def isotropic() -> elastic.Isotropic:
    """Steel-like, plane strain in 2D."""
    return elastic.Isotropic(210e9, 0.3)


@pytest.fixture
def transversely_isotropic() -> elastic.TransverselyIsotropic:
    """A unidirectional composite along x."""
    return elastic.TransverselyIsotropic(El=11580, Et=500, Gl=450, vl=0.02, vt=0.44)

# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Moved to `tests/_ranks.py`; removed with its last user."""

from tests._ranks import (  # noqa: F401
    RUNS,
    _cracked_plate,
    assert_iterations_equal,
    check_gather,
    check_ghost_rows,
    check_solve,
    elastic,
    history,
    iterations_of,
    load_steps,
    order_mesh,
    serial_run,
    serial_run_here,
    two_meshes,
)

# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
load
====

Active-stress and pressure time histories for the cardiac benchmark.

Both follow the same first-order ODE ``dτ/dt = -|a(t)| τ + σ0 max(a(t), 0)``, where the activation ``a(t)`` is a smooth systole/diastole window built from two ``tanh`` functions; the pressure adds a pre-ejection term.
"""

# sphinx_gallery_thumbnail_number = 2

import numpy as np

from easyfea import viz


def get_stresses(
    times: np.ndarray,
    sig_0=1.5 * 1e5,
    gamma=0.005,
    alpha_min=-30,
    alpha_max=5,
    t_sys=0.16,
    t_dias=0.484,
):

    def get_window(t: float):
        sp = 1 / 2 * (1 + np.tanh((t - t_sys) / gamma))
        sm = 1 / 2 * (1 - np.tanh((t - t_dias) / gamma))
        return sp * sm

    def get_activation(t: float):
        return alpha_max * get_window(t) + alpha_min * (1 - get_window(t))

    def dtau_dt(t: float, tau: float):
        return -np.abs(get_activation(t)) * tau + sig_0 * np.max([get_activation(t), 0])

    values = np.zeros_like(times)

    dt = times[1] - times[0]
    for i in range(values.size - 1):
        values[i + 1] = values[i] + dt * dtau_dt(times[i], values[i])

    return values


def get_pressures(
    times: np.ndarray,
    alpha_min=-30,
    alpha_max=5,
    alpha_pre=5,
    alpha_mid=1,
    sig_pre=7000,
    sig_mid=16000,
    t_sys_pre=0.17,
    t_dias_pre=0.484,
    gamma=0.005,
):

    def get_window_pre(t: float):
        sp = 1 / 2 * (1 + np.tanh((t - t_sys_pre) / gamma))
        sm = 1 / 2 * (1 - np.tanh((t - t_dias_pre) / gamma))
        return sp * sm

    def get_decay_pre(t: float):
        return 1 / 2 * (1 - np.tanh((t - t_dias_pre) / gamma))

    def get_activation_pre(t: float):
        return alpha_max * get_window_pre(t) + alpha_min * (1 - get_window_pre(t))

    def get_drive(t: float):
        return get_activation_pre(t) + alpha_pre * get_decay_pre(t) + alpha_mid

    def dp_dt(t: float, p: float):
        return (
            -np.abs(get_drive(t)) * p
            + sig_mid * np.max([get_drive(t), 0])
            + sig_pre * np.max([get_decay_pre(t), 0])
        )

    values = np.zeros_like(times)

    dt = times[1] - times[0]
    for i in range(values.size - 1):
        values[i + 1] = values[i] + dt * dp_dt(times[i], values[i])

    return values


if __name__ == "__main__":
    times = np.linspace(0, 1, 201)

    ax = viz.matplotlib.init_axes()
    ax.grid()
    ax.set_xlabel(r"$t$ [s]")
    ax.set_ylabel(r"$\tau(t)$ [Pa]")
    ax.plot(times, get_stresses(times))

    ax = viz.matplotlib.init_axes()
    ax.grid()
    ax.set_xlabel(r"$t$ [s]")
    ax.set_ylabel(r"$p(t)$ [Pa]")
    ax.plot(times, get_pressures(times))

    viz.matplotlib.plt.show()

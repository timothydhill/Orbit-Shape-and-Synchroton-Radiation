import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from rk4 import (
    BENCHMARK_GAMMA,
    BENCHMARK_MOMENTUM,
    BENCHMARK_EFFECTIVE_FIELD,
    ELECTRON_CHARGE_ALTHLU,
    REFERENCE_RADIUS,
    PULSE_HALF_CT,
    PULSE_STEPS_PER_SIDE,
    run_apex_passage,
    uniform_benchmark_field,
)

from config import CFG

CFG["constants"] = {
    "c": 1.0,
    "e": ELECTRON_CHARGE_ALTHLU,
    "me": 1.0,
    "mu0": 1.0,
    "eps0": 1.0,
}

CFG["simulation"] = {
    "dt": PULSE_HALF_CT / PULSE_STEPS_PER_SIDE,
    "total_time": 2 * PULSE_HALF_CT,
}

from boris import initial_correction, boris_loop


def analytical_path(ct):
    angle = ct * BENCHMARK_EFFECTIVE_FIELD / BENCHMARK_GAMMA

    return REFERENCE_RADIUS * np.column_stack((
        np.sin(angle),
        2 * np.sin(angle / 2)**2,
    ))


def boris_half_path(steps, dt):
    s = np.zeros(3)
    u = np.array([BENCHMARK_MOMENTUM, 0.0, 0.0])
    t = 0.0

    E0 = np.zeros(3)
    B0 = np.array([
        0.0,
        0.0,
        BENCHMARK_EFFECTIVE_FIELD / abs(ELECTRON_CHARGE_ALTHLU),
    ])

    def E(s, t):
        return E0

    def B(s, t):
        return B0

    u = initial_correction(s, u, E, B, dt / 2)

    positions = np.zeros((steps + 1, 2))

    for i in range(1, steps + 1):
        s, u, _, t = boris_loop(s, u, E, B, dt, t)
        positions[i] = s[:2]

    return positions


def compare(steps):
    dt = PULSE_HALF_CT / steps

    ct, states = run_apex_passage(
        uniform_benchmark_field,
        BENCHMARK_MOMENTUM,
        PULSE_HALF_CT,
        steps,
    )

    past = boris_half_path(steps, -dt)
    future = boris_half_path(steps, dt)

    boris = np.vstack((past[:0:-1], future))

    exact = analytical_path(ct)

    rk4_error = np.linalg.norm(
        states[:, :2] - exact, axis=1
    )

    boris_error = np.linalg.norm(
        boris - exact, axis=1
    )

    return ct, rk4_error, boris_error


if __name__ == "__main__":

    print("Position errors over the pulse sampling window")
    print(f"Emission ct: ±{PULSE_HALF_CT:g} m")

    print(
        f"{'Step (m)':>12}"
        f" {'RK4 max':>14}"
        f" {'RK4 mean':>14}"
        f" {'Boris max':>14}"
        f" {'Boris mean':>14}"
    )

    for steps in (
        PULSE_STEPS_PER_SIDE,
        2 * PULSE_STEPS_PER_SIDE,
    ):
        ct, rk_err, bo_err = compare(steps)

        print(
            f"{PULSE_HALF_CT / steps:12.2e}"
            f" {rk_err.max():14.6e}"
            f" {rk_err.mean():14.6e}"
            f" {bo_err.max():14.6e}"
            f" {bo_err.mean():14.6e}"
        )
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import matplotlib.pyplot as plt

from rk4 import *

def circle_benchmark(steps=2000):
    gamma, momentum, seconds_per_ct, _ = circle_parameters()
    period = 2.0 * np.pi * gamma / BENCHMARK_EFFECTIVE_FIELD
    time, states = run_orbit(
        uniform_benchmark_field, period, steps, [*BENCHMARK_APEX, momentum, 0.0]
    )

    angle = time * BENCHMARK_EFFECTIVE_FIELD / gamma
    x_exact = BENCHMARK_APEX[0] + REFERENCE_RADIUS * np.sin(angle)
    y_exact = BENCHMARK_APEX[1] + 2.0 * REFERENCE_RADIUS * np.sin(angle / 2.0)**2
    error_m = np.hypot(states[:, 0] - x_exact, states[:, 1] - y_exact)

    print(f"Circular radius = {REFERENCE_RADIUS:.6f} m")
    print(f"Circular period = {period * seconds_per_ct:.8e} s")
    print(f"Maximum RK4 position error = {error_m.max():.3e} m")
    return states, x_exact, y_exact


def plot_circle_benchmark():
    states, x_exact, y_exact = circle_benchmark()
    _, ax = plt.subplots(layout="constrained")
    ax.plot(states[:, 0], states[:, 1], label="RK4")
    ax.plot(x_exact, y_exact, "--", label="Exact circle")
    ax.set(xlabel="x (m)", ylabel="y (m)", aspect="equal")
    ax.legend()
    plt.show()


def plot_apex_geometry():
    _, orbit_ax = plt.subplots(figsize=(7, 6), layout="constrained")
    speed = BENCHMARK_BETA
    steps_per_circle = 6000

    print(f"gamma = {BENCHMARK_GAMMA:.6f}, v/c = {speed:.10f}")
    print(f"Apex passage: ct = ±{PULSE_HALF_CT:g} m, step = {PULSE_DT_CT:g} m")

    for case in ORBIT_CASES:
        _, states, field = sample_comparison_orbit(case)
        apex_state = states[PULSE_STEPS_PER_SIDE]
        dt = 2.0 * np.pi * case.radius / (speed * steps_per_circle)
        step_limit = elongated_step_limit if case.field in RACETRACK_FIELDS else None

        full_orbit = trace_full_orbit(
            field, apex_state, dt, max_steps=8 * steps_per_circle,
            step_limit=step_limit,
        )
        orbit_ax.plot(
            full_orbit[:, 0], full_orbit[:, 1],
            color=case.color, label=case.name, linewidth=2.2,
        )

        apex_b = field(*case.apex) / abs(ELECTRON_CHARGE_ALTHLU)
        closure = np.linalg.norm(full_orbit[-1, :2] - apex_state[:2])
        print(
            f"{case.name:<10} apex radius = {case.radius:8.2f} m, "
            f"apex B = {apex_b:.6g} altHLU, closure error = {closure:.3g} m"
        )

    observer_x, observer_y, _ = COMPARISON_DETECTOR
    orbit_ax.scatter(
        observer_x, observer_y, color="black",
        marker="+", s=115, label=f"Observer ({observer_x:g}, {observer_y:g}) m",
        zorder=5,
    )
    orbit_ax.annotate(
        "", xy=(0.17 * REFERENCE_RADIUS, 0.0), xytext=(0.0, 0.0),
        arrowprops={"arrowstyle": "->", "color": "black", "lw": 1.5},
        zorder=4,
    )
    orbit_ax.set(
        xlabel="x (m)", ylabel="y (m)", aspect="equal",
        title="Trajectories with a shared apex",
    )
    orbit_ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.15), ncols=2, fontsize=9
    )
    plt.show()


if __name__ == "__main__":
    circle_benchmark()
    plot_apex_geometry()
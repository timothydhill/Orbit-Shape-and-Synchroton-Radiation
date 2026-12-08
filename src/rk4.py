from collections import namedtuple

import matplotlib.pyplot as plt
import numpy as np


LIGHT_SPEED_SI = 299_792_458.0
ELECTRON_CHARGE_ALTHLU = -1.88178858e-7
BENCHMARK_B_ALTHLU = 9.35300403e7
BENCHMARK_ONE_MINUS_BETA = 1.0e-10  # exact; avoids rounding in 1 - 0.9999999999
BENCHMARK_BETA = 1.0 - BENCHMARK_ONE_MINUS_BETA
BENCHMARK_GAMMA = 1.0 / np.sqrt(
    BENCHMARK_ONE_MINUS_BETA * (2.0 - BENCHMARK_ONE_MINUS_BETA)
)
BENCHMARK_MOMENTUM = BENCHMARK_GAMMA * BENCHMARK_BETA
BENCHMARK_EFFECTIVE_FIELD = -ELECTRON_CHARGE_ALTHLU * BENCHMARK_B_ALTHLU
REFERENCE_RADIUS = BENCHMARK_MOMENTUM / BENCHMARK_EFFECTIVE_FIELD

PULSE_DT_CT = 1.0e-4
PULSE_TOTAL_CT = 5.0e-2
PULSE_HALF_CT = PULSE_TOTAL_CT / 2.0
PULSE_STEPS_PER_SIDE = round(PULSE_HALF_CT / PULSE_DT_CT)

REFERENCE_APEX = (0.0, 0.0)
BENCHMARK_APEX = REFERENCE_APEX
REFERENCE_HEADING_DEGREES = 0.0
COMPARISON_DETECTOR = (10.0, 0.0, 0.0)
COMPARISON_GAMMAS = (BENCHMARK_GAMMA,)

TEMPLATE_LENGTH_M = REFERENCE_RADIUS / np.sqrt(3.0)

OVAL_A = 1.22
OVAL_B = 1.90
OVAL_APEX_RADIUS = OVAL_A**2 / OVAL_B

FOURFOLD_RADIUS = 1.23
FOURFOLD_EPSILON = 0.20
FOURFOLD_EIGHTH_HARMONIC = -0.0475
FOURFOLD_APEX_RADIUS = (
    FOURFOLD_RADIUS * (1.0 + FOURFOLD_EPSILON + FOURFOLD_EIGHTH_HARMONIC)**2
    / (1.0 + 17.0 * FOURFOLD_EPSILON + 65.0 * FOURFOLD_EIGHTH_HARMONIC)
)

RACETRACK_RADIUS = 0.86
RACETRACK_HEIGHT = 4.10
RACETRACK_TRANSITION = 0.40 * RACETRACK_RADIUS
RACETRACK_RADIUS_M = TEMPLATE_LENGTH_M * RACETRACK_RADIUS
RACETRACK_HEIGHT_M = TEMPLATE_LENGTH_M * RACETRACK_HEIGHT

APEX_VARIATION_ARC_M = 0.024
APEX_CURVATURE_CONTRAST = 0.80


APEX_VARIATION_DEPTH = 2.0 * RACETRACK_RADIUS * np.sin(
    APEX_VARIATION_ARC_M / (2.0 * RACETRACK_RADIUS_M)
)**2


def uniform_field(x, y):
    """Unit field profile for the circle and matched-curvature controls."""
    return 1.0


def uniform_benchmark_field(x, y):
    return BENCHMARK_EFFECTIVE_FIELD


def oval_field(x, y):
    u = np.clip(x / OVAL_A, -1.0, 1.0)
    denominator = (OVAL_A**2 + (OVAL_B**2 - OVAL_A**2) * u**2)**1.5
    return OVAL_APEX_RADIUS * OVAL_A * OVAL_B / denominator


def fourfold_field(x, y):
    radius = FOURFOLD_RADIUS
    e4, e8 = FOURFOLD_EPSILON, FOURFOLD_EIGHTH_HARMONIC
    center_y = radius * (1.0 + e4 + e8)
    theta = np.arctan2(y - center_y, x)

    r = radius * (1.0 + e4 * np.cos(4.0 * theta) + e8 * np.cos(8.0 * theta))
    dr = -radius * (4.0 * e4 * np.sin(4.0 * theta) + 8.0 * e8 * np.sin(8.0 * theta))
    d2r = -radius * (
        16.0 * e4 * np.cos(4.0 * theta) + 64.0 * e8 * np.cos(8.0 * theta)
    )
    curvature = (r**2 + 2.0 * dr**2 - r * d2r) / (r**2 + dr**2)**1.5
    return FOURFOLD_APEX_RADIUS * curvature


def make_outer_field(apex_contrast):
    """Racetrack field. apex_contrast scales the local curvature structure that
    is imposed within ~APEX_VARIATION_ARC_M of the apex (0 = smooth racetrack)."""
    def field(x, y):
        depth = min(y, RACETRACK_HEIGHT - y)
        start = RACETRACK_RADIUS - RACETRACK_TRANSITION / 2.0
        fraction = np.clip((depth - start) / RACETRACK_TRANSITION, 0.0, 1.0)
        cap = (1.0 - fraction)**2 * (1.0 + 2.0 * fraction)

        u = np.clip((depth / RACETRACK_RADIUS - 0.012) / 0.16, 0.0, 1.0)
        bend = 25.0 * u**2 * (1.0 - u)**2 * (2.0 * u - 1.0)

        apex_u = np.clip(depth / APEX_VARIATION_DEPTH, 0.0, 1.0)
        apex_bend = (
            25.0 * np.sqrt(5.0) * apex_contrast
            * apex_u**2 * (1.0 - apex_u)**2 * (1.0 - 2.0 * apex_u)
        )
        return cap + bend + apex_bend
    return field


outer_field = make_outer_field(APEX_CURVATURE_CONTRAST)   # "Elongated"
smooth_racetrack_field = make_outer_field(0.0)           # shape-only control


OrbitCase = namedtuple(
    "OrbitCase",
    ["name", "field", "color", "apex", "radius", "heading_degrees"],
)

ORBIT_CASES = (
    OrbitCase(
        "Circle", uniform_field, "tab:blue",
        REFERENCE_APEX, REFERENCE_RADIUS, REFERENCE_HEADING_DEGREES,
    ),
    OrbitCase(
        "Oval", oval_field, "tab:orange",
        REFERENCE_APEX, TEMPLATE_LENGTH_M * OVAL_APEX_RADIUS,
        REFERENCE_HEADING_DEGREES,
    ),
    OrbitCase(
        "Fourfold", fourfold_field, "tab:green",
        REFERENCE_APEX, TEMPLATE_LENGTH_M * FOURFOLD_APEX_RADIUS,
        REFERENCE_HEADING_DEGREES,
    ),
    OrbitCase(
        "Elongated", outer_field, "tab:purple",
        REFERENCE_APEX, RACETRACK_RADIUS_M, REFERENCE_HEADING_DEGREES,
    ),
)

SMOOTH_RACETRACK_CASE = ORBIT_CASES[3]._replace(
    name="Racetrack (smooth)", field=smooth_racetrack_field, color="tab:gray",
)
RACETRACK_FIELDS = (outer_field, smooth_racetrack_field)


def evaluate(x, y, p_x, p_y, field):
    effective_field = field(x, y)
    gamma = np.sqrt(1.0 + p_x**2 + p_y**2)
    v_x, v_y = p_x / gamma, p_y / gamma
    return np.array([v_x, v_y, -v_y * effective_field, v_x * effective_field])


def rk4(x, y, p_x, p_y, dt, field):
    state = np.array([x, y, p_x, p_y])
    k1 = dt * evaluate(*state, field)
    k2 = dt * evaluate(*(state + k1 / 2.0), field)
    k3 = dt * evaluate(*(state + k2 / 2.0), field)
    k4 = dt * evaluate(*(state + k3), field)
    return state + (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0


def run_orbit(field, duration, num_steps, initial_state):
    """Return samples at equal intervals of ct, in meters."""
    dt = duration / num_steps
    time = np.arange(num_steps + 1) * dt
    states = np.zeros((num_steps + 1, 4))
    states[0] = initial_state

    for step in range(num_steps):
        states[step + 1] = rk4(*states[step], dt, field)

    return time, states


def trace_full_orbit(field, initial_state, dt, max_steps, *, step_limit=None):
    """Trace one revolution and check the endpoint against the apex."""
    state = np.asarray(initial_state, dtype=float)
    samples = [state]
    rotation = 0.0
    target = 2.0 * np.pi

    for _ in range(max_steps):
        step_dt = dt if step_limit is None else min(dt, step_limit(state))
        candidate = rk4(*state, step_dt, field)
        p_x, p_y = state[2:]
        q_x, q_y = candidate[2:]
        step_rotation = np.arctan2(
            p_x * q_y - p_y * q_x, p_x * q_x + p_y * q_y
        )

        if rotation < target <= rotation + step_rotation:
            last_dt = step_dt * (target - rotation) / step_rotation
            endpoint = rk4(*state, last_dt, field)

            if np.linalg.norm(endpoint[:2] - samples[0][:2]) <= 3.0 * dt:
                samples.append(endpoint)
                return np.asarray(samples)

        rotation += step_rotation
        samples.append(candidate)
        state = candidate

    raise RuntimeError("The trajectory did not complete a revolution.")


def elongated_step_limit(state):
    """Resolve the short curvature changes near the elongated end caps."""
    y = state[1]
    depth_m = max(0.0, min(y, RACETRACK_HEIGHT_M - y))
    arc_to_cap_m = np.sqrt(2.0 * RACETRACK_RADIUS_M * depth_m)
    return max(PULSE_DT_CT, 0.25 * (arc_to_cap_m - 2.0 * APEX_VARIATION_ARC_M))


def run_apex_passage(
    field, momentum, half_duration, steps, *,
    apex=BENCHMARK_APEX, tangent=(1.0, 0.0),
):
    """Integrate on both sides of the apex and include the apex once."""
    initial_state = [*apex, momentum * tangent[0], momentum * tangent[1]]
    past_time, past = run_orbit(field, -half_duration, steps, initial_state)
    future_time, future = run_orbit(field, half_duration, steps, initial_state)

    time = np.concatenate((past_time[:0:-1], future_time))
    states = np.vstack((past[:0:-1], future))
    return time, states


def sample_comparison_orbit(
    case, gamma=BENCHMARK_GAMMA, steps=PULSE_STEPS_PER_SIDE, *,
    half_duration=PULSE_HALF_CT,
):
    """Return ct, states, and the charge-scaled field for the apex pass."""
    if gamma <= 1.0:
        raise ValueError("The apex comparison requires gamma > 1.")
    if case.radius <= 0.0:
        raise ValueError("The apex radius must be positive.")

    momentum = np.sqrt((gamma - 1.0) * (gamma + 1.0))
    heading = np.deg2rad(case.heading_degrees)
    tangent_x, tangent_y = np.cos(heading), np.sin(heading)
    field_at_apex = momentum / case.radius

    def scaled_field(x, y):
        dx, dy = x - case.apex[0], y - case.apex[1]
        local_x = (tangent_x * dx + tangent_y * dy) / TEMPLATE_LENGTH_M
        local_y = (-tangent_y * dx + tangent_x * dy) / TEMPLATE_LENGTH_M
        return field_at_apex * case.field(local_x, local_y)

    time, states = run_apex_passage(
        scaled_field, momentum, half_duration, steps,
        apex=case.apex, tangent=(tangent_x, tangent_y),
    )
    return time, states, scaled_field


def formation_length(radius, gamma=BENCHMARK_GAMMA):
    """Arc length over which the beam sweeps one opening angle, rho/gamma (m)."""
    return radius / gamma


def apex_field_variation(case, gamma=BENCHMARK_GAMMA, n_lengths=1.0, steps=400):
    """Largest |B/B_apex - 1| met within +-n_lengths formation lengths of the apex.

    The pulse depends on the curvature inside a few formation lengths, so this is
    the number that predicts whether an orbit can differ from its matched circle.
    """
    half = n_lengths * formation_length(case.radius, gamma)
    _, states, field = sample_comparison_orbit(
        case, gamma, steps, half_duration=half,
    )
    apex_value = field(*case.apex)
    values = np.array([field(x, y) for x, y in states[:, :2]])
    return float(np.max(np.abs(values / apex_value - 1.0)))


def momentum_drift(states):
    """Max relative change of |p| (gamma should stay constant without an E field)."""
    magnitude = np.hypot(states[:, 2], states[:, 3])
    return float(np.max(np.abs(magnitude / magnitude[len(magnitude) // 2] - 1.0)))


def circle_parameters():
    """Return gamma, momentum, seconds per unit of ct, and meters per unit."""
    return BENCHMARK_GAMMA, BENCHMARK_MOMENTUM, 1.0 / LIGHT_SPEED_SI, 1.0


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
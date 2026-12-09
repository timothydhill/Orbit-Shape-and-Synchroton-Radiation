import numpy as np

from rk4 import (
    BENCHMARK_GAMMA,
    COMPARISON_DETECTOR,
    COMPARISON_GAMMAS,
    LIGHT_SPEED_SI,
    ORBIT_CASES,
    PULSE_HALF_CT,
    PULSE_STEPS_PER_SIDE,
    SMOOTH_RACETRACK_CASE,
    apex_field_variation,
    circle_parameters,
    formation_length,
    momentum_drift,
    run_apex_passage,
    run_orbit,
    sample_comparison_orbit,
    uniform_benchmark_field,
    uniform_field,
)


BENCHMARK_DETECTOR_M = None
WIDE_WINDOW_FACTOR = 4
ARRIVAL_SCALE_M = 1.0e-12

DETECTOR_MODELS = (
    ("Far field", True, False),
    ("Finite distance, radiation field", False, False),
    ("Finite distance, radiation and velocity fields", False, True),
)


def detector_fields(
    states, field, detector, *, include_velocity_field=False, far_field=False
):
    """Evaluate the Liénard–Wiechert fields at the observer."""
    if far_field and include_velocity_field:
        raise ValueError("The far-field approximation uses only the radiation term.")

    x, y, p_x, p_y = states.T
    zeros = np.zeros_like(x)
    position = np.column_stack((x, y, zeros))
    momentum = np.hypot(p_x, p_y)
    gamma = np.hypot(1.0, momentum)
    speed = momentum / gamma

    momentum_vector = np.column_stack((p_x, p_y, zeros))
    velocity_direction = np.divide(
        momentum_vector, momentum[:, None],
        out=np.zeros_like(position), where=momentum[:, None] > 0.0,
    )

    applied_field = np.array([field(x_i, y_i) for x_i, y_i in zip(x, y)])
    beta_dot = np.column_stack((-applied_field * p_y, applied_field * p_x, zeros))
    beta_dot /= gamma[:, None]**2

    detector_position = np.asarray(detector, dtype=float)
    if detector_position.shape == (2,):
        detector_position = np.append(detector_position, 0.0)
    if detector_position.shape != (3,):
        raise ValueError("The detector needs two or three coordinates.")

    source_to_detector = detector_position - position
    if far_field:
        apex = len(states) // 2
        source_to_detector = np.broadcast_to(source_to_detector[apex], position.shape)

    distance = np.linalg.norm(source_to_detector, axis=1)
    if np.any(distance == 0.0):
        raise ValueError("The detector coincides with a sampled electron position.")
    direction = source_to_detector / distance[:, None]

    speed_deficit = 1.0 / (gamma * (gamma + momentum))

    direction_difference = (
        np.cross(direction + velocity_direction, np.cross(direction, velocity_direction))
        / (1.0 + np.einsum("ij,ij->i", direction, velocity_direction))[:, None]
    )
    angular_term = 0.5 * np.sum(direction_difference**2, axis=1)      
    beaming_factor = speed_deficit + speed * angular_term             
    direction_minus_beta = (
        direction_difference + speed_deficit[:, None] * velocity_direction
    )

    numerator = np.cross(direction, np.cross(direction_minus_beta, beta_dot))
    electric_field = numerator / (distance * beaming_factor**3)[:, None]

    if include_velocity_field:
        denominator = (gamma * distance)**2 * beaming_factor**3
        electric_field += direction_minus_beta / denominator[:, None]

    return distance, direction, beaming_factor, electric_field


def detector_signal(
    time, states, field, detector, *, include_velocity_field=False, far_field=False
):
    _, direction, beaming_factor, electric_field = detector_fields(
        states, field, detector, include_velocity_field=include_velocity_field,
        far_field=far_field,
    )

    midpoint = len(time) // 2
    arrival_steps = (
        0.5 * (beaming_factor[:-1] + beaming_factor[1:]) * np.diff(time)
    )
    past_arrival = -np.cumsum(arrival_steps[:midpoint][::-1])[::-1]
    future_arrival = np.cumsum(arrival_steps[midpoint:])
    arrival_time = np.concatenate((past_arrival, [0.0], future_arrival))
    return arrival_time, electric_field, direction


def radiation_fields(field, momentum, detector, half_duration, steps):
    time, states = run_apex_passage(field, momentum, half_duration, steps)
    return detector_signal(time, states, field, detector)


def radiation_poynting(electric_field, direction):
    magnetic_field = np.cross(direction, electric_field)
    return np.cross(electric_field, magnetic_field)


def normalized_poynting_flux(poynting_vector):
    flux = np.linalg.norm(poynting_vector, axis=1)
    peak = flux.max()
    return flux / peak if peak > 0.0 else flux


def comparison_flux(
    time, states, field, detector, *, include_velocity_field, far_field=False,
    normalize=True,
):
    arrival, electric, direction = detector_signal(
        time, states, field, detector, include_velocity_field=include_velocity_field,
        far_field=far_field,
    )

    transverse_field = np.cross(direction, electric)
    flux = np.einsum("ij,ij->i", transverse_field, transverse_field)
    peak = np.max(flux)
    if normalize and peak > 0.0:
        flux = flux / peak
    return arrival, flux


def radiation_pulse(
    field, steps=PULSE_STEPS_PER_SIDE, gamma_start=BENCHMARK_GAMMA, *,
    detector=COMPARISON_DETECTOR, far_field=False,
):
    case = next(
        (case for case in ORBIT_CASES if case.field is field),
        ORBIT_CASES[0]._replace(field=field),
    )
    time, states, scaled_field = sample_comparison_orbit(case, gamma_start, steps)
    return comparison_flux(
        time, states, scaled_field, detector,
        include_velocity_field=False, far_field=far_field,
    )


def half_max_width(time, intensity):
    """Find the FWHM of the lobe containing the highest peak."""
    time = np.asarray(time, dtype=float)
    intensity = np.asarray(intensity, dtype=float)
    if (
        time.ndim != 1 or time.shape != intensity.shape or time.size < 3
        or not np.all(np.isfinite(time)) or not np.all(np.isfinite(intensity))
        or not np.all(np.diff(time) > 0.0)
    ):
        raise ValueError("The pulse needs finite samples in increasing time order.")

    peak = np.argmax(intensity)
    half = 0.5 * intensity[peak]
    if half <= 0.0:
        raise ValueError("The pulse needs a positive peak.")

    left_crossings = np.flatnonzero(intensity[:peak] < half)
    right_crossings = np.flatnonzero(intensity[peak:] < half)
    if left_crossings.size == 0 or right_crossings.size == 0:
        raise ValueError("The sampled pulse needs both half-maximum crossings.")

    left = left_crossings[-1]
    right = peak + right_crossings[0]
    t_left = np.interp(half, intensity[left:left + 2], time[left:left + 2])
    t_right = np.interp(
        half, intensity[right - 1:right + 1][::-1], time[right - 1:right + 1][::-1],
    )
    return t_right - t_left


def comparison_width(time, flux):
    try:
        return half_max_width(time, flux)
    except ValueError:
        return None


def circle_radiation(steps=PULSE_STEPS_PER_SIDE, return_poynting=False):
    """Return the circular benchmark signal with arrival time in seconds."""
    _, momentum, time_unit, _ = circle_parameters()
    detector = (
        COMPARISON_DETECTOR if BENCHMARK_DETECTOR_M is None else BENCHMARK_DETECTOR_M
    )
    time, electric_field, direction = radiation_fields(
        uniform_benchmark_field, momentum, detector, PULSE_HALF_CT, steps,
    )
    time_s = time * time_unit

    if return_poynting:
        return time_s, electric_field, radiation_poynting(electric_field, direction)
    return time_s, electric_field




def percent_change(value, reference, *, signed=False):
    if value is None or reference is None or reference <= 0.0:
        return "undefined"
    change = value / reference - 1.0
    return f"{change:+.3%}" if signed else f"{abs(change):.3%}"

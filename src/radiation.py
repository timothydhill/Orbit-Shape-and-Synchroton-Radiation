import matplotlib.pyplot as plt
import numpy as np

from rk4 import (
    BENCHMARK_GAMMA,
    COMPARISON_DETECTOR,
    COMPARISON_GAMMAS,
    LIGHT_SPEED_SI,
    ORBIT_CASES,
    PULSE_HALF_CT,
    PULSE_STEPS_PER_SIDE,
    circle_parameters,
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
    direction_difference = direction - velocity_direction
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


def plot_circle_radiation():
    for factor in (1, 2, 4):
        steps = factor * PULSE_STEPS_PER_SIDE
        time, _, poynting_vector = circle_radiation(steps, return_poynting=True)
        flux = normalized_poynting_flux(poynting_vector)
        width = comparison_width(time, flux)
        width_text = f"{width:.8e} s" if width is not None else "undefined"
        print(f"{steps} steps per side: FWHM = {width_text}")

    _, ax = plt.subplots(layout="constrained")
    ax.plot(time, flux)
    ax.axhline(0.5, color="gray", linestyle=":")
    ax.set(xlabel="Relative arrival time (s)", ylabel="Normalized radiation flux")
    plt.show()


def plot_full_orbit_trace(detector_m=(500.0, 0.0), total_time_s=25e-6, steps=10000):
    _, momentum, time_unit, length_unit = circle_parameters()
    electron_charge = -1.602176634e-19
    epsilon_0 = 8.8541878128e-12
    mu_0 = 1.25663706212e-6
    electric_unit = electron_charge / (4.0 * np.pi * epsilon_0 * length_unit**2)

    detector = np.asarray(detector_m) / length_unit
    initial_state = [0.0, -1000.0 / length_unit, momentum, 0.0]
    duration = total_time_s / time_unit

    def fourfold_trace_field(x, y):
        radius_m = np.hypot(x, y) * length_unit
        angle = np.arctan2(y, x)
        radial_factor = radius_m**4 / (0.02**4 + radius_m**4)
        return uniform_benchmark_field(x, y) * (
            1.0 + 0.4 * radial_factor * np.cos(4.0 * angle)
        )

    _, ax = plt.subplots(layout="constrained")
    for label, field in (
        ("Uniform", uniform_benchmark_field),
        ("Fourfold", fourfold_trace_field),
    ):
        time, states = run_orbit(field, duration, steps, initial_state)
        distance, direction, _, electric_field = detector_fields(states, field, detector)
        poynting = radiation_poynting(electric_unit * electric_field, direction)
        flux = np.linalg.norm(poynting, axis=1) / (mu_0 * LIGHT_SPEED_SI)
        ax.plot((time + distance) * time_unit, flux, label=label)

    ax.set(xlabel="Arrival time (s)", ylabel="Radiation flux (W/m²)")
    ax.legend()
    plt.show()


def percent_change(value, reference, *, signed=False):
    if value is None or reference is None or reference <= 0.0:
        return "undefined"
    change = value / reference - 1.0
    return f"{change:+.3%}" if signed else f"{abs(change):.3%}"


def plot_orbit_comparison():
    steps = PULSE_STEPS_PER_SIDE
    wide_steps = 2 * steps * WIDE_WINDOW_FACTOR
    wide_half = PULSE_HALF_CT * WIDE_WINDOW_FACTOR
    num_speeds = len(COMPARISON_GAMMAS)

    axes_by_model = []
    for mode, _, _ in DETECTOR_MODELS:
        fig, axes = plt.subplots(
            1, num_speeds, squeeze=False, sharey=True,
            figsize=(7 * num_speeds, 4.5), layout="constrained",
        )
        fig.suptitle(mode)
        fig.supxlabel("Arrival ct relative to the apex signal (10^-12 m)")        
        axes_by_model.append(axes[0])

    print("FWHM is the interval around the highest peak in meters of ct.")
    print("Step change halves the step. Window change expands the refined window.")
    print("Peak change compares the full field with radiation alone at finite distance.")

    for column, gamma in enumerate(COMPARISON_GAMMAS):
        beta = np.sqrt((gamma - 1.0) * (gamma + 1.0)) / gamma
        print(f"\ngamma = {gamma:.6f}, v/c = {beta:.10f}")
        print(
            f"{'Orbit':<10} {'Detector model':<46} {'FWHM (m)':>12}"
            f" {'Step change':>12} {'Window change':>14}"
            f" {'vs. matched circle':>19} {'Peak change':>12}"
        )
        visible_bounds = [0.0]
        sampled_bounds = []

        for case in ORBIT_CASES:
            coarse = sample_comparison_orbit(case, gamma, steps)
            fine = sample_comparison_orbit(case, gamma, 2 * steps)
            wide = sample_comparison_orbit(
                case, gamma, wide_steps, half_duration=wide_half,
            )
            if case.field is uniform_field:
                matched_circle = wide
            else:
                matched_circle = sample_comparison_orbit(
                    case._replace(field=uniform_field),
                    gamma, wide_steps, half_duration=wide_half,
                )
            finite_radiation_peak = None

            for row, (mode, far_field, velocity) in enumerate(DETECTOR_MODELS):
                options = dict(far_field=far_field, include_velocity_field=velocity)
                time, flux = comparison_flux(
                    *wide, COMPARISON_DETECTOR, normalize=False, **options,
                )
                width = comparison_width(time, flux)
                width_coarse = comparison_width(
                    *comparison_flux(*coarse, COMPARISON_DETECTOR, **options)
                )
                width_fine = comparison_width(
                    *comparison_flux(*fine, COMPARISON_DETECTOR, **options)
                )
                width_circle = comparison_width(
                    *comparison_flux(*matched_circle, COMPARISON_DETECTOR, **options)
                )

                peak = float(np.max(flux))
                if not far_field and not velocity:
                    finite_radiation_peak = peak
                peak_change = (
                    percent_change(peak, finite_radiation_peak, signed=True)
                    if velocity else "-"
                )
                width_text = f"{width:.5e}" if width is not None else "undefined"
                step_change = percent_change(width_fine, width_coarse)
                window_change = percent_change(width, width_fine)
                shape_change = percent_change(width, width_circle, signed=True)
                print(
                    f"{case.name:<10} {mode:<46} {width_text:>12}"
                    f" {step_change:>12} {window_change:>14}"
                    f" {shape_change:>19} {peak_change:>12}"
                )

                relative_flux = flux / peak if peak > 0.0 else flux
                axes_by_model[row][column].plot(
                    time / ARRIVAL_SCALE_M, relative_flux,
                    label=case.name, color=case.color,
                )

                visible = time[relative_flux >= 0.01]
                if visible.size:
                    visible_bounds.extend((visible[0], visible[-1]))
                sampled_bounds.extend((time[0], time[-1]))

        bounds = visible_bounds if len(visible_bounds) > 1 else sampled_bounds
        left = min(bounds) / ARRIVAL_SCALE_M
        right = max(bounds) / ARRIVAL_SCALE_M
        padding = 0.05 * (right - left)

        for model_axes in axes_by_model:
            ax = model_axes[column]
            ax.axhline(0.5, color="0.5", linestyle=":", linewidth=1)
            ax.axvline(0.0, color="0.8", linestyle=":", linewidth=1)
            ax.set(xlim=(left - padding, right + padding), ylim=(0.0, 1.06))
            if num_speeds > 1:
                ax.set_title(rf"$\gamma_0 = {gamma:g}$")
            ax.legend(fontsize=8)

    plt.show()



if __name__ == "__main__":
    plot_orbit_comparison()
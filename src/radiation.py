from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from rk4 import fourfold_field, outer_field, oval_field, run_orbit, uniform_field


COMPARISON_DETECTOR = (5.0, 0.0)  # Simulation length units.
BENCHMARK_DETECTOR_M = None       # Defaults to five circle radii along +x.


def detector_fields(states, field, detector):
    """Evaluate the signed radiation field at a fixed detector."""
    x, y, p_x, p_y = states.T
    zeros = np.zeros_like(x)
    position = np.column_stack((x, y, zeros))

    momentum = np.hypot(p_x, p_y)
    gamma = np.hypot(1.0, momentum)
    speed = momentum / gamma
    velocity_direction = np.column_stack(
        (p_x / momentum, p_y / momentum, zeros)
    )

    applied_field = np.array([field(x_i, y_i) for x_i, y_i in zip(x, y)])
    beta_dot = np.column_stack(
        (-applied_field * p_y, applied_field * p_x, zeros)
    )
    beta_dot /= gamma[:, None]**2

    # Every row is a different electron position, with the same detector.
    detector_position = np.array([detector[0], detector[1], 0.0])
    source_to_detector = detector_position - position
    distance = np.linalg.norm(source_to_detector, axis=1)

    if np.any(distance == 0):
        raise ValueError("The detector coincides with a sampled electron position.")

    direction = source_to_detector / distance[:, None]

    # Compute 1 - n dot beta without subtracting nearly equal numbers.
    speed_deficit = 1.0 / (gamma * (gamma + momentum))
    direction_difference = direction - velocity_direction
    angular_term = 0.5 * np.sum(direction_difference**2, axis=1)
    beaming_factor = speed_deficit + speed * angular_term
    direction_minus_beta = (
        direction_difference + speed_deficit[:, None] * velocity_direction
    )

    inner_cross = np.cross(direction_minus_beta, beta_dot)
    numerator = np.cross(direction, inner_cross)
    electric_field = numerator / (distance * beaming_factor**3)[:, None]

    return distance, direction, beaming_factor, electric_field


def radiation_fields(field, momentum, detector, half_duration, steps):
    """Sample one passage and return relative arrival time and the signed field."""
    initial_state = [0.0, 0.0, momentum, 0.0]

    past_time, past_states = run_orbit(
        field, -half_duration, steps, initial_state
    )
    future_time, future_states = run_orbit(
        field, half_duration, steps, initial_state
    )

    # Reverse the backward trajectory and keep the t = 0 sample once.
    time = np.concatenate((past_time[:0:-1], future_time))
    states = np.vstack((past_states[:0:-1], future_states))

    _, direction, beaming_factor, electric_field = detector_fields(
        states, field, detector
    )

    # Integrate d(t_arrival)/dt = 1 - n dot beta around the time-zero sample.
    # This resolves very short pulses without subtracting large travel times.
    arrival_steps = (
        0.5 * (beaming_factor[:-1] + beaming_factor[1:]) * np.diff(time)
    )
    past_arrival = -np.cumsum(arrival_steps[:steps][::-1])[::-1]
    future_arrival = np.cumsum(arrival_steps[steps:])
    arrival_time = np.concatenate((past_arrival, [0.0], future_arrival))

    return arrival_time, electric_field, direction


def radiation_poynting(electric_field, direction):
    # In simulation units, B_rad = n × E_rad.
    magnetic_field = np.cross(direction, electric_field)
    return np.cross(electric_field, magnetic_field)


def normalized_poynting_flux(poynting_vector):
    flux = np.linalg.norm(poynting_vector, axis=1)
    return flux / flux.max()


def radiation_pulse(field, steps=300, gamma_start=2.0, *, detector=COMPARISON_DETECTOR):
    momentum = np.sqrt(gamma_start**2 - 1.0)
    field_scale = momentum / np.sqrt(3.0)

    def scaled_field(x, y):
        # Keep the orbit geometry fixed as gamma changes.
        return field_scale * field(x, y)

    time, electric_field, direction = radiation_fields(
        scaled_field, momentum, detector, half_duration=1.5, steps=steps
    )
    poynting_vector = radiation_poynting(electric_field, direction)
    return time, normalized_poynting_flux(poynting_vector)


def half_max_width(time, intensity):
    peak = np.argmax(intensity)
    left_crossings = np.flatnonzero(intensity[:peak] < 0.5)
    right_crossings = np.flatnonzero(intensity[peak:] < 0.5)

    if len(left_crossings) == 0 or len(right_crossings) == 0:
        raise ValueError("The sampled pulse needs both half-maximum crossings.")

    left = left_crossings[-1]
    right = peak + right_crossings[0]

    t_left = np.interp(
        0.5,
        intensity[left:left + 2],
        time[left:left + 2],
    )
    t_right = np.interp(
        0.5,
        intensity[right - 1:right + 1][::-1],
        time[right - 1:right + 1][::-1],
    )
    return t_right - t_left


def circle_radiation(steps=4800, return_poynting=False):
    from rk4 import circle_parameters

    _, momentum, time_unit, length_unit = circle_parameters()

    detector_m = BENCHMARK_DETECTOR_M
    if detector_m is None:
        detector_m = (5.0 * momentum * length_unit, 0.0)

    detector = np.array(detector_m) / length_unit
    time, electric_field, direction = radiation_fields(
        uniform_field, momentum, detector, half_duration=12.0, steps=steps
    )
    time_s = time * time_unit

    if return_poynting:
        poynting_vector = radiation_poynting(electric_field, direction)
        return time_s, electric_field, poynting_vector

    return time_s, electric_field


def plot_circle_radiation():
    for steps in (1200, 2400, 4800):
        time, _, poynting_vector = circle_radiation(
            steps, return_poynting=True
        )
        flux = normalized_poynting_flux(poynting_vector)
        width = half_max_width(time, flux)
        print(f"{steps} steps per side: FWHM = {width:.8e} s")

    peak_time = time[np.argmax(flux)]

    _, ax = plt.subplots(layout="constrained")
    ax.plot(time, flux)
    ax.axhline(0.5, color="gray", linestyle=":")
    ax.set(
        xlabel="Relative arrival time (s)",
        ylabel="Normalized radiation flux",
        xlim=(peak_time - 4 * width, peak_time + 4 * width),
    )
    plt.show()


def plot_full_orbit_trace(
    detector_m=(500.0, 0.0),
    total_time_s=25e-6,
    steps=10000,
):
    from rk4 import circle_parameters

    _, momentum, time_unit, length_unit = circle_parameters()
    light_speed = length_unit / time_unit

    electron_charge = -1.602176634e-19
    epsilon_0 = 8.8541878128e-12
    mu_0 = 1.25663706212e-6
    electric_unit = electron_charge / (
        4.0 * np.pi * epsilon_0 * length_unit**2
    )

    detector = np.array(detector_m) / length_unit
    initial_state = [0.0, -1000.0 / length_unit, momentum, 0.0]
    duration = total_time_s / time_unit

    def fourfold_trace_field(x, y):
        # Field profile used for the full-orbit comparison.
        radius_m = np.hypot(x, y) * length_unit
        angle = np.arctan2(y, x)
        radial_factor = radius_m**4 / (0.02**4 + radius_m**4)
        return 1.0 + 0.4 * radial_factor * np.cos(4.0 * angle)

    cases = [
        ("Uniform", uniform_field),
        ("Fourfold", fourfold_trace_field),
    ]

    _, ax = plt.subplots(layout="constrained")

    for label, field in cases:
        time, states = run_orbit(field, duration, steps, initial_state)
        distance, direction, _, electric_field = detector_fields(
            states, field, detector
        )

        electric_field_si = electric_unit * electric_field
        poynting = radiation_poynting(electric_field_si, direction)
        flux = np.linalg.norm(poynting, axis=1) / (mu_0 * light_speed)

        # Add R/c to the emission time and convert to seconds.
        arrival_time = (time + distance) * time_unit
        ax.plot(arrival_time, flux, label=label)

    ax.set(xlabel="Arrival time (s)", ylabel="Radiation flux (W/m²)")
    ax.ticklabel_format(axis="x", style="sci", scilimits=(-5, -5))
    ax.ticklabel_format(axis="y", style="sci", scilimits=(-31, -31))
    ax.legend()
    plt.show()

def plot_orbit_comparison():
    gamma_values = [2.0, 5.0, 10.0]
    cases = [
        ("Circle", uniform_field, "tab:blue", "-"),
        ("Oval", oval_field, "tab:orange", "-"),
        ("Fourfold", fourfold_field, "tab:green", "-."),
        ("Outer", outer_field, "tab:purple", "--"),
    ]

    widths = {}
    pulse_data = {}

    for name, field, _, _ in cases:
        widths[name] = []

        for gamma in gamma_values:
            coarse_time, coarse_flux = radiation_pulse(
                field, steps=1200, gamma_start=gamma
            )
            time, flux = radiation_pulse(
                field, steps=2400, gamma_start=gamma
            )

            coarse_width = half_max_width(coarse_time, coarse_flux)
            width = half_max_width(time, flux)
            width_change = abs(width - coarse_width)
            widths[name].append(width)

            if gamma == 2.0:
                pulse_data[name] = (time, flux)

            print(
                f"{name}, gamma = {gamma:g}: FWHM = {width:.8f}, "
                f"refinement change = {width_change:.2e}"
            )

    pulse_fig, pulse_ax = plt.subplots(
        num="Radiation pulses", layout="constrained"
    )
    detail_fig, detail_ax = plt.subplots(
        num="Half-maximum zoom", layout="constrained"
    )
    width_fig, width_ax = plt.subplots(
        num="Pulse-width comparison", layout="constrained"
    )

    circle_widths = np.array(widths["Circle"])

    for name, _, color, style in cases:
        time, flux = pulse_data[name]
        pulse_ax.plot(time, flux, color=color, linestyle=style, label=name)
        detail_ax.plot(time, flux, color=color, linestyle=style, label=name)

        orbit_widths = np.array(widths[name])
        reduction_percent = 100.0 * (circle_widths - orbit_widths) / circle_widths

        width_ax.plot(
            gamma_values,
            reduction_percent,
            color=color,
            linestyle=style,
            marker="o",
            label=name,
        )

    pulse_ax.set_title(r"Radiation pulses at $\gamma=2$")
    pulse_ax.set_xlabel("Relative arrival time (simulation units)")
    pulse_ax.set_ylabel("Normalized radiation flux")
    pulse_ax.set_xlim(-0.13, 0.13)
    pulse_ax.axhline(0.5, color="gray", linestyle=":")
    pulse_ax.legend(loc="upper left")

    detail_ax.set_title("Falling edge near half maximum")
    detail_ax.set_xlabel("Relative arrival time (simulation units)")
    detail_ax.set_ylabel("Normalized radiation flux")
    detail_ax.set_xlim(0.038, 0.050)
    detail_ax.set_ylim(0.38, 0.64)
    detail_ax.axhline(0.5, color="gray", linestyle=":")
    detail_ax.legend(loc="upper right")

    width_ax.set_title("Pulse-width comparison")
    width_ax.set_xlabel(r"Lorentz factor $\gamma$")
    width_ax.set_ylabel("FWHM reduction relative to circle (%)")
    width_ax.set_xticks(gamma_values)
    width_ax.legend(loc="upper right")

    figures = [
        (pulse_fig, "radiation_pulses.png"),
        (detail_fig, "half_maximum_zoom.png"),
        (width_fig, "pulse_width_comparison.png"),
    ]

    for figure, filename in figures:
        output = Path(__file__).with_name(filename)
        figure.savefig(output, dpi=240)

    plt.show()


if __name__ == "__main__":
    plot_orbit_comparison()
import matplotlib.pyplot as plt
import numpy as np

from radiation import detector_signal
from rk4 import (
    BENCHMARK_GAMMA,
    COMPARISON_DETECTOR,
    LIGHT_SPEED_SI,
    ORBIT_CASES as BASE_ORBIT_CASES,
    PULSE_DT_CT,
    PULSE_HALF_CT,
    SMOOTH_RACETRACK_CASE,
    sample_comparison_orbit,
    uniform_field,
)


ORBIT_CASES = (*BASE_ORBIT_CASES, SMOOTH_RACETRACK_CASE)


HALF_WINDOW_CT = 16 * PULSE_HALF_CT
UNIFORM_SAMPLES = 2**16          
PAD_FACTOR = 4
TAPER_FRACTION = 0.2             
FREQUENCY_SCALE_HZ = 1.0e19
CT_SCALE = 1.0e-12               
WIDTH_OF_POWER = True           


def observer_field(case, half_window_ct, step_ct):
    """Arrival time (s, apex = 0) and field transverse to the detector line."""
    steps = round(half_window_ct / step_ct)
    time, states, field = sample_comparison_orbit(
        case, steps=steps, half_duration=half_window_ct,
    )
    arrival_ct, electric, direction = detector_signal(
        time, states, field, COMPARISON_DETECTOR,
        far_field=False, include_velocity_field=False,
    )

    detector_normal = direction[len(direction) // 2]
    transverse = electric - (electric @ detector_normal)[:, None] * detector_normal
    return arrival_ct / LIGHT_SPEED_SI, transverse


def full_width_half_max(time, field, power=WIDTH_OF_POWER):
    """FWHM in ct units (m), from linear interpolation of the half-max crossings."""
    signal = np.sum(field**2, axis=1) if power else np.linalg.norm(field, axis=1)
    signal = signal / signal.max()
    peak = np.argmax(signal)

    above = signal >= 0.5
    left = peak
    while left > 0 and above[left - 1]:
        left -= 1
    right = peak
    while right < len(signal) - 1 and above[right + 1]:
        right += 1
    if left == 0 or right == len(signal) - 1:
        return np.nan  # pulse not contained in the window

    t_left = np.interp(0.5, signal[left - 1:left + 1], time[left - 1:left + 1])
    t_right = np.interp(
        0.5, signal[right:right + 2][::-1], time[right:right + 2][::-1],
    )
    return (t_right - t_left) * LIGHT_SPEED_SI


def spectra_for_run(cases, half_window_ct, step_ct):
    traces = {
        case: observer_field(case, half_window_ct, step_ct)
        for case in cases
    }

    samples = round(UNIFORM_SAMPLES * half_window_ct / HALF_WINDOW_CT)
    fft_size = PAD_FACTOR * samples

    half_span = min(min(-time[0], time[-1]) for time, _ in traces.values())
    time_uniform = np.linspace(-half_span, half_span, samples)
    dt = time_uniform[1] - time_uniform[0]
    frequency = np.fft.rfftfreq(fft_size, d=dt)

    edge = np.clip(
        (np.abs(time_uniform) / half_span - (1.0 - TAPER_FRACTION)) / TAPER_FRACTION,
        0.0, 1.0,
    )
    taper = 0.5 * (1.0 + np.cos(np.pi * edge))

    spectra = {}
    for case, (time, field) in traces.items():
        field_uniform = np.column_stack([
            np.interp(time_uniform, time, component) for component in field.T
        ])
        field_fft = dt * np.fft.rfft(
            field_uniform * taper[:, None], n=fft_size, axis=0,
        )

        density = np.sum(np.abs(field_fft)**2, axis=1)
        density[1:-1] *= 2.0
        spectra[case] = density

    largest_gap = max(np.max(np.diff(time)) for time, _ in traces.values())
    limit = min(0.25 / largest_gap, 0.5 / dt)
    return frequency, spectra, limit, traces


def peak_frequency(frequency, density, limit):
    last = np.searchsorted(frequency, limit, side="right") - 1
    peak = np.argmax(density[:last + 1])
    if peak == 0 or peak == last:
        return frequency[peak]

    left, center, right = density[peak - 1:peak + 2]
    curvature = left - 2.0 * center + right
    if curvature == 0.0:
        return frequency[peak]

    offset = 0.5 * (left - right) / curvature
    return frequency[peak] + offset * (frequency[1] - frequency[0])


def fractional_change(value, reference):
    if not reference > 0.0 or not np.isfinite(value):
        return float("nan")
    return value / reference - 1.0


def percent(x):
    return "undefined" if not np.isfinite(x) else f"{x:+.3%}"


def plot_spectrum():
    controls = {
        case: case._replace(field=uniform_field) for case in ORBIT_CASES
    }
    cases = tuple(dict.fromkeys((*ORBIT_CASES, *controls.values())))

    f_coarse, coarse, limit_coarse, _ = spectra_for_run(
        cases, HALF_WINDOW_CT, PULSE_DT_CT / 2.0,
    )
    f_fine, fine, limit_fine, traces_fine = spectra_for_run(
        cases, HALF_WINDOW_CT, PULSE_DT_CT / 4.0,
    )
    frequency, spectra, limit_wide, _ = spectra_for_run(
        cases, 2 * HALF_WINDOW_CT, PULSE_DT_CT / 4.0,
    )

    smallest_radius = min(case.radius for case in ORBIT_CASES)
    highest_critical_frequency = (
        3.0 * LIGHT_SPEED_SI * BENCHMARK_GAMMA**3 / (4.0 * np.pi * smallest_radius)
    )
    limit = min(
        3.0 * highest_critical_frequency, limit_coarse, limit_fine, limit_wide,
    )
    visible = frequency <= limit
    reference_peak = np.max(spectra[ORBIT_CASES[0]][visible])
    plotted_frequency = frequency[visible] / FREQUENCY_SCALE_HZ

    print("TABLE I  pulse widths (apex-curvature-matched control)")
    print(
        f"{'Orbit':<10} {'rho0 (m)':>10} {'FWHM (1e-12 m)':>15}"
        f" {'FWHM/rho0':>11} {'Ctrl FWHM/rho0':>15} {'dW vs ctrl':>11}"
    )
    for case in ORBIT_CASES:
        control = controls[case]
        width = full_width_half_max(*traces_fine[case])
        width_control = full_width_half_max(*traces_fine[control])
        norm = width / case.radius
        norm_control = width_control / control.radius
        print(
            f"{case.name:<10} {case.radius:10.2f} {width / CT_SCALE:15.5f}"
            f" {norm:11.4e} {norm_control:15.4e}"
            f" {percent(fractional_change(norm, norm_control)):>11}"
        )

    print("\nTABLE II  peak frequencies (1e19 Hz)")
    print(
        f"{'Orbit':<10} {'Peak':>10} {'Control':>10} {'Shift':>10}"
        f" {'Step check':>11} {'Window check':>13}"
    )

    _, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
    for case in ORBIT_CASES:
        control = controls[case]
        peak = peak_frequency(frequency, spectra[case], limit)
        peak_control = peak_frequency(frequency, spectra[control], limit)
        peak_coarse = peak_frequency(f_coarse, coarse[case], limit)
        peak_fine = peak_frequency(f_fine, fine[case], limit)
        print(
            f"{case.name:<10} {peak / FREQUENCY_SCALE_HZ:10.6f}"
            f" {peak_control / FREQUENCY_SCALE_HZ:10.6f}"
            f" {percent(fractional_change(peak, peak_control)):>10}"
            f" {percent(fractional_change(peak_fine, peak_coarse)):>11}"
            f" {percent(fractional_change(peak, peak_fine)):>13}"
        )

        ax.plot(
            plotted_frequency, spectra[case][visible] / reference_peak,
            color=case.color, label=case.name,
        )
        if control != case:
            ax.plot(
                plotted_frequency, spectra[control][visible] / reference_peak,
                "--", color=case.color, linewidth=1.2, alpha=0.7,
            )

    ax.plot([], [], "--", color="0.4", label="Matched circles")
    ax.set(
        xlabel=r"Frequency ($10^{19}$ Hz)",
        ylabel="Relative spectral fluence (arb. units)",
        title="Single-pass synchrotron spectra at the 10 m detector",
        xlim=(0.0, limit / FREQUENCY_SCALE_HZ),
        ylim=(0.0, None),
    )
    ax.legend()
    plt.show()


if __name__ == "__main__":
    plot_spectrum()
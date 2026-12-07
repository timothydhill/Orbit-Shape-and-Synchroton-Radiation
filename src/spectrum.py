import matplotlib.pyplot as plt
import numpy as np

from radiation import detector_signal
from rk4 import (
    BENCHMARK_GAMMA,
    COMPARISON_DETECTOR,
    LIGHT_SPEED_SI,
    ORBIT_CASES,
    PULSE_DT_CT,
    PULSE_HALF_CT,
    sample_comparison_orbit,
    uniform_field,
)


HALF_WINDOW_CT = 16 * PULSE_HALF_CT
UNIFORM_SAMPLES = 2**16
FFT_SIZE = 4 * UNIFORM_SAMPLES
FREQUENCY_SCALE_HZ = 1.0e19


def observer_field(case, half_window_ct, step_ct):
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


def spectra_for_run(cases, half_window_ct, step_ct):
    traces = {
        case: observer_field(case, half_window_ct, step_ct)
        for case in cases
    }

    half_span = min(min(-time[0], time[-1]) for time, _ in traces.values())
    time_uniform = np.linspace(-half_span, half_span, UNIFORM_SAMPLES)
    dt = time_uniform[1] - time_uniform[0]
    frequency = np.fft.rfftfreq(FFT_SIZE, d=dt)

    edge = np.clip((np.abs(time_uniform) / half_span - 0.8) / 0.2, 0.0, 1.0)
    taper = 0.5 * (1.0 + np.cos(np.pi * edge))

    spectra = {}
    for case, (time, field) in traces.items():
        field_uniform = np.column_stack([
            np.interp(time_uniform, time, component) for component in field.T
        ])
        field_fft = dt * np.fft.rfft(
            field_uniform * taper[:, None], n=FFT_SIZE, axis=0,
        )

        density = np.sum(np.abs(field_fft)**2, axis=1)
        density[1:-1] *= 2.0
        spectra[case] = density

    largest_gap = max(np.max(np.diff(time)) for time, _ in traces.values())
    return frequency, spectra, 0.25 / largest_gap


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


def fractional_peak_change(value, reference):
    if reference <= 0.0:
        return "undefined"
    return f"{value / reference - 1.0:+.3%}"


def plot_spectrum():
    controls = {
        case: case._replace(field=uniform_field) for case in ORBIT_CASES
    }
    cases = tuple(dict.fromkeys((*ORBIT_CASES, *controls.values())))

    f_coarse, coarse, limit_coarse = spectra_for_run(
        cases, HALF_WINDOW_CT, PULSE_DT_CT / 2.0,
    )
    f_fine, fine, limit_fine = spectra_for_run(
        cases, HALF_WINDOW_CT, PULSE_DT_CT / 4.0,
    )
    frequency, spectra, limit_wide = spectra_for_run(
        cases, 2 * HALF_WINDOW_CT, PULSE_DT_CT / 4.0,
    )

    smallest_radius = min(case.radius for case in ORBIT_CASES)
    highest_critical_frequency = (
        3.0 * LIGHT_SPEED_SI * BENCHMARK_GAMMA**3 / (4.0 * np.pi * smallest_radius)
    )
    limit = min(3.0 * highest_critical_frequency, limit_coarse, limit_fine, limit_wide)
    visible = frequency <= limit
    reference_peak = np.max(spectra[ORBIT_CASES[0]][visible])
    plotted_frequency = frequency[visible] / FREQUENCY_SCALE_HZ

    _, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
    print(
        f"{'Orbit':<10} {'Peak (Hz)':>13} {'Circle (Hz)':>13}"
        f" {'vs. circle':>12} {'Step check':>12} {'Window check':>13}"
    )

    for case in ORBIT_CASES:
        control = controls[case]
        peak = peak_frequency(frequency, spectra[case], limit)
        peak_circle = peak_frequency(frequency, spectra[control], limit)
        peak_coarse = peak_frequency(f_coarse, coarse[case], limit)
        peak_fine = peak_frequency(f_fine, fine[case], limit)
        print(
            f"{case.name:<10} {peak:13.5e} {peak_circle:13.5e}"
            f" {fractional_peak_change(peak, peak_circle):>12}"
            f" {fractional_peak_change(peak_fine, peak_coarse):>12}"
            f" {fractional_peak_change(peak, peak_fine):>13}"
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
        xlabel="Frequency (10^19 Hz)",
        ylabel="Spectral fluence / circular reference peak",
        title="Single-pass synchrotron spectra at the 10 m detector",
        xlim=(0.0, limit / FREQUENCY_SCALE_HZ),
        ylim=(0.0, None),
    )
    ax.legend()
    plt.show()


if __name__ == "__main__":
    plot_spectrum()
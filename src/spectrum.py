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

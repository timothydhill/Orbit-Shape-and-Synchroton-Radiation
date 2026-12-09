import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import matplotlib.pyplot as plt

from spectrum import *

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
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import matplotlib.pyplot as plt

from radiation import *

def plot_circle_radiation():
    time = flux = None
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


def plot_orbit_comparison():
    steps = PULSE_STEPS_PER_SIDE
    wide_steps = 2 * steps * WIDE_WINDOW_FACTOR
    wide_half = PULSE_HALF_CT * WIDE_WINDOW_FACTOR
    num_speeds = len(COMPARISON_GAMMAS)
    cases = (*ORBIT_CASES, SMOOTH_RACETRACK_CASE)

    axes_by_model = []
    for mode, _, _ in DETECTOR_MODELS:
        fig, axes = plt.subplots(
            1, num_speeds, squeeze=False, sharey=True,
            figsize=(7 * num_speeds, 4.5), layout="constrained",
        )
        fig.suptitle(mode)
        fig.supxlabel("Arrival ct relative to the apex signal (10^-12 m)")
        axes_by_model.append(axes[0])

    print("FWHM is the interval around the highest peak of |E|^2, in ct (m).")
    print("Step change halves the step. Window change expands the refined window.")
    print("'vs. matched circle' compares with the same-rho0 uniform-field orbit.")
    print("Peak change compares the full field with radiation alone at finite distance.")

    for column, gamma in enumerate(COMPARISON_GAMMAS):
        beta = np.sqrt((gamma - 1.0) * (gamma + 1.0)) / gamma
        print(f"\ngamma = {gamma:.6f}, v/c = {beta:.10f}")

        # What the pulse can actually see: the field within ~rho/gamma of the apex.
        print(f"\n{'Orbit':<19} {'rho0 (m)':>10} {'rho0/gamma (m)':>15}"
              f" {'max |dB/B| in +-1 rho/gamma':>29}")
        for case in cases:
            print(
                f"{case.name:<19} {case.radius:10.2f}"
                f" {formation_length(case.radius, gamma):15.5f}"
                f" {apex_field_variation(case, gamma):29.3e}"
            )

        print(
            f"\n{'Orbit':<19} {'Detector model':<46} {'FWHM (1e-12 m)':>14}"
            f" {'FWHM/rho0':>10} {'Step change':>12} {'Window change':>14}"
            f" {'vs. matched circle':>19} {'Peak change':>12}"
        )
        visible_bounds = [0.0]
        sampled_bounds = []

        for case in cases:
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
            drift = momentum_drift(wide[1])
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
                width_text = (
                    f"{width / ARRIVAL_SCALE_M:.5f}" if width is not None else "undefined"
                )
                norm_text = (
                    f"{width / case.radius:.4e}" if width is not None else "undefined"
                )
                print(
                    f"{case.name:<19} {mode:<46} {width_text:>14} {norm_text:>10}"
                    f" {percent_change(width_fine, width_coarse):>12}"
                    f" {percent_change(width, width_fine):>14}"
                    f" {percent_change(width, width_circle, signed=True):>19}"
                    f" {peak_change:>12}"
                )

                relative_flux = flux / peak if peak > 0.0 else flux
                axes_by_model[row][column].plot(
                    time / ARRIVAL_SCALE_M, relative_flux,
                    label=case.name, color=case.color,
                    linestyle="--" if case is SMOOTH_RACETRACK_CASE else "-",
                )

                visible = time[relative_flux >= 0.01]
                if visible.size:
                    visible_bounds.extend((visible[0], visible[-1]))
                sampled_bounds.extend((time[0], time[-1]))
            print(f"{'':<19} |p| drift over the window: {drift:.1e}")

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
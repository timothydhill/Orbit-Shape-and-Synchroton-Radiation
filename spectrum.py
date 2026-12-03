import numpy as np 
import matplotlib.pyplot as plt

from radiation import half_max_width
from rk4 import fourfold_field, outer_field, oval_field, run_orbit, uniform_field


def observer_field(field, gamma_start, steps_per_side=6000):
    p0 = np.sqrt(gamma_start**2 - 1)
    scale = p0 / np.sqrt(3)
    initial_state = [0.0, 0.0, p0, 0.0]

    # Scale the field with momentum to keep the orbit geometry fixed.
    def scaled_field(x, y):
        return scale * field(x, y)

    past_time, past_states = run_orbit(
        scaled_field, -8.0, steps_per_side, initial_state
    )
    future_time, future_states = run_orbit(
        scaled_field, 8.0, steps_per_side, initial_state
    )

    # Join the two halves of the trajectory and include t = 0 once.
    time = np.concatenate((past_time[:0:-1], future_time))
    states = np.vstack((past_states[:0:-1], future_states))
    x, y, p_x, p_y = states.T

    gamma = np.sqrt(1 + p_x**2 + p_y**2)
    v_x = p_x / gamma
    v_y = p_y / gamma
    B_z = np.array([scaled_field(x_i, y_i) for x_i, y_i in zip(x, y)])

    a_x = -B_z * v_y / gamma
    a_y = B_z * v_x / gamma

    # Signed electric field for an in-plane observer along +x.
    electric_y = (-(1 - v_x) * a_y - v_y * a_x) / (1 - v_x)**3
    arrival_time = time - x

    return arrival_time, electric_y


def pulse_spectrum(arrival_time, electric_y, half_window=3.0, samples=2**17):
    if arrival_time[0] > -half_window or arrival_time[-1] < half_window:
        raise ValueError("The trajectory does not cover the observer-time window.")

    # Use the same evenly spaced observer times for every orbit.
    time = np.linspace(-half_window, half_window, samples, endpoint=False)
    dt = time[1] - time[0]
    field_samples = np.interp(time, arrival_time, electric_y)

    # Smooth the edges of the record before taking the FFT.
    edge = np.clip((np.abs(time) / half_window - 0.8) / 0.2, 0.0, 1.0)
    taper = 0.5 * (1 + np.cos(np.pi * edge))

    fft_size = 8 * samples
    electric_fft = dt * np.fft.rfft(field_samples * taper, n=fft_size)
    omega = 2 * np.pi * np.fft.rfftfreq(fft_size, d=dt)

    return omega, np.abs(electric_fft)**2


def median_frequency(omega, spectral_energy):
    bin_energy = (
        0.5 * (spectral_energy[:-1] + spectral_energy[1:]) * np.diff(omega)
    )
    cumulative = np.concatenate(([0.0], np.cumsum(bin_energy)))
    return np.interp(0.5 * cumulative[-1], cumulative, omega)


if __name__ == "__main__":
    cases = [
        ("Circle", uniform_field, "tab:blue", "-"),
        ("Oval", oval_field, "tab:orange", "-"),
        ("Fourfold", fourfold_field, "tab:green", "-"),
        ("Outer", outer_field, "tab:red", "--"),
    ]
    gammas = [2.0, 5.0, 10.0]

    fig, axes = plt.subplots(
        1, 3, figsize=(12, 4), sharey=True, layout="constrained"
    )
    fig.suptitle("Single-pulse spectra for four electron orbits")

    print(f"{'Gamma':>5}  {'Orbit':<9}  {'Pulse FWHM':>12}  "
          f"{'Peak omega':>12}  {'Median omega':>13}")

    for gamma_start, ax in zip(gammas, axes):
        spectra = {}
        # All four orbits have the same starting radius of curvature.
        omega_c = 1.5 * gamma_start**3 / np.sqrt(3)

        for name, field, _, _ in cases:
            arrival_time, electric_y = observer_field(field, gamma_start)

            intensity = electric_y**2
            width = half_max_width(arrival_time, intensity / intensity.max())

            omega, spectral_energy = pulse_spectrum(arrival_time, electric_y)
            spectra[name] = (omega, spectral_energy)

            peak_index = 1 + np.argmax(spectral_energy[1:])
            omega_peak = omega[peak_index]
            omega_median = median_frequency(omega, spectral_energy)

            print(f"{gamma_start:5g}  {name:<9}  {width:12.8f}  "
                  f"{omega_peak:12.3f}  {omega_median:13.3f}")

        # Use the circular peak as the common intensity scale for this panel.
        circle_peak = spectra["Circle"][1].max()

        for name, _, color, style in cases:
            omega, spectral_energy = spectra[name]
            scaled_omega = omega / omega_c
            visible = scaled_omega <= 6

            ax.plot(
                scaled_omega[visible],
                spectral_energy[visible] / circle_peak,
                color=color,
                linestyle=style,
                label=name,
            )

        ax.set_title(rf"$\gamma = {gamma_start:g}$")
        ax.set_xlabel(r"Angular frequency $\omega / \omega_c$")
        ax.set_xlim(0, 6)

    axes[0].set_ylabel("Spectral energy density / circle peak")
    axes[-1].legend()
    fig.savefig("all_orbit_spectra.pdf", bbox_inches="tight")
    plt.show()
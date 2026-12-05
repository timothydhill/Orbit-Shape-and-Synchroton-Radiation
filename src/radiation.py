import numpy as np
import matplotlib.pyplot as plt


from rk4 import fourfold_field, outer_field, oval_field, run_orbit, uniform_field

def radiation_pulse(field, steps=300, gamma_start=2.0):
    p0 = np.sqrt(gamma_start**2 - 1)
    field_scale = p0 / np.sqrt(3)
    initial_state = [0.0, 0.0, p0, 0.0]

    def scaled_field(x, y):
        return field_scale * field(x, y)

    past_time, past_states = run_orbit(scaled_field, -1.5, steps, initial_state)
    future_time, future_states = run_orbit(scaled_field, 1.5, steps, initial_state)

    #reverse both backward arrays so that each state is paired with the correct time
    earlier_time = past_time[1:][::-1]
    earlier_states = past_states[1:][::-1]
    emission_time = np.concatenate((earlier_time, future_time))
    states = np.vstack((earlier_states, future_states))
    x, y, p_x, p_y = states.T


    gamma = np.sqrt(1 + p_x**2 + p_y**2)
    v_x = p_x / gamma
    v_y = p_y / gamma
    B_z = np.array([scaled_field(x_i, y_i) for x_i, y_i in zip(x, y)])

    zeros = np.zeros_like(v_x)
    beta = np.column_stack((v_x, v_y, zeros))
    beta_dot = np.column_stack((-B_z * v_y / gamma, B_z * v_x / gamma, zeros))
    observer_direction = np.array([1.0, 0.0, 0.0])

    numerator = np.cross(
        observer_direction,
        np.cross(observer_direction - beta, beta_dot),
    )
    radiation_field = numerator / (1 - v_x)[:, None]**3

    intensity = np.sum(radiation_field**2, axis=1)
    normalized_intensity = intensity / intensity.max()
    arrival_time = emission_time - x
    return arrival_time, normalized_intensity

def half_max_width(time, intensity):
    peak = np.argmax(intensity)
    left = np.flatnonzero(intensity[:peak] < 0.5)[-1]
    right = peak + np.flatnonzero(intensity[peak:] < 0.5)[0]

    t_left = np.interp(
        0.5, intensity[left:left + 2], time[left:left + 2]
    )
    t_right = np.interp(
        0.5, intensity[right - 1:right + 1][::-1], time[right - 1:right + 1][::-1]
    )
    return t_right - t_left


if __name__ == "__main__":
    gamma_values = [2.0, 5.0, 10.0]
    cases = [
        ("Circle", uniform_field),
        ("Oval", oval_field),
        ("Fourfold", fourfold_field),
        ("Outer", outer_field),
    ]
    percent_narrower = {name: [] for name, _ in cases}

    for gamma_start in gamma_values:
        widths = {}
        changes = {}

        for name, field in cases:
            coarse_time, coarse_intensity = radiation_pulse(
                field, steps=1200, gamma_start=gamma_start
            )
            fine_time, fine_intensity = radiation_pulse(
                field, steps=2400, gamma_start=gamma_start
            )

            coarse_width = half_max_width(coarse_time, coarse_intensity)
            fine_width = half_max_width(fine_time, fine_intensity)
            widths[name] = fine_width
            changes[name] = abs(fine_width - coarse_width)

        print(f"\nGamma = {gamma_start:g}")
        for name, _ in cases:
            percent = 100 * (1 - widths[name] / widths["Circle"])
            percent_narrower[name].append(percent)
            print(
                f"  {name:8} FWHM = {widths[name]:.8f}, "
                f"narrower = {percent:.3f}%, "
                f"refinement change = {changes[name]:.2e}"
            )



      # Figure 1: How pulse width changes relative to the circle.
    _, width_ax = plt.subplots()
    width_ax.axhline(0, color="gray", linestyle=":", label="Circle benchmark")

    for name, _ in cases[1:]:
        width_ax.plot(gamma_values, percent_narrower[name], "o-", label=name)

    width_ax.set_xlabel("Lorentz factor")
    width_ax.set_ylabel("Pulse-width reduction relative to circle (%)")
    width_ax.set_xticks(gamma_values)
    width_ax.legend()

    # Figure 2: What the observer sees during one pass.
    _, pulse_ax = plt.subplots()

    for name, field in cases:
        arrival_time, intensity = radiation_pulse(field, steps=2400, gamma_start=2.0)
        style = "--" if name == "Outer" else "-"
        pulse_ax.plot(arrival_time, intensity, linestyle=style, label=name)

    pulse_ax.axhline(0.5, color="gray", linestyle=":")
    pulse_ax.set_xlabel("Arrival time relative to the starting-point pass")
    pulse_ax.set_ylabel("Normalized intensity")
    pulse_ax.set_title("Radiation pulses at gamma = 2")
    pulse_ax.set_xlim(-0.12, 0.12)
    pulse_ax.legend()

    plt.show()
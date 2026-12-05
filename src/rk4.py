import numpy as np
import matplotlib.pyplot as plt

def uniform_field(x, y):
    return 1.0

def oval_field(x, y):
    p0 = np.sqrt(3)
    a = 2 * p0 #horizontal semiaxis
    b = 4 * p0 #horizontal semiaxis

    denominator = (a**2 + (b**2 - a**2) * (x / a)**2)**1.5
    return p0 * a * b / denominator

def fourfold_field(x, y):
    p0 = np.sqrt(3)
    epsilon = 0.04
    R = p0 * (1 + 17 * epsilon) / (1 + epsilon)**2
    y_center = R * (1 + epsilon)

    theta = np.arctan2(y - y_center, x)
    r = R * (1 + epsilon * np.cos(4 * theta))
    dr = 4 * R * epsilon * np.sin(4 * theta)
    d2r = -16 * R * epsilon * np.cos(4 * theta)

    curvature = (r**2 + 2 * dr**2 - r * d2r) / (r**2 + dr**2)**1.5
    return p0 * curvature

def outer_field(x, y):
    p0 = np.sqrt(3)
    height = 16.0
    arc_depth = 0.25
    transition = 1.0

    strong_field_width = 2 * arc_depth + transition
    middle_field = (2 * p0 - strong_field_width) / (height - strong_field_width)

    distance = min(y, height - y)
    fraction = np.clip((distance - arc_depth) / transition, 0.0, 1.0)
    blend = fraction**2 * (3 - 2 * fraction)

    return 1.0 + (middle_field - 1.0) * blend

def evaluate(x, y, p_x, p_y, field):
    B_z = field(x, y)
    gamma = np.sqrt(1 + p_x**2 + p_y**2)
    v_x = p_x / gamma
    v_y = p_y / gamma

    ds_dt = np.array([v_x, v_y, -v_y * B_z, v_x * B_z])
    return ds_dt


def rk4(x, y, p_x, p_y, dt, field):
    k1 = dt * evaluate(x, y, p_x, p_y, field)

    k2 = dt * evaluate(x + k1[0] / 2, y + k1[1] / 2, p_x + k1[2] / 2, p_y + k1[3] / 2, field)

    k3 = dt * evaluate(x + k2[0] / 2, y + k2[1] / 2, p_x + k2[2] / 2, p_y + k2[3] / 2, field)

    k4 = dt * evaluate(x + k3[0], y + k3[1], p_x + k3[2], p_y + k3[3], field)

    z = np.array([x, y, p_x, p_y])
    z_new = z + (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return z_new

def run_orbit(field, duration, num_steps, initial_state):
    dt = duration / num_steps
    time = np.arange(num_steps + 1) * dt
    states = np.zeros((num_steps + 1, 4))
    states[0] = initial_state

    for step in range(num_steps):
        x, y, p_x, p_y = states[step]
        states[step + 1] = rk4(x, y, p_x, p_y, dt, field)

    return time, states


light_speed = 299792458.0
electron_mass = 9.1093837015e-31
elementary_charge = 1.602176634e-19

benchmark_B_T = 0.135 
benchmark_beta = 0.9999999999

def circle_parameters(): 
    time_unit = electron_mass / (elementary_charge * benchmark_B_T)
    length_unit = light_speed * time_unit

    beta = benchmark_beta 
    gamma = 1.0 / np.sqrt((1.0 - beta) * (1.0 + beta))
    momentum = gamma * beta 
    return gamma, momentum, time_unit, length_unit

def plot_circle_benchmark():
    gamma, momentum, time_unit, length_unit = circle_parameters()

    period = 2.0 * np.pi * gamma 
    initial_state = [0.0, 0.0, momentum, 0.0]
    time, states = run_orbit(uniform_field, period, 2000, initial_state)

    angle = time / gamma 
    x_exact = momentum * np.sin(angle)
    y_exact = 2.0 * momentum * np.sin(angle / 2.0)**2

    error_m = length_unit * np.hypot(states[:,0] - x_exact, states[:, 1] - y_exact)

    print(f"gamma = {gamma:.6f}")
    print(f"Radius = {momentum * length_unit:.6f} m")
    print(f"Period = {period * time_unit:.8e} s")
    print(f"Maximum RK4 position error = {error_m.max():.3e} m")

    plt.plot(states[:, 0] * length_unit, states[:, 1] * length_unit, label="RK4")
    plt.plot(x_exact * length_unit, y_exact * length_unit, "--", label="Exact circle")
    plt.axis("equal")
    plt.xlabel("x (m)")
    plt.ylabel("y (m)")
    plt.legend()
    plt.show()


# Running one orbit
if __name__ == "__main__":
    num_steps = 200
    period = 4 * np.pi 
    dt = period / num_steps
#doubling Bz halves the period

    states = np.zeros((num_steps + 1, 4))
    states[0] = [0.0, 0.0, np.sqrt(3), 0.0]

    for step in range(num_steps):
        x, y, p_x, p_y = states[step]
        states[step + 1] = rk4(x, y, p_x, p_y, dt, uniform_field)

    print("Final position:", states[-1, :2])

    time = np.arange(num_steps + 1) * dt

    x_exact = np.sqrt(3) * np.sin(time / 2)
    y_exact = np.sqrt(3) * (1 - np.cos(time / 2))
    
    x_error = states[:, 0] - x_exact
    y_error = states[:, 1] - y_exact
    position_error = np.sqrt(x_error**2 + y_error**2)

    print("Maximum position error:", np.max(position_error))

    oval_steps = 1000
    oval_dt = 40.0 / oval_steps
    oval_states = np.zeros((oval_steps + 1, 4)) 
    oval_states[0] = states [0] 

    for step in range(oval_steps):
        x, y, p_x, p_y = oval_states[step]
        oval_states[step + 1] = rk4(x, y, p_x, p_y, oval_dt, oval_field)

    print("Oval field at the start:", oval_field(0.0, 0.0))
    print("Oval coordinates are finite:", np.isfinite(oval_states[:, :2]).all())

    fourfold_steps = 1200
    fourfold_dt = 24.0 / fourfold_steps
    fourfold_states = np.zeros((fourfold_steps + 1, 4))
    fourfold_states[0] = states[0]

    for step in range(fourfold_steps):
        x, y, p_x, p_y = fourfold_states[step]
        fourfold_states[step + 1] = rk4(x, y, p_x, p_y, fourfold_dt, fourfold_field)

    print("Fourfold field at the statrt:", fourfold_field(0.0, 0.0))

    outer_steps = 2200
    outer_dt = 44.0 / outer_steps
    outer_states = np.zeros((outer_steps + 1, 4))
    outer_states[0] = states[0]

    for step in range(outer_steps):
        x, y, p_x, p_y = outer_states[step]
        outer_states[step + 1] = rk4(
            x, y, p_x, p_y, outer_dt, outer_field
        )

    print("Outer field at the start:", outer_field(0.0, 0.0))
    print("Outer maximum height:", np.max(outer_states[:, 1]))
    
    plt.plot(states[:, 0], states[:, 1], color="tab:blue", label="Circle")
    plt.plot(oval_states[:, 0], oval_states[:, 1], color="tab:orange", label="Oval")
    plt.plot(
        fourfold_states[:, 0], fourfold_states[:, 1],
        color="tab:green", label="Fourfold",
    )
    plt.plot(
        outer_states[:, 0], outer_states[:, 1],
        color="tab:red", linestyle="--", label="Outer",
    )

    plt.annotate(
        "", xy=(5.3, 0), xytext=(0, 0),
        arrowprops={"arrowstyle": "->", "color": "black"},
    )
    plt.text(1.8, 0.55, "Toward observer (+x)", fontsize=9)

    plt.xlabel("x (simulation units)")
    plt.ylabel("y (simulation units)")
    plt.xlim(-4.4, 6.8)
    plt.gca().set_aspect("equal", adjustable="box")
    plt.legend()
    plt.show()
import numpy as np 

# boris-c algorithm- exact gyration solver for arbitrary magnetic field config, u = gamma v

if __package__:
    from .vector_func import norm, gamma, gamma_convert, abs
else:
    from vector_func import norm, gamma, gamma_convert, abs
from config import CFG

c = CFG["constants altHLU"]["c"]
e = CFG["constants altHLU"]["e"]
me = CFG["constants altHLU"]["me"]


def velo(u, E_field, B_field, time_int):
    eps = e * E_field / (2 * me)
    if B_field.any():
        b = norm(B_field)
    else: b = np.zeros(3)

    uminus = u + eps * time_int
    uint = (uminus.T @ b) * b
    theta = e * time_int * np.sqrt(abs(B_field)) / (me * gamma_convert(uminus))

    uplus = uint + (uminus - uint) * np.cos(theta) + np.cross(uminus, b) * np.sin(theta)
    unew = uplus + eps * time_int

    return unew

def boris_loop(s, u, E, B, dt, t):   # t represent SPATIAL time u(t) at that instant
    snew = s + (dt * u) / gamma_convert(u)

    E_field = E(snew, t + dt)
    B_field = B(snew, t + dt)
    unew = velo(u, E_field, B_field, dt)

    ucurr = velo(u, E_field, B_field, dt/2)
    vcurr = ucurr / gamma_convert(ucurr)

    t += dt

    return snew, unew, vcurr, t

def initial_correction(sin, uin, E, B, time):   # advancing half step at x0 with one time error
    E_field = E(sin, 0.0)
    B_field = B(sin, 0.0)

    ustart = velo(uin, E_field, B_field, time)

    return ustart

def boris_algo(sx, sy, vx, vy, E, B, dt, total_time):
    s = np.array([sx, sy, 0.0])
    v = np.array([vx, vy, 0.0])
    time = 0.0

    u = v * gamma(v)
    u = initial_correction(s, u, E, B, dt/2)

    runs = total_time / dt
    if type(runs) != int:
        runs = int(runs // 1)

    s_arr = [s,]
    v_arr = [v,]
    t_arr = [0.0,]

    for iter in range(0, runs):
        snew, unew, vnew, t = boris_loop(s, u, E, B, dt, time)

        s = snew
        u = unew
        v = vnew
        time = t

        s_arr.append(s)
        v_arr.append(v),
        t_arr.append(time)

    return s_arr, v_arr, t_arr

def precision_loop():
    pass

def rad_reaction():
    pass
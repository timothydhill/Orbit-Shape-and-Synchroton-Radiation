import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

from src.vector_func import gamma
from src.boris import boris_algo
from src.rk4 import run_orbit, rk4

from config import CFG

mpl.rcParams['agg.path.chunksize'] = 10000

B0 = CFG["initial conditions altHLU"]["B"]
sx = CFG["initial conditions altHLU"]["posx"]
sy = CFG["initial conditions altHLU"]["posy"]
vx = CFG["initial conditions altHLU"]["vx"]
vy = CFG["initial conditions altHLU"]["vy"]
me = CFG["constants altHLU"]["me"]
e = CFG["constants altHLU"]["e"]
dt = 2000.0
time = 10000000000.0

def zeroE(s, t):
    return np.zeros(3)


def config_Bfield(vector=True):
    def scaleB(x, y):
        return -e * B0

    def vecB(s, t):
        return np.array([0.0, 0.0, B0])

    if vector:
        return vecB
    else: 
        return scaleB


if __name__ == "__main__":
    num_steps = int(time / dt)

    s_in = np.array([sx, sy])
    v_in = np.array([vx, vy])
    p_in = gamma(v_in) * me * v_in
    initial_state = np.concatenate((s_in, p_in))

    _, states_rk = run_orbit(         #rk4 and boris under exact conditions testing for long term energy drifts
        field=config_Bfield(vector=False),
        duration=time,
        num_steps=num_steps,
        initial_state=initial_state,
    )

    x_rk, y_rk = states_rk[:, 0],  states_rk[:, 1]

    s_arr, _, _ = boris_algo(sx=sx, sy=sy, vx=vx, vy=vy, E=zeroE, B=config_Bfield(), dt=dt, total_time=time)
    s_arr = np.array(s_arr)
    x_boris, y_boris = s_arr[:, 0], s_arr[:, 1]

    import matplotlib.pyplot as plt

    for x, y, label in [
    (x_rk, y_rk, r"Runge Kutta 4 for coarse integration over $2 \times 10^6$ orbits"),
    (x_boris, y_boris, r"Boris Pusher for coarse integration over $2 \times 10^6$ orbits"),
      ]:
        fig, ax = plt.subplots()
        ax.plot(x, y, label=label)
        ax.set_xlabel(r"$s_x$ (m)")
        ax.set_ylabel(r"$s_y$ (m)")
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend()
        fig.tight_layout()

plt.show()




    
    

    


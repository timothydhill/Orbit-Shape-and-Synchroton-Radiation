import numpy as np

if __package__:
    from .vector_func import norm, gamma, abs, observed_time, relative_vector
else:
    from vector_func import norm, gamma, abs, observed_time, relative_vector
from config import CFG

__all__ = ['local_accel', 'rad_field', 'poynting_field', 'fwhm']

c = CFG["constants altHLU"]["c"]   
e = CFG["constants altHLU"]["e"]
me = CFG["constants altHLU"]["me"]
mu0 = CFG["constants altHLU"]["mu0"]
eps0 = CFG["constants altHLU"]["eps0"]


def local_accel(v, B_field):
  denom = gamma(v) * me
  num = e * np.cross(v, B_field)

  return  num / denom

def rad_field(accel, vel, relative_vec):    # for instantaenous radiated electric field with retarded time 
  u_vec = c * norm(relative_vec) - vel
  cross = np.cross(
    relative_vec, 
    np.cross(u_vec, accel)
      )
  
  num = e * cross * np.sqrt(abs(relative_vec))
  denom = 4 * np.pi * eps0 * (relative_vec.T @ u_vec)**3

  return num/denom

def poynting_field(e_vec):      # for use with numpy vectorization

 return abs(e_vec) / (mu0 * c)

def rad_field_array(
    solver, sx, sy, vx, vy, E, B, dt, total_time, obsx, obsy,
    poynting=True,
    symmetrical=False):
  obs = np.array([obsx, obsy, 0.0])
  s_in = np.array([sx, sy, 0.0])
  initial_dist = np.sqrt(abs(obs - s_in))

  if symmetrical:
    s_past, v_past, t_past = solver(sx, sy, vx, vy, E, B, -dt, total_time)
    s_future, v_future, t_future = solver(sx, sy, vx, vy, E, B, dt, total_time)

    s_arr = np.concatenate(
      [s_past[::-1], 
       s_future[1:]]
      )
    v_arr = np.concatenate(
      [v_past[::-1], 
       v_future[1:]]
      )
    t_arr = np.concatenate(
      [t_past[::-1], 
       t_future[1:]]
    )

  else:
    s_arr, v_arr, t_arr = solver(sx, sy, vx, vy, E, B, dt, total_time)

  distances = obs - np.asarray(s_arr, dtype=float)
  check = np.linalg.norm(distances, axis=1)

  if np.any(check < 1):
    raise ValueError("The observer is within eps = 1m of the electron")
  
  e_obs = []
  t_obs = []

  for s, v, t in zip(s_arr, v_arr, t_arr):
    B_field = B(s, t)
    a = local_accel(v, B_field)
    time = observed_time(obs, s, t, initial=initial_dist, symmetrical=symmetrical)

    obs_vec = relative_vector(s, obs)
    field = rad_field(a, v, obs_vec)

    if poynting:
      field = poynting_field(field)

    e_obs.append(field)
    t_obs.append(time)

  return e_obs, t_obs
import numpy as np

from vector_func import norm, gamma, abs, observed_time, relative_vector
from config import CFG

__all__ = ['local_accel', 'rad_field', 'poynting_field', 'fwhm']

c = CFG["constants"]["c"]   
e = CFG["constants"]["e"]
me = CFG["constants"]["me"]
mu0 = CFG["constants"]["mu0"]
eps0 = CFG["constants"]["eps0"]
obsx = CFG["observer"]["x"]
obsy = CFG["observer"]["y"]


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
    solver, sx, sy, ux, uy, E, B, dt, total_time, obsx, obsy,
    poynting=True):
  obs = np.array([obsx, obsy, 0.0])
  s_arr, v_arr, t_arr = solver(sx, sy, ux, uy, E, B, dt, total_time)

  e_obs = []
  t_obs = []

  for s, v, t in zip(s_arr, v_arr, t_arr):
    B_field = B(s, t)
    a = local_accel(v, B_field)
    time = observed_time(obs, s, t)
    obs_vec = relative_vector(s, obs)
    field = rad_field(a, v, obs_vec)

    if poynting:
      field = poynting_field(field)

    e_obs.append(field)
    t_obs.append(time)

  return e_obs, t_obs
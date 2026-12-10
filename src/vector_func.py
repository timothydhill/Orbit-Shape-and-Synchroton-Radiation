import numpy as np

from config import CFG

__all__ = ['observed_time', 'relative_vector', 'abs', 'norm', 'gamma', 'gamma_convert']

c = CFG["constants altHLU"]["c"]


def abs(v): 
  
  return v.T @ v

def norm(vec): 
  
  return vec/np.sqrt(abs(vec))

def gamma(v):
  ratio = abs(v) / c**2

  return (1 - ratio)**(-1/2)

def gamma_convert(u):
  ratio = abs(u) / c**2

  return (1 + ratio)**(1/2)

def observed_time(observer, s, time, initial=0.0, symmetrical=False):
  arr = np.sqrt(abs(observer - s)) * 1/c

  if symmetrical:
    arr = arr - initial / c
  
  return arr + time

def relative_vector(s, observer):
  arr = observer - s

  return arr

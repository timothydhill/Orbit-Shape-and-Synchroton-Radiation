import numpy as np 
from config import CFG

B0 = CFG["simulation"]["tesla"]

def E_zero(s, t):
    return np.zeros(3)

def B_uniform(s, t):
    return np.array([0.0, 0.0, B0])

def B_oval(s, t):
    x, y, _ = s
    a, b = 0.02, 0.01  # horizontal and vertical scales, meters
    Bz = B0 * np.exp(-((x / a)**2 + (y / b)**2))
    return np.array([0.0, 0.0, Bz])

def B_fourfold(s, t):
    x, y, _ = s
    r = np.hypot(x, y)
    phi = np.arctan2(y, x)
    R = 0.02
    modulation = r**4 / (R**4 + r**4)
    Bz = B0 * (1 + 0.4 * modulation * np.cos(4 * phi))
    return np.array([0.0, 0.0, Bz])

def B_outer(s, t):
    x, y, _ = s
    r = np.hypot(x, y)
    R, width = 0.02, 0.005  # ring radius and radial width, meters
    Bz = B0 * np.exp(-0.5 * ((r - R) / width)**2)
    return np.array([0.0, 0.0, Bz])
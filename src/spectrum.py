import numpy as np

from scipy.interpolate import make_interp_spline
from scipy.fft import fftshift, rfft2, rfftfreq

from config import CFG

mu0 = CFG["constants altHLU"]["mu0"]
eps0 = CFG["constants altHLU"]["eps0"]

interp = make_interp_spline

def interp_e(e_vec, t_arr, t_start, t_stop, dt):
    approx_curve = interp(t_arr, e_vec, k=3)

    t_samples = np.arange(t_start, t_stop, dt) # rounding error automatically fixed via np.arange
    e_samples = approx_curve(t_samples)

    samples = np.vstack([t_samples, e_samples])

    return samples


from scipy.fft import rfft2, fft2, fftshift, rfftfreq
def intensity_spectra(e_sam, t_sam, farfield_vector):
    e_mean = fftshift(e_sam)
    timestep = t_sam[1] - t_sam[0]   # for evenly spaced time series data

    mag = rfft2(e_mean)
    freq_bins = rfftfreq(len(e_mean), timestep)
    product = np.vecdot(mag, mag, axis=1)
    intensity = 4.0 * np.pi * farfield_vector**2 * np.sqrt(eps0 / mu0) * product

    return intensity, freq_bins
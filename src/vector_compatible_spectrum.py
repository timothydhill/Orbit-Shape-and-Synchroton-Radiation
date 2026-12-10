import numpy as np

from scipy.interpolate import make_interp_spline
from scipy.fft import rfft2, rfftfreq

from config import CFG

c = CFG["constants SI"]["c"]

mu0 = CFG["constants altHLU"]["mu0"]
eps0 = CFG["constants altHLU"]["eps0"]

interp = make_interp_spline

def interp_e(e_vec, t_arr, t_start, t_stop, dt):
    if np.any(np.diff(t_arr) <= 0.0):
      raise ValueError("obs time must strictly increase")

    t_samples = np.arange(t_start, t_stop, dt) # rounding error automatically fixed via np.arange
    t = np.array(t_arr)
    t = t - t[0]

    approx_curve = interp(t, e_vec, k=4)
    e_samples = approx_curve(t_samples)

    return t_samples, e_samples


def intensity_spectra_modified(e_sam, t_sam, *, time_is_ct, pad_factor=4):
    #e_sam = e_sam - np.mean(e_sam)
    n = len(t_sam)
    if n < 4:
        raise ValueError("Too few samples across the pulse window")

    dt = t_sam[1] - t_sam[0]
    dt_seconds = dt / c if time_is_ct else dt

    x = np.linspace(-1.0, 1.0, n)
    edge = np.clip((np.abs(x) - 0.9) / 0.1, 0.0, 1.0)
    taper = 0.5 * (1.0 + np.cos(np.pi * edge))

    fft_size = pad_factor * n
    field_fft = dt_seconds * rfft2(
        e_sam * taper[:, None],
        s=(fft_size,),
        axes=(0,),
    )


    frequency = rfftfreq(fft_size, d=dt_seconds)
    power = np.sum(np.abs(field_fft)**2, axis=1)

    if power.max() == 0:
        raise ValueError("The sampled field is zero throughout the window")
    return frequency, power / power.max()
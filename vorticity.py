"""
vorticity.py
============
The numerical pieces of Figure 8, the frequency of the near-inertial
oscillation along the trajectories against the relative vorticity and the
latitude that each particle samples. Nothing here reads a file, so every
function can be checked on a field or a series of known answer.

  curl            relative vorticity at the psi points of a block of the grid
  depth_weights   level below a fixed depth and the weight of the level above
  at_depth        a field on levels brought to that depth
  boxcar          running mean along time, zero where the window leaves the
                  record
  amplitude       near-inertial amplitude of every particle, the residual
                  velocity turned back at one frequency and averaged over one
                  inertial period
  phase_rate      rate of change of the phase of that amplitude times its
                  squared modulus, and the squared modulus
  cross_lagged    sum over start times of y(t + lag) conj(z(t)) for every
                  particle
  efold           decay time of the exponential closest to a curve

Author: Arian Dialectaquiz
"""

import numpy as np

OMEGA_EARTH = 7.292115e-5


def coriolis(lat):
    """Magnitude of the Coriolis parameter (rad s-1) at a latitude in degrees."""
    return 2.0*OMEGA_EARTH*np.abs(np.sin(np.radians(lat)))


def psi_mean(a):
    """A field on rho points averaged onto the psi points between them."""
    return 0.25*(a[:-1, :-1] + a[1:, :-1] + a[:-1, 1:] + a[1:, 1:])


def curl(u, v, pm_psi, pn_psi):
    """Relative vorticity at psi points, dv/dx - du/dy along the grid lines.

    u (..., ny + 1, nx) holds the velocity along xi at the u points of the rho
    rows j0 to j1 + 1, v (..., ny, nx + 1) the velocity along eta at the v
    points of the rho columns i0 to i1 + 1, and pm_psi, pn_psi (ny, nx) the
    inverse grid spacings at the psi points. The vorticity does not depend on
    the angle of the grid.
    """
    return ((v[..., :, 1:] - v[..., :, :-1])*pm_psi
            - (u[..., 1:, :] - u[..., :-1, :])*pn_psi)


def depth_weights(z, depth):
    """Level below a depth and weight of the level above it.

    z (level, ny, nx) is the depth of the levels, negative, from the bottom
    level to the top one, and depth is positive. Returns the index k of the
    highest level below the depth and the weight w of level k + 1 in the
    linear interpolation, both (ny, nx).
    """
    nlev = z.shape[0]
    k = np.clip((z < -depth).sum(axis=0) - 1, 0, nlev - 2)
    zk = np.take_along_axis(z, k[None], axis=0)[0]
    zk1 = np.take_along_axis(z, (k + 1)[None], axis=0)[0]
    w = np.clip((-depth - zk)/(zk1 - zk), 0.0, 1.0)
    return k, w


def at_depth(a, k, w, k0=0):
    """A field (time, level, ny, nx), whose first level is level k0 of the
    grid, interpolated to the depth of depth_weights. Returns (time, ny, nx)."""
    lo = np.take_along_axis(a, (k - k0)[None, None], axis=1)[:, 0]
    hi = np.take_along_axis(a, (k - k0 + 1)[None, None], axis=1)[:, 0]
    return lo + (hi - lo)*w


def boxcar(x, nw):
    """Mean of x (particle, time) over a window of nw samples (odd) centred on
    each sample. Samples whose window leaves the record are zero."""
    half = nw//2
    c = np.cumsum(np.concatenate(
        [np.zeros((x.shape[0], 1), dtype=np.result_type(x.dtype, np.float64)), x],
        axis=1), axis=1)
    out = np.zeros(x.shape, dtype=c.dtype)
    out[:, half:x.shape[1] - half] = (c[:, nw:] - c[:, :-nw])/nw
    return out


def amplitude(res, used, omega, dt_s):
    """Near-inertial amplitude of every particle.

    The residual velocity res (particle, time, complex, zero where not used)
    is turned back at the frequency omega (rad s-1, anticlockwise) and
    averaged over one period of it, which removes the subinertial and the
    semidiurnal motions. Returns the amplitude and the mask of the samples
    whose window holds only used samples.
    """
    nt = res.shape[1]
    nw = int(round(2.0*np.pi/omega/dt_s)) | 1
    turn = np.exp(-1j*omega*dt_s*np.arange(nt))
    a = boxcar(res*turn[None, :], nw)
    ok = boxcar(used.astype(float), nw) > 1.0 - 0.5/nw
    return np.where(ok, a, 0.0).astype('complex64'), ok


def phase_rate(a, ok, dt_s):
    """Rate of change of the phase of the amplitude, weighted by its energy.

    Returns num = |a|^2 dphase/dt (rad s-1 times energy), den = |a|^2 and the
    mask of the samples where the centred difference is formed. The ratio of
    sums of num and den is the mean frequency shift weighted by the
    near-inertial kinetic energy, which is how the autocovariance weights it.
    """
    num = np.zeros(a.shape, dtype='float32')
    den = np.zeros(a.shape, dtype='float32')
    good = np.zeros(a.shape, dtype=bool)
    da = (a[:, 2:] - a[:, :-2])/(2.0*dt_s)
    mid = a[:, 1:-1]
    good[:, 1:-1] = ok[:, 1:-1] & ok[:, 2:] & ok[:, :-2]
    num[:, 1:-1] = (np.conj(mid)*da).imag
    den[:, 1:-1] = np.abs(mid)**2
    return np.where(good, num, 0.0), np.where(good, den, 0.0), good


def cross_lagged(y, z, n_lag, chunk=2000):
    """Sum over start times of y(t + lag) conj(z(t)) for every particle and
    the lags 0 to n_lag. y and z (particle, time) are zero where not used."""
    nfft = 1 << int(np.ceil(np.log2(y.shape[1] + n_lag + 1)))
    out = np.empty((y.shape[0], n_lag + 1), dtype='complex64')
    for i in range(0, y.shape[0], chunk):
        fy = np.fft.fft(y[i:i + chunk], n=nfft, axis=1)
        fz = np.fft.fft(z[i:i + chunk], n=nfft, axis=1)
        out[i:i + chunk] = np.fft.ifft(fy*np.conj(fz), axis=1)[:, :n_lag + 1]
    return out


def efold(curve, lags_h, grid_h, chunk=40):
    """Decay time (h) of the exponential exp(-lag/T) closest in the least
    squares sense to a curve that is one at zero lag. curve is (lag) or
    (draw, lag) and grid_h holds the decay times tried."""
    curve = np.asarray(curve, dtype=float)
    single = curve.ndim == 1
    c = np.atleast_2d(curve)
    model = np.exp(-np.asarray(lags_h)[None, :]/np.asarray(grid_h)[:, None])
    out = np.full(c.shape[0], np.nan)
    for i in range(0, c.shape[0], chunk):
        part = c[i:i + chunk]
        cost = ((part[:, None, :] - model[None, :, :])**2).sum(axis=-1)
        best = grid_h[np.argmin(cost, axis=1)]
        out[i:i + chunk] = np.where(np.isfinite(part).all(axis=1), best, np.nan)
    return float(out[0]) if single else out

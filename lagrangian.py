"""
lagrangian.py
=============
The single particle estimator of the manuscript, used by every figure that
reads the 24 members, so each of them forms the residual velocity, the
autocovariance and the spectra in the same way.

The steps follow the methods.

  records     an element enters up to its first contact with the coast (the
              first repeated position), up to the sample it was retired at the
              edge of the grid, and, in the 25 m class, up to the first sample
              over water shallower than the class allows

  residual    the velocity of an element minus the mean, over the release, of
              the velocity of every element of the member that crosses the
              same 15 km box, and minus the velocity shared at each instant by
              the elements of its region, low-passed below 0.5 cpd

  moments     the complex autocovariance R of the residual over the elements
              of a region and over the start time, the running diffusivity,
              its plateau, the energy and the integral time scale, and the
              same for the component across the isobaths

  spectra     the rotary spectrum of the complete records under a Hann taper,
              and the share of each band

Author: Arian Dialectaquiz
"""

import warnings

import numpy as np
import netCDF4
from scipy.signal import butter, filtfilt
from scipy.ndimage import uniform_filter

import paper
from paper import config
import traj_io

M_PER_DEG = 111320.0
LON0, LAT0, COSLAT = -54.0, -34.0, np.cos(np.radians(-27.0))   # origin of the boxes
N_BOX_STANDARD = 256                         # boxes of BOX_KM along each direction
DT_H = config.OUTPUT_STEP/3600.0
DT_S = float(config.OUTPUT_STEP)
N_LAG = int(round(paper.LAG_MAX_H/DT_H))
LAGS_H = np.arange(N_LAG + 1)*DT_H
REGIONS = sorted(paper.REGIONS)


# ==========================================================================
# RELEASE POSITIONS AND THE ISOBATH FRAME
# ==========================================================================
def seeds():
    """Release positions with the direction across the isobaths at each.

    The direction is that of the gradient of the bathymetry smoothed over
    BOX_KM, a complex unit vector (east + i north) that points to deeper
    water. The direction along the isobaths is a quarter turn anticlockwise
    from it.
    """
    sd = np.load(paper.SEED_FILE)
    eta, xi = sd['eta'].astype(int), sd['xi'].astype(int)
    with netCDF4.Dataset(paper.GRID_FILE) as g:
        h = np.asarray(g.variables['h'][:], dtype=float)
        angle = np.asarray(g.variables['angle'][:], dtype=float)
        pm = (np.asarray(g.variables['pm'][:], dtype=float)
              if 'pm' in g.variables else np.full(h.shape, 1e-3))
        pn = (np.asarray(g.variables['pn'][:], dtype=float)
              if 'pn' in g.variables else np.full(h.shape, 1e-3))
    cells = max(3, int(round(paper.BOX_KM*1000.0*np.median(pm))) | 1)
    hs = uniform_filter(h, size=cells, mode='nearest')
    d_eta, d_xi = np.gradient(hs)
    grad = (d_xi*pm + 1j*d_eta*pn)*np.exp(1j*angle)
    n = grad[eta, xi]
    mag = np.abs(n)
    n = np.where(mag > 0, n/np.where(mag > 0, mag, 1.0), 1.0 + 0.0j)
    return dict(lon=sd['lon'], lat=sd['lat'], h=sd['h'],
                region=sd['origin_marker'].astype(int), across=n,
                slope=mag[...], smoothing_cells=cells)


# ==========================================================================
# ONE MEMBER
# ==========================================================================
def load_member(run, release, eclass):
    """Velocity, positions and the open part of every record of one member."""
    d = traj_io.load(config.member_path(run, release, eclass))
    lon, lat = d['lon'], d['lat']
    ok = (np.isfinite(lon) & np.isfinite(lat) &
          np.isfinite(d['u']) & np.isfinite(d['v']))
    retired = (~ok).any(axis=1)

    at_coast = np.zeros_like(ok)
    at_coast[:, 1:] = (lon[:, 1:] == lon[:, :-1]) & (lat[:, 1:] == lat[:, :-1])

    shallow = np.zeros_like(ok)
    dmin = config.CLASSES[eclass]['min_depth']
    if dmin is not None and d['floor'] is not None:
        with np.errstate(invalid='ignore'):
            shallow = d['floor'] < dmin

    valid = ~np.maximum.accumulate(~ok | at_coast | shallow, axis=1)
    chi = np.where(valid, d['u'] + 1j*d['v'], 0.0).astype('complex64')
    return dict(run=run, release=release, eclass=eclass, chi=chi, valid=valid,
                lon=lon, lat=lat, seed_index=d['seed_index'],
                region=d['region'], n_elem=d['n_elem'], n_time=d['n_time'],
                dt_s=d['dt_s'], attrs=d['attrs'],
                velocity_source=d['velocity_source'],
                n_retired=int(retired.sum()),
                n_coast=int((at_coast & ok).any(axis=1).sum()),
                n_shallow=int((shallow & ok).any(axis=1).sum()),
                n_complete=int(valid.all(axis=1).sum()))


def shorten(m, n_samples):
    """A member cut to its first n_samples samples, for the sensitivity of the
    statistics to the length of the record."""
    out = dict(m)
    for k in ('chi', 'valid', 'lon', 'lat'):
        out[k] = m[k][:, :n_samples]
    out['n_time'] = n_samples
    return out


def residual(m, box_km=None, regional_mean=True):
    """Residual velocity of a member, with what each step removed.

    box_km is the side of the box of the mean flow (BOX_KM of paper.py where
    not given) and regional_mean says whether the subinertial velocity shared
    by the elements of a region is removed. Both are changed only by the
    sensitivity test of the supplement. Returns the residual (zero where a
    sample is not used), the mask of the samples used and a dictionary of
    diagnostics.
    """
    chi, valid = m['chi'], m['valid'].copy()
    n = chi.shape[0]
    box_km = paper.BOX_KM if box_km is None else float(box_km)
    nbox = int(np.ceil(N_BOX_STANDARD*paper.BOX_KM/box_km))   # the same extent

    # mean of the box over the release
    with np.errstate(invalid='ignore'):
        x = (m['lon'] - LON0)*COSLAT*M_PER_DEG/1000.0/box_km
        y = (m['lat'] - LAT0)*M_PER_DEG/1000.0/box_km
        inside = valid & (x >= 0) & (x < nbox) & (y >= 0) & (y < nbox)
    key = (np.floor(x[inside]).astype(np.int64)*nbox +
           np.floor(y[inside]).astype(np.int64))
    w = chi[inside]
    count = np.bincount(key, minlength=nbox*nbox)
    mean = (np.bincount(key, weights=w.real, minlength=nbox*nbox) +
            1j*np.bincount(key, weights=w.imag, minlength=nbox*nbox))
    mean = mean/np.maximum(count, 1)
    elem = np.broadcast_to(np.arange(n)[:, None], valid.shape)[inside]
    crossed = np.bincount(np.unique(key*n + elem)//n, minlength=nbox*nbox)
    keep = crossed[key] >= paper.BOX_MIN_ELEMENTS

    res = np.zeros_like(chi)
    res[inside] = np.where(keep, w - mean[key], 0.0)
    used = np.zeros_like(valid)
    used[inside] = keep
    energy_total = float((np.abs(w[keep])**2).sum())
    energy_box = float((np.abs(res)**2).sum())

    # velocity shared by the elements of a region, below COHERENT_CPD
    b, a = butter(paper.COHERENT_ORDER, paper.COHERENT_CPD/(0.5*24.0/DT_H),
                  btype='low')
    coherent_share = {}
    coherent = {}
    for reg in REGIONS if regional_mean else ():
        sel = m['region'] == reg
        if not sel.any():
            continue
        num = res[sel].sum(axis=0)
        den = used[sel].sum(axis=0)
        c = np.where(den > 0, num/np.maximum(den, 1), 0.0)
        c = (filtfilt(b, a, c.real, method='gust') +
             1j*filtfilt(b, a, c.imag, method='gust'))
        before = float((np.abs(res[sel])**2).sum())
        res[sel] = np.where(used[sel], res[sel] - c[None, :], 0.0)
        after = float((np.abs(res[sel])**2).sum())
        coherent_share[reg] = 1.0 - after/before if before > 0 else np.nan
        coherent[reg] = c

    diag = dict(sparse_share=float(1.0 - keep.mean()) if keep.size else np.nan,
                box_mean_share=1.0 - energy_box/energy_total if energy_total else np.nan,
                coherent_share=coherent_share, coherent=coherent,
                n_boxes=int((crossed >= paper.BOX_MIN_ELEMENTS).sum()))
    return res.astype('complex64'), used, diag


# ==========================================================================
# MOMENTS
# ==========================================================================
def lagged(x, used, chunk=2000):
    """Sum over elements and start times of x(t + lag) conj(x(t)), and the
    number of pairs, for the lags of LAGS_H. x is zero where not used."""
    nfft = 1 << int(np.ceil(np.log2(x.shape[1] + N_LAG + 1)))
    r = np.zeros(N_LAG + 1, dtype=complex)
    npair = np.zeros(N_LAG + 1)
    for i in range(0, x.shape[0], chunk):
        f = np.fft.fft(x[i:i + chunk], n=nfft, axis=1)
        r += np.fft.ifft(f*np.conj(f), axis=1)[:, :N_LAG + 1].sum(axis=0)
        g = np.fft.rfft(used[i:i + chunk].astype('float32'), n=nfft, axis=1)
        npair += np.fft.irfft(g*np.conj(g), n=nfft, axis=1)[:, :N_LAG + 1].sum(axis=0)
    return r, np.rint(npair)


def lagged_each(x, used, chunk=2000):
    """The sums of lagged() kept apart for every element, for statistics formed
    over any weighted set of elements. Returns the sums (element, lag) and the
    numbers of pairs (element, lag)."""
    nfft = 1 << int(np.ceil(np.log2(x.shape[1] + N_LAG + 1)))
    real = not np.iscomplexobj(x)
    r = np.empty((x.shape[0], N_LAG + 1), dtype='float32' if real else 'complex64')
    npair = np.empty((x.shape[0], N_LAG + 1), dtype='float32')
    for i in range(0, x.shape[0], chunk):
        f = np.fft.fft(x[i:i + chunk], n=nfft, axis=1)
        c = np.fft.ifft(f*np.conj(f), axis=1)[:, :N_LAG + 1]
        r[i:i + chunk] = c.real if real else c
        g = np.fft.rfft(used[i:i + chunk].astype('float32'), n=nfft, axis=1)
        npair[i:i + chunk] = np.rint(np.fft.irfft(g*np.conj(g), n=nfft,
                                                  axis=1)[:, :N_LAG + 1])
    return r, npair


def block_index(sd):
    """Block of every release position for the bootstrap.

    A block is a box of BLOCK_KM on the plane of the mean flow boxes, kept
    inside one region, so the elements of a block share the eddies they were
    released in and no block straddles two regions. Returns the block of every
    release position and the region of every block.
    """
    x, y = box_xy(sd['lon'], sd['lat'])
    key = (sd['region'].astype(np.int64)*10**8 +
           np.floor(x/paper.BLOCK_KM).astype(np.int64)*10**4 +
           np.floor(y/paper.BLOCK_KM).astype(np.int64))
    uniq, inv = np.unique(key, return_inverse=True)
    return inv, (uniq//10**8).astype(int)


def block_draws(n_blocks):
    """Numbers of times each block enters each draw of the bootstrap, drawn
    with replacement, the same for every run."""
    rng = np.random.default_rng(paper.BOOT_SEED + n_blocks)
    return rng.multinomial(n_blocks, np.full(n_blocks, 1.0/n_blocks),
                           size=paper.N_BOOT).astype(float)


def element_spectra(res, used, lat):
    """Rotary spectrum and band variances of every complete record. Returns
    the mask of the complete records, the frequencies, the spectra and the
    variances (record by total, subinertial, near-inertial, semidiurnal)."""
    full = used.all(axis=1)
    fr = np.sort(np.fft.fftfreq(res.shape[1], d=DT_H)*24.0)
    if not full.any():
        return full, fr, np.zeros((0, fr.size)), np.zeros((0, len(paper.BAND_NAMES)))
    fr, sp = paper.rotary_spectrum(res[full], DT_H, detrend=False)
    bv = paper.band_variance(fr, sp, lat[full])
    return full, fr, sp, np.column_stack([bv[b] for b in paper.BAND_NAMES])


def box_xy(lon, lat):
    """Positions in km on the plane of the mean flow boxes."""
    return ((np.asarray(lon) - LON0)*COSLAT*M_PER_DEG/1000.0,
            (np.asarray(lat) - LAT0)*M_PER_DEG/1000.0)


def xy_lonlat(x, y):
    """Longitude and latitude of positions on that plane."""
    return (LON0 + np.asarray(x)*1000.0/(COSLAT*M_PER_DEG),
            LAT0 + np.asarray(y)*1000.0/M_PER_DEG)


def running(cov):
    """Integral of a covariance from zero lag, in m2 s-1, by the trapezoidal
    rule."""
    out = np.zeros(cov.size)
    out[1:] = np.cumsum(0.5*(cov[1:] + cov[:-1]))*DT_S
    return out


def running_rows(cov):
    """Integral from zero lag of every row of covariances (row, lag), in
    m2 s-1, by the trapezoidal rule."""
    out = np.zeros(cov.shape)
    out[:, 1:] = np.cumsum(0.5*(cov[:, 1:] + cov[:, :-1]), axis=1)*DT_S
    return out


def interval(draws, axis=0):
    """The two ends of the interval of a set of bootstrap draws."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)      # draws all empty
        return np.nanpercentile(draws, paper.INTERVAL, axis=axis)


def plateau(kappa):
    """Plateau of a running diffusivity, its value over the inertial period
    before and the relative change between the two."""
    in_p = (LAGS_H >= paper.PLATEAU_H[0]) & (LAGS_H <= paper.PLATEAU_H[1])
    in_b = (LAGS_H >= paper.BEFORE_H[0]) & (LAGS_H < paper.BEFORE_H[1])
    kp, kb = float(kappa[in_p].mean()), float(kappa[in_b].mean())
    scale = max(abs(kp), abs(kb))
    return kp, kb, (kp - kb)/scale if scale > 0 else np.nan


def region_statistics(res, used, sel, across, lat):
    """Every statistic of the methods for the elements sel of a member.

    across is the unit vector across the isobaths and lat the release
    latitude of every element of the member.
    """
    x, u = res[sel], used[sel]
    out = dict(n_elem=int(sel.sum()))
    r, npair = lagged(x, u)
    cov = r/np.maximum(npair, 1.0)                   # R of the methods
    out['R'], out['npair'] = cov, npair
    out['sigma2'] = float(cov[0].real/2.0)
    out['kappa'] = 0.5*running(cov.real)             # mean of the two components
    out['kappa_inf'], out['kappa_before'], out['drift'] = plateau(out['kappa'])
    out['T_L_h'] = out['kappa_inf']/out['sigma2']/3600.0 if out['sigma2'] > 0 else np.nan

    # component across the isobaths, the one along them follows by difference
    xc = (x*np.conj(across[sel])[:, None]).real.astype('float32')
    rc, _ = lagged(xc, u)
    cov_c = rc.real/np.maximum(npair, 1.0)
    cov_a = cov.real - cov_c
    out['R_across'], out['R_along'] = cov_c, cov_a
    out['kappa_across'], out['kappa_along'] = running(cov_c), running(cov_a)
    out['kappa_across_inf'] = plateau(out['kappa_across'])[0]
    out['kappa_along_inf'] = plateau(out['kappa_along'])[0]
    out['sigma2_across'], out['sigma2_along'] = float(cov_c[0]), float(cov_a[0])

    # spectra of the complete records
    full = u.all(axis=1)
    out['n_complete'] = int(full.sum())
    nt = x.shape[1]
    out['freq'] = np.sort(np.fft.fftfreq(nt, d=DT_H)*24.0)
    out['spec'] = np.full(nt, np.nan)
    out['band_share'] = {b: np.nan for b in paper.BAND_NAMES[1:]}
    out['kappa_spec'] = np.nan
    if full.any():
        fr, sp = paper.rotary_spectrum(x[full], DT_H, detrend=False)
        bv = paper.band_variance(fr, sp, lat[sel][full])
        total = float(bv['total'].mean())
        out['spec'] = sp.mean(axis=0)
        out['band_share'] = {b: float(bv[b].mean())/total
                             for b in paper.BAND_NAMES[1:]}
        # the diffusivity read from the spectrum at zero frequency
        out['kappa_spec'] = float(out['spec'][np.argmin(np.abs(fr))])*86400.0/4.0
    return out

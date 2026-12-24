"""
fig_08_compute.py
=================
Figure 8 of the manuscript, what sets the decay time of the near-inertial
oscillation along the trajectories.

    nohup python -u fig_08_compute.py > fig_08_compute.log 2>&1 &

The superposition model of Figure 4 gave a near-inertial oscillation that
decorrelates along the path of a particle faster than the wake decays in the
Eulerian velocity, at a frequency above the inertial frequency of the region.
Two things can do both, and they are separated here.

  the latitude    the autocovariance of a region sums particles whose inertial
                  frequency differs with their latitude, so the oscillations
                  of a region drift out of phase, and its frequency is that
                  of the latitudes that hold the near-inertial kinetic energy

  the eddies      the relative vorticity zeta of the subinertial flow shifts
                  the frequency of a near-inertial oscillation by zeta/2
                  (Kunze 1985), a different shift for every particle

For the storm run and the full run in the release that the storm crosses, in
both classes, the script

  reads the velocity of the run over the block of the grid that the particles
  of the region cross, at the surface or at 25 m, forms the relative vorticity
  at the psi points every hour, averages it over 25 h and samples it at the
  position of every particle

  turns the residual velocity of every particle back at the inertial
  frequency of the region and averages it over one inertial period, which
  gives the near-inertial amplitude and, from the rate of change of its
  phase, the frequency of the oscillation along the trajectory

  sets that frequency, once the shift of the local inertial frequency is
  taken out, against the shift zeta/2 that the sampled vorticity predicts,
  averaged along the trajectory over the same inertial period

  forms the autocovariance of the near-inertial amplitudes over the lags of
  Figure 4, as simulated, and again with the simulated modulus of every
  amplitude and a phase that follows a prescribed shift, which is none (the
  particles kept in phase, so only the decay of the amplitude is left), the
  shift of the latitude, the shift of the vorticity, or both. The estimator
  and the samples are the same in the five curves, so they differ by the
  phase alone, and the decay time of each is read with the same rule

Every number carries the interval of the block bootstrap of the other
figures (blocks of release position, the same draws).

Outputs, in fig_08_out

  fig_08_data.nc              everything fig_08_plot.py draws
  fig_08_zeta_<class>_<run>.npz   vorticity sampled along the trajectories,
                              kept so that a second run reads no archive
  fig_08_report.txt           the numbers the text quotes

Author: Arian Dialectaquiz
"""

import os
import time as clock

import numpy as np
import xarray as xr
import netCDF4
from scipy.spatial import cKDTree
from scipy.ndimage import uniform_filter1d

import paper
from paper import config
import eulerian
import lagrangian as lg
import vorticity as vt

# ==========================================================================
# SETTINGS
# ==========================================================================
OUTDIR = './fig_08_out/'
os.makedirs(OUTDIR, exist_ok=True)
FIG03 = './fig_03_out/fig_03_data.nc'      # T_a, T_d and the fitted shift
CACHE = OUTDIR + 'fig_08_zeta_{}_{}.npz'

RELEASE = 'R2'                             # the release that the storm crosses
REGION = 1                                 # southern slope
CLASSES = paper.CLASSES                    # ['surf', 'z25']
CLASS_DEPTH = {'surf': 0.0, 'z25': 25.0}
PAIRS = [('WIND', 'BACK'), ('FULL', 'TIDE')]   # as in Figure 4
STORM_RUNS = [p[0] for p in PAIRS]

SIGN_F = -1.0                              # sign of f, Southern Hemisphere, so
                                           # the shift of the frequency is -zeta/2
MEAN_HOURS = 25                            # running mean of the vorticity, which
                                           # removes the tidal and inertial parts
MARGIN_CELLS = 10                          # cells added around the block read
CHUNK = 6                                  # records read at a time
WAKE_START = np.datetime64('2004-03-28T12:00:00')   # after the peak of the
                                           # near-inertial kinetic energy, for
                                           # the relation between the shifts
MAP_CLASS, MAP_RUN = 'surf', 'WIND'        # member whose vorticity is mapped
MAP_TIME = np.datetime64('2004-03-30T00:00:00')

SHIFT_EDGES = np.arange(-0.17, 0.1701, 0.02)    # bins of the predicted shift
PDF_EDGES = np.arange(-0.20, 0.2001, 0.01)      # bins of the distributions
T_GRID = np.arange(6.0, 600.5, 0.5)             # decay times tried, h

lags_s = lg.LAGS_H*3600.0
nl = lags_s.size
f_R = paper.region_f(REGION)               # the frequency the fit of Figure 4 used

# ==========================================================================
# GRID, RELEASE POSITIONS, BLOCKS OF THE BOOTSTRAP
# ==========================================================================
with netCDF4.Dataset(paper.GRID_FILE) as g:
    h = np.asarray(g.variables['h'][:], dtype=float)
    lon_rho = np.asarray(g.variables['lon_rho'][:], dtype=float)
    lat_rho = np.asarray(g.variables['lat_rho'][:], dtype=float)
    pm = (np.asarray(g.variables['pm'][:], dtype=float)
          if 'pm' in g.variables else np.full(h.shape, 1e-3))
    pn = (np.asarray(g.variables['pn'][:], dtype=float)
          if 'pn' in g.variables else np.full(h.shape, 1e-3))
lon_psi, lat_psi = vt.psi_mean(lon_rho), vt.psi_mean(lat_rho)
pm_psi, pn_psi = vt.psi_mean(pm), vt.psi_mean(pn)
nyp, nxp = lon_psi.shape
tree = cKDTree(np.column_stack([c.ravel() for c in lg.box_xy(lon_psi, lat_psi)]))

sd = lg.seeds()
block_of, block_region = lg.block_index(sd)
idx = np.flatnonzero(block_region == REGION)
nb = idx.size
C = lg.block_draws(nb)                     # the draws of every other figure
print(f'{paper.REGION_NAMES[REGION]}  {nb} blocks, f of the region '
      f'{f_R:.4e} rad s-1 ({24.0/(2*np.pi/f_R/3600.0):.3f} cpd)')

with xr.open_dataset(FIG03) as d3:
    rel3 = [str(r) for r in d3.release.values].index(RELEASE)
    reg3 = [int(m) for m in d3.region.values].index(REGION)
    cls3 = [str(c) for c in d3.eclass.values]
    F3 = {k: d3[k].values[:, :, rel3, reg3] for k in ('T_a_h', 'T_d_h', 'delta_f')}
    F3ci = {k: np.stack([d3[f'{k}_lo'].values[:, :, rel3, reg3],
                         d3[f'{k}_hi'].values[:, :, rel3, reg3]], axis=-1)
            for k in ('T_d_h', 'delta_f') if f'{k}_lo' in d3}

n_steps = config.n_output_steps()
t_s = np.arange(n_steps)*lg.DT_S
t_m = paper.RELEASES[RELEASE] + (np.arange(n_steps)*int(round(lg.DT_S))).astype('timedelta64[s]')
half = np.timedelta64((MEAN_HOURS//2 + 1)*3600, 's')
axis = eulerian.hourly_axis(t_m[0] - half, t_m[-1] + half)
t_hour = (t_m - axis[0])/np.timedelta64(3600, 's')      # samples on the hourly axis
wake = t_m >= WAKE_START


# ==========================================================================
# THE VORTICITY OF A RUN ON A BLOCK OF THE GRID
# ==========================================================================
def read_vorticity(arc, ds, ck, j0, j1, i0, i1, depth):
    """Hourly relative vorticity at the psi points j0 to j1, i0 to i1, at the
    surface (depth 0) or at a depth below the resting surface, on the hourly
    axis. The psi point (j, i) lies between the rho rows j and j + 1 and the
    rho columns i and i + 1."""
    sel = eulerian.needed(ck, axis)
    pos = ck['pos'][sel]
    t = eulerian._tname(arc)
    du, dv = ds['u'].dims, ds['v'].dims
    ku = {du[-2]: slice(j0, j1 + 2), du[-1]: slice(i0, i1 + 1)}
    kv = {dv[-2]: slice(j0, j1 + 1), dv[-1]: slice(i0, i1 + 2)}
    pmb, pnb = pm_psi[j0:j1 + 1, i0:i1 + 1], pn_psi[j0:j1 + 1, i0:i1 + 1]
    nlev = ds['u'].sizes[du[1]]
    if depth > 0:
        hu = 0.5*(h[j0:j1 + 2, i0:i1 + 1] + h[j0:j1 + 2, i0 + 1:i1 + 2])
        hv = 0.5*(h[j0:j1 + 1, i0:i1 + 2] + h[j0 + 1:j1 + 2, i0:i1 + 2])
        zu = eulerian.sigma_depths(ds, hu.ravel()).reshape((nlev,) + hu.shape)
        zv = eulerian.sigma_depths(ds, hv.ravel()).reshape((nlev,) + hv.shape)
        k_u, w_u = vt.depth_weights(zu, depth)
        k_v, w_v = vt.depth_weights(zv, depth)
        k0 = int(min(k_u.min(), k_v.min()))
        ku[du[1]] = kv[dv[1]] = slice(k0, nlev)
        dry_u, dry_v = hu < depth, hv < depth
    else:
        ku[du[1]] = kv[dv[1]] = nlev - 1
    out = np.empty((len(pos), j1 - j0 + 1, i1 - i0 + 1), dtype='float32')
    for a in range(0, len(pos), CHUNK):
        p = np.asarray(pos[a:a + CHUNK])
        u = ds['u'].isel({t: p, **ku}).values.astype('float32')
        v = ds['v'].isel({t: p, **kv}).values.astype('float32')
        if depth > 0:
            u = np.where(dry_u, np.nan, vt.at_depth(u, k_u, w_u, k0))
            v = np.where(dry_v, np.nan, vt.at_depth(v, k_v, w_v, k0))
        out[a:a + p.size] = vt.curl(u, v, pmb, pnb)
    return eulerian.to_axis(ck, sel, out, axis)


def sample_vorticity(run, eclass, lon, lat, used):
    """Relative vorticity averaged over MEAN_HOURS at the position of every
    particle (particle, time), NaN where the sample is not used or the
    vorticity is not defined. Also the map of the block at MAP_TIME."""
    path = CACHE.format(eclass, run)
    if os.path.isfile(path):
        with np.load(path) as z:
            if z['zeta'].shape == lon.shape and int(z['mean_hours']) == MEAN_HOURS:
                print(f'   vorticity read from {path}')
                return z['zeta'], dict(lon=z['map_lon'], lat=z['map_lat'],
                                       zeta=z['map_zeta'])
    ok = used & np.isfinite(lon) & np.isfinite(lat)
    x, y = lg.box_xy(lon[ok], lat[ok])
    _, node = tree.query(np.column_stack([x, y]))
    jj, ii = np.divmod(node, nxp)
    j0, j1 = max(int(jj.min()) - MARGIN_CELLS, 0), min(int(jj.max()) + MARGIN_CELLS, nyp - 1)
    i0, i1 = max(int(ii.min()) - MARGIN_CELLS, 0), min(int(ii.max()) + MARGIN_CELLS, nxp - 1)
    print(f'   block of {j1 - j0 + 1} by {i1 - i0 + 1} psi points, '
          f'{axis.size} hourly records')
    ds = arcs[run].open_dataset(variables=['u', 'v'])
    z = read_vorticity(arcs[run], ds, cks[run], j0, j1, i0, i1, CLASS_DEPTH[eclass])
    ds.close()
    z = uniform_filter1d(z, size=MEAN_HOURS, axis=0, mode='nearest')

    jf = np.zeros(lon.shape, dtype=np.int64)
    kf = np.zeros(lon.shape, dtype=np.int64)
    jf[ok], kf[ok] = jj - j0, ii - i0
    out = np.full(lon.shape, np.nan, dtype='float32')
    for k in range(lon.shape[1]):
        a = int(np.clip(np.floor(t_hour[k]), 0, axis.size - 2))
        w = float(t_hour[k] - a)
        field = (1.0 - w)*z[a] + w*z[a + 1]
        out[:, k] = np.where(ok[:, k], field[jf[:, k], kf[:, k]], np.nan)
    km = int(np.argmin(np.abs(axis - MAP_TIME)))
    mp = dict(lon=lon_psi[j0:j1 + 1, i0:i1 + 1], lat=lat_psi[j0:j1 + 1, i0:i1 + 1],
              zeta=z[km])
    np.savez_compressed(path, zeta=out, mean_hours=MEAN_HOURS, map_lon=mp['lon'],
                        map_lat=mp['lat'], map_zeta=mp['zeta'])
    return out, mp


# ==========================================================================
# SUMS OVER THE BLOCKS OF RELEASE POSITION
# ==========================================================================
def by_block(values, blk):
    """Sum of a quantity (particle,) or (particle, n) over the particles of
    every block. Returns (block,) or (block, n)."""
    values = np.asarray(values)
    if values.ndim == 1:
        return np.bincount(blk, weights=values, minlength=nb)
    out = np.zeros((nb, values.shape[1]), dtype=values.dtype)
    np.add.at(out, blk, values)
    return out


def by_block_bin(weights, x, edges, blk, mask):
    """Sum of weights (particle, time) over the samples of every block and
    every bin of x. Returns (block, bin)."""
    nbin = edges.size - 1
    b = np.digitize(x, edges) - 1
    good = mask & (b >= 0) & (b < nbin)
    key = np.broadcast_to(blk[:, None], x.shape)[good]*nbin + b[good]
    return np.bincount(key, weights=weights[good], minlength=nb*nbin).reshape(nb, nbin)


def value_and_interval(sums_to_value, *sums):
    """A statistic formed from sums over blocks, for the whole region and for
    the draws of the bootstrap. Returns [value, lower end, upper end] along a
    new last axis."""
    whole = sums_to_value(*[s.sum(axis=0, keepdims=True) for s in sums])[0]
    with np.errstate(invalid='ignore', divide='ignore'):
        draws = sums_to_value(*[C @ s for s in sums])
    lo, hi = lg.interval(draws)
    return np.stack([whole, lo, hi], axis=-1), draws


def ratio(a, b):
    with np.errstate(invalid='ignore', divide='ignore'):
        return a/b


def slope(sw, sx, sy, sxx, sxy):
    """Slope of the weighted least squares line of y on x, from the sums."""
    with np.errstate(invalid='ignore', divide='ignore'):
        return (sw*sxy - sx*sy)/(sw*sxx - sx*sx)


def spread(sw, sx, sxx):
    """Weighted standard deviation from the sums."""
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.sqrt(np.maximum(sxx/sw - (sx/sw)**2, 0.0))


def decay_curve(x, ok, blk):
    """Modulus of the autocovariance of x (particle, time, zero where not ok)
    over its value at zero lag, with its interval, and the decay time of the
    exponential closest to it, with its interval."""
    r, n = lg.lagged_each(x, ok)
    r_b, n_b = by_block(r.astype(complex), blk), by_block(n.astype(float), blk)

    def modulus(rr, nn):
        cov = np.abs(rr/np.maximum(nn, 1.0))
        return cov/cov[:, :1]

    whole = modulus(r_b.sum(axis=0, keepdims=True), n_b.sum(axis=0, keepdims=True))[0]
    with np.errstate(invalid='ignore', divide='ignore'):
        draws = modulus(C @ r_b, C @ n_b)
    lo, hi = lg.interval(draws)
    t_whole = vt.efold(whole, lg.LAGS_H, T_GRID)
    t_lo, t_hi = lg.interval(vt.efold(draws, lg.LAGS_H, T_GRID))
    return np.stack([whole, lo, hi], axis=-1), [t_whole, t_lo, t_hi]


# ==========================================================================
# THE MEMBERS
# ==========================================================================
arcs, cks, _ = eulerian.clocks(STORM_RUNS, verbose=False)
shape = (len(CLASSES), len(STORM_RUNS))
nbin, npdf = SHIFT_EDGES.size - 1, PDF_EDGES.size - 1
PARTS = ('latitude', 'vorticity', 'both')
CURVES = ('simulated', 'amplitude') + PARTS    # the five curves of the decay


def empty(*extra):
    return np.full(shape + extra, np.nan)


S = dict(n_elem=empty(), share_used=empty(),
         zeta_mean=empty(), zeta_std=empty(), zeta_p05=empty(), zeta_p95=empty(),
         relation=empty(nbin, 3), relation_share=empty(nbin),
         relation_total=empty(nbin, 3), relation_total_share=empty(nbin),
         pdf_latitude=empty(npdf), pdf_vorticity=empty(npdf),
         pdf_vorticity_mean=empty(npdf), spread_vorticity_mean=empty(3),
         slope=empty(3), slope_total=empty(3),
         shift_simulated=empty(3), shift_local=empty(3),
         )
for part in PARTS:
    S[f'shift_{part}'] = empty(3)          # mean shift over f, energy weighted
    S[f'spread_{part}'] = empty(3)         # its standard deviation over f
for part in CURVES:
    S[f'curve_{part}'] = empty(nl, 3)      # modulus of the autocovariance over
                                           # its value at zero lag
    S[f'T_{part}_h'] = empty(3)            # decay time of that curve
map_field = None
notes = []

for ic, eclass in enumerate(CLASSES):
    for ir, run in enumerate(STORM_RUNS):
        path = config.member_path(run, RELEASE, eclass)
        if not os.path.isfile(path):
            notes.append(f'{run} {RELEASE} {eclass} MISSING {path}')
            print(notes[-1])
            continue
        t0 = clock.time()
        print(f'{eclass} {run}')
        m = lg.load_member(run, RELEASE, eclass)
        if m['n_time'] != n_steps:
            notes.append(f'{run} {RELEASE} {eclass} holds {m["n_time"]} samples, '
                         f'not {n_steps}')
            continue
        res, used, _ = lg.residual(m)
        sel = m['region'] == REGION
        res, used = res[sel], used[sel]
        lon, lat = m['lon'][sel], m['lat'][sel]
        si = m['seed_index'][sel]
        blk = np.searchsorted(idx, block_of[si])
        if np.any(idx[blk] != block_of[si]):
            raise SystemExit('a particle of the region lies in no block of it')

        zeta, mp = sample_vorticity(run, eclass, lon, lat, used)
        if (eclass, run) == (MAP_CLASS, MAP_RUN):
            map_field = mp

        # the two shifts of the frequency, relative to that of the region
        lat_f = np.where(np.isfinite(lat), lat, sd['lat'][si][:, None])
        f_loc = vt.coriolis(lat_f)
        d_lat = f_loc - f_R                         # the latitude of the particle
        d_vor = SIGN_F*0.5*zeta                     # the vorticity it samples
        has = np.isfinite(zeta)

        # near-inertial amplitude and the frequency along the trajectory
        amp, ok_a = vt.amplitude(res, used, f_R, lg.DT_S)
        num, den, good = vt.phase_rate(amp, ok_a, lg.DT_S)
        good &= has
        gw = good & wake[None, :]
        num64, den64 = num.astype(float), den.astype(float)
        xv = np.where(has, d_vor, 0.0)/f_R
        xl = d_lat/f_R
        # the frequency along the trajectory is that of an amplitude averaged
        # over one inertial period, so the shifts it is set against in the
        # relation are averaged over the same window
        nw = int(round(2.0*np.pi/f_R/lg.DT_S)) | 1
        cover = vt.boxcar(has.astype(float), nw)
        full = cover > 1.0 - 0.5/nw
        xv_s = np.where(full, vt.boxcar(xv, nw), 0.0)
        xl_s = vt.boxcar(xl, nw)
        gw &= full

        S['n_elem'][ic, ir] = sel.sum()
        S['share_used'][ic, ir] = good.sum()/max(used.sum(), 1)
        zf = (zeta/f_loc)[gw]
        S['zeta_mean'][ic, ir], S['zeta_std'][ic, ir] = zf.mean(), zf.std()
        S['zeta_p05'][ic, ir], S['zeta_p95'][ic, ir] = np.percentile(zf, [5, 95])

        # --- the relation between the shifts, in the wake -------------------
        # y is the frequency along the trajectory minus the local inertial
        # frequency, x the shift that the vorticity predicts, both over f
        wy = np.where(gw, num64/f_R - den64*xl_s, 0.0)
        ww = np.where(gw, den64, 0.0)
        b_wy = by_block_bin(wy, xv_s, SHIFT_EDGES, blk, gw)
        b_ww = by_block_bin(ww, xv_s, SHIFT_EDGES, blk, gw)
        S['relation'][ic, ir], _ = value_and_interval(ratio, b_wy, b_ww)
        S['relation_share'][ic, ir] = b_ww.sum(axis=0)/ww.sum()
        b_ty = by_block_bin(np.where(gw, num64/f_R, 0.0), xv_s + xl_s, SHIFT_EDGES,
                            blk, gw)
        b_tw = by_block_bin(ww, xv_s + xl_s, SHIFT_EDGES, blk, gw)
        S['relation_total'][ic, ir], _ = value_and_interval(ratio, b_ty, b_tw)
        S['relation_total_share'][ic, ir] = b_tw.sum(axis=0)/ww.sum()

        sw = by_block(ww.sum(axis=1), blk)
        sx = by_block((ww*xv_s).sum(axis=1), blk)
        sy = by_block(wy.sum(axis=1), blk)
        sxx = by_block((ww*xv_s*xv_s).sum(axis=1), blk)
        sxy = by_block((wy*xv_s).sum(axis=1), blk)
        S['slope'][ic, ir], _ = value_and_interval(slope, sw, sx, sy, sxx, sxy)
        xt = xv_s + xl_s
        st = by_block((ww*xt).sum(axis=1), blk)
        syt = by_block(np.where(gw, num64/f_R, 0.0).sum(axis=1), blk)
        stt = by_block((ww*xt*xt).sum(axis=1), blk)
        sty = by_block((np.where(gw, num64/f_R, 0.0)*xt).sum(axis=1), blk)
        S['slope_total'][ic, ir], _ = value_and_interval(slope, sw, st, syt, stt, sty)
        S['shift_local'][ic, ir], _ = value_and_interval(ratio, sy, sw)

        S['pdf_latitude'][ic, ir] = np.histogram(
            xl[gw], bins=PDF_EDGES, weights=den64[gw], density=True)[0]
        S['pdf_vorticity'][ic, ir] = np.histogram(
            xv[gw], bins=PDF_EDGES, weights=den64[gw], density=True)[0]
        S['pdf_vorticity_mean'][ic, ir] = np.histogram(
            xv_s[gw], bins=PDF_EDGES, weights=den64[gw], density=True)[0]
        S['spread_vorticity_mean'][ic, ir], _ = value_and_interval(spread, sw, sx, sxx)

        # --- over the whole release, as the autocovariance weights it -------
        wa = np.where(good, den64, 0.0)
        aw = by_block(wa.sum(axis=1), blk)
        S['shift_simulated'][ic, ir], _ = value_and_interval(
            ratio, by_block(np.where(good, num64/f_R, 0.0).sum(axis=1), blk), aw)
        for part, x in (('latitude', xl), ('vorticity', xv), ('both', xl + xv)):
            ax1 = by_block((wa*x).sum(axis=1), blk)
            ax2 = by_block((wa*x*x).sum(axis=1), blk)
            S[f'shift_{part}'][ic, ir], _ = value_and_interval(ratio, ax1, aw)
            S[f'spread_{part}'][ic, ir], _ = value_and_interval(spread, aw, ax1, ax2)

        # --- decay of the near-inertial autocovariance over the lags ---------
        # the same samples, the same estimator and the simulated modulus in
        # every curve, which differ by the phase given to the amplitudes
        okp = ok_a & has
        mod = np.where(okp, np.abs(amp), 0.0).astype('float32')
        zero = np.where(has, d_vor, 0.0)
        S['curve_simulated'][ic, ir], S['T_simulated_h'][ic, ir] = decay_curve(
            np.where(okp, amp, 0.0).astype('complex64'), okp, blk)
        S['curve_amplitude'][ic, ir], S['T_amplitude_h'][ic, ir] = decay_curve(
            mod, okp, blk)
        for part, dw in (('latitude', d_lat), ('vorticity', zero),
                         ('both', d_lat + zero)):
            phase = np.cumsum(np.where(okp, dw, 0.0), axis=1)*lg.DT_S
            S[f'curve_{part}'][ic, ir], S[f'T_{part}_h'][ic, ir] = decay_curve(
                (mod*np.exp(1j*phase)).astype('complex64'), okp, blk)
        print(f'   done in {clock.time() - t0:.0f} s')

# ==========================================================================
# SAVE
# ==========================================================================
d2 = ('eclass', 'erun')
out = {}
for k, v in S.items():
    extra = tuple({3: 'stat', nbin: 'bin', npdf: 'pdfbin', nl: 'lag'}[n]
                  for n in v.shape[2:])
    out[k] = (d2 + extra, v)
for k, v in F3.items():
    out[f'fig03_{k}'] = (d2, v)
for k, v in F3ci.items():
    out[f'fig03_{k}_lo'], out[f'fig03_{k}_hi'] = (d2, v[..., 0]), (d2, v[..., 1])
if map_field is not None:
    out['map_lon'] = (('y', 'x'), map_field['lon'])
    out['map_lat'] = (('y', 'x'), map_field['lat'])
    out['map_zeta_over_f'] = (('y', 'x'), map_field['zeta']/vt.coriolis(map_field['lat']))
xr.Dataset(out, coords=dict(
    eclass=CLASSES, erun=STORM_RUNS, stat=['value', 'lo', 'hi'], lag=lg.LAGS_H,
    bin=0.5*(SHIFT_EDGES[1:] + SHIFT_EDGES[:-1]),
    pdfbin=0.5*(PDF_EDGES[1:] + PDF_EDGES[:-1])),
    attrs=dict(release=RELEASE, region=REGION, f_region=f_R, sign_f=SIGN_F,
               mean_hours=MEAN_HOURS, wake_start=str(WAKE_START),
               map_time=str(MAP_TIME), map_class=MAP_CLASS, map_run=MAP_RUN,
               n_boot=paper.N_BOOT, block_km=paper.BLOCK_KM)
).to_netcdf(OUTDIR + 'fig_08_data.nc')
print('written', OUTDIR + 'fig_08_data.nc')

# ==========================================================================
# REPORT
# ==========================================================================


def cell(name, i, scale=1.0, fmt='%+.3f'):
    v = S[name][i]
    if not np.isfinite(v[0]):
        return 'not formed'
    return (fmt + ' [' + fmt + ', ' + fmt + ']') % tuple(scale*v)


R = ['FIGURE 8 REPORT', '=' * 78,
     f'release {RELEASE}, {paper.REGION_NAMES[REGION]}, {nb} blocks of '
     f'{paper.BLOCK_KM:.0f} km, {paper.N_BOOT} draws',
     f'vorticity  relative vorticity of the run at the psi points, averaged over '
     f'{MEAN_HOURS} h, at the surface or at 25 m, sampled at the particles',
     'frequency  the residual velocity turned back at the inertial frequency of '
     'the region and averaged over one inertial period, rate of its phase',
     'shifts     in units of the inertial frequency of the region, weighted by '
     'the near-inertial kinetic energy of the particles',
     f'relation   samples from {WAKE_START} on, the frequency along the '
     'trajectory minus the local inertial frequency against -zeta/2, both '
     'averaged over one inertial period']
R += notes
for ic, eclass in enumerate(CLASSES):
    for ir, run in enumerate(STORM_RUNS):
        i = (ic, ir)
        if not np.isfinite(S['n_elem'][i]):
            continue
        ip = cls3.index(eclass), ir
        R += ['', '#' * 78, f'CLASS {eclass}  {run}', '#' * 78,
              '   %d particles, the vorticity is defined at %.1f %% of the samples used'
              % (S['n_elem'][i], 100*S['share_used'][i]),
              '   vorticity sampled in the wake over the local f   mean %+.3f  '
              'standard deviation %.3f  5 to 95 %% from %+.3f to %+.3f'
              % (S['zeta_mean'][i], S['zeta_std'][i], S['zeta_p05'][i], S['zeta_p95'][i]),
              '',
              '   MEAN SHIFT OF THE FREQUENCY over f of the region',
              '      fitted in Figure 4                    %+.3f' % F3['delta_f'][ip]
              + ('  [%+.3f, %+.3f]' % tuple(F3ci['delta_f'][ip]) if 'delta_f' in F3ci else ''),
              '      along the trajectories (phase rate)   ' + cell('shift_simulated', i),
              '      predicted by the latitude             ' + cell('shift_latitude', i),
              '      predicted by the vorticity            ' + cell('shift_vorticity', i),
              '      predicted by both                     ' + cell('shift_both', i),
              '',
              '   SPREAD OF THE SHIFT among the particles over f of the region',
              '      latitude    ' + cell('spread_latitude', i, 1.0, '%.3f'),
              '      vorticity   ' + cell('spread_vorticity', i, 1.0, '%.3f'),
              '      vorticity averaged over one inertial period (wake)   '
              + cell('spread_vorticity_mean', i, 1.0, '%.3f'),
              '      both        ' + cell('spread_both', i, 1.0, '%.3f'),
              '',
              '   RELATION IN THE WAKE (a slope of one is the shift of -zeta/2)',
              '      slope of the frequency minus the local f on -zeta/2     '
              + cell('slope', i, 1.0, '%.2f'),
              '      slope of the frequency minus f of the region on both    '
              + cell('slope_total', i, 1.0, '%.2f'),
              '      mean of the frequency minus the local f over f          '
              + cell('shift_local', i),
              '',
              '   DECAY TIME (h) of the autocovariance of the near-inertial amplitudes',
              '      simulated                                    '
              + cell('T_simulated_h', i, 1.0, '%.0f'),
              '      every particle kept in phase (amplitude)     '
              + cell('T_amplitude_h', i, 1.0, '%.0f'),
              '      phase shifted by the latitude                '
              + cell('T_latitude_h', i, 1.0, '%.0f'),
              '      phase shifted by the vorticity               '
              + cell('T_vorticity_h', i, 1.0, '%.0f'),
              '      phase shifted by both                        '
              + cell('T_both_h', i, 1.0, '%.0f'),
              '      Figure 4, for reference   T_d fitted %.0f' % F3['T_d_h'][ip]
              + ('  [%.0f, %.0f]' % tuple(F3ci['T_d_h'][ip]) if 'T_d_h' in F3ci else '')
              + '   Eulerian T_a %.0f' % F3['T_a_h'][ip],
              '      a decay time of %.0f h is the upper end of the times tried'
              % T_GRID[-1]]

with open(OUTDIR + 'fig_08_report.txt', 'w') as fh:
    fh.write('\n'.join(R) + '\n')
print()
print('\n'.join(R))

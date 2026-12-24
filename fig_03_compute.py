"""
fig_03_compute.py
=================
Figure 3 of the manuscript, the dispersive efficiency of the energy the storm
adds and what sets it.

    nohup python -u fig_03_compute.py > fig_03_compute.log 2>&1 &

It reads the statistics of fig_02_compute.py and forms, for the storm run
against the background run and for the storm and tide run against the tidal
run, in every release, region and class,

  the autocovariance the storm adds and its running efficiency, the running
  diffusivity it adds over the energy it adds times the integral time scale of
  the reference run

  the superposition model fitted to the added autocovariance, a subinertial
  part that decays without turning and a near-inertial part that turns at the
  inertial rate while it decays, with the diffusivity of each part and the
  lifetime T_d of the inertial rotation along the trajectories

  the efficiency the model predicts over the same lags as the simulated one

and, from the model fields and no trajectory,

  the near-inertial energy of the storm runs at the region points, by complex
  demodulation at the local inertial frequency, at the surface (velocity saved
  by fig_01_compute.py) and at 25 m (read once from the archives and saved),
  and its decay time T_a after the peak

  the diffusivity of the inertial rotation with T_a in place of T_d and the
  near-inertial energy read from the spectra, a prediction that uses no fit

Every curve and number then takes the interval of the block bootstrap of
Figure 5. The sums over blocks of release position written by
fig_05_compute.py (fig_05_blocks.nc) are drawn with replacement, the same
draws in the storm run and in its reference run, and the added
autocovariance, the efficiency and the fit are formed again for each draw.
The decay of the wake takes its interval from the same bootstrap over blocks
of the region points. Without the block file the intervals are left empty.

Outputs, in fig_03_out

  fig_03_data.nc           everything fig_03_plot.py draws
  fig_03_velocity_25m.nc   hourly velocity at 25 m at the region points
  fig_03_report.txt        the numbers the text quotes

Author: Arian Dialectaquiz
"""

import os

import numpy as np
import xarray as xr
import netCDF4
from scipy.optimize import least_squares

import paper
import eulerian
import lagrangian as lg

# ==========================================================================
# SETTINGS
# ==========================================================================
OUTDIR = './fig_03_out/'
os.makedirs(OUTDIR, exist_ok=True)
FIG02 = './fig_02_out/fig_02_data_{}.nc'
SURFACE_VELOCITY = './fig_01_out/fig_01_surface_velocity.nc'
DEPTH_VELOCITY = OUTDIR + 'fig_03_velocity_25m.nc'
BLOCKS = './fig_05_out/fig_05_blocks.nc'   # sums over blocks, for the intervals

CLASSES = paper.CLASSES                    # ['surf', 'z25']
CLASS_DEPTH = {'surf': 0.0, 'z25': 25.0}
PAIRS = [('WIND', 'BACK'), ('FULL', 'TIDE')]
EULERIAN_RUNS = ['WIND', 'FULL']           # runs whose wake is followed
EULERIAN_REGIONS = (1,)                    # regions read at 25 m (southern slope)
DECAY_RELEASE = 'R2'                       # the peak is sought in this release
DECAY_END = paper.RELEASE_END['R2']        # and the decay fitted up to here

# bounds of the fit, times in hours
TS_BOUNDS = (1.0, 600.0)
TD_BOUNDS = (6.0, 1200.0)
DELTA_BOUND = 0.3                          # departure of the rotation rate, in |f|

lags_s = lg.LAGS_H*3600.0
in_plateau = (lg.LAGS_H >= paper.PLATEAU_H[0]) & (lg.LAGS_H <= paper.PLATEAU_H[1])


# ==========================================================================
# THE SUPERPOSITION MODEL
# ==========================================================================
def model_parts(p, f):
    """Subinertial and near-inertial parts of the added autocovariance."""
    s2s, ts, s2n, td, delta = p
    sub = 2.0*s2s*np.exp(-lags_s/ts) + 0j
    ni = 2.0*s2n*np.exp(-lags_s/td)*np.exp(1j*(f + delta)*lags_s)
    return sub, ni


def model_kappa(p, f):
    """Running diffusivity of each part, half the integral of its real part."""
    s2s, ts, s2n, td, delta = p
    sub = s2s*ts*(1.0 - np.exp(-lags_s/ts))
    g = -1.0/td + 1j*(f + delta)
    ni = s2n*((np.exp(g*lags_s) - 1.0)/g).real
    return sub, ni


def fit_model(d_cov, f, start=None):
    """Least squares fit of the model to the added autocovariance, from several
    starting points, or from the parameters start of an earlier fit alone.
    Returns the parameters and the misfit over the rms of the added
    autocovariance."""
    scale = max(abs(d_cov[0].real)/2.0, 1e-8)

    def resid(q):
        p = (q[0]*scale, q[1]*3600.0, q[2]*scale, q[3]*3600.0, q[4]*f)
        sub, ni = model_parts(p, f)
        r = sub + ni - d_cov
        return np.concatenate([r.real, r.imag])/scale

    lo = [-5.0, TS_BOUNDS[0], 0.0, TD_BOUNDS[0], -DELTA_BOUND]
    hi = [5.0, TS_BOUNDS[1], 5.0, TD_BOUNDS[1], DELTA_BOUND]
    if start is None:
        starts = [[s0, ts0, 0.6, td0, 0.0] for s0 in (0.2, -0.2, 0.6)
                  for ts0 in (12.0, 60.0) for td0 in (48.0, 150.0)]
    else:
        q0 = [start[0]/scale, start[1]/3600.0, start[2]/scale, start[3]/3600.0,
              start[4]/f]
        starts = [np.clip(q0, np.array(lo) + 1e-6, np.array(hi) - 1e-6)]
    best = None
    for q0 in starts:
        sol = least_squares(resid, q0, bounds=(lo, hi))
        if best is None or sol.cost < best.cost:
            best = sol
    q = best.x
    p = np.array([q[0]*scale, q[1]*3600.0, q[2]*scale, q[3]*3600.0, q[4]*f])
    sub, ni = model_parts(p, f)
    misfit = np.sqrt(np.mean(np.abs(sub + ni - d_cov)**2)
                     / np.mean(np.abs(d_cov)**2))
    return p, float(misfit)


def kappa_inertial(s2n, t, f):
    """Diffusivity of an inertial rotation of energy s2n and lifetime t."""
    return s2n*t/(1.0 + (f*t)**2)


# ==========================================================================
# LAGRANGIAN PART
# ==========================================================================
data = {c: xr.open_dataset(FIG02.format(c)) for c in CLASSES}
RUNS = [str(r) for r in data['surf'].run.values]
RELEASES = [str(r) for r in data['surf'].release.values]
REGIONS = [int(m) for m in data['surf'].region.values]
BANDS = [str(b) for b in data['surf'].band.values]
shape = (len(CLASSES), len(PAIRS), len(RELEASES), len(REGIONS))
nl = lags_s.size


def empty(*extra):
    return np.full(shape + extra, np.nan)


fitted = {}                                # parameters of every fit, by case
P = dict(gain=empty(), d_sigma2=empty(), d_kappa=empty(), T_ref_h=empty(),
         eta=empty(), s2_sub=empty(), T_s_h=empty(), s2_ni=empty(),
         T_d_h=empty(), delta_f=empty(), misfit=empty(), explained=empty(),
         kappa_sub=empty(), kappa_ni=empty(), eta_model=empty(),
         d_band_ni=empty(), d_band_sub=empty(),
         dR_re=empty(nl), dR_im=empty(nl), sub_re=empty(nl), ni_re=empty(nl),
         ni_im=empty(nl), eta_run=empty(nl), eta_run_sub=empty(nl),
         eta_run_ni=empty(nl), ni_envelope=empty(nl))

for ic, c in enumerate(CLASSES):
    d = data[c]
    cov = d.R_re.values + 1j*d.R_im.values           # run release region lag
    kap, s2 = d.kappa.values, d.sigma2.values
    tl, kinf = d.T_L_h.values*3600.0, d.kappa_inf.values
    band = d.band_share.values*s2[..., None]
    for ip, (storm, ref) in enumerate(PAIRS):
        a, b = RUNS.index(storm), RUNS.index(ref)
        for il in range(len(RELEASES)):
            for ig, reg in enumerate(REGIONS):
                if not np.isfinite(s2[a, il, ig] + s2[b, il, ig]):
                    continue
                f = paper.region_f(reg)
                ds2 = s2[a, il, ig] - s2[b, il, ig]
                dcov = cov[a, il, ig] - cov[b, il, ig]
                norm = ds2*tl[b, il, ig]
                i = (ic, ip, il, ig)
                P['gain'][i] = ds2/s2[b, il, ig]
                P['d_sigma2'][i], P['T_ref_h'][i] = ds2, tl[b, il, ig]/3600.0
                P['d_kappa'][i] = kinf[a, il, ig] - kinf[b, il, ig]
                P['d_band_ni'][i] = (band[a, il, ig, BANDS.index('near-inertial')]
                                     - band[b, il, ig, BANDS.index('near-inertial')])
                P['d_band_sub'][i] = (band[a, il, ig, BANDS.index('subinertial')]
                                      - band[b, il, ig, BANDS.index('subinertial')])
                P['dR_re'][i], P['dR_im'][i] = dcov.real, dcov.imag
                if ds2 <= 0:
                    continue
                P['eta'][i] = P['d_kappa'][i]/norm
                P['eta_run'][i] = (kap[a, il, ig] - kap[b, il, ig])/norm

                p, misfit = fit_model(dcov, f)
                fitted[i] = p
                sub, ni = model_parts(p, f)
                ksub, kni = model_kappa(p, f)
                P['s2_sub'][i], P['T_s_h'][i] = p[0], p[1]/3600.0
                P['s2_ni'][i], P['T_d_h'][i] = p[2], p[3]/3600.0
                P['delta_f'][i], P['misfit'][i] = p[4]/f, misfit
                P['explained'][i] = (p[0] + p[2])/ds2
                P['kappa_sub'][i] = ksub[in_plateau].mean()
                P['kappa_ni'][i] = kni[in_plateau].mean()
                P['eta_model'][i] = (P['kappa_sub'][i] + P['kappa_ni'][i])/norm
                P['sub_re'][i] = sub.real
                P['ni_re'][i], P['ni_im'][i] = ni.real, ni.imag
                P['eta_run_sub'][i], P['eta_run_ni'][i] = ksub/norm, kni/norm
                # what is left of the added autocovariance once the subinertial
                # part is taken out, turned back at the fitted rotation rate
                rest = (dcov - sub)*np.exp(-1j*(f + p[4])*lags_s)
                P['ni_envelope'][i] = rest.real/(2.0*p[2]) if p[2] > 0 else np.nan
    print(f'{c} fitted')

# ==========================================================================
# EULERIAN PART, THE DECAY OF THE WAKE IN THE MODEL FIELDS
# ==========================================================================
with xr.open_dataset(SURFACE_VELOCITY) as dv:
    t_e = dv.time.values.astype('datetime64[s]')
    pt_eta, pt_xi = dv.eta.values.astype(int), dv.xi.values.astype(int)
    pt_reg, pt_lat, pt_h = dv.region.values.astype(int), dv.lat.values, dv.h.values
    pt_lon = dv.lon.values
    vel = {('surf', r): dv[f'u_{r}'].values + 1j*dv[f'v_{r}'].values
           for r in EULERIAN_RUNS}

deep = np.isin(pt_reg, EULERIAN_REGIONS) & (pt_h >= paper.config.CLASSES['z25']['min_depth'])
have = False
if os.path.isfile(DEPTH_VELOCITY):
    with xr.open_dataset(DEPTH_VELOCITY) as dz:
        have = (dz.sizes['time'] == t_e.size and dz.sizes['point'] == int(deep.sum())
                and np.array_equal(dz.eta.values, pt_eta[deep])
                and all(f'u_{r}' in dz for r in EULERIAN_RUNS))
        if have:
            for r in EULERIAN_RUNS:
                vel[('z25', r)] = dz[f'u_{r}'].values + 1j*dz[f'v_{r}'].values
            print(f'velocity at 25 m read from {DEPTH_VELOCITY}')
if not have:
    with netCDF4.Dataset(paper.GRID_FILE) as g:
        h_grid = np.asarray(g.variables['h'][:], dtype=float)
        angle = np.asarray(g.variables['angle'][:], dtype=float)
    arcs, cks, _ = eulerian.clocks(EULERIAN_RUNS, verbose=False)
    for r in EULERIAN_RUNS:
        sel = eulerian.needed(cks[r], t_e)
        ds_r = arcs[r].open_dataset(variables=['u', 'v'])
        w = eulerian.read_vector_depth(arcs[r], ds_r, ('u', 'v'), cks[r]['pos'][sel],
                                       pt_eta[deep], pt_xi[deep], angle, h_grid,
                                       CLASS_DEPTH['z25'])
        vel[('z25', r)] = eulerian.to_axis(cks[r], sel, w, t_e)
        ds_r.close()
        print(f'{r} velocity at 25 m read at {int(deep.sum())} points')
    xr.Dataset(
        data_vars={**{f'u_{r}': (('time', 'point'), vel[('z25', r)].real.astype('float32'))
                      for r in EULERIAN_RUNS},
                   **{f'v_{r}': (('time', 'point'), vel[('z25', r)].imag.astype('float32'))
                      for r in EULERIAN_RUNS},
                   'eta': (('point',), pt_eta[deep]), 'xi': (('point',), pt_xi[deep]),
                   'region': (('point',), pt_reg[deep]), 'lat': (('point',), pt_lat[deep])},
        coords=dict(time=t_e)).to_netcdf(DEPTH_VELOCITY)
    print('written', DEPTH_VELOCITY)

# near-inertial energy by region, its peak and its decay time
eshape = (len(CLASSES), len(EULERIAN_RUNS), len(REGIONS))
E_ni = np.full(eshape + (t_e.size,), np.nan)
T_a_h, t_peak = np.full(eshape, np.nan), np.full(eshape, np.nan)
E_fit = np.full(eshape + (t_e.size,), np.nan)
E_ci = np.full(eshape + (t_e.size, 2), np.nan)       # interval of the energy
T_a_draws = np.full(eshape + (paper.N_BOOT,), np.nan)
px, py = lg.box_xy(pt_lon, pt_lat)
pt_block = (np.floor(px/paper.BLOCK_KM).astype(np.int64)*10**4 +
            np.floor(py/paper.BLOCK_KM).astype(np.int64))
hours = (t_e - t_e[0])/np.timedelta64(1, 'h')
in_rel = (t_e >= paper.RELEASES[DECAY_RELEASE]) & (t_e < paper.RELEASE_END[DECAY_RELEASE])
for ic, c in enumerate(CLASSES):
    reg_c = pt_reg if c == 'surf' else pt_reg[deep]
    lat_c = pt_lat if c == 'surf' else pt_lat[deep]
    blk_c = pt_block if c == 'surf' else pt_block[deep]
    for ir, r in enumerate(EULERIAN_RUNS):
        amp = eulerian.demodulate(vel[(c, r)], paper.inertial_cpd(lat_c))
        energy = 0.5*np.abs(amp)**2                          # per component
        for ig, reg in enumerate(REGIONS):
            if not (reg_c == reg).any():
                continue
            e = np.nanmean(energy[:, reg_c == reg], axis=1)
            E_ni[ic, ir, ig] = e
            k = int(np.nanargmax(np.where(in_rel, e, np.nan)))
            use = (np.arange(t_e.size) >= k) & (t_e <= DECAY_END) & np.isfinite(e)
            if use.sum() < 24:
                continue
            slope, icpt = np.polyfit(hours[use], np.log(e[use]), 1)
            t_peak[ic, ir, ig] = hours[k]
            if slope >= 0 or -2.0/slope > TD_BOUNDS[1]:
                continue                     # no decay to speak of in this region
            T_a_h[ic, ir, ig] = -2.0/slope
            E_fit[ic, ir, ig, use] = np.exp(icpt + slope*hours[use])

            # the same over draws of the blocks of the region points
            sel = reg_c == reg
            _, inv = np.unique(blk_c[sel], return_inverse=True)
            good = np.isfinite(energy[:, sel])
            sums = np.zeros((inv.max() + 1, t_e.size))
            cnts = np.zeros((inv.max() + 1, t_e.size))
            np.add.at(sums, inv, np.where(good, energy[:, sel], 0.0).T)
            np.add.at(cnts, inv, good.T.astype(float))
            Cp = lg.block_draws(inv.max() + 1)
            with np.errstate(invalid='ignore', divide='ignore'):
                e_d = (Cp @ sums)/(Cp @ cnts)
                E_ci[ic, ir, ig] = lg.interval(e_d).T
                sl = np.polyfit(hours[use], np.log(e_d[:, use]).T, 1)[0]
                T_a_draws[ic, ir, ig] = np.where(sl < 0, -2.0/sl, np.nan)
print('decay of the wake fitted')

# the prediction with no fitted parameter. The near-inertial energy the storm
# adds is read from the spectra, its lifetime is T_a and the subinertial energy
# it adds persists as long as the motion of the reference run
P['kappa_ni_Ta'], P['eta_nofit'], P['T_a_h'] = empty(), empty(), empty()
for ic in range(len(CLASSES)):
    for ip, (storm, ref) in enumerate(PAIRS):
        ir = EULERIAN_RUNS.index(storm)
        for ig, reg in enumerate(REGIONS):
            f, ta = paper.region_f(reg), T_a_h[ic, ir, ig]*3600.0
            P['T_a_h'][ic, ip, :, ig] = T_a_h[ic, ir, ig]
            kn = kappa_inertial(np.maximum(P['d_band_ni'][ic, ip, :, ig], 0.0), ta, f)
            P['kappa_ni_Ta'][ic, ip, :, ig] = kn
            norm = P['d_sigma2'][ic, ip, :, ig]*P['T_ref_h'][ic, ip, :, ig]*3600.0
            P['eta_nofit'][ic, ip, :, ig] = (
                P['d_band_sub'][ic, ip, :, ig]*P['T_ref_h'][ic, ip, :, ig]*3600.0 + kn)/norm

# ==========================================================================
# INTERVALS, THE BLOCK BOOTSTRAP OF FIGURE 5
# ==========================================================================
# The statistics above are ratios of sums over the elements of a region, so
# they are formed again from the sums over blocks, each block entering a draw
# as many times as it was drawn. The fit of a draw starts from the fit of the
# whole region, and is made where the storm added enough energy for the
# efficiency to be read.
SCALARS = ('eta', 'd_sigma2', 's2_ni', 'T_d_h', 'delta_f', 'kappa_ni', 'kappa_sub',
           'eta_model', 'kappa_ni_Ta', 'eta_nofit')
CURVES = ('dR_re', 'eta_run', 'ni_envelope')
CI = {k: np.full(shape + (2,), np.nan) for k in SCALARS}
CI.update({k: np.full(shape + (nl, 2), np.nan) for k in CURVES})
run_ci = {k: np.full((len(CLASSES), len(RUNS), len(RELEASES), len(REGIONS), 2), np.nan)
          for k in ('sigma2', 'T_L_h')}
T_a_ci = lg.interval(T_a_draws, axis=-1)             # (2, class, run, region)
have_blocks = os.path.isfile(BLOCKS)
if not have_blocks:
    print(f'no intervals, {BLOCKS} not found (run fig_05_compute.py first)')
else:
    with xr.open_dataset(BLOCKS) as blk:
        b_r = blk.r_re.values + 1j*blk.r_im.values   # class run release block lag
        b_n = blk.npair.values
        b_band = blk.band_variance.values            # class run release block band
        b_region = blk.block_region.values
        b_bands = [str(b) for b in blk.band.values]
    j_sub, j_ni = b_bands.index('subinertial'), b_bands.index('near-inertial')
    for ig, reg in enumerate(REGIONS):
        idx = np.flatnonzero(b_region == reg)
        C = lg.block_draws(idx.size)
        f = paper.region_f(reg)
        for ic in range(len(CLASSES)):
            for il in range(len(RELEASES)):
                D = {}
                for ir, run in enumerate(RUNS):
                    cov = (C @ b_r[ic, ir, il, idx])/np.maximum(C @ b_n[ic, ir, il, idx], 1.0)
                    s2d = 0.5*cov[:, 0].real
                    kap = 0.5*lg.running_rows(cov.real)
                    kinf = kap[:, in_plateau].mean(axis=1)
                    bd = C @ b_band[ic, ir, il, idx]
                    share = bd/np.maximum(bd[:, :1], 1e-30)
                    D[run] = dict(cov=cov, s2=s2d, kap=kap, kinf=kinf, tl=kinf/s2d,
                                  sub=share[:, j_sub]*s2d, ni=share[:, j_ni]*s2d)
                    run_ci['sigma2'][ic, ir, il, ig] = lg.interval(s2d)
                    run_ci['T_L_h'][ic, ir, il, ig] = lg.interval(kinf/s2d/3600.0)
                for ip, (storm, ref) in enumerate(PAIRS):
                    i = (ic, ip, il, ig)
                    a, b = D[storm], D[ref]
                    ds2 = a['s2'] - b['s2']
                    dcov = a['cov'] - b['cov']
                    CI['d_sigma2'][i] = lg.interval(ds2)
                    CI['dR_re'][i] = lg.interval(dcov.real).T
                    if not np.isfinite(P['eta'][i]):
                        continue
                    with np.errstate(invalid='ignore', divide='ignore'):
                        norm = np.where(ds2 > 0, ds2*b['tl'], np.nan)
                        CI['eta'][i] = lg.interval((a['kinf'] - b['kinf'])/norm)
                        CI['eta_run'][i] = lg.interval(
                            (a['kap'] - b['kap'])/norm[:, None]).T
                        ta = T_a_draws[ic, EULERIAN_RUNS.index(storm), ig]*3600.0
                        kn = kappa_inertial(np.maximum(a['ni'] - b['ni'], 0.0), ta, f)
                        CI['kappa_ni_Ta'][i] = lg.interval(kn)
                        CI['eta_nofit'][i] = lg.interval(
                            ((a['sub'] - b['sub'])*b['tl'] + kn)/norm)
                    if i not in fitted or P['gain'][i] < paper.MIN_ADDED_ENERGY:
                        continue
                    draws = {k: np.full(paper.N_BOOT, np.nan) for k in SCALARS[2:8]}
                    env = np.full((paper.N_BOOT, nl), np.nan)
                    for k in np.flatnonzero(np.isfinite(norm)):
                        p, _ = fit_model(dcov[k], f, start=fitted[i])
                        sub, _ = model_parts(p, f)
                        ksub, kni = model_kappa(p, f)
                        draws['s2_ni'][k], draws['T_d_h'][k] = p[2], p[3]/3600.0
                        draws['delta_f'][k] = p[4]/f
                        draws['kappa_ni'][k] = kni[in_plateau].mean()
                        draws['kappa_sub'][k] = ksub[in_plateau].mean()
                        draws['eta_model'][k] = (draws['kappa_sub'][k]
                                                 + draws['kappa_ni'][k])/norm[k]
                        if p[2] > 0:
                            env[k] = ((dcov[k] - sub)*np.exp(-1j*(f + p[4])*lags_s)
                                      ).real/(2.0*p[2])
                    for k, v in draws.items():
                        CI[k][i] = lg.interval(v)
                    CI['ni_envelope'][i] = lg.interval(env).T
        print(f'{paper.REGION_NAMES[reg]}  intervals from {idx.size} blocks')

# ==========================================================================
# SAVE
# ==========================================================================
d4 = ('eclass', 'pair', 'release', 'region')
out = {k: (d4 if v.ndim == 4 else d4 + ('lag',), v) for k, v in P.items()}
for c in CLASSES:
    for k in ('sigma2', 'T_L_h', 'kappa_inf', 'drift'):
        out[f'{k}_{c}'] = (('run', 'release', 'region'), data[c][k].values)
for k, v in CI.items():
    for j, end in enumerate(('lo', 'hi')):
        out[f'{k}_{end}'] = (d4 if v.ndim == 5 else d4 + ('lag',), v[..., j])
for c_i, c in enumerate(CLASSES):
    for k, v in run_ci.items():
        for j, end in enumerate(('lo', 'hi')):
            out[f'{k}_{c}_{end}'] = (('run', 'release', 'region'), v[c_i, ..., j])
for j, end in enumerate(('lo', 'hi')):
    out[f'E_ni_{end}'] = (('eclass', 'erun', 'region', 'time'), E_ci[..., j])
    out[f'T_a_h_run_{end}'] = (('eclass', 'erun', 'region'), T_a_ci[j])
out['E_ni'] = (('eclass', 'erun', 'region', 'time'), E_ni)
out['E_fit'] = (('eclass', 'erun', 'region', 'time'), E_fit)
out['T_a_h_run'] = (('eclass', 'erun', 'region'), T_a_h)
xr.Dataset(out, coords=dict(eclass=CLASSES, run=RUNS, release=RELEASES,
                            region=REGIONS, lag=lg.LAGS_H, time=t_e,
                            erun=EULERIAN_RUNS,
                            pair=[f'{a} against {b}' for a, b in PAIRS]),
           attrs=dict(decay_release=DECAY_RELEASE, decay_end=str(DECAY_END),
                      intervals=int(have_blocks), n_boot=paper.N_BOOT,
                      block_km=paper.BLOCK_KM)
           ).to_netcdf(OUTDIR + 'fig_03_data.nc')
print('written', OUTDIR + 'fig_03_data.nc')

# ==========================================================================
# REPORT
# ==========================================================================
R = ['FIGURE 3 REPORT', '=' * 78,
     'efficiency  added diffusivity over added energy times the integral time '
     'scale of the reference run, read over the plateau window',
     'model       2 s2_sub exp(-lag/T_s) + 2 s2_ni exp(-lag/T_d) exp(i (f + delta) lag), '
     'fitted to the added autocovariance over all lags',
     'units       energy in 1e-4 m2 s-2, diffusivity in m2 s-1, time in h, delta in f']

R += ['', 'DECAY OF THE WAKE IN THE MODEL FIELDS  near-inertial energy by '
          f'demodulation, peak in {DECAY_RELEASE} and decay time T_a fitted from '
          f'the peak to {DECAY_END}']
for ic, c in enumerate(CLASSES):
    for ir, r in enumerate(EULERIAN_RUNS):
        for ig, reg in enumerate(REGIONS):
            if not np.isfinite(t_peak[ic, ir, ig]):
                continue
            k = int(np.argmin(np.abs(hours - t_peak[ic, ir, ig])))
            if not np.isfinite(T_a_h[ic, ir, ig]):
                R.append('   %-4s %-5s %-15s peak %6.1f on %s  no decay fitted'
                         % (c, r, paper.REGION_NAMES[reg], 1e4*E_ni[ic, ir, ig, k],
                            str(t_e[k])[:13]))
                continue
            R.append('   %-4s %-5s %-15s peak %6.1f on %s  T_a %6.1f [%.1f, %.1f] h '
                     '(%.1f inertial periods)'
                     % (c, r, paper.REGION_NAMES[reg], 1e4*E_ni[ic, ir, ig, k],
                        str(t_e[k])[:13], T_a_h[ic, ir, ig], T_a_ci[0, ic, ir, ig],
                        T_a_ci[1, ic, ir, ig],
                        T_a_h[ic, ir, ig]*paper.region_f(reg)*3600/(2*np.pi)))

for ic, c in enumerate(CLASSES):
    for ip, (storm, ref) in enumerate(PAIRS):
        R += ['', '#' * 78, f'CLASS {c}  {storm} against {ref}', '#' * 78,
              '   release region          gain   eta  | s2_sub   T_s  s2_ni   T_d  '
              'delta  expl misfit | k_sub  k_ni  eta_model |  T_a  k_ni(T_a) '
              'eta_nofit']
        for il, rel in enumerate(RELEASES):
            for ig, reg in enumerate(REGIONS):
                i = (ic, ip, il, ig)
                if not np.isfinite(P['s2_sub'][i]):
                    continue
                flag = ' ' if P['gain'][i] >= paper.MIN_ADDED_ENERGY else '<'
                R.append('   %s %-15s %s%5.2f %+6.2f | %+6.1f %5.0f %6.1f %5.0f %+6.3f '
                         '%5.2f %5.2f | %+6.0f %+5.1f %+8.2f | %5.0f %7.1f %+8.2f'
                         % (rel, paper.REGION_NAMES[reg], flag, P['gain'][i],
                            P['eta'][i], 1e4*P['s2_sub'][i], P['T_s_h'][i],
                            1e4*P['s2_ni'][i], P['T_d_h'][i], P['delta_f'][i],
                            P['explained'][i], P['misfit'][i], P['kappa_sub'][i],
                            P['kappa_ni'][i], P['eta_model'][i], P['T_a_h'][i],
                            P['kappa_ni_Ta'][i], P['eta_nofit'][i]))
        R.append('   < the energy rose by less than %.0f %%, the efficiency is a '
                 'ratio of small numbers' % (100*paper.MIN_ADDED_ENERGY))


def cell(name, i, scale=1.0, fmt='%.2f'):
    """Value and interval of a number of one case."""
    if not np.isfinite(P[name][i]):
        return 'not formed'
    return (fmt + ' [' + fmt + ', ' + fmt + ']') % (
        scale*P[name][i], scale*CI[name][i][0], scale*CI[name][i][1])


if have_blocks:
    R += ['', '#' * 78, 'INTERVALS  block bootstrap of Figure 5 '
          f'({paper.N_BOOT} draws of blocks of {paper.BLOCK_KM:.0f} km, the same in '
          'the storm run and in its reference run), where the energy rose by at '
          f'least {100*paper.MIN_ADDED_ENERGY:.0f} %', '#' * 78]
    for ic, c in enumerate(CLASSES):
        for ip, (storm, ref) in enumerate(PAIRS):
            for il, rel in enumerate(RELEASES):
                for ig, reg in enumerate(REGIONS):
                    i = (ic, ip, il, ig)
                    if not (np.isfinite(P['eta'][i])
                            and P['gain'][i] >= paper.MIN_ADDED_ENERGY):
                        continue
                    R += ['   %s  %s against %s  %s  %s'
                          % (c, storm, ref, rel, paper.REGION_NAMES[reg]),
                          '      efficiency            simulated ' + cell('eta', i)
                          + '   model ' + cell('eta_model', i)
                          + '   without a fit ' + cell('eta_nofit', i),
                          '      inertial rotation     energy ' + cell('s2_ni', i, 1e4, '%.0f')
                          + '   T_d ' + cell('T_d_h', i, 1.0, '%.0f') + ' h   delta '
                          + cell('delta_f', i, 1.0, '%+.3f') + ' f',
                          '      its diffusivity       fitted ' + cell('kappa_ni', i, 1.0, '%.1f')
                          + '   with T_a ' + cell('kappa_ni_Ta', i, 1.0, '%.1f') + ' m2 s-1']

with open(OUTDIR + 'fig_03_report.txt', 'w') as fh:
    fh.write('\n'.join(R) + '\n')
print()
print('\n'.join(R))

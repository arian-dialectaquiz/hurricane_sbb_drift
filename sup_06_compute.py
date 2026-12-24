"""
sup_06_compute.py
=================
Figure S6 of the Supplementary Material, the stratification of the four runs
at the start of each release.

    nohup python -u sup_06_compute.py > sup_06_compute.log 2>&1 &

It reads the potential temperature and the salinity of the four runs at the
region points of Figure 1 (every SPEC_STRIDE th grid point of the four
regions), over the first day of each release, and forms at every point

  the potential density, from the equation of state of seawater at
  atmospheric pressure (Millero and Poisson 1981), so that no compression
  enters the stratification

  the squared buoyancy frequency N2 between each pair of levels, set on a
  regular depth axis

  the depth of the mixed layer, where the potential density first exceeds its
  value at 10 m by 0.03 kg m-3 (de Boyer Montegut et al. 2004)

  the first baroclinic deformation radius, from the WKB phase speed, the
  integral of N over the water column divided by pi, over the local inertial
  frequency (Chelton et al. 1998)

The profiles are averaged over the records of the first day, which removes
most of the heave of the internal tide and of the inertial rotation, and then
over the points of each region. The interval of a regional mean is that of a
bootstrap over blocks of 30 km of the points (the blocks and the number of
draws of Figure 5), the same draws in the four runs.

Outputs, in sup_06_out

  sup_06_data.nc      mean profiles with intervals, mixed layer depth, radius
  sup_06_report.txt   the numbers the text quotes

Author: Arian Dialectaquiz
"""

import os
import time as clock

import numpy as np
import xarray as xr

import paper
import eulerian
import lagrangian as lg

# ==========================================================================
# SETTINGS
# ==========================================================================
OUTDIR = './sup_06_out/'
os.makedirs(OUTDIR, exist_ok=True)
POINTS = './fig_01_out/fig_01_surface_velocity.nc'     # the region points

RUNS = paper.RUNS
RELEASES = list(paper.RELEASES)
REGIONS = lg.REGIONS
HOURS = (0, 6, 12, 18, 24)                 # records read, hours from the release
DEPTHS = np.arange(2.5, 400.1, 2.5)        # depth axis of the profiles (m)
MLD_REFERENCE = 10.0                       # m
MLD_STEP = 0.03                            # kg m-3
GRAV, RHO0 = 9.81, 1025.0


def potential_density(theta, salt):
    """Density anomaly (kg m-3) of seawater at atmospheric pressure, from its
    potential temperature (deg C) and practical salinity (Millero and Poisson
    1981)."""
    t, s = np.asarray(theta, dtype=float), np.asarray(salt, dtype=float)
    pure = (999.842594 + 6.793952e-2*t - 9.095290e-3*t**2 + 1.001685e-4*t**3
            - 1.120083e-6*t**4 + 6.536332e-9*t**5)
    a = (0.824493 - 4.0899e-3*t + 7.6438e-5*t**2 - 8.2467e-7*t**3
         + 5.3875e-9*t**4)
    b = -5.72466e-3 + 1.0227e-4*t - 1.6546e-6*t**2
    return pure + a*s + b*s**1.5 + 4.8314e-4*s**2 - 1000.0


check = float(potential_density(5.0, 35.0))            # 27.67547 kg m-3
if abs(check - 27.67547) > 1e-4:
    raise SystemExit(f'equation of state check failed, {check}')

# ==========================================================================
# POINTS, LEVELS AND BLOCKS
# ==========================================================================
with xr.open_dataset(POINTS) as dv:
    pt_eta, pt_xi = dv.eta.values.astype(int), dv.xi.values.astype(int)
    pt_reg, pt_lat, pt_h = dv.region.values.astype(int), dv.lat.values, dv.h.values
    px, py = lg.box_xy(dv.lon.values, dv.lat.values)
npts = pt_eta.size
pt_block = (np.floor(px/paper.BLOCK_KM).astype(np.int64)*10**4 +
            np.floor(py/paper.BLOCK_KM).astype(np.int64))
pt_f = 2.0*paper.OMEGA_EARTH*np.abs(np.sin(np.radians(pt_lat)))
e0, e1, x0, x1 = pt_eta.min(), pt_eta.max() + 1, pt_xi.min(), pt_xi.max() + 1
print(f'{npts} region points, records at {HOURS} h from each release')

arcs, cks, _ = eulerian.clocks(RUNS, verbose=False)
for r in RUNS:
    absent = [v for v in ('temp', 'salt') if v not in arcs[r].common_vars]
    if absent:
        raise SystemExit(f'{r}, not in every file of the archive, ' + ', '.join(absent))


def read_profiles(arc, ds, name, pos):
    """A field on rho points and levels at the region points, for one archive
    position. Returns an array (level, point)."""
    d = ds[name].dims
    blk = ds[name].isel({eulerian._tname(arc): [int(pos)], d[-2]: slice(e0, e1),
                         d[-1]: slice(x0, x1)}).values[0]
    return blk[:, pt_eta - e0, pt_xi - x0]


# ==========================================================================
# PROFILES AT EVERY POINT, MEAN OVER THE FIRST DAY OF EACH RELEASE
# ==========================================================================
shape = (len(RUNS), len(RELEASES), npts)
SIG = np.full(shape + (DEPTHS.size,), np.nan, dtype='float32')     # sigma theta
N2 = np.full(shape + (DEPTHS.size,), np.nan, dtype='float32')
MLD = np.full(shape, np.nan)
RD = np.full(shape, np.nan)                                        # km

for ir, run in enumerate(RUNS):
    ck = cks[run]
    ds_r = arcs[run].open_dataset(variables=['temp', 'salt'])
    z = eulerian.sigma_depths(ds_r, pt_h)              # (level, point), negative
    depth = -z
    for il, rel in enumerate(RELEASES):
        t0 = clock.time()
        sig = np.zeros(z.shape)
        for hh in HOURS:
            t = paper.RELEASES[rel] + np.timedelta64(hh, 'h')
            k = int(np.argmin(np.abs(ck['time'] - t)))
            if abs((ck['time'][k] - t)/np.timedelta64(1, 'h')) > 1.0:
                raise SystemExit(f'{run} holds no record within an hour of {t}')
            sig += potential_density(read_profiles(arcs[run], ds_r, 'temp', ck['pos'][k]),
                                     read_profiles(arcs[run], ds_r, 'salt', ck['pos'][k]))
        sig /= len(HOURS)
        for j in range(npts):
            s, d = sig[:, j], depth[:, j]              # from the bottom upwards
            good = np.isfinite(s) & (np.abs(s) < 100.0)
            if good.sum() < 3:
                continue
            s, d = s[good][::-1], d[good][::-1]        # from the surface downwards
            n2 = (GRAV/RHO0)*np.diff(s)/np.diff(d)
            dm = 0.5*(d[1:] + d[:-1])
            SIG[ir, il, j] = np.interp(DEPTHS, d, s, left=np.nan, right=np.nan)
            N2[ir, il, j] = np.interp(DEPTHS, dm, n2, left=np.nan, right=np.nan)
            c1 = np.sum(np.sqrt(np.maximum(n2, 0.0))*np.diff(d))/np.pi   # m s-1
            RD[ir, il, j] = c1/pt_f[j]/1000.0
            if d[0] < MLD_REFERENCE < d[-1]:
                ref = np.interp(MLD_REFERENCE, d, s)
                below = np.flatnonzero((d > MLD_REFERENCE) & (s > ref + MLD_STEP))
                if below.size:
                    i = below[0]
                    MLD[ir, il, j] = np.interp(ref + MLD_STEP, [s[i - 1], s[i]],
                                               [d[i - 1], d[i]])
                else:
                    MLD[ir, il, j] = d[-1]             # mixed to the last level
        print(f'{run} {rel}  {len(HOURS)} records, {clock.time() - t0:.0f} s')
    ds_r.close()

# ==========================================================================
# REGIONAL MEANS WITH THE INTERVAL OVER BLOCKS OF POINTS
# ==========================================================================
dims = (len(RUNS), len(RELEASES), len(REGIONS))
sig_m = np.full(dims + (DEPTHS.size, 3), np.nan)
n2_m = np.full(dims + (DEPTHS.size, 3), np.nan)
share = np.full((len(REGIONS), DEPTHS.size), np.nan)   # points that reach a depth
mld_m = np.full(dims + (3,), np.nan)
rd_q = np.full(dims + (3,), np.nan)                    # quartiles of the radius
n_points = np.zeros(len(REGIONS), dtype=int)


def mean_of(C, sums, counts):
    with np.errstate(invalid='ignore', divide='ignore'):
        return (C @ sums)/(C @ counts)


for ig, reg in enumerate(REGIONS):
    sel = pt_reg == reg
    n_points[ig] = int(sel.sum())
    if n_points[ig] < 3:
        continue
    _, inv = np.unique(pt_block[sel], return_inverse=True)
    M = np.zeros((int(inv.max()) + 1, n_points[ig]))
    M[inv, np.arange(n_points[ig])] = 1.0              # block by point
    C = lg.block_draws(M.shape[0])
    one = np.ones((1, M.shape[0]))
    share[ig] = np.isfinite(N2[0, 0, sel]).mean(axis=0)
    for ir in range(len(RUNS)):
        for il in range(len(RELEASES)):
            for field, out in ((SIG, sig_m), (N2, n2_m)):
                v = field[ir, il, sel].astype(float)
                ok = np.isfinite(v)
                sums, cnts = M @ np.where(ok, v, 0.0), M @ ok.astype(float)
                lo, hi = lg.interval(mean_of(C, sums, cnts))
                out[ir, il, ig] = np.stack([mean_of(one, sums, cnts)[0], lo, hi], axis=-1)
            v = MLD[ir, il, sel]
            ok = np.isfinite(v)
            sums, cnts = M @ np.where(ok, v, 0.0), M @ ok.astype(float)
            lo, hi = lg.interval(mean_of(C, sums, cnts))
            mld_m[ir, il, ig] = mean_of(one, sums, cnts)[0], lo, hi
            v = RD[ir, il, sel]
            if np.isfinite(v).any():
                rd_q[ir, il, ig] = np.nanpercentile(v, [25, 50, 75])

# ==========================================================================
# SAVE
# ==========================================================================
d3 = ('run', 'release', 'region')
xr.Dataset(
    data_vars=dict(
        sigma_theta=(d3 + ('depth', 'stat'), sig_m),
        N2=(d3 + ('depth', 'stat'), n2_m),
        share=(('region', 'depth'), share),
        mixed_layer_depth=(d3 + ('stat',), mld_m),
        deformation_radius_km=(d3 + ('quartile',), rd_q),
        n_points=(('region',), n_points)),
    coords=dict(run=RUNS, release=RELEASES, region=REGIONS, depth=DEPTHS,
                stat=['value', 'low', 'high'], quartile=[25, 50, 75]),
    attrs=dict(hours=str(HOURS), block_km=paper.BLOCK_KM, n_boot=paper.N_BOOT,
               interval=str(paper.INTERVAL), mld_step=MLD_STEP,
               mld_reference=MLD_REFERENCE)
).to_netcdf(OUTDIR + 'sup_06_data.nc')
print('written', OUTDIR + 'sup_06_data.nc')

# ==========================================================================
# REPORT
# ==========================================================================
LAYERS = [(0, 25), (25, 50), (50, 100)]    # layers of the report (m)
R = ['FIGURE S6 REPORT', '=' * 78,
     f'potential density of the four runs at the region points, mean of the '
     f'records at {HOURS} h from each release',
     f'interval    bootstrap over blocks of {paper.BLOCK_KM:.0f} km of the points, '
     f'{paper.N_BOOT} draws, the same in the four runs',
     'points  ' + ', '.join(f'{paper.REGION_NAMES[m]} {n}'
                            for m, n in zip(REGIONS, n_points))]
for ig, reg in enumerate(REGIONS):
    R += ['', '#' * 78, paper.REGION_NAMES[reg], '#' * 78,
          f'   mixed layer depth (m), {MLD_STEP} kg m-3 above the density at '
          f'{MLD_REFERENCE:.0f} m']
    for il, rel in enumerate(RELEASES):
        R.append('      %s  ' % rel + '   '.join(
            '%s %.1f [%.1f, %.1f]' % (run, *mld_m[ir, il, ig])
            for ir, run in enumerate(RUNS)))
    for a, b in LAYERS:
        w = (DEPTHS > a) & (DEPTHS <= b)
        R.append(f'   N2 between {a} and {b} m (1e-4 s-2)')
        for il, rel in enumerate(RELEASES):
            R.append('      %s  ' % rel + '   '.join(
                '%s %.2f' % (run, 1e4*np.nanmean(n2_m[ir, il, ig, w, 0]))
                for ir, run in enumerate(RUNS)))
    R.append('   first baroclinic deformation radius (km), median and quartiles')
    for il, rel in enumerate(RELEASES):
        R.append('      %s  ' % rel + '   '.join(
            '%s %.1f (%.1f, %.1f)' % (run, rd_q[ir, il, ig, 1], rd_q[ir, il, ig, 0],
                                      rd_q[ir, il, ig, 2])
            for ir, run in enumerate(RUNS)))

slope = np.isin(pt_reg, [m for m in REGIONS if paper.REGIONS[m]['depth'][0] >= 100.0])
if slope.any():
    v = RD[RUNS.index('BACK'), 0, slope]
    R += ['', 'deformation radius of the background run at the start of '
              f'{RELEASES[0]} over the two slopes, km  p25 %.1f, median %.1f, '
              'p75 %.1f' % tuple(np.nanpercentile(v, [25, 50, 75])),
          'formed from the potential density, to set beside the value of the '
          'Figure 1 report, which used the density variable of the model']

with open(OUTDIR + 'sup_06_report.txt', 'w') as fh:
    fh.write('\n'.join(R) + '\n')
print()
print('\n'.join(R))

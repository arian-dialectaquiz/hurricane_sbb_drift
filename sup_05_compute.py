"""
sup_05_compute.py
=================
Figure S5 of the Supplementary Material, the pattern correlation of the
subinertial surface velocity between the runs, which says whether two runs
hold the same eddies at a given time.

    python sup_05_compute.py            # a few seconds, no archive is read

It reads the hourly surface velocity of the four runs at the region points,
saved by fig_01_compute.py. The velocity of every point is averaged over 25 h,
which removes the tide and the inertial rotation, and the mean of the region
at each time is removed, so what is left is the pattern of the eddies. For
two runs a and b the correlation of the two patterns is the magnitude of

    sum( conj(a') b' ) / sqrt( sum|a'|^2 sum|b'|^2 )

over the points of the region, and the ratio of the rms speeds is
sqrt( sum|b'|^2 / sum|a'|^2 ). Both are formed at every hour. A correlation
near one means that the two runs hold the same eddies in the same places, so
their difference is the response of the same water to the agent that
separates them.

The interval is that of a bootstrap over blocks of 30 km of the region points
(the blocks and the number of draws of Figure 5), the same draws at every
time and for every pair.

Outputs, in sup_05_out

  sup_05_data.nc      correlation and ratio of the rms speeds, with intervals
  sup_05_report.txt   means over each release

Author: Arian Dialectaquiz
"""

import os

import numpy as np
import xarray as xr

import paper
import lagrangian as lg

# ==========================================================================
# SETTINGS
# ==========================================================================
OUTDIR = './sup_05_out/'
os.makedirs(OUTDIR, exist_ok=True)
SURFACE_VELOCITY = './fig_01_out/fig_01_surface_velocity.nc'

MEAN_HOURS = 25                            # running mean that leaves the eddies
PAIRS = [('BACK', 'WIND'), ('TIDE', 'FULL'),       # runs that differ by the storm
         ('BACK', 'TIDE'), ('WIND', 'FULL')]       # runs that differ by the tide
REGIONS = lg.REGIONS
RELEASES = list(paper.RELEASES)

# ==========================================================================
# SUBINERTIAL VELOCITY AT THE REGION POINTS
# ==========================================================================
with xr.open_dataset(SURFACE_VELOCITY) as dv:
    t_e = dv.time.values.astype('datetime64[s]')
    pt_reg = dv.region.values.astype(int)
    px, py = lg.box_xy(dv.lon.values, dv.lat.values)
    vel = {r: dv[f'u_{r}'].values + 1j*dv[f'v_{r}'].values for r in paper.RUNS}

half = MEAN_HOURS//2
box = np.ones(MEAN_HOURS)/MEAN_HOURS
keep = slice(half, t_e.size - half)                # hours with a whole window
time = t_e[keep]
slow = {r: np.stack([np.convolve(vel[r][:, j], box, mode='same')
                     for j in range(vel[r].shape[1])], axis=1)[keep]
        for r in paper.RUNS}
pt_block = (np.floor(px/paper.BLOCK_KM).astype(np.int64)*10**4 +
            np.floor(py/paper.BLOCK_KM).astype(np.int64))
print(f'{pt_reg.size} region points, {time.size} hours from {time[0]} to {time[-1]}')


# ==========================================================================
# CORRELATION OF THE PATTERNS, WITH THE INTERVAL OVER BLOCKS OF POINTS
# ==========================================================================
def pattern(C, s):
    """Correlation and ratio of the rms speeds for the block weights C
    (draw, block) and the sums over blocks s (block, time)."""
    n = C @ s['n']
    ab = C @ s['ab'] - np.conj(C @ s['a'])*(C @ s['b'])/n
    aa = C @ s['aa'] - np.abs(C @ s['a'])**2/n
    bb = C @ s['bb'] - np.abs(C @ s['b'])**2/n
    return np.abs(ab)/np.sqrt(aa*bb), np.sqrt(bb/aa)


shape = (len(PAIRS), len(REGIONS))
corr = np.full(shape + (time.size, 3), np.nan)
amp = np.full(shape + (time.size, 3), np.nan)
by_release = np.full(shape + (len(RELEASES), 2, 3), np.nan)
n_points = np.zeros(len(REGIONS), dtype=int)
n_blocks = np.zeros(len(REGIONS), dtype=int)

for ig, reg in enumerate(REGIONS):
    sel = pt_reg == reg
    n_points[ig] = int(sel.sum())
    if n_points[ig] < 3:
        continue
    _, inv = np.unique(pt_block[sel], return_inverse=True)
    nb = int(inv.max()) + 1
    n_blocks[ig] = nb
    M = np.zeros((nb, n_points[ig]))
    M[inv, np.arange(n_points[ig])] = 1.0          # block by point
    C = lg.block_draws(nb)
    one = np.ones((1, nb))
    for ip, (ra, rb) in enumerate(PAIRS):
        a, b = slow[ra][:, sel].T, slow[rb][:, sel].T          # point by time
        s = dict(n=M @ np.ones_like(a.real), a=M @ a, b=M @ b,
                 ab=M @ (np.conj(a)*b), aa=M @ np.abs(a)**2, bb=M @ np.abs(b)**2)
        (c0, r0), (cd, rd) = pattern(one, s), pattern(C, s)
        for out, p0, pd in ((corr, c0, cd), (amp, r0, rd)):
            lo, hi = lg.interval(pd)
            out[ip, ig] = np.stack([p0[0], lo, hi], axis=-1)
        for il, rel in enumerate(RELEASES):
            w = (time >= paper.RELEASES[rel]) & (time < paper.RELEASE_END[rel])
            for j, (p0, pd) in enumerate(((c0, cd), (r0, rd))):
                lo, hi = lg.interval(pd[:, w].mean(axis=1))
                by_release[ip, ig, il, j] = p0[0, w].mean(), lo, hi

# ==========================================================================
# SAVE
# ==========================================================================
pair_names = [f'{a} and {b}' for a, b in PAIRS]
xr.Dataset(
    data_vars=dict(
        correlation=(('pair', 'region', 'time', 'stat'), corr),
        speed_ratio=(('pair', 'region', 'time', 'stat'), amp),
        by_release=(('pair', 'region', 'release', 'measure', 'stat'), by_release),
        n_points=(('region',), n_points), n_blocks=(('region',), n_blocks)),
    coords=dict(pair=pair_names, region=REGIONS, time=time, release=RELEASES,
                stat=['value', 'low', 'high'],
                measure=['correlation', 'speed ratio']),
    attrs=dict(mean_hours=MEAN_HOURS, block_km=paper.BLOCK_KM,
               n_boot=paper.N_BOOT, interval=str(paper.INTERVAL))
).to_netcdf(OUTDIR + 'sup_05_data.nc')
print('written', OUTDIR + 'sup_05_data.nc')

# ==========================================================================
# REPORT
# ==========================================================================
R = ['FIGURE S5 REPORT', '=' * 78,
     f'subinertial surface velocity ({MEAN_HOURS} h mean, mean of the region '
     'removed) at the region points',
     'correlation of the patterns of two runs, and in parentheses the rms '
     'speed of the second run over that of the first, mean over each release',
     f'interval    bootstrap over blocks of {paper.BLOCK_KM:.0f} km of the region '
     f'points, {paper.N_BOOT} draws',
     'points and blocks  ' + ', '.join(
         f'{paper.REGION_NAMES[m]} {n} and {b}'
         for m, n, b in zip(REGIONS, n_points, n_blocks))]
for ip, name in enumerate(pair_names):
    R += ['', f'   {name}']
    for ig, reg in enumerate(REGIONS):
        v = by_release[ip, ig]
        R.append('      %-15s ' % paper.REGION_NAMES[reg] + '   '.join(
            '%s %.2f [%.2f, %.2f] (%.2f)' % (rel, *v[il, 0], v[il, 1, 0])
            for il, rel in enumerate(RELEASES)))

with open(OUTDIR + 'sup_05_report.txt', 'w') as fh:
    fh.write('\n'.join(R) + '\n')
print()
print('\n'.join(R))

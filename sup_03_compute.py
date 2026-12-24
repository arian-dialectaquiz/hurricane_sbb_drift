"""
sup_03_compute.py
=================
Figure S3 of the Supplementary Material, how far the residual velocity is from
stationary through each release, and the spreading of the elements read with
no assumption on it.

    nohup python -u sup_03_compute.py > sup_03_compute.log 2>&1 &

The running eddy diffusivity of Figure 2 is half the integral of the
autocovariance of the residual velocity, in which every pair of samples of a
record enters whatever its start time. Its plateau is therefore the mean,
over the nine days of a release, of the rate at which the elements spread
(Taylor 1921). The storm crosses the second release, where the kinetic energy
of the residual velocity changes by an order of magnitude within a day, so
the spreading itself is formed here beside that mean. The residual velocity
of every element is integrated from the release into a displacement X, and
the variance of that displacement, <|X|^2>/2 for the mean of the two
components, is followed through the nine days. It holds no average over the
start time and no choice of lag, and its growth rate is twice the eddy
diffusivity once the elements have lost the memory of their velocity.

For every member (lagrangian.py, the residual of Figure 2) it keeps, summed
over blocks of release position of 30 km,

  the kinetic energy of the residual velocity at every time of the release
  the squared displacement by the residual velocity since the release
  the lagged products of the running eddy diffusivity

and forms each curve and number with the interval of the block bootstrap of
Figure 5 (the same draws in the four runs, so the ratio of two runs is
paired).

Outputs, in sup_03_out

  sup_03_data.nc      curves, numbers and intervals
  sup_03_report.txt   the numbers the text quotes

Author: Arian Dialectaquiz
"""

import os
import time as clock

import numpy as np
import xarray as xr
from scipy.sparse import csr_matrix

import paper
import lagrangian as lg
from paper import config

# ==========================================================================
# SETTINGS
# ==========================================================================
OUTDIR = './sup_03_out/'
os.makedirs(OUTDIR, exist_ok=True)

CLASSES = paper.CLASSES
RUNS = paper.RUNS
RELEASES = list(paper.RELEASES)
REGIONS = lg.REGIONS
THIRDS_DAYS = [(0, 3), (3, 6), (6, 9)]     # parts of the release in the report
FIT_DAYS = (3.0, float(config.RELEASE_DAYS))   # the growth rate is fitted here
PAIRS = [('WIND', 'BACK'), ('FULL', 'TIDE'),   # storm run over its reference
         ('TIDE', 'BACK'), ('FULL', 'WIND')]   # run with the tide over without

nl, nt = lg.N_LAG + 1, config.n_output_steps()
t_days = np.arange(nt)*lg.DT_H/24.0
in_plateau = (lg.LAGS_H >= paper.PLATEAU_H[0]) & (lg.LAGS_H <= paper.PLATEAU_H[1])
in_fit = (t_days >= FIT_DAYS[0]) & (t_days <= FIT_DAYS[1])

# ==========================================================================
# SUMS OVER BLOCKS OF RELEASE POSITION, FOR THE 24 MEMBERS
# ==========================================================================
sd = lg.seeds()
block_of, block_region = lg.block_index(sd)
nb_all = block_region.size
shape = (len(CLASSES), len(RUNS), len(RELEASES), nb_all)
B = dict(r=np.zeros(shape + (nl,)), n=np.zeros(shape + (nl,)),    # lagged products
         d=np.zeros(shape + (nt,)), m=np.zeros(shape + (nt,)),    # displacement
         e=np.zeros(shape + (nt,)), u=np.zeros(shape + (nt,)))    # energy

for ic, eclass in enumerate(CLASSES):
    for il, rel in enumerate(RELEASES):
        for ir, run in enumerate(RUNS):
            path = config.member_path(run, rel, eclass)
            if not os.path.isfile(path):
                raise SystemExit(f'missing member {path}')
            t0 = clock.time()
            m = lg.load_member(run, rel, eclass)
            res, used, _ = lg.residual(m)
            si = m['seed_index']
            A = csr_matrix((np.ones(si.size), (block_of[si], np.arange(si.size))),
                           shape=(nb_all, si.size))
            r, npair = lg.lagged_each(res, used)

            # displacement by the residual velocity since the release, by the
            # trapezoidal rule, over the unbroken part of every record
            whole = np.minimum.accumulate(used, axis=1)
            X = (np.cumsum(res, axis=1, dtype='complex128') - 0.5*res
                 - 0.5*res[:, :1])*lg.DT_S
            i = (ic, ir, il)
            B['r'][i], B['n'][i] = A @ r.real.astype(float), A @ npair.astype(float)
            B['d'][i] = A @ np.where(whole, 0.5*np.abs(X)**2, 0.0)
            B['m'][i] = A @ whole.astype(float)
            B['e'][i] = A @ (0.5*np.abs(res)**2).astype(float)
            B['u'][i] = A @ used.astype(float)
            print(f'{eclass} {rel} {run}  {si.size} elements, {clock.time() - t0:.0f} s')


# ==========================================================================
# CURVES AND NUMBERS WITH THE INTERVAL OF THE BLOCK BOOTSTRAP
# ==========================================================================
def three(point, draws):
    """Value and the two ends of its interval, along a new last axis."""
    lo, hi = lg.interval(draws)
    return np.stack([point, lo, hi], axis=-1)


def formed(C, s):
    """For the block weights C (draw, block), the energy through the release,
    the variance of the displacement, its growth rate over FIT_DAYS as a
    diffusivity and the plateau of the running eddy diffusivity."""
    energy = (C @ s['e'])/np.maximum(C @ s['u'], 1.0)
    disp = (C @ s['d'])/np.maximum(C @ s['m'], 1.0)               # m2
    slope = np.polyfit(t_days[in_fit]*86400.0, disp[:, in_fit].T, 1)[0]
    cov = (C @ s['r'])/np.maximum(C @ s['n'], 1.0)
    k_run = 0.5*lg.running_rows(cov)[:, in_plateau].mean(axis=1)
    return energy, disp, 0.5*slope, k_run


dims = (len(CLASSES), len(RUNS), len(RELEASES), len(REGIONS))
E_t = np.full(dims + (nt, 3), np.nan)
D_t = np.full(dims + (nt, 3), np.nan)
numbers = np.full(dims + (4, 3), np.nan)   # see the coordinate below
thirds = np.full(dims + (len(THIRDS_DAYS), 3), np.nan)
ratio = np.full((len(CLASSES), len(PAIRS), len(RELEASES), len(REGIONS), 2, 3), np.nan)
still = np.full(dims, np.nan)              # share of the elements followed to the end
n_blocks = np.zeros(len(REGIONS), dtype=int)

for ig, reg in enumerate(REGIONS):
    idx = np.flatnonzero(block_region == reg)
    n_blocks[ig] = idx.size
    C = lg.block_draws(idx.size)
    one = np.ones((1, idx.size))
    for ic in range(len(CLASSES)):
        for il in range(len(RELEASES)):
            keep = {}
            for ir, run in enumerate(RUNS):
                s = {k: v[ic, ir, il][idx] for k, v in B.items()}
                (e0, d0, g0, k0), (e1, d1, g1, k1) = formed(one, s), formed(C, s)
                i = (ic, ir, il, ig)
                E_t[i], D_t[i] = three(e0[0], e1), three(d0[0], d1)
                numbers[i] = np.stack([three(d0[0, -1], d1[:, -1]), three(g0[0], g1),
                                       three(k0[0], k1), three(g0[0]/k0[0], g1/k1)])
                for j, (a, b) in enumerate(THIRDS_DAYS):
                    w = (t_days >= a) & (t_days < b)
                    thirds[i + (j,)] = three(e0[0, w].mean(), e1[:, w].mean(axis=1))
                still[i] = s['m'][:, -1].sum()/max(s['m'][:, 0].sum(), 1.0)
                keep[run] = (d0[0, -1], d1[:, -1], k0[0], k1)
            for ip, (a, b) in enumerate(PAIRS):
                ratio[ic, ip, il, ig, 0] = three(keep[a][0]/keep[b][0],
                                                 keep[a][1]/keep[b][1])
                ratio[ic, ip, il, ig, 1] = three(keep[a][2]/keep[b][2],
                                                 keep[a][3]/keep[b][3])
print(f'bootstrap of {paper.N_BOOT} draws formed')

# ==========================================================================
# SAVE
# ==========================================================================
d4 = ('eclass', 'run', 'release', 'region')
xr.Dataset(
    data_vars=dict(
        energy=(d4 + ('day', 'stat'), E_t),
        displacement_variance=(d4 + ('day', 'stat'), D_t),
        numbers=(d4 + ('number', 'stat'), numbers),
        thirds=(d4 + ('third', 'stat'), thirds),
        ratio=(('eclass', 'pair', 'release', 'region', 'of', 'stat'), ratio),
        followed=(d4, still),
        n_blocks=(('region',), n_blocks)),
    coords=dict(eclass=CLASSES, run=RUNS, release=RELEASES, region=REGIONS,
                day=t_days, stat=['value', 'low', 'high'],
                number=['displacement variance at the end (m2)',
                        'half its growth rate (m2 s-1)',
                        'running eddy diffusivity (m2 s-1)',
                        'the second over the third'],
                third=[f'days {a} to {b}' for a, b in THIRDS_DAYS],
                pair=[f'{a} over {b}' for a, b in PAIRS],
                of=['displacement variance at the end', 'running eddy diffusivity']),
    attrs=dict(block_km=paper.BLOCK_KM, n_boot=paper.N_BOOT,
               interval=str(paper.INTERVAL), fit_days=str(FIT_DAYS))
).to_netcdf(OUTDIR + 'sup_03_data.nc')
print('written', OUTDIR + 'sup_03_data.nc')


# ==========================================================================
# REPORT
# ==========================================================================
def cell(v, scale=1.0, fmt='%.0f'):
    return (fmt + ' [' + fmt + ', ' + fmt + ']') % tuple(scale*np.asarray(v))


R = ['FIGURE S3 REPORT', '=' * 78,
     'energy      kinetic energy of the residual velocity over the elements of '
     'a region at every time of the release',
     'spreading   variance of the displacement X by the residual velocity since '
     'the release, mean of the two components',
     f'growth      half the slope of that variance over days {FIT_DAYS[0]:g} to '
     f'{FIT_DAYS[1]:g}, set beside the plateau of the running eddy diffusivity',
     f'interval    block bootstrap of Figure 5, {paper.N_BOOT} draws of blocks of '
     f'{paper.BLOCK_KM:.0f} km, the same in the four runs',
     'a star where the interval of a ratio leaves out one']
for ic, c in enumerate(CLASSES):
    for ig, reg in enumerate(REGIONS):
        R += ['', '#' * 78, f'{c}  {paper.REGION_NAMES[reg]}', '#' * 78,
              '   eddy kinetic energy in the three parts of the release '
              '(1e-4 m2 s-2), the largest over the smallest and the largest '
              'value of the release over its median']
        for il, rel in enumerate(RELEASES):
            for ir, run in enumerate(RUNS):
                t3, e = thirds[ic, ir, il, ig], E_t[ic, ir, il, ig, :, 0]
                R.append('      %s %-5s ' % (rel, run)
                         + '   '.join(cell(t3[j], 1e4) for j in range(len(THIRDS_DAYS)))
                         + '   x%.2f   x%.1f' % (t3[:, 0].max()/t3[:, 0].min(),
                                                 np.nanmax(e)/np.nanmedian(e)))
        R.append('   variance of the displacement after %g days (km2), half its '
                 'growth rate and the running eddy diffusivity (m2 s-1), the '
                 'second over the third, elements followed to the end (%%)'
                 % FIT_DAYS[1])
        for il, rel in enumerate(RELEASES):
            for ir, run in enumerate(RUNS):
                v = numbers[ic, ir, il, ig]
                star = '*' if (v[3, 1] > 1) or (v[3, 2] < 1) else ' '
                R.append('      %s %-5s %-20s %-20s %-20s %s%s  %3.0f'
                         % (rel, run, cell(v[0], 1e-6), cell(v[1]), cell(v[2]),
                            cell(v[3], 1.0, '%.2f'), star,
                            100*still[ic, ir, il, ig]))
        R.append('   one run over another, variance of the displacement after '
                 '%g days and running eddy diffusivity' % FIT_DAYS[1])
        for ip, (a, b) in enumerate(PAIRS):
            for il, rel in enumerate(RELEASES):
                v = ratio[ic, ip, il, ig]
                R.append('      %s %-5s over %-5s %s%s   %s%s'
                         % (rel, a, b, cell(v[0], 1.0, '%.2f'),
                            '*' if (v[0, 1] > 1) or (v[0, 2] < 1) else ' ',
                            cell(v[1], 1.0, '%.2f'),
                            '*' if (v[1, 1] > 1) or (v[1, 2] < 1) else ' '))

with open(OUTDIR + 'sup_03_report.txt', 'w') as fh:
    fh.write('\n'.join(R) + '\n')
print()
print('\n'.join(R))

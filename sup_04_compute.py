"""
sup_04_compute.py
=================
Figure S4 of the Supplementary Material, the sensitivity of the results to
the definition of the mean flow and to the length of the record.

    nohup python -u sup_04_compute.py > sup_04_compute.log 2>&1 &

The residual velocity of the methods is what is left of the velocity of an
element once the mean of its 15 km box over the nine days of the release is
removed, and then the subinertial velocity shared by the elements of its
region. Both choices are varied here, one at a time, with every other step of
the estimator of Figure 2 (lagrangian.py) untouched,

  the side of the box of the mean flow, from 7.5 to 30 km
  the length of the record, from six to nine days from the release
  the regional mean, removed (the methods) or kept

and for each variant the numbers the paper rests on are formed again, with
the interval of the block bootstrap of Figure 5 (the same draws in the four
runs and in every variant, so each ratio is paired),

  the eddy kinetic energy, the Lagrangian integral time scale and the eddy
  diffusivity of the four runs

  what the storm adds, the ratio of the storm run to its reference run and
  the dispersive efficiency, in every release

  what the tide changes, the ratio of the run with the tide to the run
  without it, in every release and over the three together

Outputs, in sup_04_out

  sup_04_data.nc      numbers and intervals of every variant
  sup_04_report.txt   the numbers the text quotes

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
OUTDIR = './sup_04_out/'
os.makedirs(OUTDIR, exist_ok=True)

BOX_KM = [7.5, 10.0, 15.0, 20.0, 30.0]     # sides of the box of the mean flow
RECORD_DAYS = [6, 7, 8, 9]                 # lengths of the record
# every variant, (name, box in km, days of record, regional mean removed)
VARIANTS = ([(f'box {b:g} km', b, config.RELEASE_DAYS, True) for b in BOX_KM]
            + [(f'record {d} days', paper.BOX_KM, d, True) for d in RECORD_DAYS
               if d != config.RELEASE_DAYS]
            + [('regional mean kept', paper.BOX_KM, config.RELEASE_DAYS, False)])
STANDARD = f'box {paper.BOX_KM:g} km'      # the estimator of the methods

CLASSES = paper.CLASSES
RUNS = paper.RUNS
RELEASES = list(paper.RELEASES)
CASES = RELEASES + ['R1 to R3']
REGIONS = lg.REGIONS
STORM_PAIRS = [('WIND', 'BACK'), ('FULL', 'TIDE')]     # storm run and reference
TIDE_PAIRS = [('TIDE', 'BACK'), ('FULL', 'WIND')]      # with the tide, without it
QUANTITIES = ['eddy kinetic energy', 'Lagrangian integral time scale',
              'eddy diffusivity']

nl = lg.N_LAG + 1
in_plateau = (lg.LAGS_H >= paper.PLATEAU_H[0]) & (lg.LAGS_H <= paper.PLATEAU_H[1])
names = [v[0] for v in VARIANTS]
print(f'{len(VARIANTS)} variants  ' + ', '.join(names))

# ==========================================================================
# SUMS OVER BLOCKS OF RELEASE POSITION, EVERY VARIANT OF THE 24 MEMBERS
# ==========================================================================
sd = lg.seeds()
block_of, block_region = lg.block_index(sd)
nb_all = block_region.size
shape = (len(VARIANTS), len(CLASSES), len(RUNS), len(RELEASES), nb_all, nl)
B_r = np.zeros(shape, dtype='float32')
B_n = np.zeros(shape, dtype='float32')

for ic, eclass in enumerate(CLASSES):
    for il, rel in enumerate(RELEASES):
        for ir, run in enumerate(RUNS):
            path = config.member_path(run, rel, eclass)
            if not os.path.isfile(path):
                raise SystemExit(f'missing member {path}')
            t0 = clock.time()
            m = lg.load_member(run, rel, eclass)
            si = m['seed_index']
            A = csr_matrix((np.ones(si.size, dtype='float32'),
                            (block_of[si], np.arange(si.size))),
                           shape=(nb_all, si.size))
            for iv, (_, box, days, regional) in enumerate(VARIANTS):
                mm = m if days == config.RELEASE_DAYS else lg.shorten(
                    m, config.n_output_steps(days))
                res, used, _ = lg.residual(mm, box_km=box, regional_mean=regional)
                r, npair = lg.lagged_each(res, used)
                B_r[iv, ic, ir, il], B_n[iv, ic, ir, il] = A @ r.real, A @ npair
            print(f'{eclass} {rel} {run}  {si.size} elements, {clock.time() - t0:.0f} s')


# ==========================================================================
# THE NUMBERS OF EVERY VARIANT, WITH THE INTERVAL OF THE BLOCK BOOTSTRAP
# ==========================================================================
def three(point, draws):
    """Value and the two ends of its interval, along a new last axis."""
    lo, hi = lg.interval(draws)
    return np.stack([point, lo, hi], axis=-1)


def numbers(C, r, n):
    """Energy, integral time scale (h) and plateau diffusivity for the block
    weights C (draw, block), as columns."""
    cov = (C @ r)/np.maximum(C @ n, 1.0)
    s2 = 0.5*cov[:, 0]
    kinf = 0.5*lg.running_rows(cov)[:, in_plateau].mean(axis=1)
    return np.column_stack([s2, kinf/s2/3600.0, kinf])


dims = (len(VARIANTS), len(CLASSES))
Q = np.full(dims + (len(RUNS), len(CASES), len(REGIONS), 3, 3), np.nan)
storm = np.full(dims + (len(STORM_PAIRS), len(CASES), len(REGIONS), 4, 3), np.nan)
tide = np.full(dims + (len(TIDE_PAIRS), len(CASES), len(REGIONS), 3, 3), np.nan)

for ig, reg in enumerate(REGIONS):
    idx = np.flatnonzero(block_region == reg)
    C = lg.block_draws(idx.size)
    one = np.ones((1, idx.size))
    for iv in range(len(VARIANTS)):
        for ic in range(len(CLASSES)):
            pts, drw = {}, {}
            for ir, run in enumerate(RUNS):
                for ik in range(len(CASES)):
                    rel = slice(None) if ik == len(RELEASES) else slice(ik, ik + 1)
                    r = B_r[iv, ic, ir, rel][:, idx].sum(axis=0).astype(float)
                    n = B_n[iv, ic, ir, rel][:, idx].sum(axis=0).astype(float)
                    pts[run, ik], drw[run, ik] = numbers(one, r, n)[0], numbers(C, r, n)
                    Q[iv, ic, ir, ik, ig] = three(pts[run, ik], drw[run, ik])
            with np.errstate(invalid='ignore', divide='ignore'):
                for ip, (a, b) in enumerate(STORM_PAIRS):
                    for ik in range(len(CASES)):
                        pa, pb, da, db = pts[a, ik], pts[b, ik], drw[a, ik], drw[b, ik]
                        storm[iv, ic, ip, ik, ig, :3] = three(pa/pb, da/db)
                        # efficiency, added diffusivity over added energy times
                        # the integral time scale of the reference run
                        storm[iv, ic, ip, ik, ig, 3] = three(
                            (pa[2] - pb[2])/((pa[0] - pb[0])*pb[1]*3600.0),
                            (da[:, 2] - db[:, 2])/((da[:, 0] - db[:, 0])*db[:, 1]*3600.0))
                for ip, (a, b) in enumerate(TIDE_PAIRS):
                    for ik in range(len(CASES)):
                        tide[iv, ic, ip, ik, ig] = three(pts[a, ik]/pts[b, ik],
                                                         drw[a, ik]/drw[b, ik])
print(f'bootstrap of {paper.N_BOOT} draws formed')

# ==========================================================================
# SAVE
# ==========================================================================
stat = ['value', 'low', 'high']
xr.Dataset(
    data_vars=dict(
        Q=(('variant', 'eclass', 'run', 'case', 'region', 'quantity', 'stat'), Q),
        storm=(('variant', 'eclass', 'storm_pair', 'case', 'region', 'storm_quantity',
                'stat'), storm),
        tide=(('variant', 'eclass', 'tide_pair', 'case', 'region', 'quantity',
               'stat'), tide),
        box_km=(('variant',), [v[1] for v in VARIANTS]),
        record_days=(('variant',), [v[2] for v in VARIANTS]),
        regional_mean=(('variant',), [int(v[3]) for v in VARIANTS])),
    coords=dict(variant=names, eclass=CLASSES, run=RUNS, case=CASES, region=REGIONS,
                quantity=QUANTITIES, stat=stat,
                storm_quantity=[q + ' ratio' for q in QUANTITIES]
                + ['dispersive efficiency'],
                storm_pair=[f'{a} over {b}' for a, b in STORM_PAIRS],
                tide_pair=[f'{a} over {b}' for a, b in TIDE_PAIRS]),
    attrs=dict(standard=STANDARD, block_km=paper.BLOCK_KM, n_boot=paper.N_BOOT,
               interval=str(paper.INTERVAL))
).to_netcdf(OUTDIR + 'sup_04_data.nc')
print('written', OUTDIR + 'sup_04_data.nc')


# ==========================================================================
# REPORT
# ==========================================================================
def cell(v, fmt='%.2f'):
    return (fmt + ' [' + fmt + ', ' + fmt + ']') % tuple(v)


i_r2 = CASES.index('R2')
i_all = CASES.index('R1 to R3')
R = ['FIGURE S4 REPORT', '=' * 78,
     f'standard   box of {paper.BOX_KM:g} km, {config.RELEASE_DAYS} days of '
     'record, regional mean removed (the methods)',
     'each variant changes one of the three and nothing else',
     f'interval   block bootstrap of Figure 5, {paper.N_BOOT} draws of blocks of '
     f'{paper.BLOCK_KM:.0f} km']
for ic, c in enumerate(CLASSES):
    for ig, reg in enumerate(REGIONS):
        R += ['', '#' * 78, f'{c}  {paper.REGION_NAMES[reg]}', '#' * 78]
        for ip, (a, b) in enumerate(STORM_PAIRS):
            R += [f'   WHAT THE STORM ADDS IN R2  {a} over {b}',
                  '   variant               energy ratio         diffusivity ratio'
                  '    efficiency']
            for iv, name in enumerate(names):
                v = storm[iv, ic, ip, i_r2, ig]
                R.append('      %-18s %-20s %-20s %s'
                         % (name, cell(v[0]), cell(v[2]), cell(v[3])))
        for ip, (a, b) in enumerate(TIDE_PAIRS):
            R += [f'   WHAT THE TIDE CHANGES OVER R1 TO R3  {a} over {b}',
                  '   variant               energy ratio         time scale ratio'
                  '     diffusivity ratio']
            for iv, name in enumerate(names):
                v = tide[iv, ic, ip, i_all, ig]
                R.append('      %-18s %-20s %-20s %s'
                         % (name, cell(v[0]), cell(v[1]), cell(v[2])))
        R.append('   THE FOUR RUNS IN R2  energy (1e-4 m2 s-2), integral time '
                 'scale (h), diffusivity (m2 s-1)')
        for iv, name in enumerate(names):
            R.append('      %-18s ' % name + '   '.join(
                '%s %.0f %.1f %.0f' % (run, 1e4*Q[iv, ic, ir, i_r2, ig, 0, 0],
                                       Q[iv, ic, ir, i_r2, ig, 1, 0],
                                       Q[iv, ic, ir, i_r2, ig, 2, 0])
                for ir, run in enumerate(RUNS)))

with open(OUTDIR + 'sup_04_report.txt', 'w') as fh:
    fh.write('\n'.join(R) + '\n')
print()
print('\n'.join(R))

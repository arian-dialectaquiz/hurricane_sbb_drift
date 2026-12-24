"""
fig_05_compute.py
=================
Figure 5 of the manuscript, what the tide changes, alone and through the storm,
with the uncertainty of every curve and number.

    nohup python -u fig_05_compute.py > fig_05_compute.log 2>&1 &

For every member it forms the residual velocity of Figure 2 (lagrangian.py)
and keeps the lagged products, the spectra and the band variances summed over
blocks of release position of 30 km, each inside one region. Every statistic
of the methods is a ratio of sums over blocks, so it is formed again for each
of the draws of a block bootstrap, in which the blocks of a region are drawn
with replacement. The draws are the same in the four runs, so the ratio of
two runs and the terms of the factor separation are paired, and their
interval is that of the difference between the runs over the same water. The
interval measures how well the eddies of a region are sampled by one release.
It cannot measure how far two runs would differ if each were run again.

What is formed, for each class, region and run, in each release and over the
three releases together

  the running eddy diffusivity and the Lagrangian rotary spectrum, with their
  interval at every lag and frequency

  the kinetic energy of the three bands, the eddy kinetic energy, the
  Lagrangian integral time scale and the eddy diffusivity in total, across and
  along the isobaths, with their interval

  the ratio of the run with the tide to the run without it, without the
  atmosphere (tide over background) and with it (storm and tide over storm)

  the terms of the factor separation over the value of the background run

and, from the velocity saved by fig_01_compute.py, the pattern correlation of
the subinertial surface velocity between every pair of runs.

Outputs, in fig_05_out

  fig_05_data.nc                 curves, numbers and intervals
  fig_05_blocks.nc               the sums over blocks, for any later bootstrap
  table_tide_ratio.tex           ratios with and without the tide, one region
  table_factor_separation.tex    the three terms, one region
  fig_05_report.txt              the numbers the text quotes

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
OUTDIR = './fig_05_out/'
os.makedirs(OUTDIR, exist_ok=True)
SURFACE_VELOCITY = './fig_01_out/fig_01_surface_velocity.nc'

CLASSES = paper.CLASSES
RUNS = paper.RUNS
RELEASES = list(paper.RELEASES)
CASES = RELEASES + ['R1 to R3']            # each release, then the three together
REGIONS = lg.REGIONS
QUANTITIES = ['subinertial kinetic energy', 'near-inertial kinetic energy',
              'semidiurnal kinetic energy', 'eddy kinetic energy',
              'Lagrangian integral time scale', 'eddy diffusivity',
              'cross-isobath eddy diffusivity', 'along-isobath eddy diffusivity']
UNIT = dict(zip(QUANTITIES, ['1e-4 m2 s-2']*4 + ['h'] + ['m2 s-1']*3))
SCALE = dict(zip(QUANTITIES, [1e4]*4 + [1.0]*4))
TIDE_PAIRS = [('TIDE', 'BACK'), ('FULL', 'WIND')]      # with the tide, without it
PAIR_NAMES = ['without the atmosphere', 'with the atmosphere']
TERMS = ['tide', 'atmosphere', 'interaction']
TABLE_REGION = 1                           # region of the two LaTeX tables
TABLE_QUANTITIES = ['subinertial kinetic energy', 'near-inertial kinetic energy',
                    'eddy kinetic energy', 'Lagrangian integral time scale',
                    'cross-isobath eddy diffusivity', 'along-isobath eddy diffusivity']

MEAN_HOURS = 25                            # pattern correlation of the eddies
CORR_PAIRS = [('BACK', 'TIDE'), ('WIND', 'FULL'), ('BACK', 'WIND'), ('TIDE', 'FULL')]

nl, nt = lg.N_LAG + 1, config.n_output_steps()
in_plateau = (lg.LAGS_H >= paper.PLATEAU_H[0]) & (lg.LAGS_H <= paper.PLATEAU_H[1])

# ==========================================================================
# SUMS OVER BLOCKS OF RELEASE POSITION, FOR THE 24 MEMBERS
# ==========================================================================
sd = lg.seeds()
block_of, block_region = lg.block_index(sd)
nb_all = block_region.size
print(f'{nb_all} blocks of {paper.BLOCK_KM:.0f} km, ' + ', '.join(
    f'{paper.REGION_NAMES[m]} {int((block_region == m).sum())}' for m in REGIONS))

shape = (len(CLASSES), len(RUNS), len(RELEASES), nb_all)
B = dict(r=np.zeros(shape + (nl,), dtype='complex64'),
         n=np.zeros(shape + (nl,), dtype='float32'),
         rc=np.zeros(shape + (nl,), dtype='float32'),
         spec=np.zeros(shape + (nt,), dtype='float32'),
         m=np.zeros(shape, dtype='float32'),
         band=np.zeros(shape + (len(paper.BAND_NAMES),), dtype='float32'))
freq = None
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
            n_el = si.size
            A = csr_matrix((np.ones(n_el, dtype='float32'),
                            (block_of[si], np.arange(n_el))), shape=(nb_all, n_el))
            r, npair = lg.lagged_each(res, used)
            xc = (res*np.conj(sd['across'][si])[:, None]).real.astype('float32')
            rc, _ = lg.lagged_each(xc, used)
            full, freq, sp, bands = lg.element_spectra(res, used, sd['lat'][si])
            i = (ic, ir, il)
            B['r'][i] = A @ r.real + 1j*(A @ r.imag)
            B['n'][i], B['rc'][i] = A @ npair, A @ rc
            Af = A[:, np.flatnonzero(full)]
            B['spec'][i], B['band'][i] = Af @ sp, Af @ bands
            B['m'][i] = np.asarray(Af.sum(axis=1)).ravel()
            print(f'{eclass} {rel} {run}  {n_el} elements, {clock.time() - t0:.0f} s')

xr.Dataset(
    data_vars=dict(
        r_re=(('eclass', 'run', 'release', 'block', 'lag'), B['r'].real),
        r_im=(('eclass', 'run', 'release', 'block', 'lag'), B['r'].imag),
        npair=(('eclass', 'run', 'release', 'block', 'lag'), B['n']),
        r_across=(('eclass', 'run', 'release', 'block', 'lag'), B['rc']),
        spec=(('eclass', 'run', 'release', 'block', 'freq'), B['spec']),
        n_complete=(('eclass', 'run', 'release', 'block'), B['m']),
        band_variance=(('eclass', 'run', 'release', 'block', 'band'), B['band']),
        block_region=(('block',), block_region)),
    coords=dict(eclass=CLASSES, run=RUNS, release=RELEASES, lag=lg.LAGS_H,
                freq=freq, band=paper.BAND_NAMES),
    attrs=dict(block_km=paper.BLOCK_KM)
).to_netcdf(OUTDIR + 'fig_05_blocks.nc')
print('written', OUTDIR + 'fig_05_blocks.nc')


# ==========================================================================
# EVERY STATISTIC AS A RATIO OF SUMS OVER BLOCKS
# ==========================================================================
def running(cov):
    """Integral from zero lag of covariances (draw, lag), in m2 s-1."""
    out = np.zeros(cov.shape)
    out[:, 1:] = np.cumsum(0.5*(cov[:, 1:] + cov[:, :-1]), axis=1)*lg.DT_S
    return out


def statistics(C, s):
    """Curves and numbers for the block weights C (draw, block) and the block
    sums s of one run, class and case."""
    den = np.maximum(C @ s['n'], 1.0)
    cov = (C @ s['r'].real)/den
    cov_c = (C @ s['rc'])/den
    kap, kc, ka = 0.5*running(cov), running(cov_c), running(cov - cov_c)
    s2 = 0.5*cov[:, 0]
    kinf = kap[:, in_plateau].mean(axis=1)
    band = C @ s['band']
    share = band[:, 1:]/np.maximum(band[:, :1], 1e-30)
    spec = (C @ s['spec'])/np.maximum(C @ s['m'], 1.0)[:, None]
    numbers = np.column_stack([share[:, 0]*s2, share[:, 1]*s2, share[:, 2]*s2, s2,
                               kinf/s2/3600.0, kinf,
                               kc[:, in_plateau].mean(axis=1),
                               ka[:, in_plateau].mean(axis=1)])
    return kap, spec, numbers


def three(point, draws):
    """Value and the two ends of its interval, along a new last axis."""
    lo, hi = np.percentile(draws, paper.INTERVAL, axis=0)
    return np.stack([point, lo, hi], axis=-1)


dims = (len(CLASSES), len(RUNS), len(CASES), len(REGIONS))
kappa = np.full(dims + (nl, 3), np.nan)
spec = np.full(dims + (nt, 3), np.nan)
Q = np.full(dims + (len(QUANTITIES), 3), np.nan)
ratio = np.full((len(CLASSES), len(TIDE_PAIRS), len(CASES), len(REGIONS),
                 len(QUANTITIES), 3), np.nan)
factor = np.full((len(CLASSES), len(TERMS), len(RELEASES), len(REGIONS),
                  len(QUANTITIES), 3), np.nan)
n_blocks = np.zeros(len(REGIONS), dtype=int)

for ig, reg in enumerate(REGIONS):
    idx = np.flatnonzero(block_region == reg)
    n_blocks[ig] = idx.size
    C = lg.block_draws(idx.size)
    one = np.ones((1, idx.size))
    for ic in range(len(CLASSES)):
        draws, points = {}, {}
        for ir, run in enumerate(RUNS):
            for ik, case in enumerate(CASES):
                rel = slice(None) if ik == len(RELEASES) else slice(ik, ik + 1)
                s = {k: v[ic, ir, rel][:, idx].sum(axis=0) for k, v in B.items()}
                kp, sp, nm = statistics(one, s)
                kd, sdr, nd = statistics(C, s)
                kappa[ic, ir, ik, ig] = three(kp[0], kd)
                spec[ic, ir, ik, ig] = three(sp[0], sdr)
                Q[ic, ir, ik, ig] = three(nm[0], nd)
                points[run, ik], draws[run, ik] = nm[0], nd
        for ip, (with_tide, without) in enumerate(TIDE_PAIRS):
            for ik in range(len(CASES)):
                ratio[ic, ip, ik, ig] = three(
                    points[with_tide, ik]/points[without, ik],
                    draws[with_tide, ik]/draws[without, ik])
        for il in range(len(RELEASES)):
            p0, d0 = points['BACK', il], draws['BACK', il]
            pt, dt_ = points['TIDE', il], draws['TIDE', il]
            pw, dw = points['WIND', il], draws['WIND', il]
            pf, df = points['FULL', il], draws['FULL', il]
            factor[ic, 0, il, ig] = three((pt - p0)/p0, (dt_ - d0)/d0)
            factor[ic, 1, il, ig] = three((pw - p0)/p0, (dw - d0)/d0)
            factor[ic, 2, il, ig] = three((pf - pw - pt + p0)/p0,
                                          (df - dw - dt_ + d0)/d0)
print(f'bootstrap of {paper.N_BOOT} draws formed')

# ==========================================================================
# PATTERN CORRELATION OF THE SUBINERTIAL SURFACE VELOCITY BETWEEN RUNS
# ==========================================================================
with xr.open_dataset(SURFACE_VELOCITY) as dv:
    t_e = dv.time.values.astype('datetime64[s]')
    pt_reg = dv.region.values.astype(int)
    vel = {r: dv[f'u_{r}'].values + 1j*dv[f'v_{r}'].values for r in RUNS}
box = np.ones(MEAN_HOURS)/MEAN_HOURS
days = np.arange(MEAN_HOURS//2, t_e.size - MEAN_HOURS//2, 24)
t_day = t_e[days]
slow = {r: np.stack([np.convolve(vel[r][:, j], box, mode='same')
                     for j in range(vel[r].shape[1])], axis=1)[days] for r in RUNS}
corr = np.full((len(CORR_PAIRS), len(REGIONS), days.size), np.nan)
amp = corr.copy()
for ip, (ra, rb) in enumerate(CORR_PAIRS):
    for ig, reg in enumerate(REGIONS):
        sel = pt_reg == reg
        a = slow[ra][:, sel] - slow[ra][:, sel].mean(axis=1, keepdims=True)
        b = slow[rb][:, sel] - slow[rb][:, sel].mean(axis=1, keepdims=True)
        saa, sbb = (np.abs(a)**2).sum(axis=1), (np.abs(b)**2).sum(axis=1)
        corr[ip, ig] = np.abs((np.conj(a)*b).sum(axis=1))/np.sqrt(saa*sbb)
        amp[ip, ig] = np.sqrt(sbb/saa)

# ==========================================================================
# SAVE
# ==========================================================================
stat = ['value', 'low', 'high']
xr.Dataset(
    data_vars=dict(
        kappa=(('eclass', 'run', 'case', 'region', 'lag', 'stat'), kappa),
        spec=(('eclass', 'run', 'case', 'region', 'freq', 'stat'), spec),
        Q=(('eclass', 'run', 'case', 'region', 'quantity', 'stat'), Q),
        ratio=(('eclass', 'pair', 'case', 'region', 'quantity', 'stat'), ratio),
        factor=(('eclass', 'term', 'release', 'region', 'quantity', 'stat'), factor),
        n_blocks=(('region',), n_blocks),
        corr=(('cpair', 'region', 'day'), corr),
        amp=(('cpair', 'region', 'day'), amp)),
    coords=dict(eclass=CLASSES, run=RUNS, case=CASES, region=REGIONS,
                lag=lg.LAGS_H, freq=freq, quantity=QUANTITIES, stat=stat,
                pair=PAIR_NAMES, term=TERMS, release=RELEASES, day=t_day,
                cpair=[f'{a} and {b}' for a, b in CORR_PAIRS]),
    attrs=dict(block_km=paper.BLOCK_KM, n_boot=paper.N_BOOT,
               interval=str(paper.INTERVAL))
).to_netcdf(OUTDIR + 'fig_05_data.nc')
print('written', OUTDIR + 'fig_05_data.nc')


# ==========================================================================
# TABLES FOR THE MANUSCRIPT
# ==========================================================================
def cell(v, digits=2):
    return f'{v[0]:.{digits}f} [{v[1]:.{digits}f}, {v[2]:.{digits}f}]'


ig = REGIONS.index(TABLE_REGION)
name = paper.REGION_NAMES[TABLE_REGION]
iqs = [QUANTITIES.index(q) for q in TABLE_QUANTITIES]
cols = [(0, len(RELEASES)), (1, RELEASES.index('R2')), (1, RELEASES.index('R3'))]

T = [r'\begin{table}[H]', r'\centering', r'\small',
     r'\caption{Ratio of the run with the tide to the run without it for the '
     f'elements released on the {name}, with the 95~\\% interval of a bootstrap '
     f'over {n_blocks[ig]} blocks of release position of '
     f'{paper.BLOCK_KM:.0f}~km drawn alike in the two runs. Without the '
     r'atmosphere the tidal run is set against the background run over the '
     r'three releases together, and with the atmosphere the storm and tide run '
     r'against the storm run in the storm release and in the wake release.}',
     r'\label{tab:tide}', r'\begin{tabular}{llll}', r'\toprule',
     r'Quantity & Without the atmosphere & Storm release & Wake release \\',
     r'\midrule']
for ic, c in enumerate(CLASSES):
    T.append(r'\multicolumn{4}{l}{\textit{%s}} \\' % ('Surface' if c == 'surf' else '25~m'))
    for iq in iqs:
        T.append(QUANTITIES[iq].capitalize() + ' & ' + ' & '.join(
            cell(ratio[ic, ip, ik, ig, iq]) for ip, ik in cols) + r' \\')
    if ic == 0:
        T.append(r'\midrule')
T += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
with open(OUTDIR + 'table_tide_ratio.tex', 'w') as fh:
    fh.write('\n'.join(T) + '\n')

T = [r'\begin{table}[H]', r'\centering', r'\footnotesize',
     r'\caption{Terms of the factor separation (Equation~\ref{eq:factor}) for '
     f'the elements released on the {name}, each over the value of the '
     r'background run, with the 95~\% interval of the paired block bootstrap.}',
     r'\label{tab:factor}', r'\begin{tabular}{lllll}', r'\toprule',
     r'Quantity & Release & Tide & Atmosphere & Interaction \\', r'\midrule']
for ic, c in enumerate(CLASSES):
    T.append(r'\multicolumn{5}{l}{\textit{%s}} \\' % ('Surface' if c == 'surf' else '25~m'))
    for iq in iqs:
        for il, rel in enumerate(RELEASES):
            T.append((QUANTITIES[iq].capitalize() if il == 0 else '') + f' & {rel} & '
                     + ' & '.join(cell(factor[ic, ik, il, ig, iq])
                                  for ik in range(len(TERMS))) + r' \\')
    if ic == 0:
        T.append(r'\midrule')
T += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
with open(OUTDIR + 'table_factor_separation.tex', 'w') as fh:
    fh.write('\n'.join(T) + '\n')
print('written the two tables')

# ==========================================================================
# REPORT
# ==========================================================================
R = ['FIGURE 5 REPORT', '=' * 78,
     f'block bootstrap  blocks of {paper.BLOCK_KM:.0f} km of release position '
     f'inside each region, {paper.N_BOOT} draws, the same in the four runs, '
     f'interval from the {paper.INTERVAL[0]} to the {paper.INTERVAL[1]} percentile',
     'blocks  ' + ', '.join(f'{paper.REGION_NAMES[m]} {n}'
                            for m, n in zip(REGIONS, n_blocks))]

R += ['', '#' * 78, 'RATIO OF THE RUN WITH THE TIDE TO THE RUN WITHOUT IT', '#' * 78,
      'without the atmosphere (tide over background) over the three releases '
      'together, with the atmosphere (storm and tide over storm) in R2 and in R3',
      'a star where the interval leaves out one']
for ic, c in enumerate(CLASSES):
    for ig, reg in enumerate(REGIONS):
        R += ['', f'   {c}  {paper.REGION_NAMES[reg]}']
        for iq, q in enumerate(QUANTITIES):
            cells = []
            for ip, ik in cols:
                v = ratio[ic, ip, ik, ig, iq]
                cells.append(cell(v) + ('*' if (v[1] > 1) or (v[2] < 1) else ' '))
            R.append('      %-32s %s   %s   %s' % (q, *cells))

R += ['', '#' * 78, 'THE SAME RATIO IN EVERY RELEASE, INTEGRAL TIME SCALE AND '
                    'EDDY DIFFUSIVITY', '#' * 78]
for q in ('Lagrangian integral time scale', 'eddy diffusivity'):
    iq = QUANTITIES.index(q)
    R.append(f'   {q}')
    for ic, c in enumerate(CLASSES):
        for ig, reg in enumerate(REGIONS):
            for ip, pname in enumerate(PAIR_NAMES):
                R.append('      %-4s %-15s %-23s ' % (c, paper.REGION_NAMES[reg], pname)
                         + '   '.join(f'{rel} ' + cell(ratio[ic, ip, il, ig, iq])
                                      for il, rel in enumerate(RELEASES)))

R += ['', '#' * 78, 'THE FOUR RUNS  value and interval', '#' * 78]
for ic, c in enumerate(CLASSES):
    for ig, reg in enumerate(REGIONS):
        R += ['', f'   {c}  {paper.REGION_NAMES[reg]}']
        for iq, q in enumerate(QUANTITIES):
            R.append(f'      {q} ({UNIT[q]})')
            for ik, case in enumerate(CASES):
                R.append('         %-8s ' % case + '   '.join(
                    f'{run} ' + cell(SCALE[q]*Q[ic, ir, ik, ig, iq], 1)
                    for ir, run in enumerate(RUNS)))

R += ['', '#' * 78, 'FACTOR SEPARATION  terms over the value of the background run',
      '#' * 78]
for ic, c in enumerate(CLASSES):
    for ig, reg in enumerate(REGIONS):
        R += ['', f'   {c}  {paper.REGION_NAMES[reg]}']
        for iq, q in enumerate(QUANTITIES):
            R.append(f'      {q}')
            for il, rel in enumerate(RELEASES):
                R.append('         %s  ' % rel + '   '.join(
                    f'{term} ' + cell(factor[ic, ik, il, ig, iq])
                    for ik, term in enumerate(TERMS)))

R += ['', '#' * 78, 'PATTERN CORRELATION OF THE EDDIES BETWEEN RUNS', '#' * 78,
      f'subinertial surface velocity ({MEAN_HOURS} h mean, mean of the region '
      'removed), correlation of the two patterns and ratio of their rms speeds '
      '(second run over first), mean over each release']
for ip, (ra, rb) in enumerate(CORR_PAIRS):
    R.append(f'   {ra} and {rb}')
    for ig, reg in enumerate(REGIONS):
        cells = []
        for rel in RELEASES:
            s = (t_day >= paper.RELEASES[rel]) & (t_day < paper.RELEASE_END[rel])
            cells.append('%s %.2f (%.2f)' % (rel, corr[ip, ig, s].mean(),
                                             amp[ip, ig, s].mean()))
        R.append('      %-15s ' % paper.REGION_NAMES[reg] + '   '.join(cells))

with open(OUTDIR + 'fig_05_report.txt', 'w') as fh:
    fh.write('\n'.join(R) + '\n')
print()
print('\n'.join(R))

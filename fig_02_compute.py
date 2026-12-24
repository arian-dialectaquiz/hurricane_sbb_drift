"""
fig_02_compute.py
=================
Figure 2 of the manuscript, energy and persistence of the residual Lagrangian
velocity, and the single particle statistics every later figure reads.

    nohup python -u fig_02_compute.py > fig_02_compute.log 2>&1 &

For each of the 24 members (four runs, three releases, two classes) and each
of the four regions of Table 1 it forms, with lagrangian.py

  the residual velocity (mean of the 15 km box over the release removed, then
  the subinertial velocity shared by the elements of the region)

  the complex autocovariance over lags of four inertial periods, the running
  diffusivity, its plateau, the energy and the integral time scale, in total
  and across and along the isobaths

  the Lagrangian rotary spectrum of the complete records and the share of the
  subinertial, near-inertial and semidiurnal bands

and, from them, the dispersive efficiency of the storm against the background
run and of the storm and tide against the tide.

It also checks what the factorial design rests on, that the four runs of a
release and class hold the same elements released at the same positions, with
complete records of 433 samples.

Outputs, in fig_02_out

  fig_02_data_surf.nc, fig_02_data_z25.nc   the statistics of each class
  fig_02_report.txt                         the numbers the text quotes

Author: Arian Dialectaquiz
"""

import os
import time as clock

import numpy as np
import xarray as xr

import paper
import lagrangian as lg
from paper import config

# ==========================================================================
# SETTINGS
# ==========================================================================
OUTDIR = './fig_02_out/'
os.makedirs(OUTDIR, exist_ok=True)

CLASSES = paper.CLASSES                    # ['surf', 'z25']
RUNS = paper.RUNS
RELEASES = list(paper.RELEASES)
REGIONS = lg.REGIONS                       # 1 to 4
BANDS = paper.BAND_NAMES[1:]
PAIRS = [('WIND', 'BACK'), ('FULL', 'TIDE')]   # storm run and its reference
MIN_ELEMENTS = 50                          # a region with fewer is not reported
SEED_TOLERANCE_KM = 3.0                    # first position against the seed file

sd = lg.seeds()
n_steps = config.n_output_steps()
print(f'{sd["lon"].size} release positions, isobath frame from the bathymetry '
      f'smoothed over {sd["smoothing_cells"]} cells')

R = ['FIGURE 2 REPORT', '=' * 78,
     f'residual  mean of the {paper.BOX_KM:.0f} km box over the release (boxes '
     f'crossed by at least {paper.BOX_MIN_ELEMENTS} elements), then the mean of '
     f'the region below {paper.COHERENT_CPD} cpd',
     f'lags      to {paper.LAG_MAX_H:.0f} h, plateau over {paper.PLATEAU_H[0]:.0f} '
     f'to {paper.PLATEAU_H[1]:.0f} h, drift against {paper.BEFORE_H[0]:.1f} to '
     f'{paper.BEFORE_H[1]:.0f} h',
     f'bands     subinertial below {paper.SUBINERTIAL_CPD} cpd, near-inertial '
     f'{paper.NI_FACTORS[0]} to {paper.NI_FACTORS[1]} f at the release latitude '
     f'(anticlockwise), semidiurnal within {paper.SD_HALF_WIDTH_CPD} cpd of M2',
     'units     energy in 1e-4 m2 s-2 (per component), diffusivity in m2 s-1, '
     'time in h']

for eclass in CLASSES:
    shape = (len(RUNS), len(RELEASES), len(REGIONS))
    nl, nt = lg.N_LAG + 1, n_steps

    def empty(*extra):
        return np.full(shape + extra, np.nan)

    S = dict(sigma2=empty(), kappa_inf=empty(), kappa_before=empty(),
             drift=empty(), T_L_h=empty(), kappa_across_inf=empty(),
             kappa_along_inf=empty(), sigma2_across=empty(),
             sigma2_along=empty(), kappa_spec=empty(), n_elem=empty(),
             n_complete=empty(), coherent_share=empty(),
             R_re=empty(nl), R_im=empty(nl), npair=empty(nl), kappa=empty(nl),
             R_across=empty(nl), R_along=empty(nl), kappa_across=empty(nl),
             kappa_along=empty(nl), spec=empty(nt), band_share=empty(len(BANDS)))
    member = {k: np.full(shape[:2], np.nan)
              for k in ('n_elem', 'n_retired', 'n_coast', 'n_shallow',
                        'n_complete', 'sparse_share', 'box_mean_share',
                        'seed_max_km')}
    freq = None
    notes = []

    for il, rel in enumerate(RELEASES):
        first = None
        for ir, run in enumerate(RUNS):
            path = config.member_path(run, rel, eclass)
            if not os.path.isfile(path):
                notes.append(f'{run} {rel} MISSING {path}')
                print(notes[-1])
                continue
            t0 = clock.time()
            m = lg.load_member(run, rel, eclass)

            # what the factorial design rests on
            if m['n_time'] != n_steps:
                notes.append(f'{run} {rel} holds {m["n_time"]} samples, not {n_steps}')
            if m['velocity_source'] != 'environment':
                notes.append(f'{run} {rel} velocity from {m["velocity_source"]}')
            si = m['seed_index']
            if first is None:
                first = si
            elif si.size != first.size or np.any(si != first):
                notes.append(f'{run} {rel} elements differ from those of {RUNS[0]}')
            lon0, lat0 = m['lon'][:, 0], m['lat'][:, 0]
            moved = 111.32*np.hypot((lon0 - sd['lon'][si])*np.cos(np.radians(lat0)),
                                    lat0 - sd['lat'][si])
            member['seed_max_km'][ir, il] = np.nanmax(moved)
            if np.nanmax(moved) > SEED_TOLERANCE_KM:
                notes.append(f'{run} {rel} first position up to '
                             f'{np.nanmax(moved):.1f} km from the seed file')
            if m['n_time'] != n_steps:
                continue

            res, used, diag = lg.residual(m)
            for k in ('n_elem', 'n_retired', 'n_coast', 'n_shallow', 'n_complete'):
                member[k][ir, il] = m[k]
            member['sparse_share'][ir, il] = diag['sparse_share']
            member['box_mean_share'][ir, il] = diag['box_mean_share']

            across, lat = sd['across'][si], sd['lat'][si]
            for ig, reg in enumerate(REGIONS):
                sel = m['region'] == reg
                if sel.sum() < MIN_ELEMENTS:
                    continue
                st = lg.region_statistics(res, used, sel, across, lat)
                for k in ('sigma2', 'kappa_inf', 'kappa_before', 'drift', 'T_L_h',
                          'kappa_across_inf', 'kappa_along_inf', 'sigma2_across',
                          'sigma2_along', 'kappa_spec', 'n_elem', 'n_complete',
                          'npair', 'kappa', 'R_across', 'R_along', 'kappa_across',
                          'kappa_along', 'spec'):
                    S[k][ir, il, ig] = st[k]
                S['R_re'][ir, il, ig] = st['R'].real
                S['R_im'][ir, il, ig] = st['R'].imag
                S['band_share'][ir, il, ig] = [st['band_share'][b] for b in BANDS]
                S['coherent_share'][ir, il, ig] = diag['coherent_share'].get(reg, np.nan)
                freq = st['freq']
            print(f'{eclass} {rel} {run}  {m["n_elem"]} elements, '
                  f'{m["n_complete"]} complete, {clock.time() - t0:.0f} s')

    # dispersive efficiency of the storm, where it adds enough energy
    eta = np.full((len(PAIRS),) + shape[1:], np.nan)
    eta_across, eta_along, gain = eta.copy(), eta.copy(), eta.copy()
    for ip, (storm, ref) in enumerate(PAIRS):
        a, b = RUNS.index(storm), RUNS.index(ref)
        d_s2 = S['sigma2'][a] - S['sigma2'][b]
        gain[ip] = d_s2/S['sigma2'][b]
        t_ref = S['T_L_h'][b]*3600.0
        with np.errstate(invalid='ignore', divide='ignore'):
            enough = gain[ip] >= paper.MIN_ADDED_ENERGY
            eta[ip] = np.where(enough, (S['kappa_inf'][a] - S['kappa_inf'][b])
                               / (d_s2*t_ref), np.nan)
            # each direction against its own energy and the time scale of the
            # reference run in that direction
            for name, out in (('across', eta_across), ('along', eta_along)):
                dk = S[f'kappa_{name}_inf'][a] - S[f'kappa_{name}_inf'][b]
                ds2 = S[f'sigma2_{name}'][a] - S[f'sigma2_{name}'][b]
                tl = S[f'kappa_{name}_inf'][b]/S[f'sigma2_{name}'][b]
                out[ip] = np.where(enough, dk/(ds2*tl), np.nan)

    # ----------------------------------------------------------------------
    # save
    # ----------------------------------------------------------------------
    d3 = ('run', 'release', 'region')
    data = {k: (d3, v) for k, v in S.items() if v.ndim == 3}
    data.update({k: (d3 + ('lag',), S[k]) for k in
                 ('R_re', 'R_im', 'npair', 'kappa', 'R_across', 'R_along',
                  'kappa_across', 'kappa_along')})
    data['spec'] = (d3 + ('freq',), S['spec'])
    data['band_share'] = (d3 + ('band',), S['band_share'])
    data.update({f'member_{k}': (('run', 'release'), v) for k, v in member.items()})
    for name, arr in (('eta', eta), ('eta_across', eta_across),
                      ('eta_along', eta_along), ('energy_gain', gain)):
        data[name] = (('pair', 'release', 'region'), arr)
    xr.Dataset(
        data_vars=data,
        coords=dict(run=RUNS, release=RELEASES, region=REGIONS, lag=lg.LAGS_H,
                    freq=freq if freq is not None else np.arange(nt, dtype=float),
                    band=BANDS, pair=[f'{a} against {b}' for a, b in PAIRS]),
        attrs=dict(eclass=eclass, box_km=paper.BOX_KM,
                   lag_max_h=paper.LAG_MAX_H, plateau_h=str(paper.PLATEAU_H),
                   ni_factors=str(paper.NI_FACTORS))
    ).to_netcdf(OUTDIR + f'fig_02_data_{eclass}.nc')
    print('written', OUTDIR + f'fig_02_data_{eclass}.nc')

    # ----------------------------------------------------------------------
    # report
    # ----------------------------------------------------------------------
    R += ['', '#' * 78, f'CLASS {eclass}', '#' * 78]
    R += ['', 'MEMBERS  elements, retired at the edge, closed at the coast, closed '
              'over shallow water, complete records, samples in boxes without a '
              'mean (%), energy in the box mean (%), largest distance of a first '
              'position from the seed file (km)']
    for il, rel in enumerate(RELEASES):
        for ir, run in enumerate(RUNS):
            v = [member[k][ir, il] for k in ('n_elem', 'n_retired', 'n_coast',
                                             'n_shallow', 'n_complete')]
            if not np.isfinite(v[0]):
                R.append(f'   {rel} {run:5s} not read')
                continue
            R.append('   %s %-5s %6d %6d %6d %6d %6d   %5.2f   %5.1f   %5.2f'
                     % (rel, run, *v, 100*member['sparse_share'][ir, il],
                        100*member['box_mean_share'][ir, il],
                        member['seed_max_km'][ir, il]))
    R += ['   ' + n for n in notes] if notes else ['   every member complete, '
                                                  'same elements in the four runs']

    R += ['', 'STATISTICS BY REGION  energy, integral time scale, plateau '
              'diffusivity (total, across, along), drift of the plateau (%), '
              'diffusivity from the spectrum at zero frequency, shares of the '
              'subinertial, near-inertial and semidiurnal bands (%), share '
              'removed with the regional mean (%), elements, complete records']
    for il, rel in enumerate(RELEASES):
        for ig, reg in enumerate(REGIONS):
            R.append(f'   {rel}  {paper.REGION_NAMES[reg]}')
            for ir, run in enumerate(RUNS):
                if not np.isfinite(S['sigma2'][ir, il, ig]):
                    R.append(f'      {run:5s} not formed')
                    continue
                R.append('      %-5s %7.1f %6.1f  %6.0f %6.0f %6.0f  %+5.0f%s %6.0f'
                         '   %4.0f %4.0f %4.0f   %4.1f  %6d %6d'
                         % (run, 1e4*S['sigma2'][ir, il, ig], S['T_L_h'][ir, il, ig],
                            S['kappa_inf'][ir, il, ig],
                            S['kappa_across_inf'][ir, il, ig],
                            S['kappa_along_inf'][ir, il, ig],
                            100*S['drift'][ir, il, ig],
                            '*' if abs(S['drift'][ir, il, ig]) > paper.DRIFT_LIMIT else ' ',
                            S['kappa_spec'][ir, il, ig],
                            *(100*S['band_share'][ir, il, ig]),
                            100*S['coherent_share'][ir, il, ig],
                            S['n_elem'][ir, il, ig], S['n_complete'][ir, il, ig]))
    R.append('   * the plateau changed by more than %.0f %% from the inertial '
             'period before it' % (100*paper.DRIFT_LIMIT))

    R += ['', 'WHAT THE STORM ADDS  ratio of the energy, of the integral time '
              'scale and of the diffusivity to the reference run, energy added '
              'in each band (1e-4 m2 s-2), efficiency (total, across, along), '
              'formed where the energy rose by at least '
              f'{100*paper.MIN_ADDED_ENERGY:.0f} %']
    for ip, (storm, ref) in enumerate(PAIRS):
        a, b = RUNS.index(storm), RUNS.index(ref)
        R.append(f'   {storm} against {ref}')
        for il, rel in enumerate(RELEASES):
            for ig, reg in enumerate(REGIONS):
                if not np.isfinite(S['sigma2'][a, il, ig] + S['sigma2'][b, il, ig]):
                    continue
                band_a = S['band_share'][a, il, ig]*S['sigma2'][a, il, ig]
                band_b = S['band_share'][b, il, ig]*S['sigma2'][b, il, ig]
                e = eta[ip, il, ig]
                R.append('      %s %-15s  x%5.2f  x%5.2f  x%5.2f   %+7.1f %+7.1f '
                         '%+7.1f   %s'
                         % (rel, paper.REGION_NAMES[reg],
                            S['sigma2'][a, il, ig]/S['sigma2'][b, il, ig],
                            S['T_L_h'][a, il, ig]/S['T_L_h'][b, il, ig],
                            S['kappa_inf'][a, il, ig]/S['kappa_inf'][b, il, ig],
                            *(1e4*(band_a - band_b)),
                            ('eta %+5.2f %+5.2f %+5.2f'
                             % (e, eta_across[ip, il, ig], eta_along[ip, il, ig]))
                            if np.isfinite(e) else 'eta not formed'))

with open(OUTDIR + 'fig_02_report.txt', 'w') as fh:
    fh.write('\n'.join(R) + '\n')
print()
print('\n'.join(R))

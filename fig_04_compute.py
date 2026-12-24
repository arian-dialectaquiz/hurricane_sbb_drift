"""
fig_04_compute.py
=================
Figure 4 of the manuscript, where the energy the storm adds lies and where and
in which direction the diffusivity changes.

    nohup python -u fig_04_compute.py > fig_04_compute.log 2>&1 &

The estimator of Figure 2 (lagrangian.py) is applied to patches of release
position in place of whole regions. Every node of a regular grid takes the
lagged products of the elements released around it, weighted by a Gaussian of
the distance between the node and the release position, so a node value is
the energy, the plateau diffusivity or its part across or along the isobaths
of the water released near that node. The residual velocity is the one of
Figure 2 (mean of the 15 km box, then the subinertial mean of the region), so
the elements released between 30 and 31 S, which belong to no region, are
left out.

Outputs, in fig_04_out

  fig_04_data.nc      node fields of the 24 members
  fig_04_report.txt   the numbers the text quotes, by region

Author: Arian Dialectaquiz
"""

import os
import time as clock

import numpy as np
import xarray as xr
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix

import paper
import lagrangian as lg
from paper import config

# ==========================================================================
# SETTINGS
# ==========================================================================
OUTDIR = './fig_04_out/'
os.makedirs(OUTDIR, exist_ok=True)

CLASSES = paper.CLASSES
RUNS = paper.RUNS
RELEASES = list(paper.RELEASES)
PAIRS = [('WIND', 'BACK'), ('FULL', 'TIDE')]

NODE_KM = 7.5                # spacing of the nodes
KERNEL_KM = 20.0             # standard deviation of the Gaussian weight
CUT_KM = 50.0                # elements farther than this carry no weight
NEAR_KM = 6.0                # a node needs a release position this close
MIN_WEIGHT = 60.0            # and this sum of weights (elements at full weight)

# classes of the ratios in the report, the ones the figure leaves white between
NO_CHANGE = (0.8, 1.25)

# ==========================================================================
# NODES AND WEIGHTS
# ==========================================================================
sd = lg.seeds()
xs, ys = lg.box_xy(sd['lon'], sd['lat'])
in_region = sd['region'] > 0
gx = np.arange(np.floor(xs[in_region].min()/NODE_KM)*NODE_KM,
               xs[in_region].max() + NODE_KM, NODE_KM)
gy = np.arange(np.floor(ys[in_region].min()/NODE_KM)*NODE_KM,
               ys[in_region].max() + NODE_KM, NODE_KM)
nx, ny = gx.size, gy.size
node_x, node_y = np.meshgrid(gx, gy)
nodes = np.column_stack([node_x.ravel(), node_y.ravel()])

tree = cKDTree(np.column_stack([xs, ys]))
near = tree.query_ball_point(nodes, r=CUT_KM)
rows = np.repeat(np.arange(len(near)), [len(n) for n in near])
cols = np.concatenate([np.asarray(n, dtype=int) for n in near])
dist2 = (nodes[rows, 0] - xs[cols])**2 + (nodes[rows, 1] - ys[cols])**2
weights = np.exp(-0.5*dist2/KERNEL_KM**2)*in_region[cols]
W_all = csr_matrix((weights, (rows, cols)), shape=(len(near), xs.size))
d_near = tree.query(nodes)[0]
# the region of a node is that of the nearest release position
node_region = sd['region'][tree.query(nodes)[1]]
print(f'{nx} x {ny} nodes at {NODE_KM} km, kernel {KERNEL_KM} km cut at {CUT_KM} km')

in_plateau = (lg.LAGS_H >= paper.PLATEAU_H[0]) & (lg.LAGS_H <= paper.PLATEAU_H[1])


def node_plateau(cov):
    """Plateau of the running integral of a covariance (node, lag)."""
    run = np.zeros(cov.shape)
    run[:, 1:] = np.cumsum(0.5*(cov[:, 1:] + cov[:, :-1]), axis=1)*lg.DT_S
    return run[:, in_plateau].mean(axis=1)


# ==========================================================================
# THE 24 MEMBERS
# ==========================================================================
shape = (len(CLASSES), len(RUNS), len(RELEASES), ny, nx)
F = {k: np.full(shape, np.nan, dtype='float32')
     for k in ('sigma2', 'kappa', 'kappa_across', 'kappa_along')}
valid = np.zeros((len(CLASSES), ny, nx), dtype=bool)

for ic, eclass in enumerate(CLASSES):
    for il, rel in enumerate(RELEASES):
        for ir, run in enumerate(RUNS):
            path = config.member_path(run, rel, eclass)
            if not os.path.isfile(path):
                print(f'{eclass} {rel} {run} MISSING')
                continue
            t0 = clock.time()
            m = lg.load_member(run, rel, eclass)
            res, used, _ = lg.residual(m)
            si = m['seed_index']
            W = W_all[:, si]                                 # node by element
            wsum = np.asarray(W.sum(axis=1)).ravel()
            ok = (wsum >= MIN_WEIGHT) & (d_near <= NEAR_KM) & (node_region > 0)
            valid[ic] = ok.reshape(ny, nx)

            r, npair = lg.lagged_each(res, used)
            across = sd['across'][si]
            xc = (res*np.conj(across)[:, None]).real.astype('float32')
            rc, _ = lg.lagged_each(xc, used)

            den = np.maximum(W @ npair, 1.0)
            cov = (W @ r.real)/den                           # Re R at every node
            cov_c = (W @ rc)/den
            out = dict(sigma2=0.5*cov[:, 0], kappa=0.5*node_plateau(cov),
                       kappa_across=node_plateau(cov_c),
                       kappa_along=node_plateau(cov - cov_c))
            for k, v in out.items():
                F[k][ic, ir, il] = np.where(ok, v, np.nan).reshape(ny, nx)
            print(f'{eclass} {rel} {run}  {int(ok.sum())} nodes, '
                  f'{clock.time() - t0:.0f} s')

# ==========================================================================
# SAVE
# ==========================================================================
node_lon, _ = lg.xy_lonlat(gx, np.zeros(nx))
_, node_lat = lg.xy_lonlat(np.zeros(ny), gy)
d5 = ('eclass', 'run', 'release', 'y', 'x')
xr.Dataset(
    data_vars={**{k: (d5, v) for k, v in F.items()},
               'valid': (('eclass', 'y', 'x'), valid),
               'node_region': (('y', 'x'), node_region.reshape(ny, nx))},
    coords=dict(eclass=CLASSES, run=RUNS, release=RELEASES, lon=('x', node_lon),
                lat=('y', node_lat)),
    attrs=dict(node_km=NODE_KM, kernel_km=KERNEL_KM, cut_km=CUT_KM)
).to_netcdf(OUTDIR + 'fig_04_data.nc')
print('written', OUTDIR + 'fig_04_data.nc')

# ==========================================================================
# REPORT
# ==========================================================================
R = ['FIGURE 4 REPORT', '=' * 78,
     f'nodes every {NODE_KM} km, Gaussian weight of {KERNEL_KM} km on the release '
     f'position cut at {CUT_KM} km, {int(valid[0].sum())} nodes at the surface and '
     f'{int(valid[-1].sum())} at 25 m ({NODE_KM**2:.0f} km2 each)',
     'ratio of the storm run to its reference run at every node, of the energy '
     'and of the plateau diffusivity across and along the isobaths',
     'for each region  median ratio, and the share of the nodes (%) where the '
     f'ratio is below {NO_CHANGE[0]}, within, and above {NO_CHANGE[1]}']


def summary(ratio, sel):
    v = ratio[sel & np.isfinite(ratio)]
    if v.size == 0:
        return '   no node'
    lo, hi = 100*np.mean(v < NO_CHANGE[0]), 100*np.mean(v > NO_CHANGE[1])
    return '%5.2f (%3.0f %3.0f %3.0f)' % (np.median(v), lo, 100 - lo - hi, hi)


for ic, eclass in enumerate(CLASSES):
    for storm, ref in PAIRS:
        a, b = RUNS.index(storm), RUNS.index(ref)
        R += ['', '#' * 78, f'CLASS {eclass}  {storm} against {ref}', '#' * 78,
              '   release region            energy                 across'
              '                 along']
        for il, rel in enumerate(RELEASES):
            with np.errstate(invalid='ignore', divide='ignore'):
                ratios = [F[k][ic, a, il]/F[k][ic, b, il]
                          for k in ('sigma2', 'kappa_across', 'kappa_along')]
                # a ratio is formed where both plateaus are positive
                for j in (1, 2):
                    k = ('sigma2', 'kappa_across', 'kappa_along')[j]
                    bad = (F[k][ic, a, il] <= 0) | (F[k][ic, b, il] <= 0)
                    ratios[j] = np.where(bad, np.nan, ratios[j])
            for reg in [1, 3, 2, 4]:
                sel = (node_region.reshape(ny, nx) == reg) & valid[ic]
                R.append('   %s %-15s  %s   %s   %s'
                         % (rel, paper.REGION_NAMES[reg],
                            *(summary(q, sel) for q in ratios)))
            sel = valid[ic]
            doubled = ratios[0] >= 2.0
            R.append('   %s energy at least doubled over %.0f %% of the nodes, median '
                     'diffusivity ratio there %.2f across and %.2f along, elsewhere '
                     '%.2f and %.2f'
                     % (rel, 100*np.mean(doubled[sel]),
                        np.nanmedian(ratios[1][sel & doubled]) if (sel & doubled).any() else np.nan,
                        np.nanmedian(ratios[2][sel & doubled]) if (sel & doubled).any() else np.nan,
                        np.nanmedian(ratios[1][sel & ~doubled]),
                        np.nanmedian(ratios[2][sel & ~doubled])))

with open(OUTDIR + 'fig_04_report.txt', 'w') as fh:
    fh.write('\n'.join(R) + '\n')
print()
print('\n'.join(R))

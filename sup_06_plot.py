"""
sup_06_plot.py
==============
Figure S6 of the Supplementary Material, the stratification of the four runs
at the start of each release. Reads sup_06_data.nc written by
sup_06_compute.py and draws, with the three releases in columns and one
region in each row, the mean profile of the squared buoyancy frequency of the
four runs over the points of the region, down to the depth that most points
of the region reach, on one horizontal axis for the twelve panels. A
horizontal line marks the depth of the 25 m class.

Every curve carries the interval of the bootstrap over blocks of the region
points as a band of its own colour.


Author: Arian Dialectaquiz
"""

import numpy as np
import xarray as xr
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D

import paper
from paper import config

# ==========================================================================
# SETTINGS
# ==========================================================================
OUTDIR = './sup_06_out/'
FIGNAME = 'sup_06_stratification'
VARIABLE = 'N2'                            # 'N2' or 'sigma_theta'
#        region  deepest depth drawn (m)
ROWS = [(1, 150.0),                        # southern slope
        (2, 150.0),                        # northern slope
        (3, 60.0),                         # southern shelf
        (4, 60.0)]                         # northern shelf
MIN_SHARE = 0.5                            # a depth is drawn where this share of
                                           # the points of the region reaches it
CLASS_DEPTH = 25.0                         # depth of the 25 m class (m)

# --- layout, heights in the units of HEIGHTS -------------------------------
FIGSIZE = (10.5, 12.4)
HEIGHTS = [2.0, 0.16, 2.0, 0.16, 2.0, 0.16, 2.0]
GS_LEFT, GS_RIGHT = 0.095, 0.955
GS_TOP, GS_BOTTOM = 0.955, 0.115
GS_WSPACE = 0.07
LABEL_X = 0.022

paper.apply_style(mpl)

# ==========================================================================
# DATA
# ==========================================================================
ds = xr.open_dataset(OUTDIR + 'sup_06_data.nc')
runs = [str(r) for r in ds.run.values]
releases = [str(r) for r in ds.release.values]
regions = [int(m) for m in ds.region.values]
depth = ds.depth.values
scale = 1e4 if VARIABLE == 'N2' else 1.0
field = scale*ds[VARIABLE].values          # run release region depth stat
share = ds.share.values                    # region depth
XLABEL = (r'squared buoyancy frequency (10$^{-4}$ s$^{-2}$)' if VARIABLE == 'N2'
          else r'potential density anomaly (kg m$^{-3}$)')

# ==========================================================================
# FIGURE AND GRID
# ==========================================================================
fig = plt.figure(figsize=FIGSIZE)
gs = gridspec.GridSpec(nrows=len(HEIGHTS), ncols=len(releases),
                       height_ratios=HEIGHTS, hspace=0.0, wspace=GS_WSPACE,
                       left=GS_LEFT, right=GS_RIGHT, top=GS_TOP, bottom=GS_BOTTOM)
letters = iter('abcdefghijkl')

# ==========================================================================
# ONE ROW FOR EACH REGION
# ==========================================================================
# what each row draws, and one horizontal range for the twelve panels
drawn = []
for reg, deepest in ROWS:
    ig = regions.index(reg)
    shown = (share[ig] >= MIN_SHARE) & (depth <= deepest)
    v = np.where(shown[None, None, :, None], field[:, :, ig], np.nan)
    if not np.isfinite(v).any():
        raise SystemExit(f'{paper.REGION_NAMES[reg]}, no depth above {deepest:.0f} m '
                         f'is reached by {100*MIN_SHARE:.0f} % of its points')
    drawn.append(v)
lo = min(np.nanmin(v[..., 1]) for v in drawn)
hi = max(np.nanmax(v[..., 2]) for v in drawn)
if VARIABLE == 'N2':
    lo = min(lo, 0.0)

for irow, (reg, deepest) in enumerate(ROWS):
    v = drawn[irow]
    for il, rel in enumerate(releases):
        ax = fig.add_subplot(gs[2*irow, il])
        ax.axhline(CLASS_DEPTH, color='gray', linestyle='dotted', linewidth=1.0,
                   zorder=1)
        for ir, run in enumerate(runs):
            st = paper.RUN_STYLE[run]
            ax.fill_betweenx(depth, v[ir, il, :, 1], v[ir, il, :, 2],
                             color=st['color'], alpha=paper.INTERVAL_ALPHA,
                             linewidth=0, zorder=2)
            ax.plot(v[ir, il, :, 0], depth, color=st['color'], linestyle=st['ls'],
                    linewidth=st['lw'], zorder=3)
        ax.set_ylim(deepest, 0.0)
        ax.set_xlim(lo - 0.04*(hi - lo), hi + 0.04*(hi - lo))
        ax.grid(True, which='major', **paper.GRID_STYLE)
        ax.tick_params(labelleft=(il == 0), labelbottom=(irow == len(ROWS) - 1))
        if irow == 0:
            ax.set_title(f'{rel} {config.RELEASE_LABELS[rel]}', pad=8,
                         fontsize=paper.FONT, fontweight='bold')
        if irow == len(ROWS) - 1 and il == len(releases)//2:
            ax.set_xlabel(XLABEL)
        if il == len(releases) - 1:
            ax.text(1.03, 0.5, paper.REGION_NAMES[reg], transform=ax.transAxes,
                    rotation=270, va='center', ha='left', fontsize=paper.FONT)
        ax.text(0.97, 0.05, f'({next(letters)})', transform=ax.transAxes,
                va='bottom', ha='right', **paper.PANEL)

fig.text(LABEL_X, 0.5*(GS_TOP + GS_BOTTOM), 'depth (m)', rotation=90, va='center',
         ha='center', fontsize=paper.FONT)
hand = [Line2D([0], [0], color=paper.RUN_STYLE[r]['color'],
               linestyle=paper.RUN_STYLE[r]['ls'], linewidth=paper.RUN_STYLE[r]['lw'],
               label=paper.RUN_STYLE[r]['label']) for r in runs]
hand.append(Line2D([0], [0], color='gray', linestyle='dotted', linewidth=1.0,
                   label='depth of the 25 m class'))
fig.legend(handles=hand, loc='lower center', bbox_to_anchor=(0.53, 0.012),
           ncol=5, frameon=False, handlelength=2.6, columnspacing=1.6)

# ==========================================================================
# SAVE
# ==========================================================================
name = FIGNAME + ('' if VARIABLE == 'N2' else '_density')
fig.savefig(OUTDIR + name + '.png', dpi=paper.DPI)
fig.savefig(OUTDIR + name + '.pdf', dpi=paper.DPI)
print('saved', OUTDIR + name + '.png and .pdf')

"""
fig_05_plot.py
==============
Figure 5 of the manuscript, what the tide changes, alone and through the storm.
Reads fig_05_data.nc written by fig_05_compute.py and draws, for the elements
released in one region, the run with the tide against the run without it in
three situations (columns),

  without the atmosphere   tidal run against background run, the three
                           releases together
  storm release            storm and tide run against storm run in R2
  wake release             storm and tide run against storm run in R3

and four rows, laid out as Figure 2,

  rows 1 and 2   the subinertial end of the Lagrangian rotary spectrum, at
                 the surface and at 25 m, whose level at zero frequency is
                 the eddy diffusivity
  rows 3 and 4   the running eddy diffusivity, at the surface and at 25 m,
                 with the window over which its plateau is read

Every curve carries the interval of the block bootstrap as a band of its own
colour. The numbers behind the figure are in the two tables written by the
compute.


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

# ==========================================================================
# SETTINGS
# ==========================================================================
OUTDIR = './fig_05_out/'
FIGNAME = 'fig_05_tide'
REGION = 1                                 # 1 southern slope, 2 northern slope
CLASSES = ['surf', 'z25']
CLASS_LABEL = {'surf': 'surface', 'z25': '25 m'}
#           title                              runs             case
COLUMNS = [('tide alone\nR1 to R3', ('BACK', 'TIDE'), 'R1 to R3'),
           ('storm release\nR2', ('WIND', 'FULL'), 'R2'),
           ('wake release\nR3', ('WIND', 'FULL'), 'R3')]

# --- layout, heights in the units of HEIGHTS -------------------------------
FIGSIZE = (10.5, 11.8)
#          spectra gap  spectra gap   lags  gap   lags
HEIGHTS = [2.00, 0.16, 2.00, 1.25, 2.00, 0.16, 2.00]
GS_LEFT, GS_RIGHT = 0.105, 0.955
GS_TOP, GS_BOTTOM = 0.915, 0.105
GS_WSPACE = 0.07
LABEL_X = 0.022                            # position of the two shared labels

SPEC_FREQ_LIM = (-0.6, 0.6)                # cpd, the subinertial end of the spectrum
LAG_TICKS = [0, 24, 48, 72, 96]

paper.apply_style(mpl)

# ==========================================================================
# DATA
# ==========================================================================
ds = xr.open_dataset(OUTDIR + 'fig_05_data.nc')
runs = [str(r) for r in ds.run.values]
cases = [str(c) for c in ds.case.values]
classes = [str(c) for c in ds.eclass.values]
ig = [int(m) for m in ds.region.values].index(REGION)
freq, lags = ds.freq.values, ds.lag.values
spec = ds.spec.values[:, :, :, ig]         # class run case freq stat
kappa = ds.kappa.values[:, :, :, ig]       # class run case lag stat
print(f'region {paper.REGION_NAMES[REGION]}, {int(ds.n_blocks.values[ig])} blocks')

shown = (freq >= SPEC_FREQ_LIM[0]) & (freq <= SPEC_FREQ_LIM[1])
used = [(runs.index(r), cases.index(case)) for _, pair, case in COLUMNS for r in pair]
spec_top = max(np.nanmax(spec[:, ir, ik][:, shown, 2]) for ir, ik in used)
kap_lo = min(0.0, min(np.nanmin(kappa[:, ir, ik, :, 1]) for ir, ik in used))
kap_hi = max(np.nanmax(kappa[:, ir, ik, :, 2]) for ir, ik in used)

# ==========================================================================
# FIGURE AND GRID
# ==========================================================================
fig = plt.figure(figsize=FIGSIZE)
gs = gridspec.GridSpec(nrows=len(HEIGHTS), ncols=len(COLUMNS),
                       height_ratios=HEIGHTS, hspace=0.0, wspace=GS_WSPACE,
                       left=GS_LEFT, right=GS_RIGHT, top=GS_TOP, bottom=GS_BOTTOM)
letters = iter('abcdefghijkl')

# ==========================================================================
# ROWS 1 AND 2, THE SUBINERTIAL END OF THE LAGRANGIAN ROTARY SPECTRUM
# ==========================================================================
for row, c in zip((0, 2), CLASSES):
    ic = classes.index(c)
    for icol, (title, pair, case) in enumerate(COLUMNS):
        ax = fig.add_subplot(gs[row, icol])
        ax.axvline(0.0, color='gray', linestyle='solid', linewidth=0.6, zorder=1)
        for run in pair:
            st = paper.RUN_STYLE[run]
            s = spec[ic, runs.index(run), cases.index(case)]
            ax.fill_between(freq, s[:, 1], s[:, 2], color=st['color'],
                            alpha=paper.INTERVAL_ALPHA, linewidth=0, zorder=2)
            ax.plot(freq, s[:, 0], color=st['color'], linestyle=st['ls'],
                    linewidth=st['lw'], zorder=3)
        ax.set_xlim(*SPEC_FREQ_LIM)
        ax.set_ylim(0.0, 1.22*spec_top)                     # room for the letter
        ax.set_xticks([-0.5, 0.0, 0.5])
        ax.grid(True, which='major', **paper.GRID_STYLE)
        ax.tick_params(labelleft=(icol == 0), labelbottom=(row == 2))
        if row == 2:
            ax.set_xlabel('frequency (cpd)')
            ax.text(0.0, -0.33, 'clockwise', transform=ax.transAxes, ha='left',
                    va='top', fontsize=paper.SMALL, style='italic')
            ax.text(1.0, -0.33, 'anticlockwise', transform=ax.transAxes,
                    ha='right', va='top', fontsize=paper.SMALL, style='italic')
        if row == 0:
            ax.set_title(title, fontsize=paper.FONT, fontweight='bold', pad=8)
        if icol == len(COLUMNS) - 1:
            ax.text(1.03, 0.5, CLASS_LABEL[c], transform=ax.transAxes,
                    rotation=270, va='center', ha='left', fontsize=paper.FONT)
        ax.text(0.03, 0.95, f'({next(letters)})', transform=ax.transAxes,
                va='top', **paper.PANEL)

# ==========================================================================
# ROWS 3 AND 4, THE RUNNING EDDY DIFFUSIVITY
# ==========================================================================
for row, c in zip((4, 6), CLASSES):
    ic = classes.index(c)
    for icol, (title, pair, case) in enumerate(COLUMNS):
        ax = fig.add_subplot(gs[row, icol])
        ax.axvspan(*paper.PLATEAU_H, color=paper.BAND_SHADE, linewidth=0, zorder=0)
        ax.axhline(0.0, color='gray', linestyle='solid', linewidth=0.6, zorder=1)
        for run in pair:
            st = paper.RUN_STYLE[run]
            k = kappa[ic, runs.index(run), cases.index(case)]
            ax.fill_between(lags, k[:, 1], k[:, 2], color=st['color'],
                            alpha=paper.INTERVAL_ALPHA, linewidth=0, zorder=2)
            ax.plot(lags, k[:, 0], color=st['color'], linestyle=st['ls'],
                    linewidth=st['lw'], zorder=3)
        ax.set_xlim(0.0, paper.LAG_MAX_H)
        ax.set_ylim(kap_lo - 0.04*(kap_hi - kap_lo), kap_hi + 0.22*(kap_hi - kap_lo))
        ax.set_xticks(LAG_TICKS)
        ax.grid(True, which='major', **paper.GRID_STYLE)
        ax.tick_params(labelleft=(icol == 0), labelbottom=(row == 6))
        if row == 6:
            ax.set_xlabel('time lag (h)')
        if icol == len(COLUMNS) - 1:
            ax.text(1.03, 0.5, CLASS_LABEL[c], transform=ax.transAxes,
                    rotation=270, va='center', ha='left', fontsize=paper.FONT)
        ax.text(0.03, 0.95, f'({next(letters)})', transform=ax.transAxes,
                va='top', **paper.PANEL)

# one label for each pair of rows, centred on the pair
unit = (GS_TOP - GS_BOTTOM)/sum(HEIGHTS)
fig.text(LABEL_X, GS_TOP - unit*0.5*sum(HEIGHTS[:3]),
         r'Lagrangian rotary spectrum (m$^{2}$ s$^{-2}$ cpd$^{-1}$)',
         rotation=90, va='center', ha='center', fontsize=paper.FONT)
fig.text(LABEL_X, GS_BOTTOM + unit*0.5*sum(HEIGHTS[4:]),
         r'running eddy diffusivity (m$^{2}$ s$^{-1}$)', rotation=90,
         va='center', ha='center', fontsize=paper.FONT)

hand = [Line2D([0], [0], color=paper.RUN_STYLE[r]['color'],
               linestyle=paper.RUN_STYLE[r]['ls'], linewidth=paper.RUN_STYLE[r]['lw'],
               label=paper.RUN_STYLE[r]['label']) for r in runs]
fig.legend(handles=hand, loc='lower center', bbox_to_anchor=(0.53, 0.012),
           ncol=4, frameon=False, handlelength=2.6, columnspacing=2.0)

# ==========================================================================
# SAVE
# ==========================================================================
name = FIGNAME if REGION == 1 else f'{FIGNAME}_region{REGION}'
fig.savefig(OUTDIR + name + '.png', dpi=paper.DPI)
fig.savefig(OUTDIR + name + '.pdf', dpi=paper.DPI)
print('saved', OUTDIR + name + '.png and .pdf')

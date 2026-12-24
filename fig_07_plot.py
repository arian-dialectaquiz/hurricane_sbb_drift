"""
fig_07_plot.py
==============
Figure of what the tide changed, the figure that takes the place of the table
of the ratios of the run with the tide to the run without it. Reads
fig_05_data.nc written by fig_05_compute.py, so no compute is run again.

Three columns, the three comparisons of the tide figure,

  tide alone       tidal run over background run, the three releases together
  storm release    full run over storm run in R2
  wake release     full run over storm run in R3

and one row for each quantity, the three kinetic energies, the Lagrangian
integral time scale and the three eddy diffusivities. Every quantity carries
two symbols, the surface above and 25 m below, each at its ratio on a line
that spans the interval of the paired block bootstrap. The horizontal axis is
logarithmic and the same in the three columns, so a ratio of one half and a
ratio of two lie at the same distance from the line at one. A symbol is filled
where its interval leaves one out and open where it holds one.


Author: Arian Dialectaquiz
"""

import os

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
DATA = './fig_05_out/fig_05_data.nc'
OUTDIR = './fig_07_out/'
os.makedirs(OUTDIR, exist_ok=True)
FIGNAME = 'fig_07_tide_ratios'
REGION = 1                                 # 1 southern slope, 2 northern slope
CLASSES = ['surf', 'z25']
CLASS_MARKER = {'surf': 'o', 'z25': 's'}
CLASS_OFFSET = {'surf': -0.17, 'z25': 0.17}                 # surface above 25 m
#           title                  pair in the data file              case
#                                  0 tidal run over background run
#                                  1 full run over storm run
COLUMNS = [('tide alone\nR1 to R3', 0, 'R1 to R3'),
           ('storm release\nR2', 1, 'R2'),
           ('wake release\nR3', 1, 'R3')]
# the rows from top to bottom, in groups set apart by a gap
GROUPS = [['subinertial kinetic energy', 'near-inertial kinetic energy',
           'eddy kinetic energy'],
          ['Lagrangian integral time scale'],
          ['eddy diffusivity', 'cross-isobath eddy diffusivity',
           'along-isobath eddy diffusivity']]
GROUP_GAP = 0.55                           # gap between two groups in rows

X_LIM = (0.4, 2.5)                         # the same ratio on both sides of one
X_TICKS = [0.5, 0.7, 1.0, 1.4, 2.0]
SIDE_GAP = 1.07                            # the words lower and higher sit this
SIDE_Y = -0.95                             # ratio from the line at one, at this row
MARKER_SIZE = 8.0
LINE_WIDTH = 2.2

# --- layout ------------------------------------------------------------------
FIGSIZE = (10.5, 6.9)
GS_LEFT, GS_RIGHT = 0.305, 0.975
GS_TOP, GS_BOTTOM = 0.875, 0.205
GS_WSPACE = 0.07

paper.apply_style(mpl)

# ==========================================================================
# DATA
# ==========================================================================
ds = xr.open_dataset(DATA)
cases = [str(c) for c in ds.case.values]
classes = [str(c) for c in ds.eclass.values]
quantities = [str(q) for q in ds.quantity.values]
ig = [int(m) for m in ds.region.values].index(REGION)
ratio = ds.ratio.values[:, :, :, ig]       # class pair case quantity stat
print(f'region {paper.REGION_NAMES[REGION]}, {int(ds.n_blocks.values[ig])} blocks')

# position of every row, with a gap between two groups
rows, y = [], 0.0
for group in GROUPS:
    for name in group:
        rows.append((name, y))
        y += 1.0
    y += GROUP_GAP
y_last = rows[-1][1]

# ==========================================================================
# FIGURE AND GRID
# ==========================================================================
fig = plt.figure(figsize=FIGSIZE)
gs = gridspec.GridSpec(nrows=1, ncols=len(COLUMNS), wspace=GS_WSPACE,
                       left=GS_LEFT, right=GS_RIGHT, top=GS_TOP, bottom=GS_BOTTOM)
letters = iter('abc')

# ==========================================================================
# THE THREE PANELS, ONE COMPARISON IN EACH
# ==========================================================================
for icol, (title, ip, case) in enumerate(COLUMNS):
    ax = fig.add_subplot(gs[0, icol])
    ik = cases.index(case)
    for j, (name, yr) in enumerate(rows):
        if j % 2 == 0:                                     # a band every other row
            ax.axhspan(yr - 0.5, yr + 0.5, color=paper.BAND_SHADE, alpha=0.55,
                       linewidth=0, zorder=0)
        iq = quantities.index(name)
        for c in CLASSES:
            st = paper.CLASS_STYLE[c]
            val, lo, hi = ratio[classes.index(c), ip, ik, iq]
            yc = yr + CLASS_OFFSET[c]
            leaves_one_out = (lo > 1.0) or (hi < 1.0)
            ax.plot([lo, hi], [yc, yc], color=st['color'], linestyle=st['ls'],
                    linewidth=LINE_WIDTH, solid_capstyle='butt',
                    dash_capstyle='butt', zorder=3)
            ax.plot(val, yc, linestyle='none', marker=CLASS_MARKER[c],
                    markersize=MARKER_SIZE, markeredgecolor=st['color'],
                    markeredgewidth=1.6,
                    markerfacecolor=st['color'] if leaves_one_out else 'white',
                    zorder=4)
    ax.axvline(1.0, color='dimgray', linestyle='solid', linewidth=1.3, zorder=2)
    ax.set_xscale('log')
    ax.set_xlim(*X_LIM)
    ax.set_xticks(X_TICKS)
    ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda t, _: f'{t:g}'))
    ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.set_ylim(y_last + 0.65, -1.45)                      # room for the letter
    ax.set_yticks([yr for _, yr in rows])
    ax.set_yticklabels([name for name, _ in rows] if icol == 0 else [])
    ax.tick_params(axis='y', length=0)
    ax.grid(True, which='major', axis='x', **paper.GRID_STYLE)
    ax.set_title(title, fontsize=paper.FONT, fontweight='bold', pad=8)
    # which side of the line at one is which, in the room above the first row
    ax.text(1.0/SIDE_GAP, SIDE_Y, 'lower', ha='right', va='center',
            fontsize=paper.SMALL, style='italic')
    ax.text(SIDE_GAP, SIDE_Y, 'higher', ha='left', va='center',
            fontsize=paper.SMALL, style='italic')
    if icol == len(COLUMNS)//2:
        ax.set_xlabel('ratio of the run with the tide to the run without it')
    ax.text(0.035, 0.975, f'({next(letters)})', transform=ax.transAxes,
            va='top', **paper.PANEL)

hand = [Line2D([0], [0], color=paper.CLASS_STYLE[c]['color'],
               linestyle=paper.CLASS_STYLE[c]['ls'], linewidth=LINE_WIDTH,
               marker=CLASS_MARKER[c], markersize=MARKER_SIZE,
               markerfacecolor=paper.CLASS_STYLE[c]['color'],
               markeredgecolor=paper.CLASS_STYLE[c]['color'],
               label=paper.CLASS_STYLE[c]['label']) for c in CLASSES]
hand += [Line2D([0], [0], linestyle='none', marker='o', markersize=MARKER_SIZE,
                markerfacecolor='gray', markeredgecolor='gray',
                markeredgewidth=1.6, label='95 % interval leaves 1 out'),
         Line2D([0], [0], linestyle='none', marker='o', markersize=MARKER_SIZE,
                markerfacecolor='white', markeredgecolor='gray',
                markeredgewidth=1.6, label='95 % interval holds 1')]
fig.legend(handles=hand, loc='lower center', bbox_to_anchor=(0.5, 0.012),
           ncol=4, frameon=False, handlelength=2.6, columnspacing=2.0)

# ==========================================================================
# SAVE
# ==========================================================================
name = FIGNAME if REGION == 1 else f'{FIGNAME}_region{REGION}'
fig.savefig(OUTDIR + name + '.png', dpi=paper.DPI)
fig.savefig(OUTDIR + name + '.pdf', dpi=paper.DPI)
print('saved', OUTDIR + name + '.png and .pdf')

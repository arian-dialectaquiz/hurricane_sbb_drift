"""
sup_04_plot.py
==============
Figure S4 of the Supplementary Material, the sensitivity of the results to
the definition of the mean flow and to the length of the record. Reads
sup_04_data.nc written by sup_04_compute.py and draws, for the elements
released in one region, against the side of the box of the mean flow (left)
and against the length of the record (right),

  (a, b)  the ratio of the eddy kinetic energy of the storm run to that of
          its reference run in the storm release
  (c, d)  the same ratio for the eddy diffusivity
  (e, f)  the dispersive efficiency of the energy the storm adds
  (g, h)  the ratio of the eddy diffusivity of the tidal run to that of the
          background run over the three releases

for the surface class and for the 25 m class. Every curve carries the
interval of the block bootstrap as a band of its own colour, a symbol marks
each value that was computed and a vertical line the choice of the methods.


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
OUTDIR = './sup_04_out/'
FIGNAME = 'sup_04_sensitivity'
REGION = 1                                 # 1 southern slope, 2 northern slope
STORM_PAIR = 0                             # 0 storm over background
                                           # 1 storm and tide over tide
TIDE_PAIR = 0                              # 0 tide over background
                                           # 1 storm and tide over storm
STORM_CASE = 'R2'                          # release of rows 1 to 3
TIDE_CASE = 'R1 to R3'                     # releases of row 4
CLASSES = ['surf', 'z25']

# --- layout, heights in the units of HEIGHTS -------------------------------
FIGSIZE = (9.0, 11.2)
HEIGHTS = [2.0, 0.22, 2.0, 0.22, 2.0, 0.22, 2.0]
GS_LEFT, GS_RIGHT = 0.170, 0.965
GS_TOP, GS_BOTTOM = 0.965, 0.115
GS_WSPACE = 0.07
MARKER = 5.5

paper.apply_style(mpl)

# ==========================================================================
# DATA
# ==========================================================================
ds = xr.open_dataset(OUTDIR + 'sup_04_data.nc').sel(region=REGION)
box, days = ds.box_km.values, ds.record_days.values
regional = ds.regional_mean.values.astype(bool)
std_box, std_days = float(paper.BOX_KM), float(config.RELEASE_DAYS)
by_box = np.flatnonzero((days == std_days) & regional)
by_box = by_box[np.argsort(box[by_box])]
by_days = np.flatnonzero((box == std_box) & regional)
by_days = by_days[np.argsort(days[by_days])]
storm = ds.storm.isel(storm_pair=STORM_PAIR).sel(case=STORM_CASE)   # variant class q stat
tide = ds.tide.isel(tide_pair=TIDE_PAIR).sel(case=TIDE_CASE)
s_name = str(ds.storm_pair.values[STORM_PAIR]).split(' over ')
t_name = str(ds.tide_pair.values[TIDE_PAIR]).split(' over ')
print(f'region {paper.REGION_NAMES[REGION]}  {" over ".join(s_name)} in {STORM_CASE}'
      f'  {" over ".join(t_name)} in {TIDE_CASE}')

s_lab = [paper.RUN_STYLE[r]['label'] for r in s_name]
t_lab = [paper.RUN_STYLE[r]['label'] for r in t_name]
#        values (variant class stat)                         label                 line at
ROWS = [(storm.sel(storm_quantity='eddy kinetic energy ratio').values,
         f'eddy kinetic energy\n{s_lab[0]} over {s_lab[1]}', 1.0),
        (storm.sel(storm_quantity='eddy diffusivity ratio').values,
         f'eddy diffusivity\n{s_lab[0]} over {s_lab[1]}', 1.0),
        (storm.sel(storm_quantity='dispersive efficiency').values,
         'dispersive efficiency', 0.0),
        (tide.sel(quantity='eddy diffusivity').values,
         f'eddy diffusivity\n{t_lab[0]} over {t_lab[1]}', 1.0)]
COLUMNS = [(by_box, box, 'side of the box of the mean flow (km)', std_box),
           (by_days, days, 'length of the record (days)', std_days)]
classes = [str(c) for c in ds.eclass.values]

# ==========================================================================
# FIGURE AND GRID
# ==========================================================================
fig = plt.figure(figsize=FIGSIZE)
gs = gridspec.GridSpec(nrows=len(HEIGHTS), ncols=len(COLUMNS),
                       height_ratios=HEIGHTS, hspace=0.0, wspace=GS_WSPACE,
                       left=GS_LEFT, right=GS_RIGHT, top=GS_TOP, bottom=GS_BOTTOM)
letters = iter('abcdefgh')

# ==========================================================================
# THE EIGHT PANELS
# ==========================================================================
for irow, (values, label, reference) in enumerate(ROWS):
    shown = np.concatenate([values[sel] for sel, _, _, _ in COLUMNS])
    lo = min(reference, np.nanmin(shown[..., 1]))
    hi = max(reference, np.nanmax(shown[..., 2]))
    for icol, (sel, x, xlabel, standard) in enumerate(COLUMNS):
        ax = fig.add_subplot(gs[2*irow, icol])
        ax.axvline(standard, color='gray', linestyle='dotted', linewidth=1.0, zorder=1)
        ax.axhline(reference, color='gray', linestyle='solid', linewidth=0.6, zorder=1)
        for c in CLASSES:
            st = paper.CLASS_STYLE[c]
            v = values[sel, classes.index(c)]
            ax.fill_between(x[sel], v[:, 1], v[:, 2], color=st['color'],
                            alpha=paper.INTERVAL_ALPHA, linewidth=0, zorder=2)
            ax.plot(x[sel], v[:, 0], color=st['color'], linestyle=st['ls'],
                    linewidth=1.8, marker='o', markersize=MARKER, zorder=3)
        ax.set_xticks(x[sel])
        ax.xaxis.set_major_formatter(mpl.ticker.FormatStrFormatter('%g'))
        pad = 0.06*(x[sel].max() - x[sel].min())
        ax.set_xlim(x[sel].min() - pad, x[sel].max() + pad)
        ax.set_ylim(lo - 0.08*(hi - lo), hi + 0.30*(hi - lo))   # room for the letter
        ax.grid(True, which='major', **paper.GRID_STYLE)
        ax.tick_params(labelleft=(icol == 0), labelbottom=(irow == len(ROWS) - 1))
        if irow == len(ROWS) - 1:
            ax.set_xlabel(xlabel)
        if icol == 0:
            ax.set_ylabel(label)
        ax.text(0.03, 0.95, f'({next(letters)})', transform=ax.transAxes, va='top',
                **paper.PANEL)

fig.align_ylabels()
hand = [Line2D([0], [0], color=paper.CLASS_STYLE[c]['color'],
               linestyle=paper.CLASS_STYLE[c]['ls'], linewidth=1.8, marker='o',
               markersize=MARKER, label=paper.CLASS_STYLE[c]['label'])
        for c in CLASSES]
hand.append(Line2D([0], [0], color='gray', linestyle='dotted', linewidth=1.0,
                   label='choice of the methods'))
fig.legend(handles=hand, loc='lower center',
           bbox_to_anchor=(0.5*(GS_LEFT + GS_RIGHT), 0.012), ncol=3, frameon=False,
           handlelength=2.6, columnspacing=2.0)

# ==========================================================================
# SAVE
# ==========================================================================
name = FIGNAME + ('' if (REGION, STORM_PAIR, TIDE_PAIR) == (1, 0, 0)
                  else f'_region{REGION}_storm{STORM_PAIR}_tide{TIDE_PAIR}')
fig.savefig(OUTDIR + name + '.png', dpi=paper.DPI)
fig.savefig(OUTDIR + name + '.pdf', dpi=paper.DPI)
print('saved', OUTDIR + name + '.png and .pdf')

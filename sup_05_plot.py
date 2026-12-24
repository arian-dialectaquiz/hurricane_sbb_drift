"""
sup_05_plot.py
==============
Figure S5 of the Supplementary Material, the pattern correlation of the
subinertial surface velocity between the runs. Reads sup_05_data.nc written
by sup_05_compute.py and draws, for the four regions, the correlation through
the simulation of the eddies of

  the two pairs of runs that differ by the storm (background and storm, tide
  and storm with tide)

  the two pairs of runs that differ by the tide (background and tide, storm
  and storm with tide)

with the three releases shaded. The colour of a curve is that of the agent by
which its two runs differ and the line style says whether the other agent is
present. Every curve carries the interval of the bootstrap over blocks of the
region points as a band of its own colour.



Author: Arian Dialectaquiz
"""

import numpy as np
import xarray as xr
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.dates as mdates
from matplotlib.lines import Line2D

import paper

# ==========================================================================
# SETTINGS
# ==========================================================================
OUTDIR = './sup_05_out/'
FIGNAME = 'sup_05_pattern_correlation'
MEASURE = 'correlation'                    # 'correlation' or 'speed_ratio'
#          region of each panel, row by row
PANELS = [[1, 2],                          # southern slope, northern slope
          [3, 4]]                          # southern shelf, northern shelf

# --- layout, heights in the units of HEIGHTS -------------------------------
FIGSIZE = (10.5, 7.6)
HEIGHTS = [2.6, 0.30, 2.6]
GS_LEFT, GS_RIGHT = 0.085, 0.975
GS_TOP, GS_BOTTOM = 0.905, 0.175
GS_WSPACE = 0.06
TICK_DAYS = 6

paper.apply_style(mpl)

# ==========================================================================
# DATA
# ==========================================================================
ds = xr.open_dataset(OUTDIR + 'sup_05_data.nc')
time = ds.time.values.astype('datetime64[s]')
pairs = [str(p) for p in ds.pair.values]
regions = [int(m) for m in ds.region.values]
values = ds[MEASURE].values                # pair region time stat
if MEASURE == 'correlation':
    ylim, ylabel = (0.0, 1.0), 'pattern correlation of the subinertial surface velocity'
else:
    top = float(np.nanmax(values[..., 2]))
    ylim, ylabel = (0.0, 1.05*top), 'ratio of the rms subinertial surface speeds'

# ==========================================================================
# FIGURE AND GRID
# ==========================================================================
fig = plt.figure(figsize=FIGSIZE)
gs = gridspec.GridSpec(nrows=len(HEIGHTS), ncols=2, height_ratios=HEIGHTS,
                       hspace=0.0, wspace=GS_WSPACE, left=GS_LEFT, right=GS_RIGHT,
                       top=GS_TOP, bottom=GS_BOTTOM)
letters = iter('abcd')
ticks = np.arange(paper.RELEASES['R1'], time[-1] + np.timedelta64(1, 'h'),
                  np.timedelta64(24*TICK_DAYS, 'h'))

# ==========================================================================
# THE FOUR REGIONS
# ==========================================================================
for irow, row in enumerate(PANELS):
    for icol, reg in enumerate(row):
        ax = fig.add_subplot(gs[2*irow, icol])
        ig = regions.index(reg)
        for r, t0 in paper.RELEASES.items():
            ax.axvspan(t0, paper.RELEASE_END[r], color=paper.RELEASE_SHADE[r],
                       alpha=paper.RELEASE_ALPHA, linewidth=0, zorder=0)
            if irow == 0:
                mid = t0 + (paper.RELEASE_END[r] - t0)//2
                ax.text(mdates.date2num(mid.astype('datetime64[ms]').astype(object)),
                        1.03, r, transform=ax.get_xaxis_transform(), ha='center',
                        va='bottom', fontsize=paper.SMALL)
        if MEASURE != 'correlation':
            ax.axhline(1.0, color='gray', linestyle='solid', linewidth=0.6, zorder=1)
        for name, st in paper.PAIR_STYLE.items():
            v = values[pairs.index(name), ig]
            ax.fill_between(time, v[:, 1], v[:, 2], color=st['color'],
                            alpha=paper.INTERVAL_ALPHA, linewidth=0, zorder=2)
            ax.plot(time, v[:, 0], color=st['color'], linestyle=st['ls'],
                    linewidth=st['lw'], zorder=3)
        ax.set_xlim(time[0], time[-1])
        ax.set_ylim(*ylim)
        ax.set_xticks(mdates.date2num(ticks.astype('datetime64[ms]').astype(object)))
        ax.xaxis.set_major_formatter(mdates.DateFormatter(paper.DATE_FORMAT))
        ax.grid(True, which='major', **paper.GRID_STYLE)
        ax.tick_params(labelleft=(icol == 0), labelbottom=(irow == len(PANELS) - 1))
        ax.text(0.5, 0.05, paper.REGION_NAMES[reg], transform=ax.transAxes,
                ha='center', va='bottom', fontsize=paper.FONT, fontweight='bold',
                bbox=dict(facecolor='white', edgecolor='none', alpha=0.75, pad=2.0))
        ax.text(0.03, 0.05, f'({next(letters)})', transform=ax.transAxes,
                va='bottom', **paper.PANEL)

fig.text(0.022, 0.5*(GS_TOP + GS_BOTTOM), ylabel, rotation=90, va='center',
         ha='center', fontsize=paper.FONT)
hand = [Line2D([0], [0], color=st['color'], linestyle=st['ls'], linewidth=st['lw'],
               label=st['label']) for st in paper.PAIR_STYLE.values()]
fig.legend(handles=hand, loc='lower center',
           bbox_to_anchor=(0.5*(GS_LEFT + GS_RIGHT), 0.012), ncol=2, frameon=False,
           handlelength=2.6, columnspacing=3.0)

# ==========================================================================
# SAVE
# ==========================================================================
name = FIGNAME + ('' if MEASURE == 'correlation' else '_speed_ratio')
fig.savefig(OUTDIR + name + '.png', dpi=paper.DPI)
fig.savefig(OUTDIR + name + '.pdf', dpi=paper.DPI)
print('saved', OUTDIR + name + '.png and .pdf')

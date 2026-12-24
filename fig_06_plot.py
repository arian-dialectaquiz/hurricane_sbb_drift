"""
fig_06_plot.py
==============
Figure of the eddy kinetic energy, the Lagrangian integral time scale and the
eddy diffusivity of the four runs in the three releases, the figure that takes
the place of the table of the four runs. Reads fig_05_data.nc written by
fig_05_compute.py, so no compute is run again.

Three rows, one for each quantity in the order of their product,

  eddy kinetic energy  x  Lagrangian integral time scale  =  eddy diffusivity

and two columns, the surface and 25 m. In every panel the three releases stand
side by side and each holds the four runs, the two without wind stress on the
left and the two with it on the right. A run is a symbol at its value on a box
that spans the interval of the block bootstrap. Nothing joins the releases,
since they are separate cases.

The three rows are logarithmic and span the same ratio over the same height.
A ratio between two runs is therefore a vertical distance, the same distance
in every panel, and a rise of the eddy kinetic energy met by an equal fall of
the integral time scale leaves the eddy diffusivity where it was. The bar at
the right of each row is a factor of two.


Author: Arian Dialectaquiz
"""

import os
import textwrap

import numpy as np
import xarray as xr
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.transforms as mtransforms
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

import paper
from paper import config

# ==========================================================================
# SETTINGS
# ==========================================================================
DATA = './fig_05_out/fig_05_data.nc'
OUTDIR = './fig_06_out/'
os.makedirs(OUTDIR, exist_ok=True)
FIGNAME = 'fig_06_runs'
REGION = 1                                 # 1 southern slope, 2 northern slope
CLASSES = ['surf', 'z25']
CLASS_LABEL = {'surf': 'surface', 'z25': '25 m'}
#        quantity in the data file           label of the axis                  scale
ROWS = [('eddy kinetic energy',
         r'eddy kinetic energy (10$^{-4}$ m$^{2}$ s$^{-2}$)', 1e4),
        ('Lagrangian integral time scale',
         'Lagrangian integral time scale (h)', 1.0),
        ('eddy diffusivity',
         r'eddy diffusivity (m$^{2}$ s$^{-1}$)', 1.0)]

# --- the four runs inside one release, without wind stress then with it -----
RUN_OFFSET = {'BACK': -0.31, 'TIDE': -0.12, 'WIND': 0.12, 'FULL': 0.31}
BOX_WIDTH = 0.15                           # width of the interval box
BOX_ALPHA = 0.32
MARKER_SIZE = 7.0
NOTE_WIDTH = 12                            # characters in a line under a release

# --- the logarithmic axes ---------------------------------------------------
PAD = 1.10                                 # room beyond the widest interval
TOP_ROOM = 1.32                            # room above it for the panel letter
TICK_MANTISSAS = [1.0, 1.5, 2.0, 3.0, 5.0, 7.0]
RULER = 2.0                                # ratio that the bar at the right spans

# --- layout, heights in the units of HEIGHTS -------------------------------
FIGSIZE = (10.5, 10.9)
#          energy gap   time  gap  diffusivity
HEIGHTS = [2.60, 0.20, 2.60, 0.20, 2.60]
GS_LEFT, GS_RIGHT = 0.105, 0.915
GS_TOP, GS_BOTTOM = 0.945, 0.155
GS_WSPACE = 0.06

paper.apply_style(mpl)

# ==========================================================================
# DATA
# ==========================================================================
ds = xr.open_dataset(DATA)
runs = [str(r) for r in ds.run.values]
cases = [str(c) for c in ds.case.values]
classes = [str(c) for c in ds.eclass.values]
quantities = [str(q) for q in ds.quantity.values]
releases = list(paper.RELEASES)
ig = [int(m) for m in ds.region.values].index(REGION)
Q = ds.Q.values[:, :, :, ig]               # class run case quantity stat
print(f'region {paper.REGION_NAMES[REGION]}, {int(ds.n_blocks.values[ig])} blocks')

# value, low and high of every row, as (class, run, release, stat)
ics = [classes.index(c) for c in CLASSES]
iks = [cases.index(r) for r in releases]
field = []
for name, _, scale in ROWS:
    v = scale*Q[:, :, :, quantities.index(name)]
    field.append(v[np.ix_(ics, range(len(runs)), iks)])

# one ratio from bottom to top for the three rows, each centred on its values
centre = [float(np.sqrt(np.nanmin(v[..., 1])*np.nanmax(v[..., 2]))) for v in field]
half = PAD*max(float(np.sqrt(np.nanmax(v[..., 2])/np.nanmin(v[..., 1])))
               for v in field)
limits = [(c/half, c*half*TOP_ROOM) for c in centre]


def ticks_between(lo, hi):
    """Round values between lo and hi, for a logarithmic axis."""
    out = [m*10.0**k for k in range(-2, 6) for m in TICK_MANTISSAS]
    return [t for t in out if lo*1.02 <= t <= hi/1.02]


# ==========================================================================
# FIGURE AND GRID
# ==========================================================================
fig = plt.figure(figsize=FIGSIZE)
gs = gridspec.GridSpec(nrows=len(HEIGHTS), ncols=len(CLASSES),
                       height_ratios=HEIGHTS, hspace=0.0, wspace=GS_WSPACE,
                       left=GS_LEFT, right=GS_RIGHT, top=GS_TOP, bottom=GS_BOTTOM)
letters = iter('abcdef')
left_axes = []

# ==========================================================================
# THE SIX PANELS, ONE QUANTITY IN EACH ROW AND ONE DEPTH IN EACH COLUMN
# ==========================================================================
for irow, (name, label, _) in enumerate(ROWS):
    v = field[irow]
    for icol, c in enumerate(CLASSES):
        ax = fig.add_subplot(gs[2*irow, icol])
        for il in range(1, len(releases)):                  # between two releases
            ax.axvline(il - 0.5, color='gray', linestyle='solid', linewidth=0.6,
                       alpha=0.6, zorder=1)
        for il in range(len(releases)):
            for ir, run in enumerate(runs):
                st = paper.RUN_STYLE[run]
                x = il + RUN_OFFSET[run]
                val, lo, hi = v[icol, ir, il]
                ax.add_patch(Rectangle((x - 0.5*BOX_WIDTH, lo), BOX_WIDTH, hi - lo,
                                       facecolor=st['color'], alpha=BOX_ALPHA,
                                       edgecolor='none', zorder=2))
                ax.plot([x - 0.5*BOX_WIDTH, x + 0.5*BOX_WIDTH], [val, val],
                        color=st['color'], linestyle='solid', linewidth=2.0,
                        solid_capstyle='butt', zorder=3)
                ax.plot(x, val, linestyle='none', marker=paper.RUN_MARKER[run],
                        markersize=MARKER_SIZE, markerfacecolor=st['color'],
                        markeredgecolor='white', markeredgewidth=0.8, zorder=4)
        ax.set_yscale('log')
        ax.set_ylim(*limits[irow])
        ax.set_yticks(ticks_between(*limits[irow]))
        ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda t, _: f'{t:g}'))
        ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())
        ax.set_xlim(-0.5, len(releases) - 0.5)
        ax.set_xticks(range(len(releases)))
        ax.set_xticklabels([f'{r}\n' + textwrap.fill(config.RELEASE_LABELS[r],
                                                     NOTE_WIDTH) for r in releases],
                           linespacing=1.25)
        ax.grid(True, which='major', axis='y', **paper.GRID_STYLE)
        ax.tick_params(labelleft=(icol == 0), labelbottom=(irow == len(ROWS) - 1))
        ax.tick_params(axis='x', length=0)
        if icol == 0:
            ax.set_ylabel(label)
            left_axes.append(ax)
        if irow == 0:
            ax.set_title(CLASS_LABEL[c], pad=8, fontsize=paper.FONT,
                         fontweight='bold')
        if icol == len(CLASSES) - 1:
            # the same ratio as the same length in the three rows
            blend = mtransforms.blended_transform_factory(ax.transAxes, ax.transData)
            y0, y1 = centre[irow]/np.sqrt(RULER), centre[irow]*np.sqrt(RULER)
            ax.plot([1.06, 1.06], [y0, y1], transform=blend, color='black',
                    linewidth=1.3, solid_capstyle='butt', clip_on=False)
            for y in (y0, y1):
                ax.plot([1.045, 1.075], [y, y], transform=blend, color='black',
                        linewidth=1.3, solid_capstyle='butt', clip_on=False)
            ax.text(1.09, centre[irow], rf'$\times${RULER:g}', transform=blend,
                    va='center', ha='left', fontsize=paper.SMALL)
        ax.text(0.03, 0.95, f'({next(letters)})', transform=ax.transAxes,
                va='top', **paper.PANEL)

fig.align_ylabels(left_axes)

hand = [Line2D([0], [0], linestyle='none', marker=paper.RUN_MARKER[r],
               markersize=MARKER_SIZE + 1.0,
               markerfacecolor=paper.RUN_STYLE[r]['color'], markeredgecolor='white',
               markeredgewidth=0.8, label=paper.RUN_STYLE[r]['label']) for r in runs]
hand.append(Patch(facecolor='gray', alpha=BOX_ALPHA, edgecolor='none',
                  label='95 % interval'))
fig.legend(handles=hand, loc='lower center', bbox_to_anchor=(0.51, 0.012),
           ncol=5, frameon=False, handletextpad=0.5, columnspacing=2.0)

# ==========================================================================
# SAVE
# ==========================================================================
name = FIGNAME if REGION == 1 else f'{FIGNAME}_region{REGION}'
fig.savefig(OUTDIR + name + '.png', dpi=paper.DPI)
fig.savefig(OUTDIR + name + '.pdf', dpi=paper.DPI)
print('saved', OUTDIR + name + '.png and .pdf')

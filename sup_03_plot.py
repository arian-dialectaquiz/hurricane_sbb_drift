"""
sup_03_plot.py
==============
Figure S3 of the Supplementary Material, how far each release is from
stationary and how the elements spread through it. Reads sup_03_data.nc
written by sup_03_compute.py and draws, for the elements released in one
region, with the three releases in columns and the four runs in every panel,

  rows 1 and 2   the eddy kinetic energy of the residual velocity at every
                 time since the release, at the surface and at 25 m, on a
                 logarithmic axis

  rows 3 and 4   the variance of the displacement by the residual velocity
                 since the release, at the surface and at 25 m, whose growth
                 rate is twice the eddy diffusivity

Every curve carries the interval of the block bootstrap as a band of its own
colour.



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
OUTDIR = './sup_03_out/'
FIGNAME = 'sup_03_spreading'
REGION = 1                                 # 1 southern slope, 2 northern slope
CLASSES = ['surf', 'z25']
CLASS_LABEL = {'surf': 'surface', 'z25': '25 m'}

# --- layout, heights in the units of HEIGHTS -------------------------------
FIGSIZE = (10.5, 11.6)
#          energy gap  energy gap  spread gap  spread
HEIGHTS = [1.55, 0.16, 1.55, 0.50, 2.20, 0.16, 2.20]
GS_LEFT, GS_RIGHT = 0.105, 0.955
GS_TOP, GS_BOTTOM = 0.945, 0.115
GS_WSPACE = 0.07
LABEL_X = 0.024                            # position of the two shared labels
DAY_TICKS = [0, 3, 6, 9]

paper.apply_style(mpl)

# ==========================================================================
# DATA
# ==========================================================================
ds = xr.open_dataset(OUTDIR + 'sup_03_data.nc').sel(region=REGION)
runs = [str(r) for r in ds.run.values]
releases = [str(r) for r in ds.release.values]
classes = [str(c) for c in ds.eclass.values]
days = ds.day.values
energy = 1e4*ds.energy.values              # class run release day stat
spread = 1e-6*ds.displacement_variance.values                     # km2
print(f'region {paper.REGION_NAMES[REGION]}')

e_lim = (10.0**np.floor(np.log10(np.nanmin(energy[..., 1]))),
         10.0**np.ceil(np.log10(np.nanmax(energy[..., 2])*1.6)))
s_top = 1.22*np.nanmax(spread[..., 2])

# ==========================================================================
# FIGURE AND GRID
# ==========================================================================
fig = plt.figure(figsize=FIGSIZE)
gs = gridspec.GridSpec(nrows=len(HEIGHTS), ncols=len(releases),
                       height_ratios=HEIGHTS, hspace=0.0, wspace=GS_WSPACE,
                       left=GS_LEFT, right=GS_RIGHT, top=GS_TOP, bottom=GS_BOTTOM)
letters = iter('abcdefghijkl')

# ==========================================================================
# THE TWELVE PANELS, ENERGY ABOVE AND SPREADING BELOW
# ==========================================================================
for field, rows, ylim, log in ((energy, (0, 2), e_lim, True),
                               (spread, (4, 6), (0.0, s_top), False)):
    for row, c in zip(rows, CLASSES):
        ic = classes.index(c)
        for il, rel in enumerate(releases):
            ax = fig.add_subplot(gs[row, il])
            for ir, run in enumerate(runs):
                st = paper.RUN_STYLE[run]
                v = field[ic, ir, il]
                ax.fill_between(days, v[:, 1], v[:, 2], color=st['color'],
                                alpha=paper.INTERVAL_ALPHA, linewidth=0, zorder=2)
                ax.plot(days, v[:, 0], color=st['color'], linestyle=st['ls'],
                        linewidth=st['lw'], zorder=3)
            if log:
                ax.set_yscale('log')
                ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())
            ax.set_xlim(0.0, float(config.RELEASE_DAYS))
            ax.set_ylim(*ylim)
            ax.set_xticks(DAY_TICKS)
            ax.grid(True, which='major', **paper.GRID_STYLE)
            ax.tick_params(labelleft=(il == 0), labelbottom=(row == 6))
            if row == 0:
                ax.set_title(f'{rel} {config.RELEASE_LABELS[rel]}', pad=8,
                             fontsize=paper.FONT, fontweight='bold')
            if row == 6 and il == len(releases)//2:
                ax.set_xlabel('time since the release (days)')
            if il == len(releases) - 1:
                ax.text(1.03, 0.5, CLASS_LABEL[c], transform=ax.transAxes,
                        rotation=270, va='center', ha='left', fontsize=paper.FONT)
            ax.text(0.03, 0.93, f'({next(letters)})', transform=ax.transAxes,
                    va='top', **paper.PANEL)

# one label for each pair of rows, centred on the pair
unit = (GS_TOP - GS_BOTTOM)/sum(HEIGHTS)
fig.text(LABEL_X, GS_TOP - unit*0.5*sum(HEIGHTS[:3]),
         r'eddy kinetic energy (10$^{-4}$ m$^{2}$ s$^{-2}$)',
         rotation=90, va='center', ha='center', fontsize=paper.FONT)
fig.text(LABEL_X, GS_BOTTOM + unit*0.5*sum(HEIGHTS[4:]),
         r'variance of the residual displacement (km$^{2}$)', rotation=90,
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

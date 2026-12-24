"""
fig_02_plot.py
==============
Figure 2 of the manuscript, energy and persistence of the residual Lagrangian
velocity of the elements released in one region. Reads the two files written
by fig_02_compute.py and draws, for the three releases in columns,

  rows 1 and 2   the Lagrangian rotary spectrum of the four runs, at the
                 surface and at 25 m, clockwise at negative and anticlockwise
                 at positive frequency

  rows 3 and 4   the running diffusivity of the four runs over lags of four
                 inertial periods, at the surface and at 25 m, with the window
                 over which its plateau is read

The spectra say where each agent puts its energy, and the running diffusivity
what that energy does. Its slope at the origin is the energy, its oscillation
the rotation of the velocity and its plateau the diffusivity, which is also
the level of the spectrum at zero frequency.

Every curve carries the interval of the block bootstrap as a band of its own
colour, read from fig_05_data.nc (written by fig_05_compute.py, which forms
the same curves from sums over blocks of release position). Without that file
the curves are drawn alone.

Written flat, one GridSpec whose rows include the gaps. Colours, line styles
and text sizes come from paper.py. 

Author: Arian Dialectaquiz
"""

import os

import numpy as np
import xarray as xr
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

import paper
from paper import config

# ==========================================================================
# SETTINGS
# ==========================================================================
OUTDIR = './fig_02_out/'
BOOTSTRAP = './fig_05_out/fig_05_data.nc'  # intervals of the curves
REGION = 1                                 # 1 southern slope, 2 northern slope,
                                           # 3 southern shelf, 4 northern shelf
FIGNAME = 'fig_02_energy_persistence'      # the region number is added when not 1
CLASSES = ['surf', 'z25']
CLASS_LABEL = {'surf': 'surface', 'z25': '25 m'}
PERSISTENCE = 'kappa'                      # 'kappa' running diffusivity
                                           # 'covariance' real part of R over 2

# --- layout, heights in the units of HEIGHTS -------------------------------
FIGSIZE = (10.5, 11.6)
#          spectra gap  spectra gap   lags  gap   lags
HEIGHTS = [2.00, 0.16, 2.00, 0.95, 2.00, 0.16, 2.00]
GS_LEFT, GS_RIGHT = 0.095, 0.955
GS_TOP, GS_BOTTOM = 0.925, 0.105
GS_WSPACE = 0.07
LABEL_X = 0.022                            # position of the two shared labels

# --- spectra ---------------------------------------------------------------
SPEC_FREQ_LIM = (-2.6, 2.6)                # cpd, negative is clockwise
SPEC_DECADES = 4.0                         # decades shown below the largest value

# --- lags ------------------------------------------------------------------
LAG_TICKS = [0, 24, 48, 72, 96]

paper.apply_style(mpl)

# ==========================================================================
# DATA
# ==========================================================================
data = {c: xr.open_dataset(OUTDIR + f'fig_02_data_{c}.nc') for c in CLASSES}
runs = [str(r) for r in data['surf'].run.values]
releases = [str(r) for r in data['surf'].release.values]
ig = [int(m) for m in data['surf'].region.values].index(REGION)
freq = data['surf'].freq.values
lags = data['surf'].lag.values

spec = {c: data[c].spec.values[:, :, ig, :] for c in CLASSES}       # run release freq
if PERSISTENCE == 'kappa':
    pers = {c: data[c].kappa.values[:, :, ig, :] for c in CLASSES}  # run release lag
    PERS_LABEL = r'running eddy diffusivity (m$^{2}$ s$^{-1}$)'
else:
    pers = {c: 0.5*data[c].R_re.values[:, :, ig, :] for c in CLASSES}
    PERS_LABEL = r'velocity autocovariance (m$^{2}$ s$^{-2}$)'

# interval of every curve, low and high (run release frequency or lag)
spec_ci, pers_ci = {}, {}
if os.path.isfile(BOOTSTRAP):
    with xr.open_dataset(BOOTSTRAP) as db:
        if 'case' in db.coords:
            for c in CLASSES:
                pick = dict(eclass=c, region=REGION, run=runs, case=releases)
                spec_ci[c] = db.spec.sel(**pick).transpose(
                    'run', 'case', 'freq', 'stat').values[..., 1:]
                if PERSISTENCE == 'kappa':
                    pers_ci[c] = db.kappa.sel(**pick).transpose(
                        'run', 'case', 'lag', 'stat').values[..., 1:]
if not spec_ci:
    print(f'no intervals, {BOOTSTRAP} not found or written by an older code')

F_BAND = paper.ni_band((REGION,))           # the near-inertial band of the region
print(f'region {paper.REGION_NAMES[REGION]}, near-inertial band '
      f'{F_BAND[0]:.3f} to {F_BAND[1]:.3f} cpd')

# ==========================================================================
# FIGURE AND GRID
# ==========================================================================
fig = plt.figure(figsize=FIGSIZE)
gs = gridspec.GridSpec(nrows=len(HEIGHTS), ncols=len(releases),
                       height_ratios=HEIGHTS, hspace=0.0, wspace=GS_WSPACE,
                       left=GS_LEFT, right=GS_RIGHT, top=GS_TOP, bottom=GS_BOTTOM)
letters = iter('abcdefghijkl')

# ==========================================================================
# ROWS 1 AND 2, LAGRANGIAN ROTARY SPECTRA
# ==========================================================================
shown = (freq >= SPEC_FREQ_LIM[0]) & (freq <= SPEC_FREQ_LIM[1])
spec_top = 10.0**np.ceil(np.log10(np.nanmax(
    [spec[c][:, :, shown] for c in CLASSES])))

for row, c in zip((0, 2), CLASSES):
    for il, rel in enumerate(releases):
        ax = fig.add_subplot(gs[row, il])
        ax.axvspan(*F_BAND, color=paper.BAND_SHADE, linewidth=0, zorder=0)
        for sgn in (-1.0, 1.0):
            ax.axvline(sgn*paper.M2_CPD, color='gray', linestyle='dotted',
                       linewidth=1.0, zorder=1)
        ax.axvline(0.0, color='gray', linestyle='solid', linewidth=0.6, zorder=1)
        for ir, run in enumerate(runs):
            st = paper.RUN_STYLE[run]
            if c in spec_ci:
                ax.fill_between(freq, spec_ci[c][ir, il, :, 0],
                                spec_ci[c][ir, il, :, 1], color=st['color'],
                                alpha=paper.INTERVAL_ALPHA, linewidth=0, zorder=2)
            ax.semilogy(freq, spec[c][ir, il], color=st['color'],
                        linestyle=st['ls'], linewidth=st['lw'], zorder=3)

        ax.set_xlim(*SPEC_FREQ_LIM)
        ax.set_ylim(spec_top*10.0**(-SPEC_DECADES), spec_top)
        ax.set_xticks([-2, -1, 0, 1, 2])
        ax.yaxis.set_major_locator(mpl.ticker.LogLocator(base=10.0, numticks=8))
        ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())
        ax.grid(True, which='major', **paper.GRID_STYLE)
        ax.tick_params(labelleft=(il == 0), labelbottom=(row == 2))
        if row == 2:
            ax.set_xlabel('frequency (cpd)')
        if row == 0:
            # names of the bands and of the release above the column
            top = ax.secondary_xaxis('top')
            top.set_xticks([-paper.M2_CPD, 0.5*sum(F_BAND), paper.M2_CPD])
            top.set_xticklabels(['M2', 'f', 'M2'], fontsize=paper.SMALL)
            top.tick_params(length=0, pad=2)
            ax.set_title(f'{rel} {config.RELEASE_LABELS[rel]}', pad=22,
                         fontsize=paper.FONT, fontweight='bold')
        if il == len(releases) - 1:
            ax.text(1.03, 0.5, CLASS_LABEL[c], transform=ax.transAxes,
                    rotation=270, va='center', ha='left', fontsize=paper.FONT)
        ax.text(0.03, 0.95, f'({next(letters)})', transform=ax.transAxes,
                va='top', **paper.PANEL)

# ==========================================================================
# ROWS 3 AND 4, PERSISTENCE OVER FOUR INERTIAL PERIODS
# ==========================================================================
for row, c in zip((4, 6), CLASSES):
    lo = min(0.0, float(np.nanmin(pers_ci.get(c, pers[c]))))
    hi = float(np.nanmax(pers_ci.get(c, pers[c])))
    for il, rel in enumerate(releases):
        ax = fig.add_subplot(gs[row, il])
        ax.axvspan(*paper.PLATEAU_H, color=paper.BAND_SHADE, linewidth=0,
                   zorder=0)
        ax.axhline(0.0, color='gray', linestyle='solid', linewidth=0.6, zorder=1)
        for ir, run in enumerate(runs):
            st = paper.RUN_STYLE[run]
            if c in pers_ci:
                ax.fill_between(lags, pers_ci[c][ir, il, :, 0],
                                pers_ci[c][ir, il, :, 1], color=st['color'],
                                alpha=paper.INTERVAL_ALPHA, linewidth=0, zorder=2)
            ax.plot(lags, pers[c][ir, il], color=st['color'], linestyle=st['ls'],
                    linewidth=st['lw'], zorder=3,
                    label=st['label'] if (row == 6 and il == 1) else None)

        ax.set_xlim(0.0, paper.LAG_MAX_H)
        ax.set_ylim(lo - 0.04*(hi - lo), hi + 0.22*(hi - lo))   # room for the letter
        ax.set_xticks(LAG_TICKS)
        ax.grid(True, which='major', **paper.GRID_STYLE)
        ax.tick_params(labelleft=(il == 0), labelbottom=(row == 6))
        if row == 6:
            ax.set_xlabel('time lag (h)')
        if il == len(releases) - 1:
            ax.text(1.03, 0.5, CLASS_LABEL[c], transform=ax.transAxes,
                    rotation=270, va='center', ha='left', fontsize=paper.FONT)
        ax.text(0.03, 0.95, f'({next(letters)})', transform=ax.transAxes,
                va='top', **paper.PANEL)
        if row == 6 and il == 1:
            ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.36), ncol=4,
                      frameon=False, handlelength=2.6, columnspacing=2.0)

# one label for each pair of rows, centred on the pair
unit = (GS_TOP - GS_BOTTOM)/sum(HEIGHTS)
y_spec = GS_TOP - unit*0.5*sum(HEIGHTS[:3])
y_pers = GS_BOTTOM + unit*0.5*sum(HEIGHTS[4:])
fig.text(LABEL_X, y_spec, r'Lagrangian rotary spectrum (m$^{2}$ s$^{-2}$ cpd$^{-1}$)',
         rotation=90, va='center', ha='center', fontsize=paper.FONT)
fig.text(LABEL_X, y_pers, PERS_LABEL, rotation=90, va='center', ha='center',
         fontsize=paper.FONT)

# ==========================================================================
# SAVE
# ==========================================================================
name = FIGNAME if REGION == 1 else f'{FIGNAME}_region{REGION}'
fig.savefig(OUTDIR + name + '.png', dpi=paper.DPI)
fig.savefig(OUTDIR + name + '.pdf', dpi=paper.DPI)
print('saved', OUTDIR + name + '.png and .pdf')

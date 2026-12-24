"""
fig_08_plot.py
==============
Figure 8 of the manuscript, what sets the decay time of the near-inertial
oscillation along the trajectories. Reads fig_08_data.nc written by
fig_08_compute.py and draws

  (a)     the relative vorticity of the subinertial flow over the Coriolis
          parameter, over the block of the grid that the particles of the
          region cross, on one day of the wake

  (b)     the frequency of the near-inertial oscillation along the
          trajectories minus the local inertial frequency, against the shift
          that the sampled vorticity predicts, both averaged over one inertial
          period, in bins of that shift, for the two classes, with the line of
          equal shifts

  (c)     the distribution, weighted by the near-inertial kinetic energy, of
          the two shifts of the frequency relative to the inertial frequency
          of the region, that of the latitude of the particle and that of the
          vorticity it samples

  (d, e)  the autocovariance of the near-inertial amplitudes over its value
          at zero lag, at the surface and at 25 m, as simulated, with every
          particle kept in phase, and with the phase shifted by the latitude,
          by the vorticity and by both

Every simulated curve carries the interval of the block bootstrap as a band of
its colour.

Author: Arian Dialectaquiz
"""

import os

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
import cmocean

import paper

# ==========================================================================
# SETTINGS
# ==========================================================================
OUTDIR = './fig_08_out/'
FIGNAME = 'fig_08_vorticity'
FIG01 = './fig_01_out/'                    # track, if fig_01_compute.py wrote it
PAIR = 0                                   # 0 storm run, 1 storm and tide run
CLASSES = ['surf', 'z25']
CLASS_TITLE = {'surf': 'surface', 'z25': '25 m'}
PDF_CLASS = 'surf'                         # class of the distributions of (c)
RELATION = 'relation'                      # 'relation' against the vorticity shift
                                           # 'relation_total' against both shifts
MIN_SHARE = 0.005                          # a bin is drawn where it holds this
                                           # share of the near-inertial energy

# --- layout ---------------------------------------------------------------
FIGSIZE = (10.5, 10.0)
#          map   gap   decay
HEIGHTS = [3.55, 1.30, 2.75]
GS_LEFT, GS_RIGHT = 0.085, 0.975
GS_TOP, GS_BOTTOM = 0.955, 0.150       # room below for the key of (c) to (e)
#              map  gap  relation
TOP_WIDTHS = [4.70, 2.10, 4.00]
BAR = [1.04, 0.0, 0.035, 1.0]          # colour bar, in the axes of the map
KEY_Y = 0.012                          # bottom of the key of (c) to (e)
#              pdf  gap  surface 25 m
LOW_WIDTHS = [3.10, 1.05, 3.30, 3.30]
LOW_WSPACE = 0.07

# --- map ------------------------------------------------------------------
ZETA_LIMIT = 0.3                           # colour scale of zeta over f
CMAP_ZETA = cmocean.cm.balance
ISOBATHS = [(100.0, 'dotted'), (1000.0, 'dashdot')]
LAND_COLOUR = 'lightgray'

# --- curves ---------------------------------------------------------------
SHIFT_LIM = (-0.16, 0.16)                  # axes of (b) and abscissa of (c)
LAG_TICKS = [0, 24, 48, 72, 96]
CURVE_STYLE = {
    'simulated': dict(color='black', ls='solid', lw=2.2, label='simulated'),
    'amplitude': dict(color='dimgray', ls='dotted', lw=1.6,
                      label='particles kept in phase'),
    'latitude': dict(color='peru', ls='dashed', lw=1.6,
                     label='phase shifted by the latitude'),
    'vorticity': dict(color='royalblue', ls='dashdot', lw=1.6,
                      label='phase shifted by the vorticity'),
    'both': dict(color='darkviolet', ls='solid', lw=1.6,
                 label='phase shifted by both'),
}
BANDED = ('simulated', 'both')             # curves drawn with their interval
# axes of (b). omega is the frequency of the near-inertial oscillation along
# the trajectory, f the local Coriolis parameter and f_R that of the region
X_LABEL = {'relation': r'$-\zeta\,/\,2|f|$',
           'relation_total': r'$(|f| - |f_R| - \zeta/2)\,/\,|f_R|$'}
Y_LABEL = {'relation': r'$(\omega - |f|)\,/\,|f|$',
           'relation_total': r'$(\omega - |f_R|)\,/\,|f_R|$'}

paper.apply_style(mpl)

# ==========================================================================
# DATA
# ==========================================================================
ds = xr.open_dataset(OUTDIR + 'fig_08_data.nc')
classes = [str(c) for c in ds.eclass.values]
run = str(ds.erun.values[PAIR])
lags = ds.lag.values
xb = ds.bin.values
xp = ds.pdfbin.values
sign_f = float(ds.attrs['sign_f'])
print(f'{paper.RUN_STYLE[run]["label"]} run  release {ds.attrs["release"]}  '
      f'{paper.REGION_NAMES[int(ds.attrs["region"])]}')

with xr.open_dataset(paper.GRID_FILE) as g:
    lon_rho, lat_rho = g.lon_rho.values, g.lat_rho.values
    h = g.h.values
    mask_rho = g.mask_rho.values if 'mask_rho' in g else np.ones(h.shape)

track = None
if os.path.isfile(FIG01 + 'fig_01_track.csv'):
    track = pd.read_csv(FIG01 + 'fig_01_track.csv', parse_dates=['time'])

fig = plt.figure(figsize=FIGSIZE)
gs = gridspec.GridSpec(3, 1, height_ratios=HEIGHTS, hspace=0.0, left=GS_LEFT,
                       right=GS_RIGHT, top=GS_TOP, bottom=GS_BOTTOM)
gs_top = gs[0].subgridspec(1, 3, width_ratios=TOP_WIDTHS, wspace=0.0)
gs_low = gs[2].subgridspec(1, 4, width_ratios=LOW_WIDTHS, wspace=LOW_WSPACE)
letters = iter('abcdefgh')

# ==========================================================================
# (a) THE RELATIVE VORTICITY THAT THE PARTICLES SAMPLE
# ==========================================================================
ax_a = fig.add_subplot(gs_top[0, 0])
if 'map_zeta_over_f' in ds:
    mlon, mlat = ds.map_lon.values, ds.map_lat.values
    mz = sign_f*ds.map_zeta_over_f.values      # positive where cyclonic
    mesh = ax_a.pcolormesh(mlon, mlat, mz, cmap=CMAP_ZETA, vmin=-ZETA_LIMIT,
                           vmax=ZETA_LIMIT, shading='auto', rasterized=True,
                           zorder=2)
    below, above = np.nanmin(mz) < -ZETA_LIMIT, np.nanmax(mz) > ZETA_LIMIT
    extend = ('both' if below and above else 'min' if below else
              'max' if above else 'neither')
    lon_lim = (float(np.nanmin(mlon)), float(np.nanmax(mlon)))
    lat_lim = (float(np.nanmin(mlat)), float(np.nanmax(mlat)))
    ax_a.pcolormesh(lon_rho, lat_rho, np.where(mask_rho > 0.5, np.nan, 1.0),
                    cmap=mpl.colors.ListedColormap([LAND_COLOUR]), shading='auto',
                    rasterized=True, zorder=3)
    for depth, ls in ISOBATHS:
        ax_a.contour(lon_rho, lat_rho, np.where(mask_rho > 0.5, h, np.nan),
                     levels=[depth], colors='black', linestyles=ls,
                     linewidths=0.9, zorder=4)
    if track is not None:
        hu = (track.type == 'HU').values
        ax_a.plot(track.lon[hu], track.lat[hu], color=paper.HURRICANE_COLOUR,
                  linestyle='solid', linewidth=2.0, zorder=5)
    ax_a.set_xlim(*lon_lim)
    ax_a.set_ylim(*lat_lim)
    ax_a.set_aspect(1.0/np.cos(np.radians(np.mean(lat_lim))), adjustable='box',
                    anchor='C')
    ax_a.xaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
    ax_a.yaxis.set_major_locator(mpl.ticker.MaxNLocator(5))
    ax_a.xaxis.set_major_formatter(
        mpl.ticker.FuncFormatter(lambda v, _: f'{abs(v):g}\N{DEGREE SIGN}W'))
    ax_a.yaxis.set_major_formatter(
        mpl.ticker.FuncFormatter(lambda v, _: f'{abs(v):g}\N{DEGREE SIGN}S'))
    day = pd.Timestamp(ds.attrs['map_time']).strftime(paper.DATE_FORMAT)
    ax_a.set_title(f'{CLASS_TITLE[ds.attrs["map_class"]]} on {day}',
                   fontsize=paper.FONT, fontweight='bold', pad=6)
    cax = ax_a.inset_axes(BAR)
    cb = fig.colorbar(mesh, cax=cax, orientation='vertical', extend=extend)
    cb.ax.tick_params(labelsize=paper.TICK, length=3)
    cb.outline.set_linewidth(0.6)
    cb.set_label(r'$\zeta/f$', fontsize=paper.FONT + 2)
    hand = [Line2D([0], [0], color='black', linestyle=ls, linewidth=0.9,
                   label=f'{depth:.0f} m') for depth, ls in ISOBATHS]
    if track is not None:
        hand.append(Line2D([0], [0], color=paper.HURRICANE_COLOUR, linewidth=2.0,
                           label='track at hurricane stage'))
    ax_a.legend(handles=hand, loc='upper center', bbox_to_anchor=(0.5, -0.09),
                ncol=len(hand), frameon=False, handlelength=2.2,
                columnspacing=1.4, borderaxespad=0.0)
ax_a.text(0.03, 0.97, f'({next(letters)})', transform=ax_a.transAxes, va='top',
          zorder=10, **paper.PANEL)

# ==========================================================================
# (b) THE FREQUENCY ALONG THE TRAJECTORIES AGAINST THE VORTICITY SHIFT
# ==========================================================================
ax_b = fig.add_subplot(gs_top[0, 2])
ax_b.plot(SHIFT_LIM, SHIFT_LIM, color='gray', linestyle='dotted', linewidth=1.4,
          zorder=1)
ax_b.axhline(0.0, color='gray', linewidth=0.6, zorder=1)
ax_b.axvline(0.0, color='gray', linewidth=0.6, zorder=1)
for c in CLASSES:
    ic = classes.index(c)
    st = paper.CLASS_STYLE[c]
    val = ds[RELATION].values[ic, PAIR]                 # bin by value, lo, hi
    keep = ds[RELATION + '_share'].values[ic, PAIR] >= MIN_SHARE
    y = np.where(keep[:, None], val, np.nan)
    ax_b.fill_between(xb, y[:, 1], y[:, 2], color=st['color'],
                      alpha=paper.INTERVAL_ALPHA, linewidth=0, zorder=2)
    ax_b.plot(xb, y[:, 0], color=st['color'], linestyle=st['ls'], linewidth=1.8,
              zorder=3)
ax_b.set_xlim(*SHIFT_LIM)
ax_b.set_ylim(*SHIFT_LIM)
ax_b.set_aspect('equal', adjustable='box', anchor='C')
ax_b.set_xlabel(X_LABEL[RELATION], fontsize=paper.FONT + 1)
ax_b.set_ylabel(Y_LABEL[RELATION], fontsize=paper.FONT + 1)
ax_b.grid(True, which='major', **paper.GRID_STYLE)
hand = [Line2D([0], [0], color=paper.CLASS_STYLE[c]['color'],
               linestyle=paper.CLASS_STYLE[c]['ls'], linewidth=1.8,
               label=paper.CLASS_STYLE[c]['label']) for c in CLASSES]
hand.append(Line2D([0], [0], color='gray', linestyle='dotted', linewidth=1.4,
                   label='equal shifts'))
ax_b.legend(handles=hand, loc='lower center', bbox_to_anchor=(0.5, 1.02), ncol=3,
            frameon=False, handlelength=2.0, columnspacing=1.2, borderaxespad=0.0)
ax_b.text(0.03, 0.97, f'({next(letters)})', transform=ax_b.transAxes, va='top',
          **paper.PANEL)

# ==========================================================================
# (c) THE TWO SHIFTS OF THE FREQUENCY AMONG THE PARTICLES
# ==========================================================================
ax_c = fig.add_subplot(gs_low[0, 0])
ic = classes.index(PDF_CLASS)
ax_c.axvline(0.0, color='gray', linewidth=0.6, zorder=1)
for part in ('latitude', 'vorticity'):
    st = CURVE_STYLE[part]
    ax_c.step(xp, ds[f'pdf_{part}'].values[ic, PAIR], where='mid',
              color=st['color'], linestyle=st['ls'], linewidth=st['lw'], zorder=3)
ax_c.set_xlim(*SHIFT_LIM)
ax_c.set_ylim(bottom=0.0)
ax_c.set_xlabel('frequency shift over |f|')
ax_c.set_ylabel('near-inertial kinetic energy\nper unit shift')
ax_c.grid(True, which='major', **paper.GRID_STYLE)
ax_c.text(0.03, 0.96, f'({next(letters)})', transform=ax_c.transAxes, va='top',
          **paper.PANEL)

# ==========================================================================
# (d, e) THE DECAY OF THE NEAR-INERTIAL AUTOCOVARIANCE AND WHAT SETS IT
# ==========================================================================
for col, c in enumerate(CLASSES):
    ax = fig.add_subplot(gs_low[0, 2 + col])
    ic = classes.index(c)
    for part, st in CURVE_STYLE.items():
        cur = ds[f'curve_{part}'].values[ic, PAIR]      # lag by value, lo, hi
        if part in BANDED:
            ax.fill_between(lags, cur[:, 1], cur[:, 2], color=st['color'],
                            alpha=paper.INTERVAL_ALPHA, linewidth=0, zorder=2)
        ax.plot(lags, cur[:, 0], color=st['color'], linestyle=st['ls'],
                linewidth=st['lw'], zorder=4 if part == 'simulated' else 3)
    ax.set_xlim(0.0, paper.LAG_MAX_H)
    ax.set_ylim(0.0, 1.1)
    ax.set_xticks(LAG_TICKS)
    ax.set_xlabel('time lag (h)')
    ax.tick_params(labelleft=(col == 0))
    if col == 0:
        ax.set_ylabel('near-inertial velocity\nautocovariance over its\n'
                      'value at zero lag')
    ax.set_title(CLASS_TITLE[c], fontsize=paper.FONT, fontweight='bold', pad=6)
    ax.grid(True, which='major', **paper.GRID_STYLE)
    ax.text(0.96, 0.96, f'({next(letters)})', transform=ax.transAxes, va='top',
            ha='right', **paper.PANEL)

hand = [Line2D([0], [0], color=st['color'], linestyle=st['ls'], linewidth=st['lw'],
               label=st['label']) for st in CURVE_STYLE.values()]
fig.legend(handles=hand, loc='lower center',
           bbox_to_anchor=(0.5*(GS_LEFT + GS_RIGHT), KEY_Y), ncol=3,
           frameon=False, handlelength=2.4, columnspacing=1.5)

# ==========================================================================
# SAVE
# ==========================================================================
name = FIGNAME + ('' if (PAIR, RELATION) == (0, 'relation')
                  else f'_pair{PAIR}' + ('' if RELATION == 'relation' else '_total'))
fig.savefig(OUTDIR + name + '.png', dpi=paper.DPI)
fig.savefig(OUTDIR + name + '.pdf', dpi=paper.DPI)
print('saved', OUTDIR + name + '.png and .pdf')

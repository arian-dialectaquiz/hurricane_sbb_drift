"""
sup_07_plot.py
==============
Figure S7 of the Supplementary Material, the maps of Figure 4 for the pair of
runs, the releases and the classes that the main text does not show. Reads
fig_04_data.nc written by fig_04_compute.py (no new computation) and writes
one page of nine maps for each entry of PAGES, laid out and coloured as
Figure 4,

  column 1   ratio of the storm run to its reference run of the eddy kinetic
             energy
  column 2   the same ratio for the eddy diffusivity across the isobaths
  column 3   and along the isobaths

at the release position of the water. The classes of the ratio and their
colours are those of Figure 4, so a colour is the same multiplication in
every map of the paper.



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
from matplotlib.patches import Patch
import cartopy
import cartopy.crs as ccrs
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter

import paper

# ==========================================================================
# SETTINGS
# ==========================================================================
DATA = './fig_04_out/fig_04_data.nc'
OUTDIR = './sup_07_out/'
os.makedirs(OUTDIR, exist_ok=True)
FIG01 = './fig_01_out/'                    # bathymetry and track
#         name of the page                  storm run and reference   class and release of each row
PAGES = [('sup_07a_maps_storm', ('WIND', 'BACK'),
          [('surf', 'R1'), ('z25', 'R1'), ('z25', 'R2')]),
         ('sup_07b_maps_storm_with_tide', ('FULL', 'TIDE'),
          [('surf', 'R2'), ('surf', 'R3'), ('z25', 'R3')]),
         ('sup_07c_maps_storm_with_tide', ('FULL', 'TIDE'),
          [('surf', 'R1'), ('z25', 'R1'), ('z25', 'R2')])]
CLASS_LABEL = {'surf': 'surface', 'z25': '25 m'}
COLUMNS = [('sigma2', 'eddy\nkinetic energy'),
           ('kappa_across', 'cross-isobath\neddy diffusivity'),
           ('kappa_along', 'along-isobath\neddy diffusivity')]

# --- layout, heights in the units of HEIGHTS -------------------------------
FIGSIZE = (10.5, 10.4)
#          maps  gap   maps  gap   maps  gap   colourbar
HEIGHTS = [3.00, 0.12, 3.00, 0.12, 3.00, 0.62, 0.15]
GS_LEFT, GS_RIGHT = 0.075, 0.955
GS_TOP, GS_BOTTOM = 0.940, 0.075
GS_WSPACE = 0.04
KEY_ROOM = 0.24                            # room left of the colour scale for the key

# --- maps ------------------------------------------------------------------
NATURAL_EARTH = True                       # False draws no land beyond the model mask
LON_LIM = (-51.4, -40.6)
LAT_LIM = (-30.5, -22.4)
LAND_COLOUR = 'lightgray'
NOT_POSITIVE = 'darkgray'                  # a plateau of one of the runs is not positive
BOUNDS = [0.2, 0.32, 0.5, 0.8, 1.25, 2.0, 3.2, 5.0]       # classes of the ratio
ISOBATHS = [(100.0, 'dotted', '100 m'), (1000.0, 'dashdot', '1000 m')]

paper.apply_style(mpl)

# ==========================================================================
# DATA
# ==========================================================================
ds = xr.open_dataset(DATA)
g = xr.open_dataset(FIG01 + 'fig_01_data.nc')
try:
    track = pd.read_csv(FIG01 + 'fig_01_track.csv', parse_dates=['time'])
except FileNotFoundError:
    track = None

runs = [str(r) for r in ds.run.values]
releases = [str(r) for r in ds.release.values]
classes = [str(c) for c in ds.eclass.values]
lon, lat = ds.lon.values, ds.lat.values
lon_rho, lat_rho, h, mask_rho = (g.lon_rho.values, g.lat_rho.values, g.h.values,
                                 g.mask_rho.values)
CMAP, norm = paper.class_colormap(BOUNDS)

# ==========================================================================
# ONE PAGE FOR EACH ENTRY OF PAGES
# ==========================================================================
for name, PAIR, ROWS in PAGES:
    a, b = runs.index(PAIR[0]), runs.index(PAIR[1])

    # ratio of every map, and the nodes where one of the two plateaus is not positive
    ratio, flagged = {}, {}
    for c, rel in ROWS:
        ic, il = classes.index(c), releases.index(rel)
        for key, _ in COLUMNS:
            num, den = ds[key].values[ic, a, il], ds[key].values[ic, b, il]
            with np.errstate(invalid='ignore', divide='ignore'):
                bad = (num <= 0) | (den <= 0)
                ratio[c, rel, key] = np.where(bad, np.nan, num/den)
            flagged[c, rel, key] = np.where(bad, 1.0, np.nan)

    everything = np.concatenate([v[np.isfinite(v)] for v in ratio.values()])
    below, above = (everything < BOUNDS[0]).any(), (everything > BOUNDS[-1]).any()
    extend = ('both' if below and above else 'min' if below else
              'max' if above else 'neither')

    # ----------------------------------------------------------------------
    # figure and grid
    # ----------------------------------------------------------------------
    fig = plt.figure(figsize=FIGSIZE)
    gs = gridspec.GridSpec(nrows=len(HEIGHTS), ncols=len(COLUMNS),
                           height_ratios=HEIGHTS, hspace=0.0, wspace=GS_WSPACE,
                           left=GS_LEFT, right=GS_RIGHT, top=GS_TOP, bottom=GS_BOTTOM)
    letters = iter('abcdefghi')

    # ----------------------------------------------------------------------
    # the nine maps
    # ----------------------------------------------------------------------
    for irow, (c, rel) in enumerate(ROWS):
        for icol, (key, title) in enumerate(COLUMNS):
            ax = fig.add_subplot(gs[2*irow, icol], projection=ccrs.PlateCarree())
            mesh = ax.pcolormesh(lon, lat, ratio[c, rel, key], cmap=CMAP, norm=norm,
                                 shading='nearest', rasterized=True, zorder=2,
                                 transform=ccrs.PlateCarree())
            ax.pcolormesh(lon, lat, flagged[c, rel, key],
                          cmap=mpl.colors.ListedColormap([NOT_POSITIVE]),
                          shading='nearest', rasterized=True, zorder=2,
                          transform=ccrs.PlateCarree())
            for depth, ls, _ in ISOBATHS:
                ax.contour(lon_rho, lat_rho, np.where(mask_rho > 0.5, h, np.nan),
                           levels=[depth], colors='black', linestyles=ls,
                           linewidths=0.8, zorder=3, transform=ccrs.PlateCarree())
            if track is not None and icol == 0:
                hu = (track.type == 'HU').values
                ax.plot(track.lon[hu], track.lat[hu], color=paper.HURRICANE_COLOUR,
                        linestyle='solid', linewidth=2.0, zorder=4,
                        transform=ccrs.PlateCarree())

            ax.set_aspect('auto')
            ax.set_xlim(*LON_LIM)
            ax.set_ylim(*LAT_LIM)
            if NATURAL_EARTH:
                ax.add_feature(cartopy.feature.LAND, facecolor=LAND_COLOUR, zorder=1)
                ax.coastlines(linewidth=0.5, zorder=5)
            else:
                ax.pcolormesh(lon_rho, lat_rho, np.where(mask_rho > 0.5, np.nan, 1.0),
                              cmap=mpl.colors.ListedColormap([LAND_COLOUR]),
                              shading='auto', rasterized=True, zorder=1,
                              transform=ccrs.PlateCarree())
            gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True, linewidth=0.0)
            gl.top_labels = gl.right_labels = False
            gl.left_labels = (icol == 0)
            gl.bottom_labels = (irow == len(ROWS) - 1)
            gl.xlocator = mpl.ticker.FixedLocator(np.arange(-50, -42, 3))
            gl.ylocator = mpl.ticker.FixedLocator(np.arange(-30, -21, 2))
            gl.xformatter, gl.yformatter = LongitudeFormatter(), LatitudeFormatter()
            gl.xlabel_style = gl.ylabel_style = {'size': paper.TICK}

            if irow == 0:
                ax.set_title(title, fontsize=paper.FONT, fontweight='bold', pad=6)
            if icol == len(COLUMNS) - 1:
                ax.text(1.03, 0.5, f'{rel} {CLASS_LABEL[c]}', transform=ax.transAxes,
                        rotation=270, va='center', ha='left', fontsize=paper.FONT)
            ax.text(0.03, 0.96, f'({next(letters)})', transform=ax.transAxes,
                    va='top', zorder=10, **paper.PANEL)

    # ----------------------------------------------------------------------
    # colour scale and key, below the maps
    # ----------------------------------------------------------------------
    sub = gs[-1, 1:].subgridspec(1, 2, width_ratios=[KEY_ROOM, 1.0], wspace=0.0)
    cax = fig.add_subplot(sub[0, 1])
    cb = fig.colorbar(mesh, cax=cax, orientation='horizontal', extend=extend,
                      ticks=BOUNDS, spacing='uniform')
    cb.ax.set_xticklabels([f'{v:g}' for v in BOUNDS])
    cb.ax.tick_params(labelsize=paper.TICK, length=3)
    cb.outline.set_linewidth(0.6)
    cb.set_label(f'ratio of the {paper.RUN_STYLE[PAIR[0]]["label"]} run to the '
                 f'{paper.RUN_STYLE[PAIR[1]]["label"]} run', fontsize=paper.FONT)

    kax = fig.add_subplot(gs[-2:, 0])
    kax.axis('off')
    hand = [Line2D([0], [0], color='black', linestyle=ls, linewidth=0.9, label=lab)
            for _, ls, lab in ISOBATHS]
    if track is not None:
        hand.append(Line2D([0], [0], color=paper.HURRICANE_COLOUR, linewidth=2.0,
                           label='track at hurricane stage'))
    hand.append(Patch(facecolor=NOT_POSITIVE, edgecolor='none', label='diffusivity not positive'))
    kax.legend(handles=hand, loc='lower left', bbox_to_anchor=(-0.02, -0.55), ncol=2,
               frameon=False, fontsize=paper.SMALL, handlelength=2.2,
               columnspacing=1.2, labelspacing=0.35)

    # ----------------------------------------------------------------------
    # save
    # ----------------------------------------------------------------------
    fig.savefig(OUTDIR + name + '.png', dpi=paper.DPI)
    fig.savefig(OUTDIR + name + '.pdf', dpi=paper.DPI)
    print('saved', OUTDIR + name + '.png and .pdf')
    plt.close(fig)

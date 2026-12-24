"""
fig_01_plot.py
==============
Figure 1 of the manuscript on the dispersion of the South Brazil Bight under
Hurricane Catarina. Reads fig_01_data.nc and fig_01_track.csv written by
fig_01_compute.py and draws

  (a) the shelf with the track of the storm, the release grid coloured by the
      four regions of Table 1 and the two wind stress stations
  (b) inertial period against latitude, on the latitude axis of (a), with the
      periods of the diurnal constituents and of half the M2 frequency
  (c) wind stress at the two stations, with the three releases
  (d) coastal elevation, its semidiurnal band and the envelope of that band
  (e) rotary spectra of the surface velocity of the four runs over the
      southern sector, for the storm and the wake together

The panels follow the order of the text, where the shelf and its frequencies
come first, then the forcing in time, then the tide at the time of the
releases, and last what each agent adds in frequency, which is the question
the Lagrangian spectra of Figure 2 take up.

Written flat. Every panel is a block of its own between the settings and the
save, and the layout is one GridSpec whose rows include the gaps, so every
height can be set in place. All colours are named colours and come from
paper.py, as do the text sizes. 

Author: Arian Dialectaquiz
"""

import ast

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
import cartopy
import cartopy.crs as ccrs
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
import cmocean

import paper

# ==========================================================================
# SETTINGS
# ==========================================================================
OUTDIR = './fig_01_out/'
FIGNAME = 'fig_01_setting'

# --- layout, heights in the units of HEIGHTS -------------------------------
FIGSIZE = (10.5, 13.6)
#          map   gap   stress gap   elevation gap  spectra
HEIGHTS = [5.20, 0.95, 1.75, 0.55, 1.75, 1.05, 2.45]
WIDTHS = [1.72, 1.00]                      # map and frequency panel
GS_LEFT, GS_RIGHT = 0.085, 0.945
GS_TOP, GS_BOTTOM = 0.965, 0.085
GS_WSPACE = 0.045

# --- map -------------------------------------------------------------------
NATURAL_EARTH = True                       # False draws no land beyond the model mask
LON_LIM = (-52.0, -39.2)
LAT_LIM = (-32.0, -21.5)
DEPTH_MAX = 3500.0
CMAP_DEPTH = cmocean.tools.crop_by_percent(cmocean.cm.ice_r, 50, which='max')
CBAR_BOX = [0.135, 0.925, 0.40, 0.030]     # inside the land area, axes fraction
SEED_SIZE = 0.85                           # points, the grid spacing is about 1 point
STATION_SIZE = 11
TRACK_SIZE = 30
LAND_COLOUR = 'lightgray'

# --- frequency panel -------------------------------------------------------
PERIOD_LIM = (23.2, 28.6)
SECTOR_SHADE = 'whitesmoke'

# --- stress and elevation --------------------------------------------------
TAU_LIM = (1e-2, 2e1)
STATION_STYLE = {'storm': dict(color='black', ls='solid', marker='^',
                               label='storm station'),
                 'coast': dict(color='gray', ls='dashed', marker='v',
                               label='coastal station')}
SSH_RAW = dict(color='darkgray', lw=0.7)
SSH_BAND = dict(color='steelblue', lw=1.0)
SSH_ENV = dict(color='navy', lw=1.8, ls='dashed')
TICK_DAYS = 3

# --- spectra ---------------------------------------------------------------
SPEC_REGIONS = paper.SOUTHERN              # the regions pooled in panel (e)
SPEC_FREQ_LIM = (-3.0, 3.0)                # cpd, negative is clockwise
SPEC_DECADES = 5.5                         # decades shown below the largest value

paper.apply_style(mpl)

# ==========================================================================
# DATA
# ==========================================================================
ds = xr.open_dataset(OUTDIR + 'fig_01_data.nc')
try:
    track = pd.read_csv(OUTDIR + 'fig_01_track.csv', parse_dates=['time'])
except FileNotFoundError:
    track = None
    print('track file not found, panel (a) is drawn without it')

TURNING = ast.literal_eval(ds.attrs['turning'])
LANDMARKS = ast.literal_eval(ds.attrs['landmarks'])
t_landfall = np.datetime64(ds.attrs['landfall'])
t_spring = np.array(ds.attrs['t_spring'].split(), dtype='datetime64[s]')
t_neap = np.array(ds.attrs['t_neap'].split(), dtype='datetime64[s]')

lon_rho, lat_rho = ds.lon_rho.values, ds.lat_rho.values
h, mask_rho = ds.h.values, ds.mask_rho.values
time = ds.time.values.astype('datetime64[s]')
tau, tau_smooth = ds.tau_mag.values, ds.tau_smooth.values
station_names = [str(s) for s in ds.station.values]
env = ds.ssh_env.values
lat_axis = ds.lat_axis.values
inertial_period_h = ds.inertial_period_h.values
seed_lon, seed_lat = ds.seed_lon.values, ds.seed_lat.values
seed_region = ds.seed_region.values
runs = [str(r) for r in ds.run.values]
regions = [int(m) for m in ds.region.values]
freq = ds.freq_storm.values
n_points = ds.n_points.values

# spectrum of the pooled regions, weighted by their number of points
gi = [regions.index(m) for m in SPEC_REGIONS]
wgt = n_points[gi]/n_points[gi].sum()
spec = (ds.spec_storm.values[:, gi, :]*wgt[None, :, None]).sum(axis=1)

SECTOR = (TURNING['K1'], TURNING['Q1'])     # the southern sector
T_HALF_M2 = 2.0*paper.T_M2_H

# ==========================================================================
# FIGURE AND GRID
# ==========================================================================
fig = plt.figure(figsize=FIGSIZE)
gs = gridspec.GridSpec(nrows=len(HEIGHTS), ncols=2, height_ratios=HEIGHTS,
                       width_ratios=WIDTHS, hspace=0.0, wspace=GS_WSPACE,
                       left=GS_LEFT, right=GS_RIGHT, top=GS_TOP, bottom=GS_BOTTOM)

# ==========================================================================
# (a) THE SHELF, THE TRACK AND THE REGIONS
# ==========================================================================
ax_a = fig.add_subplot(gs[0, 0], projection=ccrs.PlateCarree())

norm_h = mpl.colors.Normalize(vmin=0.0, vmax=DEPTH_MAX)
ax_a.pcolormesh(lon_rho, lat_rho, np.where(mask_rho > 0.5, h, np.nan),
                cmap=CMAP_DEPTH, norm=norm_h, shading='auto', rasterized=True,
                zorder=0, transform=ccrs.PlateCarree())

for m in [0, 1, 3, 2, 4]:
    sel = seed_region == m
    ax_a.plot(seed_lon[sel], seed_lat[sel], linestyle='none', marker='o',
              markersize=SEED_SIZE, markeredgewidth=0,
              color=paper.REGION_COLOUR[m], rasterized=True, zorder=4,
              transform=ccrs.PlateCarree())

ax_a.plot(LON_LIM, [TURNING['M2/2']]*2, color='black', linestyle='dashed',
          linewidth=1.0, zorder=5, transform=ccrs.PlateCarree())

if track is not None:
    is_hu = (track.type == 'HU').values
    ax_a.plot(track.lon, track.lat, color='black', linestyle='solid',
              linewidth=0.9, zorder=6, transform=ccrs.PlateCarree())
    ax_a.scatter(track.lon[~is_hu], track.lat[~is_hu], s=TRACK_SIZE, marker='o',
                 facecolors='white', edgecolors='black', linewidths=0.8,
                 zorder=7, transform=ccrs.PlateCarree())
    ax_a.scatter(track.lon[is_hu], track.lat[is_hu], s=TRACK_SIZE, marker='o',
                 facecolors=paper.HURRICANE_COLOUR, edgecolors='black',
                 linewidths=0.8, zorder=8, transform=ccrs.PlateCarree())

for k, name in enumerate(station_names):
    st = STATION_STYLE[name]
    ax_a.plot(ds.station_lon.values[k], ds.station_lat.values[k],
              marker=st['marker'], color=st['color'], markersize=STATION_SIZE,
              markeredgecolor='white', markeredgewidth=1.2, linestyle='none',
              zorder=9, transform=ccrs.PlateCarree())

for name, (la, lo) in LANDMARKS.items():
    ax_a.plot(lo, la, marker='D', color='black', markersize=4,
              linestyle='none', zorder=9, transform=ccrs.PlateCarree())
    ax_a.text(lo - 0.25, la + 0.15, name, fontsize=paper.SMALL,
              fontweight='bold', ha='right', va='bottom', zorder=9,
              path_effects=[pe.withStroke(linewidth=2.5, foreground='white')],
              transform=ccrs.PlateCarree())

ax_a.set_aspect('auto')
ax_a.set_xlim(*LON_LIM)
ax_a.set_ylim(*LAT_LIM)
if NATURAL_EARTH:
    ax_a.add_feature(cartopy.feature.LAND, facecolor=LAND_COLOUR, zorder=1)
    ax_a.coastlines(linewidth=0.5, zorder=2)
else:
    ax_a.pcolormesh(lon_rho, lat_rho, np.where(mask_rho > 0.5, np.nan, 1.0),
                    cmap=mpl.colors.ListedColormap([LAND_COLOUR]),
                    shading='auto', rasterized=True, zorder=1,
                    transform=ccrs.PlateCarree())
gl = ax_a.gridlines(crs=ccrs.PlateCarree(), draw_labels=True, linewidth=0.0)
gl.top_labels = gl.right_labels = False
gl.xlocator = mpl.ticker.FixedLocator(np.arange(-52, -38, 2))
gl.ylocator = mpl.ticker.FixedLocator(np.arange(-32, -20, 2))
gl.xformatter, gl.yformatter = LongitudeFormatter(), LatitudeFormatter()
gl.xlabel_style = gl.ylabel_style = {'size': paper.TICK}

hand_a = [Line2D([0], [0], marker='s', linestyle='none', markersize=8,
                 color=paper.REGION_COLOUR[m],
                 label=paper.REGION_NAMES[m])
          for m in [1, 3, 2, 4]]
if track is not None:
    hand_a += [Line2D([0], [0], marker='o', color='black', linewidth=0.9,
                      markersize=6, markerfacecolor=paper.HURRICANE_COLOUR,
                      markeredgecolor='black', label='hurricane stage'),
               Line2D([0], [0], marker='o', color='black', linewidth=0.9,
                      markersize=6, markerfacecolor='white',
                      markeredgecolor='black', label='other stages')]
hand_a += [Line2D([0], [0], marker=STATION_STYLE[n]['marker'], linestyle='none',
                  color=STATION_STYLE[n]['color'], markersize=9,
                  markeredgecolor='white', label=STATION_STYLE[n]['label'])
           for n in station_names]
ax_a.legend(handles=hand_a, loc='lower right', ncol=2, fontsize=paper.SMALL,
            frameon=True, framealpha=0.95, edgecolor='none', borderpad=0.5,
            labelspacing=0.35, columnspacing=1.0, handletextpad=0.4)

cax = ax_a.inset_axes(CBAR_BOX)
cb = mpl.colorbar.ColorbarBase(
    cax, cmap=CMAP_DEPTH, norm=norm_h, orientation='horizontal',
    extend='max' if np.nanmax(np.where(mask_rho > 0.5, h, np.nan)) > DEPTH_MAX
    else 'neither')
cb.set_ticks(np.arange(0.0, DEPTH_MAX + 1.0, 1000.0))
cb.outline.set_linewidth(0.5)
cax.tick_params(labelsize=paper.SMALL, length=2, pad=1.5)
cax.set_xlabel('depth (m)', fontsize=paper.SMALL, labelpad=1.5)
ax_a.text(0.015, 0.985, '(a)', transform=ax_a.transAxes, va='top', ha='left',
          zorder=20, **paper.PANEL)

# ==========================================================================
# (b) THE FREQUENCY SETTING, ON THE LATITUDE AXIS OF (a)
# ==========================================================================
ax_b = fig.add_subplot(gs[0, 1])

ax_b.axhspan(SECTOR[0], SECTOR[1], color=SECTOR_SHADE, zorder=0)
ax_b.plot(inertial_period_h, lat_axis, color='black', linestyle='solid',
          linewidth=2.0, zorder=4)

for name, period in paper.DIURNAL_H.items():
    ax_b.axvline(period, color='gray', linestyle='dotted', linewidth=1.0,
                 zorder=2)
    ax_b.plot(period, TURNING[name], marker='o', color='white', markersize=6,
              markeredgecolor='black', markeredgewidth=1.0, linestyle='none',
              zorder=6)
ax_b.axvline(T_HALF_M2, color='black', linestyle='dashed', linewidth=1.0,
             zorder=3)
ax_b.axhline(TURNING['M2/2'], color='black', linestyle='dashed', linewidth=1.0,
             zorder=3)
ax_b.plot(T_HALF_M2, TURNING['M2/2'], marker='s', color='black', markersize=7,
          linestyle='none', zorder=7)

if track is not None:
    j = int(np.argmin(np.abs(track.time.values.astype('datetime64[s]')
                             - t_landfall)))
    ax_b.axhline(float(track.lat.iloc[j]), color=paper.HURRICANE_COLOUR,
                 linestyle='solid', linewidth=1.6, zorder=3)

ax_b.set_xlim(*PERIOD_LIM)
ax_b.set_ylim(*LAT_LIM)
ax_b.set_xlabel('period (h)')
ax_b.set_yticks(np.arange(-32, -20, 2))
ax_b.yaxis.tick_right()
ax_b.yaxis.set_major_formatter(
    mpl.ticker.FuncFormatter(lambda v, _: f'{abs(v):.0f}' + '\N{DEGREE SIGN}S'))
ax_b.grid(True, axis='y', **paper.GRID_STYLE)

# constituent names above the panel, outside the data area
top_b = ax_b.secondary_xaxis('top')
top_b.set_xticks([0.5*(paper.DIURNAL_H['K1'] + paper.DIURNAL_H['P1']), T_HALF_M2,
                  paper.DIURNAL_H['O1'], paper.DIURNAL_H['Q1']])
top_b.set_xticklabels(['K1 P1', 'M2/2', 'O1', 'Q1'], fontsize=paper.SMALL)
top_b.tick_params(length=0, pad=3)

hand_b = [Line2D([0], [0], color='black', linewidth=2.0, label='inertial period')]
if track is not None:
    hand_b.append(Line2D([0], [0], color=paper.HURRICANE_COLOUR, linewidth=1.6,
                         label='landfall'))
ax_b.legend(handles=hand_b, loc='upper left', fontsize=paper.SMALL,
            frameon=True, facecolor='white', framealpha=1.0, edgecolor='none',
            borderpad=0.3, labelspacing=0.3, handlelength=1.6)
ax_b.text(0.96, 0.015, '(b)', transform=ax_b.transAxes, va='bottom', ha='right',
          **paper.PANEL)

# ==========================================================================
# (c) WIND STRESS AND THE THREE RELEASES
# ==========================================================================
ax_c = fig.add_subplot(gs[2, :])

for r, t0 in paper.RELEASES.items():
    ax_c.axvspan(t0, paper.RELEASE_END[r], color=paper.RELEASE_SHADE[r],
                 alpha=paper.RELEASE_ALPHA, linewidth=0, zorder=0)
    ax_c.text(t0 + np.timedelta64(8, 'h'), 0.90, r, fontsize=paper.FONT,
              fontweight='bold', va='top', ha='left', zorder=6,
              transform=ax_c.get_xaxis_transform())
ax_c.axvline(t_landfall, color=paper.HURRICANE_COLOUR, linestyle='dotted',
             linewidth=1.6, zorder=5)

for k, name in enumerate(station_names):
    st = STATION_STYLE[name]
    ax_c.semilogy(time, np.maximum(tau[k], 1e-4), color=st['color'],
                  linestyle='solid', linewidth=0.5, alpha=0.35, zorder=2)
    ax_c.semilogy(time, np.maximum(tau_smooth[k], 1e-4), color=st['color'],
                  linestyle=st['ls'], linewidth=1.6, zorder=3, label=st['label'])

ax_c.set_ylim(*TAU_LIM)
ax_c.set_ylabel('wind stress\nmagnitude (Pa)')
ax_c.grid(True, which='major', **paper.GRID_STYLE)
ax_c.legend(loc='lower left', bbox_to_anchor=(0.0, 1.0), ncol=2, frameon=False,
            borderpad=0.2, borderaxespad=0.15, handlelength=2.2,
            columnspacing=1.4)
ax_c.text(0.008, 0.93, '(c)', transform=ax_c.transAxes, va='top', **paper.PANEL)

# ==========================================================================
# (d) COASTAL ELEVATION AND THE PHASE OF THE TIDE
# ==========================================================================
ax_d = fig.add_subplot(gs[4, :], sharex=ax_c)

for r, t0 in paper.RELEASES.items():
    ax_d.axvspan(t0, paper.RELEASE_END[r], color=paper.RELEASE_SHADE[r],
                 alpha=paper.RELEASE_ALPHA, linewidth=0, zorder=0)
ax_d.axvline(t_landfall, color=paper.HURRICANE_COLOUR, linestyle='dotted',
             linewidth=1.6, zorder=5)

ax_d.plot(time, ds.ssh_raw.values, linestyle='solid', zorder=2,
          label='coastal elevation', **SSH_RAW)
ax_d.plot(time, ds.ssh_sd.values, linestyle='solid', zorder=3,
          label='semidiurnal band', **SSH_BAND)
ax_d.plot(time, env, zorder=4, label='envelope', **SSH_ENV)
for t in t_spring:
    j = int(np.argmin(np.abs(time - t)))
    ax_d.plot(time[j], env[j], marker='o', color=SSH_ENV['color'], markersize=8,
              markeredgecolor='white', markeredgewidth=0.8, linestyle='none',
              zorder=6)
for t in t_neap:
    j = int(np.argmin(np.abs(time - t)))
    ax_d.plot(time[j], env[j], marker='o', color='white', markersize=8,
              markeredgecolor=SSH_ENV['color'], markeredgewidth=1.5,
              linestyle='none', zorder=6)

hand_d, _ = ax_d.get_legend_handles_labels()
hand_d += [Line2D([0], [0], marker='o', linestyle='none', markersize=8,
                  color=SSH_ENV['color'], markeredgecolor='white', label='spring'),
           Line2D([0], [0], marker='o', linestyle='none', markersize=8,
                  color='white', markeredgecolor=SSH_ENV['color'],
                  markeredgewidth=1.5, label='neap')]
ax_d.legend(handles=hand_d, loc='lower right', bbox_to_anchor=(1.0, 1.0),
            ncol=5, frameon=False, borderpad=0.2, borderaxespad=0.15,
            handlelength=2.2, columnspacing=1.4)

ssh_top = float(np.nanmax(np.abs(ds.ssh_raw.values)))
ax_d.set_ylim(-1.15*ssh_top, 1.60*ssh_top)       # room for the panel letter
ax_d.set_ylabel('sea surface\nelevation (m)')
ax_d.set_xlim(time[0], time[-1])
ticks = np.arange(paper.RELEASES['R1'] - np.timedelta64(24*TICK_DAYS, 'h'),
                  time[-1] + np.timedelta64(1, 'h'),
                  np.timedelta64(24*TICK_DAYS, 'h'))
ax_d.set_xticks(mdates.date2num(ticks[ticks >= time[0]].astype('datetime64[ms]').astype(object)))
ax_d.xaxis.set_major_formatter(mdates.DateFormatter(paper.DATE_FORMAT))
ax_d.grid(True, which='major', **paper.GRID_STYLE)
plt.setp(ax_c.get_xticklabels(), visible=False)
ax_d.text(0.008, 0.93, '(d)', transform=ax_d.transAxes, va='top', **paper.PANEL)

# ==========================================================================
# (e) ROTARY SPECTRA OF THE SURFACE VELOCITY
# ==========================================================================
ax_e = fig.add_subplot(gs[6, :])

ax_e.axvspan(*paper.NI_BAND_CPD, color=paper.BAND_SHADE, linewidth=0, zorder=0)
d1 = (24.0/paper.DIURNAL_H['Q1'], 24.0/paper.DIURNAL_H['K1'])
ax_e.axvspan(-d1[1], -d1[0], color=paper.BAND_SHADE, linewidth=0, zorder=0)
for sgn in (-1.0, 1.0):
    ax_e.axvline(sgn*paper.M2_CPD, color='gray', linestyle='dotted',
                 linewidth=1.0, zorder=1)
ax_e.axvline(0.0, color='gray', linestyle='solid', linewidth=0.6, zorder=1)

for k, r in enumerate(runs):
    st = paper.RUN_STYLE[r]
    ax_e.semilogy(freq, spec[k], color=st['color'], linestyle=st['ls'],
                  linewidth=st['lw'], label=st['label'], zorder=3)

shown = (freq >= SPEC_FREQ_LIM[0]) & (freq <= SPEC_FREQ_LIM[1])
top = 10.0**np.ceil(np.log10(spec[:, shown].max()))
ax_e.set_xlim(*SPEC_FREQ_LIM)
ax_e.set_ylim(top*10.0**(-SPEC_DECADES), top)
ax_e.set_xlabel('frequency (cpd)')
ax_e.set_ylabel('rotary spectrum\n' + r'(m$^{2}$ s$^{-2}$ cpd$^{-1}$)')
ax_e.yaxis.set_major_locator(mpl.ticker.LogLocator(base=10.0, numticks=8))
ax_e.yaxis.set_minor_locator(mpl.ticker.NullLocator())
ax_e.grid(True, which='major', **paper.GRID_STYLE)
ax_e.text(0.0, -0.20, 'clockwise', transform=ax_e.transAxes, ha='left',
          va='top', fontsize=paper.SMALL, style='italic')
ax_e.text(1.0, -0.20, 'anticlockwise', transform=ax_e.transAxes, ha='right',
          va='top', fontsize=paper.SMALL, style='italic')

# band names above the panel, outside the data area
top_e = ax_e.secondary_xaxis('top')
top_e.set_xticks([-paper.M2_CPD, -0.5*(d1[0] + d1[1]),
                  0.5*sum(paper.NI_BAND_CPD), paper.M2_CPD])
top_e.set_xticklabels(['M2', 'D1', 'f', 'M2'], fontsize=paper.SMALL)
top_e.tick_params(length=0, pad=3)

ax_e.legend(loc='upper center', bbox_to_anchor=(0.5, -0.30), ncol=4,
            frameon=False, handlelength=2.6, columnspacing=2.0)
ax_e.text(0.008, 0.95, '(e)', transform=ax_e.transAxes, va='top', **paper.PANEL)

# ==========================================================================
# SAVE
# ==========================================================================
fig.savefig(OUTDIR + FIGNAME + '.png', dpi=paper.DPI)
fig.savefig(OUTDIR + FIGNAME + '.pdf', dpi=paper.DPI)
print('saved', OUTDIR + FIGNAME + '.png and .pdf')

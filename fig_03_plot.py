"""
fig_03_plot.py
==============
Figure 3 of the manuscript, the dispersive efficiency of the energy the storm
adds to one region. Reads fig_03_data.nc written by fig_03_compute.py and
draws, with the surface class on the left and the 25 m class on the right,

  (a, b)  energy against integral time scale of the four runs in the three
          releases, on logarithmic axes whose diagonals are lines of equal
          diffusivity, with an arrow from each reference run to its storm run

  (c, d)  the autocovariance the storm adds in one release, with its
          subinertial and its near-inertial part from the superposition model

  (e, f)  the running efficiency of that added energy, simulated and by part,
          with the window over which the efficiency is read and the
          prediction that uses no fit

and below, for both classes,

  (g)     the near-inertial energy of the storm run in the model fields, with
          the decay fitted after its peak

  (h)     the near-inertial part of the added autocovariance turned back at
          its rotation rate, against the decay of the wake in the model fields

The subinertial part is either the exponential fitted with the near-inertial
part (SUBINERTIAL_PART = 'fitted', drawn with the sum of the two parts) or
what is left of the simulated curve once the fitted near-inertial part is
taken out (SUBINERTIAL_PART = 'remainder', which assumes no shape for it).

Where fig_03_compute.py found the sums over blocks of Figure 5, every simulated
quantity carries the interval of the block bootstrap, as bars on the symbols
of (a, b) and as a band of the colour of the curve elsewhere.

Written flat, one GridSpec whose rows include the gaps. Colours, line styles
and text sizes come from paper.py.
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
from matplotlib.patches import Patch

import paper

# ==========================================================================
# SETTINGS
# ==========================================================================
OUTDIR = './fig_03_out/'
FIGNAME = 'fig_03_efficiency'
REGION = 1                                 # 1 southern slope
PAIR = 0                                   # 0 storm against background
                                           # 1 storm and tide against tide
RELEASE = 'R2'                             # release of panels (c) to (f) and (h)
CLASSES = ['surf', 'z25']
CLASS_TITLE = {'surf': 'surface', 'z25': '25 m'}
STORM_RUN = ['WIND', 'FULL'][PAIR]
SUBINERTIAL_PART = 'remainder'                # 'fitted' or 'remainder'

# --- layout, heights in the units of HEIGHTS -------------------------------
FIGSIZE = (10.5, 13.4)
#          plane gap  added gap  running gap  decay
HEIGHTS = [3.30, 1.00, 1.90, 0.18, 1.90, 1.35, 2.10]
GS_LEFT, GS_RIGHT = 0.125, 0.975
GS_TOP, GS_BOTTOM = 0.915, 0.055
GS_WSPACE = 0.07
LOW_WSPACE = 0.36                          # between (g) and (h)

KAPPA_LINES = [125, 250, 500, 1000, 2000, 4000]      # m2 s-1
LAG_TICKS = [0, 24, 48, 72, 96]
TICK_DAYS = 3

paper.apply_style(mpl)

# ==========================================================================
# DATA
# ==========================================================================
ds = xr.open_dataset(OUTDIR + 'fig_03_data.nc')
runs = [str(r) for r in ds.run.values]
releases = [str(r) for r in ds.release.values]
ig = [int(m) for m in ds.region.values].index(REGION)
il = releases.index(RELEASE)
lags = ds.lag.values
time = ds.time.values.astype('datetime64[s]')
ie = [str(r) for r in ds.erun.values].index(STORM_RUN)
pairs = [(runs.index('WIND'), runs.index('BACK')), (runs.index('FULL'), runs.index('TIDE'))]
print(f'region {paper.REGION_NAMES[REGION]}  {str(ds.pair.values[PAIR])}  {RELEASE}')
BANDS = 'dR_re_lo' in ds                   # intervals of the block bootstrap
if not BANDS:
    print('no intervals in fig_03_data.nc, the curves are drawn alone')


def band(ax, x, name, index, scale=1.0, colour='black', zorder=2):
    """Interval of a curve of the data file, as a band of its colour."""
    if BANDS:
        ax.fill_between(x, scale*ds[name + '_lo'].values[index],
                        scale*ds[name + '_hi'].values[index], color=colour,
                        alpha=paper.INTERVAL_ALPHA, linewidth=0, zorder=zorder)


# ==========================================================================
# FIGURE AND GRID
# ==========================================================================
fig = plt.figure(figsize=FIGSIZE)
gs = gridspec.GridSpec(nrows=len(HEIGHTS), ncols=2, height_ratios=HEIGHTS,
                       hspace=0.0, wspace=GS_WSPACE, left=GS_LEFT,
                       right=GS_RIGHT, top=GS_TOP, bottom=GS_BOTTOM)
letters = iter('abcdefgh')

# ==========================================================================
# (a, b) ENERGY AGAINST INTEGRAL TIME SCALE
# ==========================================================================
s2 = {c: 1e4*ds[f'sigma2_{c}'].values[:, :, ig] for c in CLASSES}     # run release
tl = {c: ds[f'T_L_h_{c}'].values[:, :, ig] for c in CLASSES}
if BANDS:
    s2_ci = {c: [1e4*ds[f'sigma2_{c}_{e}'].values[:, :, ig] for e in ('lo', 'hi')]
             for c in CLASSES}
    tl_ci = {c: [ds[f'T_L_h_{c}_{e}'].values[:, :, ig] for e in ('lo', 'hi')]
             for c in CLASSES}
    x_all = np.concatenate([v.ravel() for c in CLASSES for v in tl_ci[c]])
    y_all = np.concatenate([v.ravel() for c in CLASSES for v in s2_ci[c]])
else:
    x_all = np.concatenate([tl[c].ravel() for c in CLASSES])
    y_all = np.concatenate([s2[c].ravel() for c in CLASSES])
xlim = (np.nanmin(x_all)/1.25, np.nanmax(x_all)*1.25)
ylim = (np.nanmin(y_all)/1.25, np.nanmax(y_all)*1.25)

for col, c in enumerate(CLASSES):
    ax = fig.add_subplot(gs[0, col])
    xx = np.array(xlim)
    for kv in KAPPA_LINES:
        yy = 1e4*kv/(xx*3600.0)
        ax.plot(xx, yy, color='lightgray', linestyle='solid', linewidth=0.8,
                zorder=0)
        xt = 1e4*kv/(ylim[1]/1.22)/3600.0
        if xlim[0]*1.05 < xt < xlim[1]/1.05:
            ax.text(xt, ylim[1]/1.22, f'{kv}', fontsize=paper.SMALL,
                    color='gray', ha='center', va='center', rotation=-45,
                    bbox=dict(facecolor='white', edgecolor='none', pad=0.6))
    for (a, b), ls in zip(pairs, ('solid', 'dashed')):
        for jl, rel in enumerate(releases):
            ax.annotate('', xy=(tl[c][a, jl], s2[c][a, jl]),
                        xytext=(tl[c][b, jl], s2[c][b, jl]), zorder=2,
                        arrowprops=dict(arrowstyle='-|>', linestyle=ls,
                                        color=paper.RELEASE_COLOUR[rel],
                                        linewidth=1.3, shrinkA=5, shrinkB=5))
    for ir, run in enumerate(runs):
        for jl, rel in enumerate(releases):
            if BANDS:
                x0, y0 = tl[c][ir, jl], s2[c][ir, jl]
                ax.errorbar(x0, y0,
                            xerr=[[x0 - tl_ci[c][0][ir, jl]], [tl_ci[c][1][ir, jl] - x0]],
                            yerr=[[y0 - s2_ci[c][0][ir, jl]], [s2_ci[c][1][ir, jl] - y0]],
                            fmt='none', ecolor=paper.RELEASE_COLOUR[rel],
                            elinewidth=1.1, capsize=0, zorder=2.5)
            ax.plot(tl[c][ir, jl], s2[c][ir, jl], marker=paper.RUN_MARKER[run],
                    color=paper.RELEASE_COLOUR[rel], markersize=9,
                    markeredgecolor='black', markeredgewidth=0.8,
                    linestyle='none', zorder=3)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(mpl.ticker.FormatStrFormatter('%g'))
        axis.set_minor_formatter(mpl.ticker.FormatStrFormatter('%g'))
        axis.set_minor_locator(mpl.ticker.LogLocator(subs=[2, 3, 5]))
    ax.tick_params(which='minor', labelsize=paper.TICK)
    ax.tick_params(which='both', labelleft=(col == 0))
    ax.set_xlabel('Lagrangian integral time scale (h)')
    if col == 0:
        ax.set_ylabel(r'eddy kinetic energy (10$^{-4}$ m$^{2}$ s$^{-2}$)')
    ax.set_title(CLASS_TITLE[c], fontsize=paper.FONT, fontweight='bold', pad=6)
    ax.text(0.03, 0.04, f'({next(letters)})', transform=ax.transAxes,
            va='bottom', **paper.PANEL)

hand = [Line2D([0], [0], marker=paper.RUN_MARKER[r], linestyle='none',
               color='lightgray', markeredgecolor='black', markersize=9,
               label=paper.RUN_STYLE[r]['label']) for r in runs]
hand += [Patch(facecolor=paper.RELEASE_COLOUR[r], edgecolor='black',
               linewidth=0.6, label=r) for r in releases]
fig.legend(handles=hand, loc='upper center', bbox_to_anchor=(0.535, 0.998),
           ncol=7, frameon=False, columnspacing=1.5, handletextpad=0.4)
hand = [Line2D([0], [0], color='black', linestyle='solid', linewidth=1.3,
               label='from background to storm'),
        Line2D([0], [0], color='black', linestyle='dashed', linewidth=1.3,
               label='from tide to storm and tide')]
fig.legend(handles=hand, loc='upper center', bbox_to_anchor=(0.535, 0.975),
           ncol=2, frameon=False, columnspacing=2.0)

# ==========================================================================
# (c, d) THE AUTOCOVARIANCE THE STORM ADDS AND ITS TWO PARTS
# ==========================================================================
ms, ns, mo, nf = (paper.PART_STYLE[k] for k in
                  ('simulated', 'near-inertial', 'model', 'no fit'))
FITTED = SUBINERTIAL_PART == 'fitted'
ss = paper.PART_STYLE['subinertial' if FITTED else 'remainder']
added = {c: 0.5e4*ds.dR_re.values[ic, PAIR, il, ig] for ic, c in enumerate(CLASSES)}
near = 0.5e4*ds.ni_re.values[:, PAIR, il, ig]                 # class lag
slow = (0.5e4*ds.sub_re.values[:, PAIR, il, ig] if FITTED
        else np.stack([added[c] for c in CLASSES]) - near)
top = max(np.nanmax(np.abs(added[c])) for c in CLASSES)

for col, c in enumerate(CLASSES):
    ax = fig.add_subplot(gs[2, col])
    ax.axhline(0.0, color='gray', linewidth=0.6, zorder=1)
    band(ax, lags, 'dR_re', (col, PAIR, il, ig), 0.5e4, ms['color'])
    ax.plot(lags, added[c], color=ms['color'], linestyle=ms['ls'],
            linewidth=ms['lw'], zorder=3)
    ax.plot(lags, slow[col], color=ss['color'], linestyle=ss['ls'],
            linewidth=ss['lw'], zorder=4)
    ax.plot(lags, near[col], color=ns['color'], linestyle=ns['ls'],
            linewidth=ns['lw'], zorder=4)
    ax.set_xlim(0.0, paper.LAG_MAX_H)
    ax.set_ylim(-1.08*top, 1.30*top)
    ax.set_xticks(LAG_TICKS)
    ax.grid(True, which='major', **paper.GRID_STYLE)
    ax.tick_params(labelleft=(col == 0), labelbottom=False)
    if col == 0:
        ax.set_ylabel('added velocity\nautocovariance\n' + r'(10$^{-4}$ m$^{2}$ s$^{-2}$)')
    ax.text(0.03, 0.95, f'({next(letters)})', transform=ax.transAxes, va='top',
            **paper.PANEL)
    if col == 0:
        hand = [Line2D([0], [0], color=s['color'], linestyle=s['ls'],
                       linewidth=s['lw'], label=s['label'])
                for s in ((ms, ss, ns, mo, nf) if FITTED else (ms, ss, ns, nf))]
        ax.legend(handles=hand, loc='lower center',
                  bbox_to_anchor=(1.0 + 0.5*GS_WSPACE, 1.02), ncol=len(hand),
                  frameon=False, columnspacing=1.1, handlelength=2.0,
                  borderaxespad=0.0)

# ==========================================================================
# (e, f) THE RUNNING EFFICIENCY, SIMULATED AND BY PART
# ==========================================================================
eta_run = ds.eta_run.values[:, PAIR, il, ig]
parts = [ds.eta_run_sub.values[:, PAIR, il, ig], ds.eta_run_ni.values[:, PAIR, il, ig]]
if not FITTED:
    parts[0] = eta_run - parts[1]
lo = min(np.nanmin(eta_run), np.nanmin(parts[0]), np.nanmin(parts[1]), 0.0)
hi = max(np.nanmax(eta_run), np.nanmax(parts[0]), np.nanmax(parts[1]))
if BANDS:
    lo = min(lo, np.nanmin(ds.eta_run_lo.values[:, PAIR, il, ig]))
    hi = max(hi, np.nanmax(ds.eta_run_hi.values[:, PAIR, il, ig]))

for col, c in enumerate(CLASSES):
    ax = fig.add_subplot(gs[4, col])
    ax.axvspan(*paper.PLATEAU_H, color=paper.BAND_SHADE, linewidth=0, zorder=0)
    ax.axhline(0.0, color='gray', linewidth=0.6, zorder=1)
    band(ax, lags, 'eta_run', (col, PAIR, il, ig), 1.0, ms['color'])
    if BANDS:
        ax.fill_between(paper.PLATEAU_H,
                        [float(ds.eta_nofit_lo.values[col, PAIR, il, ig])]*2,
                        [float(ds.eta_nofit_hi.values[col, PAIR, il, ig])]*2,
                        color=nf['color'], alpha=paper.INTERVAL_ALPHA, linewidth=0,
                        zorder=5)
    ax.plot(lags, eta_run[col], color=ms['color'], linestyle=ms['ls'],
            linewidth=ms['lw'], zorder=3)
    ax.plot(lags, parts[0][col], color=ss['color'], linestyle=ss['ls'],
            linewidth=ss['lw'], zorder=4)
    ax.plot(lags, parts[1][col], color=ns['color'], linestyle=ns['ls'],
            linewidth=ns['lw'], zorder=4)
    if FITTED:
        ax.plot(lags, parts[0][col] + parts[1][col], color=mo['color'],
                linestyle=mo['ls'], linewidth=mo['lw'], zorder=5)
    ax.plot(paper.PLATEAU_H, [float(ds.eta_nofit.values[col, PAIR, il, ig])]*2,
            color=nf['color'], linestyle=nf['ls'], linewidth=nf['lw'], zorder=6)
    ax.set_xlim(0.0, paper.LAG_MAX_H)
    ax.set_ylim(lo - 0.06*(hi - lo), hi + 0.25*(hi - lo))
    ax.set_xticks(LAG_TICKS)
    ax.grid(True, which='major', **paper.GRID_STYLE)
    ax.tick_params(labelleft=(col == 0))
    ax.set_xlabel('time lag (h)')
    if col == 0:
        ax.set_ylabel('running dispersive\nefficiency')
    ax.text(0.03, 0.95, f'({next(letters)})', transform=ax.transAxes, va='top',
            **paper.PANEL)

# ==========================================================================
# (g) THE DECAY OF THE WAKE IN THE MODEL FIELDS
# ==========================================================================
gs_low = gs[6, :].subgridspec(1, 2, wspace=LOW_WSPACE)
ax_g = fig.add_subplot(gs_low[0, 0])
for r, t0 in paper.RELEASES.items():
    ax_g.axvspan(t0, paper.RELEASE_END[r], color=paper.RELEASE_SHADE[r],
                 alpha=paper.RELEASE_ALPHA, linewidth=0, zorder=0)
for ic, c in enumerate(CLASSES):
    st = paper.CLASS_STYLE[c]
    band(ax_g, time, 'E_ni', (ic, ie, ig), 1e4, st['color'])
    ax_g.semilogy(time, 1e4*ds.E_ni.values[ic, ie, ig], color=st['color'],
                  linestyle=st['ls'], linewidth=1.8, zorder=3, label=st['label'])
    ax_g.semilogy(time, 1e4*ds.E_fit.values[ic, ie, ig], color=st['color'],
                  linestyle='dotted', linewidth=1.4, zorder=4)
e_all = 1e4*np.stack([ds[k].values[:, ie, ig] for k in
                      (('E_ni_lo', 'E_ni_hi') if BANDS else ('E_ni',))])
ax_g.set_ylim(10.0**np.floor(np.log10(np.nanmin(e_all))), 1.6*np.nanmax(e_all))
ax_g.yaxis.set_minor_locator(mpl.ticker.NullLocator())
ax_g.set_xlim(time[0], time[-1])
ticks = np.arange(paper.RELEASES['R1'], time[-1] + np.timedelta64(1, 'h'),
                  np.timedelta64(24*2*TICK_DAYS, 'h'))
ax_g.set_xticks(mdates.date2num(ticks.astype('datetime64[ms]').astype(object)))
ax_g.xaxis.set_major_formatter(mdates.DateFormatter(paper.DATE_FORMAT))
ax_g.set_ylabel('near-inertial\nkinetic energy\n' + r'(10$^{-4}$ m$^{2}$ s$^{-2}$)')
ax_g.grid(True, which='major', **paper.GRID_STYLE)
ax_g.legend(loc='lower left', bbox_to_anchor=(0.0, 1.02), ncol=2, frameon=False,
            handlelength=2.4, columnspacing=1.6, borderaxespad=0.0)
ax_g.text(0.03, 0.95, f'({next(letters)})', transform=ax_g.transAxes, va='top',
          **paper.PANEL)

# ==========================================================================
# (h) THE LIFETIME OF THE ROTATION ALONG THE TRAJECTORIES AGAINST THAT DECAY
# ==========================================================================
ax_h = fig.add_subplot(gs_low[0, 1])
ax_h.axhline(0.0, color='gray', linewidth=0.6, zorder=1)
for ic, c in enumerate(CLASSES):
    st = paper.CLASS_STYLE[c]
    band(ax_h, lags, 'ni_envelope', (ic, PAIR, il, ig), 1.0, st['color'])
    ax_h.plot(lags, ds.ni_envelope.values[ic, PAIR, il, ig], color=st['color'],
              linestyle=st['ls'], linewidth=1.8, zorder=3)
    ta = float(ds.T_a_h.values[ic, PAIR, il, ig])
    if np.isfinite(ta):
        ax_h.plot(lags, np.exp(-lags/ta), color=st['color'], linestyle='dotted',
                  linewidth=1.4, zorder=2)
ax_h.set_xlim(0.0, paper.LAG_MAX_H)
ax_h.set_ylim(-0.25, 1.25)
ax_h.set_xticks(LAG_TICKS)
ax_h.set_xlabel('time lag (h)')
ax_h.set_ylabel('near-inertial velocity\nautocovariance over its\nvalue at zero lag')
ax_h.grid(True, which='major', **paper.GRID_STYLE)
hand = [Line2D([0], [0], color='black', linestyle='solid', linewidth=1.8,
               label='along the trajectories'),
        Line2D([0], [0], color='black', linestyle='dotted', linewidth=1.4,
               label='in the Eulerian velocity')]
ax_h.legend(handles=hand, loc='lower right', bbox_to_anchor=(1.0, 1.02), ncol=2,
            frameon=False, handlelength=2.0, columnspacing=1.2, borderaxespad=0.0)
ax_h.text(0.03, 0.05, f'({next(letters)})', transform=ax_h.transAxes, va='bottom',
          **paper.PANEL)

# ==========================================================================
# SAVE
# ==========================================================================
name = (FIGNAME + ('' if (REGION, PAIR, RELEASE) == (1, 0, 'R2')
                   else f'_region{REGION}_pair{PAIR}_{RELEASE}')
        + ('' if FITTED else '_remainder'))
fig.savefig(OUTDIR + name + '.png', dpi=paper.DPI)
fig.savefig(OUTDIR + name + '.pdf', dpi=paper.DPI)
print('saved', OUTDIR + name + '.png and .pdf')

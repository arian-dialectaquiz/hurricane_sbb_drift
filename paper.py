"""
paper.py
========
Settings shared by every figure script of the manuscript "How much of the
kinetic energy a hurricane leaves on a continental shelf disperses its water".

Three things live here and nowhere else, so that the figures cannot drift
apart.

  the design, read from the configuration the 24 members were run with
  (releases, regions, classes, seed file, grid file)

  the frequency bands and the spectral estimator, used alike for the Eulerian
  series of Figure 1 and for the Lagrangian series of the later figures

  the style, one colour and one line style for each run, release and region
  in every figure, and the text sizes



Author: Arian Dialectaquiz
"""

import os
import sys

import numpy as np

# ==========================================================================
# THE PACKAGE THE MEMBERS WERE RUN WITH
# ==========================================================================
PACKAGE = os.environ.get('HURRICANE_DIFF', '/data1/Deriva/hurricane_diff')
if not os.path.isfile(os.path.join(PACKAGE, 'config.py')):
    raise SystemExit(f'no config.py in {PACKAGE}, set HURRICANE_DIFF to the '
                     f'folder of the OpenDrift package')
if PACKAGE not in sys.path:
    sys.path.insert(0, PACKAGE)

import config                                            # noqa: E402

# ==========================================================================
# DESIGN
# ==========================================================================
RUNS = ['BACK', 'TIDE', 'WIND', 'FULL']
CLASSES = list(config.CLASSES)
RELEASE_DAYS = int(config.RELEASE_DAYS)
RELEASE_HOURS = 24*RELEASE_DAYS
RELEASES = {k: np.datetime64(v, 's') for k, v in config.RELEASES.items()}
RELEASE_END = {k: v + np.timedelta64(RELEASE_HOURS, 'h')
               for k, v in RELEASES.items()}
LANDFALL = np.datetime64(config.LANDFALL, 's')

REGIONS = config.REGIONS                     # 1 to 4, Table 1 of the manuscript
REGION_NAMES = config.REGION_NAMES
SOUTHERN = (1, 3)                            # slope and shelf of the storm sector
NORTHERN = (2, 4)                            # slope and shelf of the control

GRID_FILE = config.GRID_FILE
SEED_FILE = config.SEED_FILE
MEMBER_DIR = config.OUT_DIR

# ==========================================================================
# FREQUENCIES
# ==========================================================================
OMEGA_EARTH = 7.292115e-5
T_M2_H = 12.420601
M2_CPD = 24.0/T_M2_H
DIURNAL_H = {'Q1': 26.868350, 'O1': 25.819342, 'P1': 24.065890,
             'K1': 23.934470}


def inertial_period_h(lat):
    """Inertial period in hours at a latitude in degrees."""
    return 2.0*np.pi/(2.0*OMEGA_EARTH*np.abs(np.sin(np.radians(lat))))/3600.0


def inertial_cpd(lat):
    """Inertial frequency in cycles per day at a latitude in degrees."""
    return 24.0/inertial_period_h(lat)


def turning_latitude(period_h):
    """Southern latitude at which the inertial period equals this period."""
    s = (2.0*np.pi/(period_h*3600.0))/(2.0*OMEGA_EARTH)
    return -np.degrees(np.arcsin(s)) if abs(s) <= 1.0 else np.nan


# The three bands of the methods. Positive frequency is anticlockwise, the
# sense of inertial motion in the Southern Hemisphere. The near-inertial band
# runs from 0.8 to 1.2 times the inertial frequency at the latitude of the
# series, so it follows the wake where its frequency sits above the local
# inertial frequency and keeps the main lobe of a nine-day record.
SUBINERTIAL_CPD = 0.5
NI_FACTORS = (0.8, 1.2)


def ni_band(regions):
    """Near-inertial band of a set of regions in cpd, from 0.8 times the
    inertial frequency at their northern limit to 1.2 times that at their
    southern limit. This is the band the spectra panels shade."""
    lat_s = min(REGIONS[m]['lat'][0] for m in regions)
    lat_n = max(REGIONS[m]['lat'][1] for m in regions)
    return (NI_FACTORS[0]*float(inertial_cpd(lat_n)),
            NI_FACTORS[1]*float(inertial_cpd(lat_s)))


def region_f(region):
    """Magnitude of the Coriolis parameter (rad s-1) at the mean latitude of a
    region."""
    lat = 0.5*sum(REGIONS[region]['lat'])
    return 2.0*OMEGA_EARTH*abs(np.sin(np.radians(lat)))


NI_BAND_CPD = ni_band(SOUTHERN)              # shaded in Figure 1
SD_HALF_WIDTH_CPD = 0.15
BANDS = {
    'subinertial': [(-SUBINERTIAL_CPD, SUBINERTIAL_CPD)],
    'semidiurnal': [(M2_CPD - SD_HALF_WIDTH_CPD, M2_CPD + SD_HALF_WIDTH_CPD),
                    (-M2_CPD - SD_HALF_WIDTH_CPD, -M2_CPD + SD_HALF_WIDTH_CPD)],
}
BAND_NAMES = ['total', 'subinertial', 'near-inertial', 'semidiurnal']


def rotary_spectrum(z, dt_h, detrend=True):
    """Two-sided spectrum of the complex series z = u + i v along its last axis.

    A Hann taper is applied, after the mean and the linear trend are removed
    where detrend is set. A residual Lagrangian velocity is passed with
    detrend off, since its level at zero frequency is the diffusivity. The
    spectrum is a density per cycle per day whose sum times the frequency step
    equals the variance of the series, the sum of the variances of the two
    components. Returns the frequencies in cpd in increasing order, negative
    for clockwise rotation, and the spectrum.
    """
    z = np.asarray(z)
    n = z.shape[-1]
    if detrend:
        t = np.arange(n) - 0.5*(n - 1)
        z = z - z.mean(axis=-1, keepdims=True)
        z = z - (z*t).sum(axis=-1, keepdims=True)/(t*t).sum()*t
    w = np.hanning(n + 1)[:-1]
    amp = np.fft.fft(z*w, axis=-1)
    freq = np.fft.fftfreq(n, d=dt_h)*24.0
    spec = np.abs(amp)**2*dt_h/(w*w).sum()/24.0
    order = np.argsort(freq)
    return freq[order], spec[..., order]


def band_weights(freq, lo, hi):
    """Share of every frequency bin that lies between lo and hi.

    The spectrum is constant over a bin, so the sum of spectrum times weight
    times frequency step is the integral over the band, whatever the record
    length does to the position of the bins. lo and hi may be arrays with a
    trailing axis of length one, one band per series.
    """
    df = freq[1] - freq[0]
    a = np.maximum(freq - 0.5*df, lo)
    b = np.minimum(freq + 0.5*df, hi)
    return np.clip(b - a, 0.0, None)/df


def band_variance(freq, spec, lat):
    """Variance of each series and of each of its bands, from rotary spectra.

    lat is the latitude of every series (one value, or one per series), which
    sets its near-inertial band.
    """
    df = freq[1] - freq[0]
    out = {'total': (spec*df).sum(axis=-1)}
    for name, pieces in BANDS.items():
        w = sum(band_weights(freq, lo, hi) for lo, hi in pieces)
        out[name] = (spec*w*df).sum(axis=-1)
    f = inertial_cpd(np.asarray(lat, dtype=float))[..., None]
    w = band_weights(freq, NI_FACTORS[0]*f, NI_FACTORS[1]*f)
    out['near-inertial'] = (spec*w*df).sum(axis=-1)
    return out


# ==========================================================================
# LAGRANGIAN ESTIMATOR
# ==========================================================================
BOX_KM = 15.0                # box of the mean flow removed from every sample
BOX_MIN_ELEMENTS = 5         # elements a box needs to hold a mean
COHERENT_CPD = SUBINERTIAL_CPD   # the regional mean is removed below this
COHERENT_ORDER = 4
LAG_MAX_H = 99.0             # four inertial periods at 29 S
PLATEAU_H = (74.0, 99.0)     # the last of them, over which the plateau is read
BEFORE_H = (49.5, 74.0)      # the one before it, the test of convergence
DRIFT_LIMIT = 0.15           # change between the two above which a plateau drifts
BLOCK_KM = 30.0              # block of release positions drawn in the bootstrap
N_BOOT = 400                 # draws of the block bootstrap
BOOT_SEED = 20040328         # the same draws in every run, so differences are paired
INTERVAL = (2.5, 97.5)       # percentiles of the interval drawn and quoted
MIN_ADDED_ENERGY = 0.5       # the efficiency is formed where the storm adds this
                             # share of the energy of the reference run

# ==========================================================================
# STYLE
# ==========================================================================
# Every colour is a named colour. A line is told apart by its style as well as
# by its colour, and each quantity keeps both in every figure.
FONT = 12
TICK = 11
LEGEND = 10.5
SMALL = 10
PANEL = dict(fontsize=14, fontweight='bold')
DPI = 300

RUN_STYLE = {
    'BACK': dict(color='dimgray', ls='solid', lw=1.4, label='background'),
    'TIDE': dict(color='steelblue', ls='dashed', lw=1.4, label='tide'),
    'WIND': dict(color='firebrick', ls='dashdot', lw=1.4, label='storm'),
    'FULL': dict(color='black', ls='solid', lw=2.0, label='storm and tide'),
}

RUN_MARKER = {'BACK': 'o', 'TIDE': 's', 'WIND': '^', 'FULL': 'D'}

RELEASE_COLOUR = {'R1': 'cadetblue', 'R2': 'indianred', 'R3': 'goldenrod'}
RELEASE_SHADE = {'R1': 'lightsteelblue', 'R2': 'lightcoral', 'R3': 'khaki'}
RELEASE_ALPHA = 0.38

REGION_COLOUR = {1: 'darkslateblue', 3: 'mediumpurple',      # southern slope, shelf
                 2: 'olivedrab', 4: 'darkkhaki',             # northern slope, shelf
                 0: 'silver'}                                # 30 to 31 S

# the two parts of the energy the storm adds (superposition model) and the
# two depth classes where both share a panel. Nothing in this work is measured.
# What the four runs and their trajectories give is called simulated, beside
# the parts fitted to it and the prediction that uses no fit
PART_STYLE = {
    'subinertial': dict(color='slategray', ls='dashed', lw=1.6,
                        label='subinertial part'),
    'near-inertial': dict(color='seagreen', ls='dashdot', lw=1.6,
                          label='near-inertial part'),
    'model': dict(color='black', ls='dotted', lw=1.4, label='sum of the parts'),
    'remainder': dict(color='slategray', ls='dashed', lw=1.6, label='remainder'),
    'simulated': dict(color='black', ls='solid', lw=2.0, label='simulated'),
    'no fit': dict(color='darkviolet', ls='solid', lw=3.0,
                   label='predicted without a fit'),
}
CLASS_STYLE = {'surf': dict(color='black', ls='solid', label='surface'),
               'z25': dict(color='teal', ls='dashed', label='25 m')}

# pairs of runs in the pattern correlation of the eddies. The colour is that of
# the agent by which the two runs differ and the line style says whether the
# other agent is present
PAIR_STYLE = {
    'BACK and WIND': dict(color='firebrick', ls='solid', lw=1.8,
                          label='background and storm'),
    'TIDE and FULL': dict(color='firebrick', ls='dashed', lw=1.8,
                          label='tide and storm with tide'),
    'BACK and TIDE': dict(color='steelblue', ls='solid', lw=1.8,
                          label='background and tide'),
    'WIND and FULL': dict(color='steelblue', ls='dashed', lw=1.8,
                          label='storm and storm with tide'),
}

INTERVAL_ALPHA = 0.25                        # opacity of the interval of a curve
HURRICANE_COLOUR = 'darkorange'              # hurricane stage and landfall
BAND_SHADE = 'gainsboro'                     # frequency bands behind spectra
GRID_STYLE = dict(linestyle=':', linewidth=0.6, color='gray', alpha=0.45)
DATE_FORMAT = '%-d %b'


def class_colormap(bounds, extend='neither'):
    """Colours and norm of a ratio or a contribution cut in classes.

    The classes take evenly spaced colours of the cmocean balance map, blue
    below and red above, so the middle class is the near white centre of the
    map whatever the number of classes and whichever end is extended. Used by
    every figure that draws classes, so a colour means the same in all.
    """
    import matplotlib as mpl
    import cmocean
    n = len(bounds) - 1
    base = cmocean.cm.balance
    cmap = mpl.colors.ListedColormap([base(x) for x in np.linspace(0.14, 0.86, n)])
    cmap.set_under(base(0.03))
    cmap.set_over(base(0.97))
    return cmap, mpl.colors.BoundaryNorm(bounds, n)


def apply_style(mpl):
    """Text sizes and axes defaults of every figure."""
    mpl.rcParams.update({
        'font.size': FONT, 'axes.labelsize': FONT, 'axes.titlesize': FONT,
        'xtick.labelsize': TICK, 'ytick.labelsize': TICK,
        'legend.fontsize': LEGEND, 'axes.linewidth': 0.8,
        'xtick.direction': 'out', 'ytick.direction': 'out',
        'savefig.dpi': DPI, 'pdf.fonttype': 42, 'ps.fonttype': 42,
    })

"""
fig_01_compute.py
=================
Figure 1 of the manuscript "How much of the kinetic energy a hurricane leaves
on a continental shelf disperses its water". The setting, the frequency
structure of the shelf, the forcing in time and what each agent adds to the
surface velocity in frequency.

    nohup python -u fig_01_compute.py > fig_01_compute.log 2>&1 &

What it computes

  the clock of the four runs (eulerian.py), so every series below is hourly
  and common to the runs

  the track of Catarina, the storm station on the 1000 m isobath beneath the
  hurricane stage and the coastal station at landfall, with the wind stress
  of the storm and tide run at both and the duration of the storm forcing

  the coastal elevation of the storm and tide run, its semidiurnal band and
  the envelope of that band, with the spring and neap phases

  the turning latitudes of the diurnal constituents and the latitude at which
  the inertial frequency equals half the M2 frequency

  the first baroclinic deformation radius from the density of the background
  run on the day before the storm release

  the rotary spectrum of the surface velocity of the four runs at every
  SPEC_STRIDE th grid point of the four regions of Table 1, over each release
  and over the storm and wake together, with the variance of the subinertial,
  near-inertial and semidiurnal bands

  the release positions by region and class, the counts of Table 1

Outputs, in fig_01_out

  fig_01_data.nc               everything fig_01_plot.py draws
  fig_01_surface_velocity.nc   hourly surface velocity of the four runs at the
                               region points, kept for the later figures
  fig_01_track.csv             the best track
  fig_01_report.txt            the numbers the text and the caption quote

Author: Arian Dialectaquiz
"""

import os

import numpy as np
import pandas as pd
import xarray as xr
import netCDF4
from scipy.signal import butter, filtfilt, hilbert, find_peaks

import paper
import eulerian
from paper import config
from make_seeds import region_of

trapz = getattr(np, 'trapezoid', None) or np.trapz

# ==========================================================================
# SETTINGS
# ==========================================================================
OUTDIR = './fig_01_out/'
os.makedirs(OUTDIR, exist_ok=True)

# The track is read from a file written by an earlier run where one exists,
# and from IBTrACS through tropycal otherwise.
TRACK_FILES = [OUTDIR + 'fig_01_track.csv',
               '/home/arian/dd_waves/opendrift_catarina/fig_01_out/fig_01_track.csv']

# Stations at which the wind stress is reported. The storm station is the
# point of the 1000 m isobath the storm passed closest to while it held
# hurricane status, the coastal one sits at the landfall position.
FORCED_RUNS = ['FULL', 'WIND']             # the stress is read from the first that holds it
LANDFALL_LON, LANDFALL_LAT = -49.72, -29.35
STORM_TARGET_DEPTH = 1000.0
STORM_DEPTH_TOL = [100.0, 200.0, 400.0]
STORM_FALLBACK_LON, STORM_FALLBACK_LAT = -47.60, -29.30
STRESS_THRESHOLD_PA = 1.0                  # Pa, above which the forcing is that of the storm
STRESS_SMOOTH_H = 12

LANDMARKS = {'CF': [-23.018, -41.970], 'SSI': [-23.831, -45.409],
             'CSM': [-28.600, -48.809]}

# Coastal elevation, one inner shelf station per degree of latitude.
ELEVATION_RUN = 'FULL'
COAST_DEPTH = (15.0, 45.0)
COAST_LATS = np.arange(-30.5, -23.0, 1.0)

# Rotary spectrum of the surface velocity. Every SPEC_STRIDE th grid point in
# both directions that lies in one of the four regions, 15 km on the 1 km grid.
SPEC_STRIDE = 15
WINDOWS = {'R1': ('R1', 'R1'), 'R2': ('R2', 'R2'), 'R3': ('R3', 'R3'),
           'R2+R3': ('R2', 'R3')}          # first and last release of each window

# Deformation radius, from the density of the background run.
RD_TIME = np.datetime64('2004-03-24T00:00')
RD_DEPTH_RANGE = (50.0, 1500.0)
RD_NPROFILES = 150
RHO0, GRAV = 1025.0, 9.81

# ==========================================================================
# THE CLOCK OF THE FOUR RUNS
# ==========================================================================
arcs, cks, clock_lines = eulerian.clocks()
t_start = max(ck['time'][0] for ck in cks.values())
t_end = min(ck['time'][-1] for ck in cks.values())
time = eulerian.hourly_axis(t_start, t_end)
t_vel = eulerian.hourly_axis(paper.RELEASES['R1'],
                             paper.RELEASE_END['R3'] - np.timedelta64(1, 'h'))
print(f'record common to the four runs {time[0]} to {time[-1]}, {time.size} hours')
if t_vel[0] < time[0] or t_vel[-1] > time[-1]:
    raise SystemExit('the releases leave the record common to the four runs')

# ==========================================================================
# GRID
# ==========================================================================
with netCDF4.Dataset(paper.GRID_FILE) as g:
    h = np.asarray(g.variables['h'][:], dtype=float)
    lon_rho = np.asarray(g.variables['lon_rho'][:], dtype=float)
    lat_rho = np.asarray(g.variables['lat_rho'][:], dtype=float)
    mask_rho = np.asarray(g.variables['mask_rho'][:], dtype=float)
    angle = np.asarray(g.variables['angle'][:], dtype=float)
water = mask_rho > 0.5
f_rho = 2.0*paper.OMEGA_EARTH*np.sin(np.radians(lat_rho))
M, L = h.shape
dims = arcs['FULL'].parts[0].dims
if (dims.get('eta_rho'), dims.get('xi_rho')) != (M, L):
    raise SystemExit(f'the grid file is {M} x {L} and the runs are '
                     f'{dims.get("eta_rho")} x {dims.get("xi_rho")}')
print(f'grid {M} x {L} rho points')

# points whose four neighbours are water, so both components can be averaged
inner = np.zeros_like(water)
inner[1:-1, 1:-1] = (water[1:-1, 1:-1] & water[1:-1, :-2] & water[1:-1, 2:] &
                     water[:-2, 1:-1] & water[2:, 1:-1])

# ==========================================================================
# BEST TRACK
# ==========================================================================
track = None
for path in TRACK_FILES:
    if os.path.isfile(path):
        track = pd.read_csv(path, parse_dates=['time'])
        print(f'track read from {path}, {len(track)} fixes')
        break
if track is None:
    try:
        import tropycal.tracks as tracks
        ib = tracks.TrackDataset(basin='all', source='ibtracs',
                                 ibtracs_mode='jtwc_neumann', catarina=True)
        storm = ib.get_storm(('catarina', 2004))
        track = pd.DataFrame({'time': pd.to_datetime(storm.time), 'lon': storm.lon,
                              'lat': storm.lat,
                              'vmax_ms': np.asarray(storm.vmax, float)*0.514444,
                              'type': storm.type})
        print(f'track read from IBTrACS, {len(track)} fixes')
    except Exception as exc:
        print('track not available', exc)
if track is not None:
    track.to_csv(OUTDIR + 'fig_01_track.csv', index=False)

if track is not None and (track.type == 'HU').any():
    hu = track[track.type == 'HU']
    t_hu0, t_hu1 = hu.time.iloc[0], hu.time.iloc[-1]
    hu_times = pd.date_range(t_hu0, t_hu1, freq='1h')
    tsec = track.time.astype('int64').values.astype(float)
    hsec = hu_times.astype('int64').values.astype(float)
    hu_lon = np.interp(hsec, tsec, track.lon.values)
    hu_lat = np.interp(hsec, tsec, track.lat.values)
    print(f'hurricane stage {t_hu0} to {t_hu1}')
else:
    t_hu0 = t_hu1 = None
    hu_times = pd.DatetimeIndex([pd.Timestamp('2004-03-27T12:00')])
    hu_lon = np.array([STORM_FALLBACK_LON])
    hu_lat = np.array([STORM_FALLBACK_LAT])
    print('no hurricane stage in the track, the fallback position is used')

# ==========================================================================
# STATIONS AND WIND STRESS
# ==========================================================================
idx_storm, storm_dist_km, storm_close_time = None, np.nan, None
for tol in STORM_DEPTH_TOL:
    band = inner & (np.abs(h - STORM_TARGET_DEPTH) <= tol)
    if not band.any():
        continue
    band_idx = np.argwhere(band)
    blon, blat = lon_rho[band], lat_rho[band]
    best_d = np.full(blon.size, np.inf)
    best_j = np.zeros(blon.size, dtype=int)
    for j in range(hu_lon.size):
        d = 111.0*np.hypot((blon - hu_lon[j])*np.cos(np.radians(blat)),
                           blat - hu_lat[j])
        closer = d < best_d
        best_d[closer] = d[closer]
        best_j[closer] = j
    k = int(np.argmin(best_d))
    idx_storm = (int(band_idx[k][0]), int(band_idx[k][1]))
    storm_dist_km = float(best_d[k])
    storm_close_time = hu_times[int(best_j[k])]
    print(f'storm station on the {STORM_TARGET_DEPTH:.0f} m isobath (tolerance '
          f'{tol:.0f} m), {storm_dist_km:.1f} km from the track on {storm_close_time}')
    break


def nearest_inner(lon0, lat0):
    """Water point with four water neighbours nearest to a position."""
    d = np.hypot((lon_rho - lon0)*np.cos(np.radians(lat_rho)), lat_rho - lat0)
    d[~inner] = np.inf
    return tuple(int(v) for v in np.unravel_index(np.argmin(d), d.shape))


if idx_storm is None:
    idx_storm = nearest_inner(STORM_FALLBACK_LON, STORM_FALLBACK_LAT)
    print('no point of the isobath found, the fallback position is used')
idx_coast = nearest_inner(LANDFALL_LON, LANDFALL_LAT)

station_names = ['storm', 'coast']
st_eta = np.array([idx_storm[0], idx_coast[0]])
st_xi = np.array([idx_storm[1], idx_coast[1]])
station_lon, station_lat = lon_rho[st_eta, st_xi], lat_rho[st_eta, st_xi]
station_depth = h[st_eta, st_xi]

forced = next((r for r in FORCED_RUNS
               if {'sustr', 'svstr'} <= set(arcs[r].common_vars)), None)
if forced is None:
    raise SystemExit('no run holds sustr and svstr in its averages')
ckf = cks[forced]
sel = eulerian.needed(ckf, time)
ds_f = arcs[forced].open_dataset(variables=['sustr', 'svstr'])
tau = eulerian.read_vector(arcs[forced], ds_f, ('sustr', 'svstr'),
                           ckf['pos'][sel], st_eta, st_xi, angle)
tau = eulerian.to_axis(ckf, sel, tau, time).T               # (station, time)
tau_mag = np.abs(tau)
ds_f.close()
for k, name in enumerate(station_names):
    print(f'station {name:6s} {station_lon[k]:.3f} {station_lat[k]:.3f}  depth '
          f'{station_depth[k]:.1f} m  peak {tau_mag[k].max():.2f} Pa at '
          f'{time[tau_mag[k].argmax()]}')

# The duration of the storm forcing is measured on the stress at the storm
# station. The full width at half maximum of the smoothed record and the time
# the hourly record spends above the threshold bracket it.
box = np.ones(STRESS_SMOOTH_H)/STRESS_SMOOTH_H
tau_smooth = np.stack([np.convolve(tau_mag[k], box, mode='same')
                       for k in range(2)])
i_peak = int(np.argmax(tau_smooth[0]))
half = 0.5*tau_smooth[0][i_peak]
lo = i_peak
while lo > 0 and tau_smooth[0][lo] >= half:
    lo -= 1
hi = i_peak
while hi < time.size - 1 and tau_smooth[0][hi] >= half:
    hi += 1
fwhm_h = float((time[hi] - time[lo])/np.timedelta64(1, 'h'))
hours_above = float((tau_mag[0] > STRESS_THRESHOLD_PA).sum())
print(f'storm forcing, full width at half maximum {fwhm_h:.0f} h, '
      f'{hours_above:.0f} h above {STRESS_THRESHOLD_PA:.0f} Pa')

# ==========================================================================
# COASTAL ELEVATION AND TIDAL PHASE
# ==========================================================================
coast = []
for la in COAST_LATS:
    cand = np.argwhere(water & (h > COAST_DEPTH[0]) & (h < COAST_DEPTH[1]) &
                       (np.abs(lat_rho - la) < 0.15))
    if len(cand):
        coast.append(tuple(int(v) for v in cand[len(cand)//2]))
print(f'{len(coast)} coastal elevation stations')

cke = cks[ELEVATION_RUN]
sel = eulerian.needed(cke, time)
ds_e = arcs[ELEVATION_RUN].open_dataset(variables=['zeta'])
ssh = []
for eta, xi in coast:
    z = eulerian.read_rho(arcs[ELEVATION_RUN], ds_e, 'zeta', cke['pos'][sel],
                          [eta], [xi])
    z = eulerian.to_axis(cke, sel, z, time)[:, 0].astype(float)
    ssh.append(z - np.nanmean(z))
ds_e.close()
ssh_raw = np.nanmean(np.stack(ssh), axis=0)

nyq = 0.5                                   # cycles per hour, hourly series
b, a = butter(3, [(1/13.0)/nyq, (1/11.0)/nyq], btype='band')
ssh_sd = filtfilt(b, a, ssh_raw)
ssh_env = np.abs(hilbert(ssh_sd))
bl, al = butter(3, (1/(3*24.0))/nyq, btype='low')
env_s = filtfilt(bl, al, ssh_env)
pad = 24
prom = 0.15*(env_s[pad:-pad].max() - env_s[pad:-pad].min())
i_spring = find_peaks(env_s[pad:-pad], distance=6*24, prominence=prom)[0] + pad
i_neap = find_peaks(-env_s[pad:-pad], distance=6*24, prominence=prom)[0] + pad
env_min, env_max = env_s[pad:-pad].min(), env_s[pad:-pad].max()
i_landfall = int(np.argmin(np.abs(time - paper.LANDFALL)))
phase_landfall = float((env_s[i_landfall] - env_min)/(env_max - env_min))
print(f'envelope at landfall {env_s[i_landfall]:.3f} m, '
      f'{100*phase_landfall:.0f} % of the range from neap to spring')

# ==========================================================================
# FREQUENCY SETTING
# ==========================================================================
lat_axis = np.linspace(-33.0, -20.0, 521)
inertial_period_h = paper.inertial_period_h(lat_axis)
turning = {name: float(paper.turning_latitude(p))
           for name, p in paper.DIURNAL_H.items()}
turning['M2/2'] = float(paper.turning_latitude(2.0*paper.T_M2_H))
for name, la in turning.items():
    print(f'{name:5s} turning latitude {la:.2f}')

# ==========================================================================
# FIRST BAROCLINIC DEFORMATION RADIUS
# ==========================================================================
# The first mode speed is the WKB estimate c1 = (1/pi) integral of N dz and the
# radius is c1 over the local inertial frequency.
rd_km = np.array([])
try:
    ckb = cks['BACK']
    i_rd = int(np.argmin(np.abs(ckb['time'] - RD_TIME)))
    ds_b = arcs['BACK'].open_dataset(variables=['rho'])
    rho3 = ds_b['rho'].isel({eulerian._tname(arcs['BACK']): int(ckb['pos'][i_rd])}).values
    s_rho, Cs_r = ds_b['s_rho'].values, ds_b['Cs_r'].values
    hc, vtr = float(ds_b['hc'].values), int(ds_b['Vtransform'].values)
    ds_b.close()
    cand = np.argwhere(water & (h > RD_DEPTH_RANGE[0]) & (h < RD_DEPTH_RANGE[1]) &
                       (lat_rho > config.SEED_LAT_RANGE[0]) &
                       (lat_rho < config.SEED_LAT_RANGE[1]))
    cand = cand[::max(1, len(cand)//RD_NPROFILES)][:RD_NPROFILES]
    rd = []
    for eta, xi in cand:
        hh = h[eta, xi]
        z = (hh*(hc*s_rho + hh*Cs_r)/(hc + hh) if vtr == 2
             else hc*s_rho + (hh - hc)*Cs_r)
        rho = rho3[:, eta, xi]
        good = np.isfinite(rho)
        if good.sum() < 5:
            continue
        n2 = np.maximum(-(GRAV/RHO0)*np.gradient(rho[good], z[good]), 0.0)
        c1 = trapz(np.sqrt(n2), z[good])/np.pi
        if np.isfinite(c1) and c1 > 0:
            rd.append(c1/abs(f_rho[eta, xi])/1000.0)
    rd_km = np.asarray(rd)
    if rd_km.size:
        print('deformation radius from %d profiles at %s, km  p25 %.1f, median '
              '%.1f, p75 %.1f' % ((rd_km.size, ckb['time'][i_rd])
                                  + tuple(np.percentile(rd_km, [25, 50, 75]))))
    else:
        print('deformation radius, no profile with five levels of density')
except Exception as exc:
    print('deformation radius not computed', exc)

# ==========================================================================
# SURFACE VELOCITY OF THE FOUR RUNS AT THE REGION POINTS
# ==========================================================================
ee, xx = np.meshgrid(np.arange(SPEC_STRIDE//2, M, SPEC_STRIDE),
                     np.arange(SPEC_STRIDE//2, L, SPEC_STRIDE), indexing='ij')
ee, xx = ee.ravel(), xx.ravel()
reg = region_of(lat_rho[ee, xx], h[ee, xx])
ok = inner[ee, xx] & (reg > 0)
pt_eta, pt_xi, pt_reg = ee[ok], xx[ok], reg[ok]
print(f'{pt_eta.size} region points at every {SPEC_STRIDE} grid points')

# The archives are read once. A later run of this script finds the velocity it
# saved and reads the archives no more, unless the points or the hours changed.
VEL_FILE = OUTDIR + 'fig_01_surface_velocity.nc'
vel = {}
if os.path.isfile(VEL_FILE):
    with xr.open_dataset(VEL_FILE) as dv:
        cand = set(zip(pt_eta.tolist(), pt_xi.tolist()))
        same = (int(dv.attrs.get('spec_stride', SPEC_STRIDE)) == SPEC_STRIDE and
                dv.sizes['time'] == t_vel.size and
                np.all(dv.time.values.astype('datetime64[s]') == t_vel) and
                all(p in cand for p in zip(dv.eta.values.tolist(),
                                           dv.xi.values.tolist())))
        if same:
            pt_eta, pt_xi = dv.eta.values.astype(int), dv.xi.values.astype(int)
            pt_reg = dv.region.values.astype(int)
            vel = {r: (dv[f'u_{r}'].values + 1j*dv[f'v_{r}'].values)
                   for r in paper.RUNS}
            print(f'   surface velocity read from {VEL_FILE}')
for run in [r for r in paper.RUNS if r not in vel]:
    ck = cks[run]
    sel = eulerian.needed(ck, t_vel)
    ds_r = arcs[run].open_dataset(variables=['u', 'v'])
    w = eulerian.read_vector(arcs[run], ds_r, ('u', 'v'), ck['pos'][sel],
                             pt_eta, pt_xi, angle, level=-1)
    vel[run] = eulerian.to_axis(ck, sel, w, t_vel)          # (time, point)
    ds_r.close()
    print(f'   {run} surface velocity read, rms speed '
          f'{np.sqrt(np.nanmean(np.abs(vel[run])**2)):.3f} m/s')

good = np.all([np.isfinite(vel[r]).all(axis=0) for r in paper.RUNS], axis=0)
if not good.all():
    print(f'   {int((~good).sum())} points without a value in some run left out')
pt_eta, pt_xi, pt_reg = pt_eta[good], pt_xi[good], pt_reg[good]
for run in paper.RUNS:
    vel[run] = vel[run][:, good]
regions = sorted(paper.REGIONS)
n_points = np.array([int((pt_reg == m).sum()) for m in regions])
for m, n in zip(regions, n_points):
    print(f'   {paper.REGION_NAMES[m]:15s} {n} points')

# ==========================================================================
# ROTARY SPECTRA AND BAND VARIANCES
# ==========================================================================
# One spectrum per point and window, averaged over the points of a region. The
# variance of a band is the sum of the spectrum over the band (paper.BANDS).
windows = list(WINDOWS)
spec = {}                                   # window -> (run, region, freq)
freq = {}
band_var = np.full((len(windows), len(paper.RUNS), len(regions),
                    len(paper.BAND_NAMES)), np.nan)
for iw, win in enumerate(windows):
    r0, r1 = WINDOWS[win]
    in_win = (t_vel >= paper.RELEASES[r0]) & (t_vel < paper.RELEASE_END[r1])
    out = []
    for ir, run in enumerate(paper.RUNS):
        fr, sp = paper.rotary_spectrum(vel[run][in_win].T, 1.0)   # (point, freq)
        bv = paper.band_variance(fr, sp, lat_rho[pt_eta, pt_xi])
        row = []
        for ig, m in enumerate(regions):
            row.append(sp[pt_reg == m].mean(axis=0))
            for ib, name in enumerate(paper.BAND_NAMES):
                band_var[iw, ir, ig, ib] = bv[name][pt_reg == m].mean()
        out.append(row)
    spec[win], freq[win] = np.array(out), fr
    print(f'   spectra over {win}, {int(in_win.sum())} hours, resolution '
          f'{fr[1] - fr[0]:.3f} cpd')

# ==========================================================================
# RELEASE POSITIONS
# ==========================================================================
sd = np.load(paper.SEED_FILE)
seed_lon, seed_lat, seed_h = sd['lon'], sd['lat'], sd['h']
seed_region = sd['origin_marker'].astype('int32')
class_count = {}
for c in paper.CLASSES:
    dmin = config.CLASSES[c]['min_depth']
    in_class = np.ones(seed_h.size, bool) if dmin is None else seed_h >= dmin
    class_count[c] = {m: int((in_class & (seed_region == m)).sum())
                      for m in [1, 3, 2, 4, 0]}
    class_count[c]['all'] = int(in_class.sum())
print(f'{seed_lon.size} release positions')

# ==========================================================================
# SAVE
# ==========================================================================
ds = xr.Dataset(
    data_vars=dict(
        h=(('eta_rho', 'xi_rho'), h.astype('float32')),
        lon_rho=(('eta_rho', 'xi_rho'), lon_rho),
        lat_rho=(('eta_rho', 'xi_rho'), lat_rho),
        mask_rho=(('eta_rho', 'xi_rho'), mask_rho.astype('float32')),
        tau_e=(('station', 'time'), tau.real.astype('float32')),
        tau_n=(('station', 'time'), tau.imag.astype('float32')),
        tau_mag=(('station', 'time'), tau_mag.astype('float32')),
        tau_smooth=(('station', 'time'), tau_smooth.astype('float32')),
        station_lon=(('station',), station_lon),
        station_lat=(('station',), station_lat),
        station_depth=(('station',), station_depth),
        ssh_raw=(('time',), ssh_raw), ssh_sd=(('time',), ssh_sd),
        ssh_env=(('time',), env_s),
        inertial_period_h=(('lat_axis',), inertial_period_h),
        seed_lon=(('element',), seed_lon), seed_lat=(('element',), seed_lat),
        seed_region=(('element',), seed_region),
        spec_release=(('release', 'run', 'region', 'freq_release'),
                      np.stack([spec[w] for w in ('R1', 'R2', 'R3')])),
        spec_storm=(('run', 'region', 'freq_storm'), spec['R2+R3']),
        band_var=(('window', 'run', 'region', 'band'), band_var),
        n_points=(('region',), n_points),
        rd_km=(('profile',), rd_km),
    ),
    coords=dict(time=time, lat_axis=lat_axis, station=station_names,
                release=['R1', 'R2', 'R3'], run=paper.RUNS, region=regions,
                window=windows, band=paper.BAND_NAMES,
                freq_release=freq['R1'], freq_storm=freq['R2+R3']),
    attrs=dict(
        releases=str({k: str(v) for k, v in paper.RELEASES.items()}),
        release_hours=paper.RELEASE_HOURS, landfall=str(paper.LANDFALL),
        turning=str(turning), landmarks=str(LANDMARKS),
        t_spring=' '.join(str(t) for t in time[i_spring]),
        t_neap=' '.join(str(t) for t in time[i_neap]),
        phase_landfall=phase_landfall, forced_run=forced,
        elevation_run=ELEVATION_RUN, spec_stride=SPEC_STRIDE,
        storm_fwhm_h=fwhm_h, storm_hours_above=hours_above))
ds.to_netcdf(OUTDIR + 'fig_01_data.nc')
print('written', OUTDIR + 'fig_01_data.nc')

xr.Dataset(
    data_vars={**{f'u_{r}': (('time', 'point'), vel[r].real.astype('float32'))
                  for r in paper.RUNS},
               **{f'v_{r}': (('time', 'point'), vel[r].imag.astype('float32'))
                  for r in paper.RUNS},
               'eta': (('point',), pt_eta), 'xi': (('point',), pt_xi),
               'region': (('point',), pt_reg),
               'lon': (('point',), lon_rho[pt_eta, pt_xi]),
               'lat': (('point',), lat_rho[pt_eta, pt_xi]),
               'h': (('point',), h[pt_eta, pt_xi])},
    coords=dict(time=t_vel),
    attrs=dict(spec_stride=SPEC_STRIDE,
               note='surface velocity to the east (u) and north (v) on the '
                    'clock of eulerian.py')
).to_netcdf(OUTDIR + 'fig_01_surface_velocity.nc')
print('written', OUTDIR + 'fig_01_surface_velocity.nc')

# ==========================================================================
# REPORT
# ==========================================================================
R = ['FIGURE 1 REPORT', '=' * 78]
R += clock_lines
R += ['', f'RECORD common to the four runs {time[0]} to {time[-1]} '
          f'({time.size} hours), grid {M} x {L}']
R += ['', 'RELEASES']
for r in paper.RELEASES:
    R.append(f'   {r}  {paper.RELEASES[r]} to {paper.RELEASE_END[r]}')

R += ['', 'TABLE 1, release positions by region and class']
R.append('   %-16s %8s %8s' % ('region', *paper.CLASSES))
for m in [1, 3, 2, 4, 0, 'all']:
    name = 'all' if m == 'all' else paper.REGION_NAMES[m]
    R.append('   %-16s ' % name
             + ' '.join('%8d' % class_count[c][m] for c in paper.CLASSES))

R += ['', 'FREQUENCY SETTING']
for name, p in paper.DIURNAL_H.items():
    R.append(f'   {name:5s} period {p:.3f} h  turning latitude {turning[name]:.2f}')
R.append(f'   M2/2  period {2*paper.T_M2_H:.3f} h  turning latitude '
         f'{turning["M2/2"]:.2f}')
R.append('   inertial period %.2f h at %.0f and %.2f h at %.0f lat, band %.3f to '
         '%.3f cpd' % (paper.inertial_period_h(config.SEED_LAT_RANGE[1]),
                       config.SEED_LAT_RANGE[1],
                       paper.inertial_period_h(config.SEED_LAT_RANGE[0]),
                       config.SEED_LAT_RANGE[0], *paper.NI_BAND_CPD))

R += ['', 'TRACK']
if track is not None:
    j = int(track.vmax_ms.values.argmax())
    R.append(f'   record {track.time.iloc[0]} to {track.time.iloc[-1]}')
    if t_hu0 is not None:
        R.append(f'   hurricane stage {t_hu0} to {t_hu1}')
    R.append(f'   peak wind {track.vmax_ms.max():.1f} m/s on {track.time.iloc[j]} '
             f'at {track.lat.iloc[j]:.2f} lat {track.lon.iloc[j]:.2f} lon')
else:
    R.append('   not available')

R += ['', f'WIND STRESS, {forced} run']
R.append(f'   storm station {storm_dist_km:.1f} km from the track on '
         f'{storm_close_time}')
for k, name in enumerate(station_names):
    R.append(f'   {name}  {station_lat[k]:.2f} lat {station_lon[k]:.2f} lon, '
             f'depth {station_depth[k]:.0f} m')
    R.append(f'      peak {tau_mag[k].max():.2f} Pa at {time[tau_mag[k].argmax()]}')
    means = []
    for r in paper.RELEASES:
        s = (time >= paper.RELEASES[r]) & (time < paper.RELEASE_END[r])
        means.append(tau_mag[k][s].mean())
        R.append(f'      mean over {r}  {means[-1]:.3f} Pa')
    R.append(f'      R2 over R1 {means[1]/means[0]:.1f}, R2 over R3 '
             f'{means[1]/means[2]:.1f}')
R.append(f'   peak at the storm station over peak at the coast '
         f'{tau_mag[0].max()/tau_mag[1].max():.2f}')
R.append(f'   storm forcing, full width at half maximum {fwhm_h:.0f} h, '
         f'{hours_above:.0f} h above {STRESS_THRESHOLD_PA:.0f} Pa, inertial '
         f'period at the storm station '
         f'{paper.inertial_period_h(station_lat[0]):.1f} h')

R += ['', f'TIDAL PHASE, {ELEVATION_RUN} run, {len(coast)} coastal stations']
R.append('   spring  ' + '  '.join(str(t)[:13] for t in time[i_spring]))
R.append('   neap    ' + '  '.join(str(t)[:13] for t in time[i_neap]))
R.append(f'   envelope {env_min:.3f} to {env_max:.3f} m, at landfall '
         f'{env_s[i_landfall]:.3f} m, {100*phase_landfall:.0f} % of the range')
for r in paper.RELEASES:
    j = int(np.argmin(np.abs(time - paper.RELEASES[r])))
    R.append(f'   envelope at the start of {r}  {env_s[j]:.3f} m, '
             f'{100*(env_s[j] - env_min)/(env_max - env_min):.0f} % of the range')

R += ['', 'DEFORMATION RADIUS']
if rd_km.size:
    R.append('   %d profiles, p25 %.1f km, median %.1f km, p75 %.1f km'
             % ((rd_km.size,) + tuple(np.percentile(rd_km, [25, 50, 75]))))
else:
    R.append('   not computed')

R += ['', 'NEAR-INERTIAL BAND %.1f to %.1f times the inertial frequency at each '
          'point' % paper.NI_FACTORS]
R += ['', 'SURFACE VELOCITY, variance by band in 1e-4 m2 s-2 '
          '(total, subinertial, near-inertial, semidiurnal) and near-inertial share']
R.append(f'   {int(n_points.sum())} points at every {SPEC_STRIDE} grid points, '
         + ', '.join(f'{paper.REGION_NAMES[m]} {n}' for m, n in zip(regions, n_points)))
groups = [(paper.REGION_NAMES[m], [regions.index(m)]) for m in [1, 3, 2, 4]]
groups += [('southern sector', [regions.index(m) for m in paper.SOUTHERN]),
           ('northern sector', [regions.index(m) for m in paper.NORTHERN])]
pooled = {}
for iw, win in enumerate(windows):
    R.append(f'   window {win}, resolution {freq[win][1] - freq[win][0]:.3f} cpd')
    for gname, gi in groups:
        wgt = n_points[gi]/n_points[gi].sum()
        for ir, run in enumerate(paper.RUNS):
            v = (band_var[iw, ir, gi, :]*wgt[:, None]).sum(axis=0)
            pooled[win, gname, run] = v
            R.append('      %-15s %-5s %8.2f %8.2f %8.2f %8.2f   %5.1f %%'
                     % (gname, run, *(1e4*v), 100*v[2]/v[0]))

R += ['', 'WHAT EACH AGENT ADDS, storm and wake (R2+R3)']
for gname in ('southern sector', 'northern sector', 'southern slope'):
    b0, bt, bw, bf = (pooled['R2+R3', gname, r] for r in paper.RUNS)
    R.append(f'   {gname}')
    R.append(f'      variance over the background  tide {bt[0]/b0[0]:.2f}, storm '
             f'{bw[0]/b0[0]:.2f}, storm and tide {bf[0]/b0[0]:.2f}')
    R.append(f'      storm and tide over storm  total {bf[0]/bw[0]:.2f}, '
             f'subinertial {bf[1]/bw[1]:.2f}, near-inertial {bf[2]/bw[2]:.2f}')
    R.append('      share of the variance the atmosphere adds, without the tide  '
             'subinertial %.0f %%, near-inertial %.0f %%'
             % (100*(bw[1] - b0[1])/(bw[0] - b0[0]), 100*(bw[2] - b0[2])/(bw[0] - b0[0])))
    R.append('      share of the variance the atmosphere adds, with the tide     '
             'subinertial %.0f %%, near-inertial %.0f %%'
             % (100*(bf[1] - bt[1])/(bf[0] - bt[0]), 100*(bf[2] - bt[2])/(bf[0] - bt[0])))

with open(OUTDIR + 'fig_01_report.txt', 'w') as fh:
    fh.write('\n'.join(R) + '\n')
print()
print('\n'.join(R))

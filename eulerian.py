"""
eulerian.py
===========
The model fields of the four runs on one hourly clock, for every Eulerian
quantity of the figures.

    python eulerian.py            # the clock of the four runs, a few seconds

The files of a run are joined by roms_archive.py of the OpenDrift package, so
the figures read the records the members read. Two things are added here.

The clock. Every run was written first with time stamps at hh:59:59 and, after
a restart, at hh:29:59, so the stamps step by 30 minutes where two files meet.
The averaging windows themselves follow one another hour by hour, since a
restart resumes the count of time steps. Whether the 30 minutes are real is
measured and not assumed. The first records of the later file are compared
with the records of the earlier file around the same stamps, which exist
because the earlier file runs past the restart. The stamp difference at which
the two files hold the same field is the offset between their clocks. With
that offset every record is placed on the clock of the first file of its run,
which is the clock of the storm and tide run from end to end, and the series
is hourly. Where no offset can be measured the stamps are kept and the series
is interpolated with a cubic spline onto the hourly axis.

The members were advected with the stamps as written. The stamps are kept
beside the clock for the day a field must be sampled along a trajectory.

The readers. Series at a set of rho points are read by the block that encloses
the points, a day or two at a time, with the two velocity components averaged
onto the rho point and turned to east and north.

Author: Arian Dialectaquiz
"""

from datetime import timedelta

import numpy as np
import netCDF4

import paper                                  # sets the path of the package
import roms_archive

ACCEPT_MISFIT = 0.35          # misfit of the best offset over the hourly change
ACCEPT_MARGIN = 2.0           # the next offset must misfit this many times more
SPAN_HOURS = 3.0              # offsets tried, either side
N_FIRST = 3                   # records of the later file used


def _rms(a, b):
    return float(np.sqrt(np.nanmean((a - b)**2)))


def seam_alignment(arc, var='zeta'):
    """Offset between the clocks of the two files of every seam.

    For each seam the first records of the later file are set against the
    records of the earlier file whose stamps lie within SPAN_HOURS. The offset
    is the stamp of the earlier file minus the stamp of the later file at
    which the two fields agree. It is accepted where its misfit is a small
    part of the change of the field over one hour and no other offset comes
    close.
    """
    rows = []
    water = arc._water()
    for s in arc.seams:
        a, b = arc.parts[s['part_a']], arc.parts[s['part_b']]
        row = dict(seam=s, lag_s=None, accepted=False, misfit=np.nan,
                   hourly=np.nan, second=np.nan, table={},
                   label_step_s=(s['t_b'] - s['t_a']).total_seconds())
        jb = [s['rec_b'] + j for j in range(N_FIRST)
              if s['rec_b'] + j < b.n and b.times[s['rec_b'] + j] is not None]
        reach = (SPAN_HOURS + N_FIRST)*3600.0
        ia = [i for i, t in enumerate(a.times)
              if t is not None and abs((t - s['t_b']).total_seconds()) <= reach]
        if not jb or len(ia) < 2 or var not in arc.common_vars:
            rows.append(row)
            continue
        with netCDF4.Dataset(a.path) as na, netCDF4.Dataset(b.path) as nb:
            def field(nc, i):
                x = np.ma.filled(np.ma.asarray(nc.variables[var][i], dtype=float),
                                 np.nan)
                return x[water] if water is not None else x.ravel()
            fa = {i: field(na, i) for i in ia}
            fb = {j: field(nb, j) for j in jb}
        hourly = [_rms(fa[i1], fa[i0]) for i0, i1 in zip(ia[:-1], ia[1:])
                  if abs((a.times[i1] - a.times[i0]).total_seconds()
                         - arc.step_s) <= arc.tol.total_seconds()]
        sums = {}
        for j in jb:
            for i in ia:
                lag = int(round((a.times[i] - b.times[j]).total_seconds()))
                if abs(lag) <= SPAN_HOURS*3600.0:
                    sums.setdefault(lag, []).append(_rms(fb[j], fa[i])**2)
        table = {lag: float(np.sqrt(np.mean(v))) for lag, v in sorted(sums.items())}
        row['table'] = table
        row['hourly'] = float(np.median(hourly)) if hourly else np.nan
        finite = {k: v for k, v in table.items() if np.isfinite(v)}
        if finite and np.isfinite(row['hourly']) and row['hourly'] > 0:
            order = sorted(finite, key=finite.get)
            best = order[0]
            row['lag_s'], row['misfit'] = best, finite[best]
            row['second'] = finite[order[1]] if len(order) > 1 else np.inf
            row['accepted'] = (row['misfit'] <= ACCEPT_MISFIT*row['hourly'] and
                               row['second'] >= ACCEPT_MARGIN*row['misfit'])
        rows.append(row)
    return rows


def consensus_offset(all_rows):
    """The offset every accepted seam with a stepped stamp agrees on, or None."""
    lags = set()
    for arc, rows in all_rows:
        for r in rows:
            stepped = abs(r['label_step_s'] - arc.step_s) > arc.tol.total_seconds()
            if stepped and r['accepted']:
                lags.add(r['lag_s'])
    return lags.pop() if len(lags) == 1 else None


def clock(arc, rows, consensus=None):
    """The records of a run on the clock of its first file.

    Returns a dictionary with pos, the positions of the records in the
    archive, time, their time on the clock (datetime64, whole minutes), label,
    the stamps the members were advected with, regular, whether the clock
    steps hour by hour, and notes, one line per seam.
    """
    tol = arc.tol.total_seconds()
    offset = {arc.used[0]: 0.0}
    notes = []
    for s, r in zip(arc.seams, rows):
        ka, kb = s['part_a'], s['part_b']
        stepped = abs(r['label_step_s'] - arc.step_s) > tol
        if r['accepted']:
            lag, how = float(r['lag_s']), 'measured'
        elif stepped and consensus is not None:
            lag, how = float(consensus), 'taken from the other seams'
        else:
            lag, how = 0.0, ('stamps kept, NOT MEASURED' if stepped else
                             'stamps kept')
        offset[kb] = offset.get(ka, 0.0) + lag
        notes.append(f'{arc.parts[kb].name} offset {lag/60:+.0f} min ({how}), '
                     f'misfit {100*r["misfit"]:.3f} cm against '
                     f'{100*r["hourly"]:.3f} cm in one hour')
    t = [arc.times[j] + timedelta(seconds=offset.get(int(k), 0.0))
         for j, k in enumerate(arc.part_index)]
    keep = []
    for j, tj in enumerate(t):
        while keep and (t[keep[-1]] - tj).total_seconds() >= -tol:
            keep.pop()                       # the later write wins
        keep.append(j)
    keep = np.array(keep, dtype=int)
    tk = np.array([t[j] for j in keep], dtype='datetime64[s]')
    tk = (tk + np.timedelta64(30, 's')).astype('datetime64[m]').astype('datetime64[s]')
    steps = np.diff(tk)/np.timedelta64(1, 's')
    regular = bool(np.all(np.abs(steps - arc.step_s) <= tol))
    label = np.array([arc.times[j] for j in keep], dtype='datetime64[s]')
    return dict(pos=keep, time=tk, label=label, regular=regular, notes=notes,
                dropped=int(arc.n - keep.size), step_s=arc.step_s)


def clocks(runs=None, verbose=True):
    """Archives, seam offsets and clocks of the runs, with a printed report."""
    runs = list(runs or paper.RUNS)
    arcs = {r: roms_archive.Archive(r) for r in runs}
    rows = {r: seam_alignment(arcs[r]) for r in runs}
    cons = consensus_offset([(arcs[r], rows[r]) for r in runs])
    cks = {r: clock(arcs[r], rows[r], cons) for r in runs}
    lines = ['CLOCK OF THE FOUR RUNS']
    for r in runs:
        ck = cks[r]
        lines.append(f'   {r}  {ck["pos"].size} records from {ck["time"][0]} to '
                     f'{ck["time"][-1]}, ' + ('hourly' if ck['regular'] else
                                              'NOT HOURLY, splined')
                     + (f', {ck["dropped"]} repeated record(s) left out'
                        if ck['dropped'] else ''))
        for n, row in zip(ck['notes'], rows[r]):
            lines.append('      ' + n)
            lines.append('         misfit in cm by stamp difference in min  '
                         + '  '.join(f'{lag/60:+.0f} {100*v:.3f}'
                                     for lag, v in row['table'].items()))
    lines.append('   offset shared by the stepped seams  '
                 + ('none measured' if cons is None else f'{cons/60:+.0f} min'))
    if verbose:
        print('\n'.join(lines))
    return arcs, cks, lines


def hourly_axis(t0, t1):
    """Hourly datetime64 axis from t0 to t1, both included."""
    t0, t1 = np.datetime64(t0, 's'), np.datetime64(t1, 's')
    return np.arange(t0, t1 + np.timedelta64(1, 's'), np.timedelta64(3600, 's'))


def needed(ck, axis, pad=4):
    """Positions in the clock that the axis needs, with a margin for a spline."""
    i0 = int(np.searchsorted(ck['time'], axis[0])) - pad
    i1 = int(np.searchsorted(ck['time'], axis[-1], side='right')) + pad
    return slice(max(i0, 0), min(i1, ck['time'].size))


def to_axis(ck, sel, values, axis):
    """Values read at ck['pos'][sel], along their first dimension, on the axis.

    Where the clock holds every time of the axis the values are picked. Where
    it does not they are interpolated with a cubic spline in time.
    """
    tk = ck['time'][sel]
    idx = np.searchsorted(tk, axis)
    idx = np.clip(idx, 0, tk.size - 1)
    if np.all(tk[idx] == axis):
        return values[idx]
    if axis[0] < tk[0] or axis[-1] > tk[-1]:
        raise ValueError('the axis leaves the record')
    from scipy.interpolate import CubicSpline
    x = (tk - tk[0])/np.timedelta64(1, 's')
    xa = (axis - tk[0])/np.timedelta64(1, 's')
    if np.iscomplexobj(values):
        return (CubicSpline(x, values.real, axis=0)(xa)
                + 1j*CubicSpline(x, values.imag, axis=0)(xa)).astype(values.dtype)
    return CubicSpline(x, values, axis=0)(xa).astype(values.dtype)


def _tname(arc):
    return arc.parts[arc.used[0]].tname


def read_rho(arc, ds, name, pos, eta, xi, level=None, chunk=48):
    """A field on rho points at the points (eta, xi), for the archive positions
    pos. Returns an array (time, point)."""
    eta, xi = np.asarray(eta), np.asarray(xi)
    e0, e1, x0, x1 = eta.min(), eta.max() + 1, xi.min(), xi.max() + 1
    dims = ds[name].dims
    out = np.empty((len(pos), eta.size), dtype='float32')
    for a in range(0, len(pos), chunk):
        p = np.asarray(pos[a:a + chunk])
        key = {_tname(arc): p, dims[-2]: slice(e0, e1), dims[-1]: slice(x0, x1)}
        if len(dims) == 4:
            key[dims[1]] = -1 if level is None else level
        blk = ds[name].isel(key).values
        out[a:a + p.size] = blk[:, eta - e0, xi - x0]
    return out


def read_vector(arc, ds, names, pos, eta, xi, angle, level=None, chunk=24):
    """A vector on the u and v points (velocity or wind stress) averaged onto
    the rho points (eta, xi) and turned to east and north with the grid angle.
    Returns the complex array east + i north, (time, point). The points must
    have their four neighbours inside the grid."""
    eta, xi = np.asarray(eta), np.asarray(xi)
    e0, e1, x0, x1 = eta.min(), eta.max() + 1, xi.min(), xi.max() + 1
    t = _tname(arc)
    du, dv = ds[names[0]].dims, ds[names[1]].dims
    rot = np.exp(1j*np.asarray(angle)[eta, xi]).astype('complex64')
    out = np.empty((len(pos), eta.size), dtype='complex64')
    for a in range(0, len(pos), chunk):
        p = np.asarray(pos[a:a + chunk])
        ku = {t: p, du[-2]: slice(e0, e1), du[-1]: slice(x0 - 1, x1)}
        kv = {t: p, dv[-2]: slice(e0 - 1, e1), dv[-1]: slice(x0, x1)}
        if len(du) == 4:
            ku[du[1]] = kv[dv[1]] = -1 if level is None else level
        u = ds[names[0]].isel(ku).values
        v = ds[names[1]].isel(kv).values
        ur = 0.5*(u[:, eta - e0, xi - x0] + u[:, eta - e0, xi - x0 + 1])
        vr = 0.5*(v[:, eta - e0, xi - x0] + v[:, eta - e0 + 1, xi - x0])
        out[a:a + p.size] = (ur + 1j*vr)*rot
    return out


def sigma_depths(ds, h):
    """Depth of the rho levels (negative, m) at points of depth h, for a
    resting sea surface. Returns an array (level, point)."""
    s_rho, cs = ds['s_rho'].values, ds['Cs_r'].values
    hc, vtr = float(ds['hc'].values), int(ds['Vtransform'].values)
    h = np.asarray(h, dtype=float)[None, :]
    s_rho, cs = s_rho[:, None], cs[:, None]
    if vtr == 2:
        return h*(hc*s_rho + h*cs)/(hc + h)
    return hc*s_rho + (h - hc)*cs


def read_vector_depth(arc, ds, names, pos, eta, xi, angle, h, depth, chunk=12):
    """Velocity at a fixed depth below the resting surface (depth in m,
    positive) at the rho points (eta, xi), east + i north, (time, point).

    The two components are averaged onto the rho point level by level and
    interpolated linearly between the two levels around the depth. Only the
    levels and the block of the grid that the points need are read.
    """
    eta, xi = np.asarray(eta), np.asarray(xi)
    z = sigma_depths(ds, np.asarray(h)[eta, xi])            # (level, point)
    nlev = z.shape[0]
    k = np.clip((z < -depth).sum(axis=0) - 1, 0, nlev - 2)  # level below the depth
    pts = np.arange(eta.size)
    w = np.clip((-depth - z[k, pts])/(z[k + 1, pts] - z[k, pts]), 0.0, 1.0)
    k0 = int(k.min())
    e0, e1, x0, x1 = eta.min(), eta.max() + 1, xi.min(), xi.max() + 1
    t = _tname(arc)
    du, dv = ds[names[0]].dims, ds[names[1]].dims
    rot = np.exp(1j*np.asarray(angle)[eta, xi]).astype('complex64')
    out = np.empty((len(pos), eta.size), dtype='complex64')
    for a in range(0, len(pos), chunk):
        p = np.asarray(pos[a:a + chunk])
        u = ds[names[0]].isel({t: p, du[1]: slice(k0, nlev), du[-2]: slice(e0, e1),
                               du[-1]: slice(x0 - 1, x1)}).values
        v = ds[names[1]].isel({t: p, dv[1]: slice(k0, nlev), dv[-2]: slice(e0 - 1, e1),
                               dv[-1]: slice(x0, x1)}).values
        ur = 0.5*(u[:, :, eta - e0, xi - x0] + u[:, :, eta - e0, xi - x0 + 1])
        vr = 0.5*(v[:, :, eta - e0, xi - x0] + v[:, :, eta - e0 + 1, xi - x0])
        c = ur + 1j*vr                                       # (time, level, point)
        lo, hi = c[:, k - k0, pts], c[:, k - k0 + 1, pts]
        out[a:a + p.size] = (lo + (hi - lo)*w)*rot
    return out


def demodulate(z, f_cpd, dt_h=1.0):
    """Near-inertial amplitude of the complex velocity z (time, point).

    Every series is turned back at its own inertial frequency f_cpd (one value
    per point, anticlockwise) and averaged over a window of one inertial
    period, which removes the mean flow and the motions away from that
    frequency. Returns the complex amplitude, NaN within half a window of the
    ends.
    """
    z = np.asarray(z)
    f_cpd = np.broadcast_to(np.asarray(f_cpd, dtype=float), z.shape[1:])
    t_d = np.arange(z.shape[0])*dt_h/24.0
    out = np.full(z.shape, np.nan + 0j, dtype='complex64')
    for j in range(z.shape[1]):
        n = max(3, int(round(24.0/f_cpd[j]/dt_h)))
        base = z[:, j]*np.exp(-2j*np.pi*f_cpd[j]*t_d)
        a = np.convolve(base, np.ones(n)/n, mode='valid')
        i0 = (n - 1)//2
        out[i0:i0 + a.size, j] = a
    return out


if __name__ == '__main__':
    clocks()

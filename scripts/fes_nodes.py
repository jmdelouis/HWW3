"""FES2014 tidal constants at the nodes of a grid (HEALPix), and the nodal arguments of a period.

usage: python fes_nodes.py consts GRID_RAW OUT_PREFIX [FES_ROOT]
       python fes_nodes.py args T0 T1 STEP_MIN OUT.npz CONSTS_JSON

consts: GRID_RAW holds lon_geo.f64, lat_geo.f64 (geographic position of
  every node, degrees) and angle.f64 (the angle from the east of the node's
  frame to the geographic east, degrees, counter-clockwise: hww3-pre
  frames). For every FES2014 constituent but Sa and Ssa (as
  scripts/fes_tides.py: FES2014b extrapolated elevations, FES2014a
  currents with gaps near the coast filled by NFILL passes of the mean of
  the valid neighbours, about 7 km per pass), the complex constant
  A exp(-i g) is interpolated bilinearly from the 1/16 deg FES grid to each
  node (missing neighbours skipped, 0 where FES has none), and the current
  constants are rotated into the node's frame like the vectors of the
  forcing (structgrid::rotate_vector). Writes OUT_PREFIX.c64 (complex64,
  shape 3 x NCONS x NODES: elevation in m, current along x and y of the
  frame in m/s) and OUT_PREFIX.json (constituents, nodes, statistics).
args: the factors F_k(t) = f_k exp(i (G_k + u_k)) of pyTMD (FES corrections,
  TT - UT1 = 69.2 s, as scripts/fes_tides.py) every STEP_MIN minutes from
  T0 to T1 (YYYYMMDDHH), so that the tide at node j is
  Re(sum_k H[k, j] F_k(t)), with numpy only (scripts/hpx_tide_forcing.py).
"""
import datetime as dt
import json
import os
import sys
import time

import numpy as np
from netCDF4 import Dataset

FES_DEFAULT = "/home/datawork-WW3/FORCING/FES2014/SRC_GLOBAL_RECT"
SKIP = {"sa", "ssa"}
NFILL = 8
DELTAT = 69.2 / 86400.0
PYTMD_NAME = {"la2": "lambda2"}
VARS = [  # (name, FES directory, amplitude, phase, scale to m or m/s)
    ("zos", "fes2014b_elevations_extrapolated/ocean_tide_extrapolated", "amplitude", "phase", 0.01),
    ("uo", "fes2014a_currents/eastward_velocity", "Ua", "Ug", 0.01),
    ("vo", "fes2014a_currents/northward_velocity", "Va", "Vg", 0.01),
]


def fes_global(path, amp, pha):
    """Complex constants A exp(-i g) on the whole FES grid (nan where missing), lat ascending, lon from 0."""
    with Dataset(path) as d:
        lat = np.asarray(d["lat"][:], float)
        lon = np.asarray(d["lon"][:], float)
        a = np.ma.filled(d[amp][:].astype(np.float64), np.nan)
        g = np.ma.filled(d[pha][:].astype(np.float64), np.nan)
    a[(a > 1e10) | (a < 0)] = np.nan
    return lat, lon, a * np.exp(-1j * np.radians(g))


def fill(c, npass):
    """Fill nan cells next to valid ones with the mean of their valid neighbours (periodic in longitude)."""
    for _ in range(npass):
        bad = np.isnan(c)
        if not bad.any():
            break
        v = np.where(bad, 0, c)
        w = (~bad).astype(float)
        vp = np.pad(np.pad(v, ((0, 0), (1, 1)), mode="wrap"), ((1, 1), (0, 0)))
        wp = np.pad(np.pad(w, ((0, 0), (1, 1)), mode="wrap"), ((1, 1), (0, 0)))
        s = np.zeros_like(v)
        n = np.zeros_like(w)
        for dy in (0, 1, 2):
            for dx in (0, 1, 2):
                if dy == 1 and dx == 1:
                    continue
                s += vp[dy:dy + v.shape[0], dx:dx + v.shape[1]]
                n += wp[dy:dy + v.shape[0], dx:dx + v.shape[1]]
        new = bad & (n > 0)
        c = c.copy()
        c[new] = s[new] / n[new]
    return c


def bilinear_points(flat, flon, c, lat, lon):
    """Bilinear interpolation of c (regular lat x lon, lon periodic) at the points, nan neighbours skipped."""
    dlon = flon[1] - flon[0]
    fy = (lat - flat[0]) / (flat[1] - flat[0])
    fx = np.mod(lon - flon[0], 360.0) / dlon
    j0 = np.clip(np.floor(fy).astype(np.int64), 0, len(flat) - 2)
    i0 = np.floor(fx).astype(np.int64) % len(flon)
    i1 = (i0 + 1) % len(flon)
    wy = np.clip(fy - j0, 0, 1)
    wx = fx - np.floor(fx)
    num = np.zeros(lat.size, complex)
    den = np.zeros(lat.size)
    for jj, wj in ((j0, 1 - wy), (j0 + 1, wy)):
        for ii, wi in ((i0, 1 - wx), (i1, wx)):
            v = c[jj, ii]
            ok = np.isfinite(v)
            w = wj * wi * ok
            num += w * np.where(ok, v, 0)
            den += w
    out = np.full(lat.size, np.nan, complex)
    good = den > 1e-6
    out[good] = num[good] / den[good]
    return out


def consts(raw, prefix, fes):
    lon = np.fromfile(os.path.join(raw, "lon_geo.f64"), "<f8")
    lat = np.fromfile(os.path.join(raw, "lat_geo.f64"), "<f8")
    ang = np.radians(np.fromfile(os.path.join(raw, "angle.f64"), "<f8"))
    n = lon.size
    assert lat.size == n and ang.size == n, (lon.size, lat.size, ang.size)
    cons = sorted({f[:-3] for f in os.listdir(os.path.join(fes, VARS[0][1])) if f.endswith(".nc")}
                  & {f[:-3] for f in os.listdir(os.path.join(fes, VARS[1][1])) if f.endswith(".nc")})
    cons = [c for c in cons if c not in SKIP]
    print(f"{n} nodes, {len(cons)} constituents: {' '.join(cons)}", flush=True)
    h = np.zeros((3, len(cons), n), np.complex64)
    miss = {}
    for iv, (name, sub, amp, pha, scale) in enumerate(VARS):
        t0 = time.time()
        for k, c in enumerate(cons):
            flat, flon, cg = fes_global(os.path.join(fes, sub, c + ".nc"), amp, pha)
            if name != "zos":
                cg = fill(cg, NFILL)
            v = scale * bilinear_points(flat, flon, cg, lat, lon)
            if k == 0:
                miss[name] = float(np.isnan(v).mean())
            h[iv, k] = np.where(np.isfinite(v), v, 0).astype(np.complex64)
        print(f"{name}: {time.time() - t0:.0f} s, {100 * miss[name]:.2f} % of the nodes without FES value", flush=True)
    # currents into the node frames: (ue cos a - un sin a, ue sin a + un cos a)
    ca, sa = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
    ue, un = h[1].copy(), h[2].copy()
    h[1] = ue * ca - un * sa
    h[2] = ue * sa + un * ca
    h.tofile(prefix + ".c64")
    k2 = cons.index("m2")
    st = {name: {"m2_amp_max": float(np.abs(h[iv, k2]).max()), "m2_amp_p99": float(np.percentile(np.abs(h[iv, k2]), 99)),
                 "missing_fraction": miss[name]} for iv, (name, *_) in enumerate(VARS)}
    st["uv_frame"] = {"m2_speed_max": float(np.sqrt(np.abs(h[1, k2]) ** 2 + np.abs(h[2, k2]) ** 2).max())}
    meta = {"nodes": int(n), "constituents": cons, "layout": "complex64, 3 x NCONS x NODES: zos (m), u, v in the node frame (m/s)",
            "fes": fes, "nfill": NFILL, "skip": sorted(SKIP), "stats": st}
    with open(prefix + ".json", "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps(st), flush=True)


def args(t0, t1, step, out, cjson):
    import pyTMD.constituents
    cons = json.load(open(cjson))["constituents"]
    d0 = dt.datetime.strptime(t0, "%Y%m%d%H")
    d1 = dt.datetime.strptime(t1, "%Y%m%d%H")
    nt = int((d1 - d0).total_seconds() // (60 * step)) + 1
    times = [d0 + dt.timedelta(minutes=step * i) for i in range(nt)]
    mjd = np.array([(t - dt.datetime(1858, 11, 17)).total_seconds() / 86400.0 for t in times])
    pu, pf, G = pyTMD.constituents.arguments(mjd, [PYTMD_NAME.get(c, c) for c in cons], deltat=DELTAT, corrections="FES")
    F = (pf * np.exp(1j * (np.radians(G) + pu))).astype(np.complex64)
    np.savez(out, F=F, mjd=mjd, step_min=step, t0=t0, constituents=np.array(cons))
    print(f"{nt} times every {step} min from {t0} to {t1}, {len(cons)} constituents: {out}")


if __name__ == "__main__":
    if sys.argv[1] == "consts":
        consts(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else FES_DEFAULT)
    elif sys.argv[1] == "args":
        args(sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5], sys.argv[6])
    else:
        sys.exit(__doc__)

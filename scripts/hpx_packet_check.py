"""Scores of the swell-packet runs of scripts/hpx_frames_test_hpc.slurm (MODE
packet) on the aquaplanet grid with direction frames.

usage: python hpx_packet_check.py SRC_HPX_DIR

For each run (packet_70N: from 70N 0E to the north across the pole;
packet_eq: from 0N 0E to the east; packet_70N_s60: the first with the split
of the frames at 60 deg; packet_eq20: from 0N 0E aimed at 20E 0N, whose rays
meet 20 deg ahead as those of the polar packet meet at the pole), from the hourly H_s and the geographic positions of
the nodes (raw/lon_geo.f64, raw/lat_geo.f64; the HEALPix cells of one nside
have equal areas):
- the total energy sum (H_s/4)^2 relative to the first hour;
- the centroid of the energy (unit vectors weighted by (H_s/4)^2) against the
  great circle travelled at the group speed of the band (deep water), as an
  angle and in cells;
- the peak H_s and the width (rms angular distance from the centroid);
- the heading of the centroid over the last 6 h, at the end (from the north,
  clockwise);
then the polar run against the equatorial one (peak and width at the same
hours) and the split at 45 against the split at 60 (H_s node by node).
Only numpy is required.
"""

import glob
import os
import sys

import numpy as np

R = 4.0e7 / (2.0 * np.pi)
G = 9.806


def unit(lon, lat):
    lo, la = np.radians(lon), np.radians(lat)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1)


def lonlat(v):
    v = v / np.linalg.norm(v)
    return np.degrees(np.arctan2(v[1], v[0])), np.degrees(np.arcsin(np.clip(v[2], -1, 1)))


def angle(a, b):
    return np.degrees(np.arccos(np.clip(np.dot(a, b), -1.0, 1.0)))


def heading(a, b):
    """Initial bearing (deg from north, clockwise) of the great circle from a to b."""
    lo1, la1 = np.radians(lonlat(a))
    lo2, la2 = np.radians(lonlat(b))
    y = np.sin(lo2 - lo1) * np.cos(la2)
    x = np.cos(la1) * np.sin(la2) - np.sin(la1) * np.cos(la2) * np.cos(lo2 - lo1)
    return np.degrees(np.arctan2(y, x)) % 360.0


def load(run_dir, grid_dir):
    files = sorted(glob.glob(os.path.join(run_dir, "hs_*.f32")))
    lon = np.fromfile(os.path.join(grid_dir, "raw", "lon_geo.f64"), "<f8")
    lat = np.fromfile(os.path.join(grid_dir, "raw", "lat_geo.f64"), "<f8")
    hs = np.array([np.fromfile(f, "<f4").astype(np.float64) for f in files])
    hs[hs < 0] = 0.0
    return unit(lon, lat), hs


def track(x, hs, start, start_dir, cg):
    """Scores of one run; start (lon, lat), start_dir: 'north' or 'east'."""
    e = (hs / 4.0) ** 2
    out = []
    p0 = unit(*start)
    # the great circle through p0 in the starting direction
    if start_dir == "north":
        # the local north at p0
        t0 = np.array([-np.sin(np.radians(start[1])) * np.cos(np.radians(start[0])),
                       -np.sin(np.radians(start[1])) * np.sin(np.radians(start[0])),
                       np.cos(np.radians(start[1]))])
    else:
        t0 = np.array([-np.sin(np.radians(start[0])), np.cos(np.radians(start[0])), 0.0])
    e0 = e[0].sum()
    cents = []
    for h in range(len(hs)):
        w = e[h]
        c = (w[:, None] * x).sum(0)
        c /= np.linalg.norm(c)
        cents.append(c)
        d = cg * h * 3600.0 / R
        ref = np.cos(d) * p0 + np.sin(d) * t0
        dist = np.degrees(np.arccos(np.clip(x @ c, -1, 1)))
        width = np.sqrt((w * dist ** 2).sum() / max(w.sum(), 1e-30))
        out.append((h, w.sum() / e0, angle(c, ref), hs[h].max(), width, c))
    head = heading(cents[-7], cents[-1]) if len(cents) > 6 else float("nan")
    return out, head


def main():
    src = sys.argv[1]
    nband = 9
    f = 0.0339 * 1.1 ** nband
    cg = G / (4.0 * np.pi * f)
    cell = np.degrees(np.sqrt(4.0 * np.pi / (12 * 128 ** 2)))
    print("band %d, %.4f Hz, deep-water group speed %.3f m/s, cell %.3f deg" % (nband, f, cg, cell))
    runs = {
        "70N": ("packet_70N", "grids/aqua128", (0.0, 70.0), "north"),
        "eq": ("packet_eq", "grids/aqua128", (0.0, 0.0), "east"),
        "70N_s60": ("packet_70N_s60", "grids/aqua128_s60", (0.0, 70.0), "north"),
        "eq20": ("packet_eq20", "grids/aqua128", (0.0, 0.0), "east"),
    }
    res = {}
    for name, (rd, gd, start, sdir) in runs.items():
        rp, gp = os.path.join(src, rd), os.path.join(src, gd)
        if not glob.glob(os.path.join(rp, "hs_*.f32")):
            print("%s: no output" % name)
            continue
        x, hs = load(rp, gp)
        tr, head = track(x, hs, start, sdir, cg)
        res[name] = (x, hs, tr)
        print("== %s (%d hours)" % (name, len(hs)))
        for h, er, dc, pk, wd, c in tr[::12] + [tr[-1]]:
            lo, la = lonlat(c)
            print("  %4d h: energy %.4f, centroid (%7.2f, %6.2f), off the great circle %.3f deg (%.2f cells), peak %.3f m, width %.3f deg"
                  % (h, er, lo, la, dc, dc / cell, pk, wd))
        print("  heading over the last 6 h: %.1f deg from north" % head)
    if "70N" in res and "eq" in res:
        a, b = res["70N"][2], res["eq"][2]
        n = min(len(a), len(b))
        print("== 70N against eq (peak ratio, width ratio)")
        for h in list(range(0, n, 24)) + [n - 1]:
            print("  %4d h: %.4f %.4f" % (h, a[h][3] / max(b[h][3], 1e-30), a[h][4] / max(b[h][4], 1e-30)))
    if "70N" in res and "eq20" in res:
        # the same geometry: rays meeting 20 deg ahead (the pole; 20E 0N)
        a, b = res["70N"][2], res["eq20"][2]
        n = min(len(a), len(b))
        print("== 70N against eq20, the packet aimed 20 deg ahead (peak ratio, width ratio, energy difference)")
        for h in list(range(0, n, 12)) + [n - 1]:
            print("  %4d h: %.4f %.4f %+.4f" % (h, a[h][3] / max(b[h][3], 1e-30), a[h][4] / max(b[h][4], 1e-30), a[h][1] - b[h][1]))
    if "70N" in res and "70N_s60" in res:
        ha, hb = res["70N"][1], res["70N_s60"][1]
        n = min(len(ha), len(hb))
        worst = max(np.abs(ha[h] - hb[h]).max() / max(ha[h].max(), 1e-30) for h in range(n))
        print("== split 45 against split 60: largest |H_s difference| / peak over %d hours %.4f" % (n, worst))


if __name__ == "__main__":
    main()

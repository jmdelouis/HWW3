"""H_s of a coupled run of hww3-prop multi against ww3_multi, per grid and zone.

    python scripts/multi_compare.py OUT_DIR GRIDS_DIR NAME:FIELD.nc [NAME:FIELD.nc ...] [--json OUT.json]

OUT_DIR is the --out directory of `hww3-prop multi` (OUT_DIR/<name>/hs_*.f32
on the NX x NY grid of each grid, and the sea points of the exchange zones:
boundary.u32 in the polar grids, corners_<polar>.u32 and
receivers_<polar>.u32 in the regular grid); GRIDS_DIR/<name>_uq is the grid
directory of each grid (raw/sea_ij.u32); FIELD.nc the ww3_ounf output of
that grid. For each grid, over the hours after the first: the RMS in time
of the H_s difference at each sea point, its median, 99th percentile and
largest value, over all the points and over each exchange zone.
"""
import argparse
import glob
import json
import os

import netCDF4
import numpy as np


def stats(v):
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"points": 0}
    return {"points": int(v.size), "median": float(np.median(v)), "p99": float(np.percentile(v, 99)), "max": float(v.max())}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("grids")
    ap.add_argument("nc", nargs="+")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    res = {}
    for item in a.nc:
        name, nc = item.split(":", 1)
        ds = netCDF4.Dataset(nc)
        times = netCDF4.num2date(ds["time"][:], ds["time"].units, only_use_cftime_datetimes=False)
        index = {f"{t.year:04d}{t.month:02d}{t.day:02d}{t.hour:02d}": i for i, t in enumerate(times)}
        ny, nx = ds["hs"].shape[1:]
        sea = np.fromfile(os.path.join(a.grids, f"{name}_uq", "raw", "sea_ij.u32"), dtype="<u4").astype(np.int64)
        d2, n, rows = np.zeros(nx * ny), np.zeros(nx * ny), []
        files = sorted(glob.glob(os.path.join(a.out, name, "hs_??????????.f32")))
        for f in files[1:]:
            tag = os.path.basename(f)[3:13]
            if tag not in index:
                continue
            g = np.fromfile(f, dtype="<f4").astype(np.float64)
            w = np.ma.filled(ds["hs"][index[tag]].astype(np.float64), np.nan).ravel()
            ok = (g > -999.0) & np.isfinite(w)
            d = np.where(ok, g - w, 0.0)
            d2 += d * d
            n += ok
            rows.append({"time": tag, "points": int(ok.sum()), "mean_gpu": float(g[ok].mean()), "mean_ww3": float(w[ok].mean()),
                         "rms": float(np.sqrt((d[ok] ** 2).mean())), "max_abs": float(np.abs(d[ok]).max())})
            r = rows[-1]
            print(f"{name} {tag}: mean H_s ours {r['mean_gpu']:.5f} m, WW3 {r['mean_ww3']:.5f} m, RMS {r['rms']:.3e} m, max {r['max_abs']:.3e} m")
        rms = np.where(n > 0, np.sqrt(d2 / np.maximum(n, 1)), np.nan)
        zones = {"all": rms[sea]}
        for z in sorted(glob.glob(os.path.join(a.out, name, "*.u32"))):
            idx = np.fromfile(z, dtype="<u4").astype(np.int64)
            zones[os.path.basename(z)[:-4]] = rms[sea[idx]]
        res[name] = {"hours": rows, "zones": {k: stats(v) for k, v in zones.items()}}
        for k, s in res[name]["zones"].items():
            if s["points"]:
                print(f"  {name} {k}: {s['points']} points, RMS in time median {s['median']:.3e} m, p99 {s['p99']:.3e} m, max {s['max']:.3e} m")
    if a.json:
        with open(a.json, "w", newline="\n") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()

"""The coupled GPU run of the IRI configuration against ww3_multi over two days, per grid and time.

    python scripts/iri_cmp2d.py GPU_OUT GRIDS_DIR WW3_DIR [--json OUT.json] [--maps DIR] [--names A,B,C]

GPU_OUT is the --out directory of `hww3-prop multi` (GPU_OUT/<name>/hs_*.f32,
t02_*.f32, dir_*.f32 on the NX x NY grid of each grid, scripts/iri_cmp2d_gpu_hpc.slurm);
GRIDS_DIR/<name>_uq the grid directory of each grid (raw/sea_ij.u32);
WW3_DIR/ww3.<name>.*.nc the ww3_ounf output of the reference with hs, t02
and dir (scripts/iri_cmp2d_ref.pbs).

For each grid, variable (H_s, T_m02, mean direction) and output time, over
the sea points where both runs have a value: the RMS of the difference
(GPU - WW3; for the direction the difference on the circle, in (-180, 180]
degrees), its median, 99th percentile and largest absolute value, and the
mean of WW3, so that a drift with lead time shows; with --maps, for H_s,
the RMS difference at each point over the first and the second day
(DIR/<name>_hs_rms_day1.f32, _day2.f32, NX x NY, NaN off the sea points)
and a PNG of both.
"""
import argparse
import glob
import json
import os

import netCDF4
import numpy as np

VARS = [("hs", "hs", "m"), ("t02", "t02", "s"), ("dir", "dir", "deg")]


def ref_index(files):
    """Time tag YYYYMMDDHH -> (dataset, record)."""
    index = {}
    for f in sorted(files):
        ds = netCDF4.Dataset(f)
        times = netCDF4.num2date(ds["time"][:], ds["time"].units, only_use_cftime_datetimes=False)
        for i, t in enumerate(times):
            index.setdefault(f"{t.year:04d}{t.month:02d}{t.day:02d}{t.hour:02d}", (ds, i))
    return index


def stats(d, y):
    a = np.abs(d)
    return {
        "points": int(d.size),
        "rms": float(np.sqrt(np.mean(d * d))),
        "bias": float(d.mean()),
        "median": float(np.median(a)),
        "p99": float(np.percentile(a, 99)),
        "max": float(a.max()),
        "mean_ww3": float(y.mean()),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("gpu")
    ap.add_argument("grids")
    ap.add_argument("ww3")
    ap.add_argument("--json", default="")
    ap.add_argument("--maps", default="")
    ap.add_argument("--names", default="IRIGLOB-7M,ARC-15KM,ANTARC-15KM")
    a = ap.parse_args()
    res = {}
    for name in a.names.split(","):
        index = ref_index(glob.glob(os.path.join(a.ww3, f"ww3.{name}.*.nc")))
        if not index:
            print(f"{name}: no reference file")
            continue
        ds0 = next(iter(index.values()))[0]
        ny, nx = ds0["hs"].shape[-2:]
        sea = np.fromfile(os.path.join(a.grids, f"{name}_uq", "raw", "sea_ij.u32"), dtype="<u4").astype(np.int64)
        tags = sorted(os.path.basename(f)[3:13] for f in glob.glob(os.path.join(a.gpu, name, "hs_??????????.f32")))
        tags = [t for t in tags if t in index]
        rows = []
        s1, n1, s2, n2 = np.zeros(sea.size), np.zeros(sea.size), np.zeros(sea.size), np.zeros(sea.size)
        for k, tag in enumerate(tags):
            ds, i = index[tag]
            row = {"time": tag, "lead_h": 0}
            for v, nc, unit in VARS:
                f = os.path.join(a.gpu, name, f"{v}_{tag}.f32")
                if not os.path.exists(f) or nc not in ds.variables:
                    continue
                x = np.fromfile(f, dtype="<f4").astype(np.float64)[sea]
                y = np.ma.filled(ds[nc][i].astype(np.float64), np.nan).reshape(-1)[sea]
                ok = np.isfinite(y) & (x > -900)
                d = x[ok] - y[ok]
                if v == "dir":
                    d = (d + 180.0) % 360.0 - 180.0
                if d.size:
                    row[v] = stats(d, y[ok])
                if v == "hs":
                    dd = np.where(ok, x - y, 0.0) ** 2
                    if k > 0 and k <= len(tags) // 2:
                        s1 += dd
                        n1 += ok
                    elif k > len(tags) // 2:
                        s2 += dd
                        n2 += ok
            rows.append(row)
        t0 = tags[0] if tags else None
        for r in rows:
            r["lead_h"] = int(round((np.datetime64(f"{r['time'][:4]}-{r['time'][4:6]}-{r['time'][6:8]}T{r['time'][8:]}") - np.datetime64(f"{t0[:4]}-{t0[4:6]}-{t0[6:8]}T{t0[8:]}")) / np.timedelta64(1, "h")))
        res[name] = rows
        print(f"{name}: {len(rows)} times")
        for r in rows:
            parts = []
            for v, _, unit in VARS:
                if v in r:
                    s = r[v]
                    parts.append(f"{v} RMS {s['rms']:.3g} {unit} (median {s['median']:.2g}, p99 {s['p99']:.2g}, max {s['max']:.2g}, bias {s['bias']:+.2g})")
            print(f"  +{r['lead_h']:3d} h {r['time']}: " + "; ".join(parts))
        if a.maps and tags:
            os.makedirs(a.maps, exist_ok=True)
            maps = []
            for day, s, n in [(1, s1, n1), (2, s2, n2)]:
                m = np.full(nx * ny, np.nan, dtype=np.float32)
                m[sea] = np.where(n > 0, np.sqrt(s / np.maximum(n, 1)), np.nan)
                m.tofile(os.path.join(a.maps, f"{name}_hs_rms_day{day}.f32"))
                maps.append(m)
            try:
                import matplotlib

                matplotlib.use("Agg")
                import matplotlib.pyplot as plt

                lim = float(np.nanpercentile(np.concatenate(maps), 99.5)) or 1.0
                fig, axs = plt.subplots(1, 2, figsize=(16, 8 * ny / nx + 1.5))
                for ax, m, day in zip(axs, maps, (1, 2)):
                    im = ax.imshow(m.reshape(ny, nx), origin="lower", cmap="magma", vmin=0, vmax=lim)
                    ax.set_title(f"{name}: RMS of H_s GPU - WW3, day {day}")
                fig.colorbar(im, ax=axs, label="m", shrink=0.8)
                fig.savefig(os.path.join(a.maps, f"{name}_hs_rms.png"), dpi=90, bbox_inches="tight")
                plt.close(fig)
            except ImportError:
                pass
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()

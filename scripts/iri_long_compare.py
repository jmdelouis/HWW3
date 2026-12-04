"""H_s of the long coupled GPU run of the IRI configuration against WW3, per grid and month.

    python scripts/iri_long_compare.py OUT_DIRS GRIDS_DIR REF_DIR [--json OUT.json] [--maps DIR] [--from YYYYMMDDHH] [--to YYYYMMDDHH]

OUT_DIRS is a comma-separated list of --out directories of `hww3-prop
multi` (the parts of scripts/iri_long_gpu_hpc.slurm, OUT/<name>/hs_*.f32 on
the NX x NY grid of each grid; a time found in several parts is taken from
the first); GRIDS_DIR/<name>_uq the grid directory of each grid
(raw/sea_ij.u32); REF_DIR/<name>/*.nc the H_s of WW3 (the monthly FIELD_NC
files of the IRI run, or their `hs` extracts made by
scripts/iri_long_prep.pbs, stage `hs`).

For each grid and month, over the output times found in both runs and the
sea points where both have H_s: the number of values, the mean H_s of both,
the bias (GPU - WW3), the RMS difference, the scatter index (RMS of the
difference minus the bias, over the mean of WW3) and the correlation; the
same over the whole period; the daily means of H_s over the sea points of
both. With --maps, the mean difference and the RMS difference at each point
over the period (DIR/<name>_bias.f32, DIR/<name>_rms.f32, NX x NY, NaN off
the sea points) and a PNG of each.
"""
import argparse
import glob
import json
import os

import netCDF4
import numpy as np


class Acc:
    """Sums for the statistics of pairs (x GPU, y WW3)."""

    def __init__(self):
        self.n = 0
        self.sx = self.sy = self.sxx = self.syy = self.sxy = 0.0

    def add(self, x, y):
        x = x.astype(np.float64)
        y = y.astype(np.float64)
        self.n += x.size
        self.sx += x.sum()
        self.sy += y.sum()
        self.sxx += (x * x).sum()
        self.syy += (y * y).sum()
        self.sxy += (x * y).sum()

    def result(self):
        if self.n == 0:
            return {"values": 0}
        n = self.n
        mx, my = self.sx / n, self.sy / n
        bias = mx - my
        msd = (self.sxx - 2 * self.sxy + self.syy) / n
        rms = float(np.sqrt(max(msd, 0.0)))
        vx, vy = self.sxx / n - mx * mx, self.syy / n - my * my
        cov = self.sxy / n - mx * my
        si = float(np.sqrt(max(msd - bias * bias, 0.0)) / my) if my > 0 else float("nan")
        r = float(cov / np.sqrt(vx * vy)) if vx > 0 and vy > 0 else float("nan")
        return {"values": n, "mean_gpu": mx, "mean_ww3": my, "bias": bias, "rms": rms, "si": si, "r": r}


def ref_index(files):
    """Time tag YYYYMMDDHH -> (dataset, record) over the reference files."""
    index = {}
    for f in sorted(files):
        ds = netCDF4.Dataset(f)
        times = netCDF4.num2date(ds["time"][:], ds["time"].units, only_use_cftime_datetimes=False)
        for i, t in enumerate(times):
            index.setdefault(f"{t.year:04d}{t.month:02d}{t.day:02d}{t.hour:02d}", (ds, i))
    return index


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("outs")
    ap.add_argument("grids")
    ap.add_argument("ref")
    ap.add_argument("--json", default="")
    ap.add_argument("--maps", default="")
    ap.add_argument("--from", dest="t0", default="")
    ap.add_argument("--to", dest="t1", default="")
    ap.add_argument("--names", default="IRIGLOB-7M,ARC-15KM,ANTARC-15KM")
    a = ap.parse_args()
    res = {}
    for name in a.names.split(","):
        index = ref_index(glob.glob(os.path.join(a.ref, name, "*.nc")))
        if not index:
            print(f"{name}: no reference file in {a.ref}/{name}")
            continue
        ds0 = next(iter(index.values()))[0]
        ny, nx = ds0["hs"].shape[-2:]
        sea = np.fromfile(os.path.join(a.grids, f"{name}_uq", "raw", "sea_ij.u32"), dtype="<u4").astype(np.int64)
        gpu = {}
        for d in a.outs.split(","):
            for f in glob.glob(os.path.join(d, name, "hs_??????????.f32")):
                gpu.setdefault(os.path.basename(f)[3:13], f)
        tags = sorted(t for t in gpu if t in index and (not a.t0 or t >= a.t0) and (not a.t1 or t <= a.t1))
        months, total, daily = {}, Acc(), {}
        sd, sdd, cnt = np.zeros(sea.size), np.zeros(sea.size), np.zeros(sea.size)
        for tag in tags:
            x = np.fromfile(gpu[tag], dtype="<f4")
            if x.size != nx * ny:
                raise SystemExit(f"{gpu[tag]}: {x.size} values for {nx} x {ny}")
            x = x[sea]
            ds, i = index[tag]
            y = np.ma.filled(ds["hs"][i].astype(np.float64), np.nan).reshape(-1)[sea]
            ok = np.isfinite(y) & (x > -900) & np.isfinite(x)
            months.setdefault(tag[:6], Acc()).add(x[ok], y[ok])
            total.add(x[ok], y[ok])
            dd = daily.setdefault(tag[:8], [0, 0.0, 0.0])
            dd[0] += int(ok.sum())
            dd[1] += float(x[ok].sum())
            dd[2] += float(y[ok].sum())
            d = np.where(ok, x - y, 0.0)
            sd += d
            sdd += d * d
            cnt += ok
        res[name] = {
            "times": len(tags),
            "first": tags[0] if tags else None,
            "last": tags[-1] if tags else None,
            "months": {m: v.result() for m, v in sorted(months.items())},
            "all": total.result(),
            "daily_mean_hs": {k: {"gpu": v[1] / v[0], "ww3": v[2] / v[0]} for k, v in sorted(daily.items()) if v[0] > 0},
        }
        r = res[name]["all"]
        print(f"{name}: {len(tags)} times ({res[name]['first']} to {res[name]['last']})")
        for m, v in res[name]["months"].items():
            if v["values"]:
                print(f"  {m}: bias {v['bias']:+.3f} m, RMS {v['rms']:.3f} m, SI {v['si']:.3f}, r {v['r']:.4f} (mean WW3 {v['mean_ww3']:.3f} m)")
        if r.get("values"):
            print(f"  all: bias {r['bias']:+.3f} m, RMS {r['rms']:.3f} m, SI {r['si']:.3f}, r {r['r']:.4f}")
        if a.maps and tags:
            os.makedirs(a.maps, exist_ok=True)
            for what, v in [("bias", sd / np.maximum(cnt, 1)), ("rms", np.sqrt(sdd / np.maximum(cnt, 1)))]:
                m = np.full(nx * ny, np.nan, dtype=np.float32)
                m[sea] = np.where(cnt > 0, v, np.nan)
                m.tofile(os.path.join(a.maps, f"{name}_{what}.f32"))
                try:
                    import matplotlib

                    matplotlib.use("Agg")
                    import matplotlib.pyplot as plt

                    fig, ax = plt.subplots(figsize=(10, 10 * ny / nx + 1))
                    lim = float(np.nanpercentile(np.abs(m), 99)) or 1.0
                    im = ax.imshow(m.reshape(ny, nx), origin="lower", cmap="RdBu_r" if what == "bias" else "viridis",
                                   vmin=-lim if what == "bias" else 0, vmax=lim)
                    fig.colorbar(im, ax=ax, label=f"H_s {what} GPU - WW3 (m)")
                    ax.set_title(f"{name}: H_s {what}, {res[name]['first']} to {res[name]['last']}")
                    fig.savefig(os.path.join(a.maps, f"{name}_{what}.png"), dpi=100, bbox_inches="tight")
                    plt.close(fig)
                except ImportError:
                    pass
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()

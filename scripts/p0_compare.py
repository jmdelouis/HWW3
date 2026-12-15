"""The starting point of the calibration: the IRI run of WW3, the coupled GPU
run on the same grids and the GPU run on the global HEALPix grid, all with
the source parameters of the IRI configuration, compared with each other
and with the altimeters over January and February 2019.

    python scripts/p0_compare.py --ww3 REF_DIR --iri-conf CONF.json --iri-out DIRS
        --hpx-grid GRID_DIR --hpx-out DIRS --l3 DIR [--from YYYYMMDDHH] [--to YYYYMMDDHH]
        [--every H] [--l3-var VAR] [--out DIR]

Runs:
- WW3: REF_DIR/NAME/*.nc, the hourly H_s of the IRI run (the FIELD_NC files
  of the run, or their `hs` extracts of scripts/iri_long_prep.pbs), on the
  NX x NY grid of each grid NAME;
- IRI: the parts of scripts/iri_long_gpu_hpc.slurm (DIRS comma separated,
  each DIR/NAME/hs_YYYYMMDDHH.f32 on the whole grid), CONF the configuration
  of multi of these runs (its grids give the sea points, their positions
  and the ownership of scripts/cal_obs_iri.py);
- HEALPix: the parts of scripts/hpx_long_gpu_hpc.slurm (DIRS comma
  separated, DIR/hs_YYYYMMDDHH.f32 on the nodes of GRID_DIR).

The three runs start from calm on 12 December 2018 00h with the same
forcing. The times are those found in all three, every H hours (default
3, the outputs of the GPU chains) from --from to --to.

Model against model, at each time:
- IRI against WW3 at the owned sea points of the three grids;
- HEALPix against WW3 and against IRI: each node takes the value of the
  nearest owned sea point of the IRI grids, if that point lies within 0.75
  of its spacing (as an altimeter sample in cal_obs_iri.py).
Bias, RMS difference, scatter index and correlation over the period, per
month and per band of latitude, over the points defined in both runs (the
models write UNDEF on land, dry and ice points).

Against the altimeters: every sample of the L3 files (cal_obs_iri.py
l3_files and l3_tracks, variable --l3-var, default swh_denoised) between the
first and last time takes, in each run, the value of the nearest owned
point (IRI grids) or node (HEALPix) within 0.75 of its spacing, linear in
time between the two outputs around it. Samples are kept where all three
runs are defined, so the three scores are on the same samples; they are
also averaged in blocks of 7 consecutive samples of a mission (at most 10 s
apart), as the operators of the calibration. Bias and RMSE of model minus
altimeter, over the period, per month, per mission and per band of
latitude, and per day for the figure.

Outputs in --out: p0_compare.json, and the figures (PNG) of the RMS
difference HEALPix - WW3 per node and of the daily RMSE against the
altimeters.
"""
import argparse
import datetime
import glob
import json
import os
import sys

import netCDF4
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cal_obs as co  # noqa: E402
import cal_obs_iri as ci  # noqa: E402

BANDS = [(-90, -50), (-50, -20), (-20, 20), (20, 50), (50, 90)]
RUNS = ("ww3", "iri", "hpx")


class Acc:
    """Sums for the statistics of pairs (x model, y reference)."""

    def __init__(self):
        self.n = 0
        self.s = np.zeros(5)

    def add(self, x, y):
        x = np.asarray(x, np.float64)
        y = np.asarray(y, np.float64)
        self.n += x.size
        self.s += [x.sum(), y.sum(), (x * x).sum(), (y * y).sum(), (x * y).sum()]

    def result(self):
        if self.n == 0:
            return {"n": 0}
        n = self.n
        sx, sy, sxx, syy, sxy = self.s / n
        bias = sx - sy
        msd = max(sxx - 2 * sxy + syy, 0.0)
        vx, vy = sxx - sx * sx, syy - sy * sy
        return {"n": int(n), "mean": sx, "mean_ref": sy, "bias": bias, "rmse": float(np.sqrt(msd)),
                "si": float(np.sqrt(max(msd - bias * bias, 0.0)) / sy) if sy > 0 else float("nan"),
                "r": float((sxy - sx * sy) / np.sqrt(vx * vy)) if vx > 0 and vy > 0 else float("nan")}


def grouped(key, x, y, labels):
    """The statistics of Acc per value of the integer KEY (0..len(LABELS)-1;
    negative keys left out), by sums of np.bincount."""
    s = key >= 0
    key, x, y = key[s], np.asarray(x, np.float64)[s], np.asarray(y, np.float64)[s]
    m = len(labels)
    sums = [np.bincount(key, w, m) for w in (x, y, x * x, y * y, x * y)]
    n = np.bincount(key, minlength=m)
    out = {}
    for k, lab in enumerate(labels):
        a = Acc()
        a.n = int(n[k])
        a.s = np.array([v[k] for v in sums])
        out[lab] = a.result()
    return out


def band_of(lat):
    b = np.full(lat.shape, -1)
    for k, (a, c) in enumerate(BANDS):
        b[(lat >= a) & (lat < c)] = k
    return b


def ref_index(files):
    index = {}
    for f in sorted(files):
        ds = netCDF4.Dataset(f)
        times = netCDF4.num2date(ds["time"][:], ds["time"].units, only_use_cftime_datetimes=False)
        for i, t in enumerate(times):
            index.setdefault(t.strftime("%Y%m%d%H"), (ds, i))
    return index


def gpu_index(dirs, sub):
    out = {}
    for d in dirs.split(","):
        for f in glob.glob(os.path.join(d, sub, "hs_??????????.f32")):
            out.setdefault(os.path.basename(f)[3:13], f)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ww3", required=True)
    ap.add_argument("--iri-conf", required=True)
    ap.add_argument("--iri-out", required=True)
    ap.add_argument("--hpx-grid", required=True)
    ap.add_argument("--hpx-out", required=True)
    ap.add_argument("--l3", required=True)
    ap.add_argument("--l3-var", default=ci.L3_VAR)
    ap.add_argument("--from", dest="t0", default="2019010100")
    ap.add_argument("--to", dest="t1", default="2019022821")
    ap.add_argument("--every", type=int, default=3)
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    # the IRI grids: sea points, ownership, the owned list
    grids = ci.load_grids(a.iri_conf)
    lon, lat, gid, spacing, owned, _ = ci.nodes_of(grids)
    own = np.flatnonzero(owned)
    print("IRI grids: %d sea points, %d owned" % (lon.size, own.size), flush=True)
    ref = {g.name: ref_index(glob.glob(os.path.join(a.ww3, g.name, "*.nc"))) for g in grids}
    iri = {g.name: gpu_index(a.iri_out, g.name) for g in grids}

    # the HEALPix grid and its nodes matched to the owned IRI points
    hg = ci.Grid(os.path.basename(os.path.normpath(a.hpx_grid)), a.hpx_grid, 0)
    hpx = gpu_index(a.hpx_out, "")
    tree_i = cKDTree(co.xyz(lon[own], lat[own]))
    dist, j = tree_i.query(co.xyz(hg.lon, hg.lat))
    hmatch = dist <= 0.75 * spacing[own[j]]
    hnode = np.flatnonzero(hmatch)
    hiri = own[j[hmatch]]
    print("HEALPix: %d nodes, %d matched to an owned IRI point" % (hg.n, hnode.size), flush=True)

    t0 = datetime.datetime.strptime(a.t0, "%Y%m%d%H")
    t1 = datetime.datetime.strptime(a.t1, "%Y%m%d%H")
    tags = []
    t = t0
    while t <= t1:
        tag = t.strftime("%Y%m%d%H")
        if all(tag in ref[g.name] and tag in iri[g.name] for g in grids) and tag in hpx:
            tags.append(tag)
        t += datetime.timedelta(hours=a.every)
    print("%d common times, %s to %s" % (len(tags), tags[0], tags[-1]), flush=True)

    def fields(tag):
        w, g3 = [], []
        for g in grids:
            ds, i = ref[g.name][tag]
            w.append(np.ma.filled(ds["hs"][i].astype(np.float64), np.nan).reshape(-1)[g.sea])
            x = np.fromfile(iri[g.name][tag], "<f4").astype(np.float64)[g.sea]
            g3.append(x)
        w = np.concatenate(w)
        x = np.concatenate(g3)
        x[~(x > -900)] = np.nan
        h = np.fromfile(hpx[tag], "<f4").astype(np.float64)
        if h.size != hg.n:
            raise SystemExit("%s: %d values for %d nodes" % (hpx[tag], h.size, hg.n))
        h[~(h > -900)] = np.nan
        return {"ww3": w, "iri": x, "hpx": h}

    # model against model
    pairs = {"iri-ww3": ("iri", "ww3"), "hpx-ww3": ("hpx", "ww3"), "hpx-iri": ("hpx", "iri")}
    acc = {p: {"all": Acc(), "months": {}, "bands": [Acc() for _ in BANDS]} for p in pairs}
    bo = band_of(lat[own])
    bh = band_of(hg.lat[hnode])
    sd = np.zeros(hnode.size)
    sdd = np.zeros(hnode.size)
    cnt = np.zeros(hnode.size)

    # the altimeter samples: each run's index (owned IRI point or HEALPix node)
    tsec = [(datetime.datetime.strptime(tg, "%Y%m%d%H") - co.EPOCH).total_seconds() for tg in tags]
    files = ci.l3_files(tsec[0], tsec[-1], a.l3)
    print("%d L3 files" % len(files), flush=True)
    S = {k: [] for k in ("mission", "t", "lat", "obs", "ii", "ih")}
    tree_h = cKDTree(co.xyz(hg.lon, hg.lat))
    for f in files:
        for mis, t, la, lo, hs in ci.l3_tracks(f, a.l3_var):
            ok = np.isfinite(t) & np.isfinite(la) & np.isfinite(lo) & np.isfinite(hs) & (t >= tsec[0]) & (t <= tsec[-1])
            if not ok.any():
                continue
            t, la, lo, hs = t[ok], la[ok], lo[ok], hs[ok]
            p = co.xyz(lo, la)
            di, ji = tree_i.query(p)
            dh, jh = tree_h.query(p)
            keep = (di <= 0.75 * spacing[own[ji]]) & (dh <= 0.75 * hg.spacing[jh])
            if not keep.any():
                continue
            S["mission"].append(np.full(int(keep.sum()), mis, dtype=object))
            S["t"].append(t[keep])
            S["lat"].append(la[keep])
            S["obs"].append(hs[keep])
            S["ii"].append(ji[keep])
            S["ih"].append(jh[keep])
    S = {k: np.concatenate(v) for k, v in S.items()}
    order = np.lexsort((S["t"], S["mission"].astype(str)))
    S = {k: v[order] for k, v in S.items()}
    ns = S["t"].size
    print("%d altimeter samples within reach of both grids" % ns, flush=True)
    model = {r: np.full(ns, np.nan) for r in RUNS}
    slot = np.searchsorted(np.array(tsec), S["t"], side="right") - 1
    slot = np.clip(slot, 0, len(tags) - 2)

    prev = None
    for k, tag in enumerate(tags):
        F = fields(tag)
        m = tag[:6]
        x = {"ww3": F["ww3"][own], "iri": F["iri"][own]}
        for p, (u, v) in pairs.items():
            if p == "iri-ww3":
                xu, xv, b = x["iri"], x["ww3"], bo
            else:
                xu = F["hpx"][hnode]
                xv = F[v][hiri]
                b = bh
            ok = np.isfinite(xu) & np.isfinite(xv)
            acc[p]["all"].add(xu[ok], xv[ok])
            acc[p]["months"].setdefault(m, Acc()).add(xu[ok], xv[ok])
            for q in range(len(BANDS)):
                s = ok & (b == q)
                acc[p]["bands"][q].add(xu[s], xv[s])
            if p == "hpx-ww3":
                d = np.where(ok, xu - xv, 0.0)
                sd += d
                sdd += d * d
                cnt += ok
        # the samples between the previous time and this one
        if prev is not None:
            s = np.flatnonzero(slot == k - 1)
            w = (S["t"][s] - tsec[k - 1]) / (tsec[k] - tsec[k - 1])
            for r in RUNS:
                idx = S["ih"][s] if r == "hpx" else own[S["ii"][s]]
                model[r][s] = (1 - w) * prev[r][idx] + w * F[r][idx]
        prev = F
        if k % 40 == 0:
            print("  %s" % tag, flush=True)

    res = {"times": len(tags), "first": tags[0], "last": tags[-1], "every_h": a.every,
           "iri_owned_points": int(own.size), "hpx_nodes": int(hg.n), "hpx_matched": int(hnode.size),
           "model": {}, "alt": {}}
    for p in pairs:
        res["model"][p] = {"all": acc[p]["all"].result(),
                           "months": {m: v.result() for m, v in sorted(acc[p]["months"].items())},
                           "bands": {"%d..%d" % ab: acc[p]["bands"][q].result() for q, ab in enumerate(BANDS)}}
        r = res["model"][p]["all"]
        print("%s: bias %+.4f m, RMS %.4f m, SI %.4f, r %.5f over %d values" % (p, r["bias"], r["rmse"], r["si"], r["r"], r["n"]))

    # the altimeters: samples where all three runs are defined
    ok = np.isfinite(model["ww3"]) & np.isfinite(model["iri"]) & np.isfinite(model["hpx"])
    print("%d samples defined in the three runs" % ok.sum())
    dnum = (S["t"] // 86400).astype(np.int64)
    udays, day = np.unique(dnum, return_inverse=True)
    daylab = [(co.EPOCH + datetime.timedelta(days=int(d))).strftime("%Y%m%d") for d in udays]
    umon = sorted(set(d[:6] for d in daylab))
    mon = np.array([umon.index(d[:6]) for d in daylab])[day]
    band = band_of(S["lat"])
    umis, misi = np.unique(S["mission"].astype(str), return_inverse=True)
    mis = misi
    # blocks of 7 consecutive samples of one mission, each within 2 s of the
    # previous one (at most 12 s from first to last), defined in all three
    # runs: runs of such samples cut into groups of 7, the rest left out
    brk = np.ones(ns, bool)
    brk[1:] = (mis[1:] != mis[:-1]) | (np.diff(S["t"]) > 2.0) | ~ok[1:] | ~ok[:-1]
    seg = np.cumsum(brk) - 1
    start = np.flatnonzero(brk)
    pos = np.arange(ns) - start[seg]
    seglen = np.diff(np.append(start, ns))[seg]
    inb = ok & (pos < seglen // 7 * 7)
    key = seg.astype(np.int64) * 1000000 + pos // 7
    blk = np.full(ns, -1)
    _, blk[inb] = np.unique(key[inb], return_inverse=True)
    nb = int(blk.max()) + 1

    def blockmean(v):
        return np.bincount(blk[inb], v[inb], nb) / 7.0

    bobs = blockmean(S["obs"])
    bfirst = np.flatnonzero(inb)[::7]
    for r in RUNS:
        out = {}
        for kind, (xm, yo, sel) in {"samples": (model[r], S["obs"], ok),
                                    "blocks": (blockmean(np.where(inb, model[r], 0.0)), bobs, np.ones(nb, bool))}.items():
            mm = mon if kind == "samples" else mon[bfirst]
            bb = band if kind == "samples" else band[bfirst]
            ms = mis if kind == "samples" else mis[bfirst]
            dd = day if kind == "samples" else day[bfirst]
            xs, ys = xm[sel], yo[sel]
            e = Acc()
            e.add(xs, ys)
            out[kind] = {"all": e.result(),
                         "months": grouped(mm[sel], xs, ys, umon),
                         "missions": grouped(ms[sel], xs, ys, list(umis)),
                         "bands": grouped(bb[sel], xs, ys, ["%d..%d" % ab for ab in BANDS]),
                         "days": grouped(dd[sel], xs, ys, daylab)}
        res["alt"][r] = out
        s, b = out["samples"]["all"], out["blocks"]["all"]
        print("alt %s: samples %d bias %+.4f RMSE %.4f; blocks %d bias %+.4f RMSE %.4f" % (r, s["n"], s["bias"], s["rmse"], b["n"], b["bias"], b["rmse"]))
    with open(os.path.join(a.out, "p0_compare.json"), "w") as f:
        json.dump(res, f, indent=1)

    # figures
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        rms = np.where(cnt > 0, np.sqrt(sdd / np.maximum(cnt, 1)), np.nan)
        sel = np.isfinite(rms)
        fig, ax = plt.subplots(figsize=(11, 5.5))
        lo = hg.lon[hnode][sel]
        o = np.argsort(rms[sel])
        sc = ax.scatter(lo[o], hg.lat[hnode][sel][o], c=rms[sel][o], s=0.05, cmap="viridis", vmin=0,
                        vmax=float(np.nanpercentile(rms, 99)), rasterized=True)
        fig.colorbar(sc, ax=ax, label="RMS difference of $H_s$, HEALPix - WW3 (m)")
        ax.set_xlim(-180, 180)
        ax.set_ylim(-90, 90)
        ax.set_xlabel("longitude")
        ax.set_ylabel("latitude")
        fig.savefig(os.path.join(a.out, "p0_hpx_ww3_rms.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(11, 4))
        for r, lab in (("ww3", "WW3 (IRI grids, CPU)"), ("iri", "HWW3, IRI grids (GPU)"), ("hpx", "HWW3, HEALPix grid (GPU)")):
            dd = res["alt"][r]["blocks"]["days"]
            ks = sorted(dd)
            # the days with altimeter files only: points, no line across the gaps
            ax.plot([datetime.datetime.strptime(k, "%Y%m%d") for k in ks], [dd[k]["rmse"] for k in ks], label=lab,
                    ls="none", marker="x" if r == "iri" else "o", ms=7 if r == "iri" else 5)
        ax.set_ylabel("RMSE of $H_s$ against the altimeters (m)")
        ax.legend()
        fig.autofmt_xdate()
        fig.savefig(os.path.join(a.out, "p0_alt_daily.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)
    except ImportError:
        pass


if __name__ == "__main__":
    main()

"""Chains of runs on a global HEALPix grid (scripts/hpx_long_gpu_hpc.slurm)
against the altimeters over a long period, on the same rows for all of them:
the validation of the calibrated parameters outside the windows of the cost.

    python scripts/hpx_chain_alt.py GRID_DIR L3_DIR START END NAME:DIR NAME:DIR [...]
        [--every H] [--sigma S] [--huber D] [--l3-var VAR] [--json OUT] [--npz OUT] [--keep OUT]

DIR is the folder of a chain (DIR/part_*/out/hs_YYYYMMDDHH.f32) or of its
outputs (DIR/hs_YYYYMMDDHH.f32); at the time shared by two parts the file of
the earlier part is read. DIR can also be a file written by --keep in an
earlier call, which holds the chain NAME at every sample: the chain is then
taken from it without its outputs, for the same period and the same samples
(anything else stops the script). START and END are YYYYMMDDHH; every output of the
period, one every H hours (default 3), must be there for every chain.

The rows are made as those of the windows (cal_obs_iri.py build): every L3
sample takes the value of the nearest wet node within 0.75 of the spacing,
linear in time between the two outputs around it, and the samples left are
averaged in blocks of 7 consecutive ones (no gap above 3 s). Two things
differ. The outputs are 3 hours apart instead of 1. A node is wet if it is
defined at some output of the period in every chain, and a sample is kept if
its node is defined at the two outputs around it IN EVERY CHAIN (a window
takes the nodes defined at all its hours, which over weeks would drop every
node under ice for a time): the samples and the blocks are then the same for
all the chains.

For each chain: the number of rows, J (Huber loss beyond D errors, default
1.5, of residuals model minus altimeter over S, default 0.25 m), bias, RMSE
and scatter index, over the period, per day, per band of latitude, per class
of observed H_s and per mission. Each chain after the first is compared with
the first: the change of J, and over the days its mean, its standard error
(days taken as independent) and the number of days where J is lower.
"""
import argparse
import datetime
import glob
import json
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cal_obs as co  # noqa: E402
import cal_obs_iri as ci  # noqa: E402

BANDS = [(-90, -50), (-50, -20), (-20, 20), (20, 50), (50, 90)]
CLASSES = [(0, 1), (1, 2), (2, 4), (4, 6), (6, 99)]


def outputs(d):
    """The H_s files of a chain by time, the earlier part first."""
    out = {}
    for f in sorted(glob.glob(os.path.join(d, "part_*", "out", "hs_??????????.f32"))) + sorted(glob.glob(os.path.join(d, "hs_??????????.f32"))):
        out.setdefault(os.path.basename(f)[3:13], f)
    return out


def read(f, n):
    v = np.fromfile(f, "<f4").astype(np.float64)
    if v.size != n:
        raise SystemExit("%s: %d values for %d nodes" % (f, v.size, n))
    if not np.isfinite(v).all():
        raise SystemExit("%s: %d non-finite values" % (f, int((~np.isfinite(v)).sum())))
    v[np.abs(v + 999.9) < ci.UNDEF_TOL] = np.nan  # land, dry and ice nodes
    return v


def stats(r, obs, sigma, delta):
    if r.size == 0:
        return {"n": 0}
    b = float(r.mean())
    z = r / sigma
    return {"n": int(r.size), "J": float(np.sum(co.rho(z, delta) if delta > 0 else z * z)), "bias": b,
            "rmse": float(np.sqrt(np.mean(r * r))), "si": float(np.sqrt(np.mean((r - b) ** 2)) / obs.mean())}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("grid")
    ap.add_argument("l3")
    ap.add_argument("start")
    ap.add_argument("end")
    ap.add_argument("runs", nargs="+", help="NAME:DIR")
    ap.add_argument("--every", type=int, default=3)
    ap.add_argument("--sigma", type=float, default=co.SIGMA[0])
    ap.add_argument("--huber", type=float, default=1.5)
    ap.add_argument("--l3-var", default=ci.L3_VAR)
    ap.add_argument("--json")
    ap.add_argument("--npz")
    ap.add_argument("--keep", help="write the chains at every sample, to compare them later without their outputs")
    a = ap.parse_args()
    runs = [tuple(x.split(":", 1)) for x in a.runs]
    names = [r[0] for r in runs]
    if len(set(names)) < len(names):
        raise SystemExit("two chains have the same name")

    tags = [t.strftime("%Y%m%d%H") for t in co.hours_of(a.start, a.end)[::a.every]]
    if tags[-1] != a.end:
        raise SystemExit("END is not a whole number of steps of %d h after START" % a.every)
    files, kept = {}, {}
    for name, d in runs:
        if d.endswith(".npz"):
            z = np.load(d)
            if [str(x) for x in z["tags"]] != tags or "m_" + name not in z:
                raise SystemExit("%s: another period or no chain %s" % (d, name))
            kept[name] = z
            continue
        files[name] = outputs(d)
        miss = [t for t in tags if t not in files[name]]
        if miss:
            raise SystemExit("%s: %d of the %d outputs are missing, the first %s" % (name, len(miss), len(tags), miss[0]))
    tm = np.array([(datetime.datetime.strptime(t, "%Y%m%d%H") - co.EPOCH).total_seconds() for t in tags])
    g = ci.Grid(os.path.basename(os.path.normpath(a.grid)), a.grid, 0)
    print("%s to %s: %d outputs every %d h, %d nodes" % (tags[0], tags[-1], len(tags), a.every, g.n), flush=True)

    # the nodes that are wet: defined at some output in every chain
    wets = {}
    for name in names:
        if name in kept:
            wets[name] = np.unpackbits(kept[name]["wet_" + name], count=g.n).astype(bool)
            continue
        wets[name] = np.zeros(g.n, bool)
        for tag in tags:
            wets[name] |= np.isfinite(read(files[name][tag], g.n))
    wet = np.flatnonzero(np.logical_and.reduce(list(wets.values())))
    print("%d nodes defined at some output in every chain" % wet.size, flush=True)

    # the samples within reach of a wet node, track by track
    tree = cKDTree(co.xyz(g.lon[wet], g.lat[wet]))
    S = {k: [] for k in ("track", "t", "lat", "lon", "obs", "node")}
    mission = []
    l3 = ci.l3_files(tm[0], tm[-1], a.l3)
    print("%d L3 files" % len(l3), flush=True)
    for f in l3:
        for mis, t, la, lo, h in ci.l3_tracks(f, a.l3_var):
            s = (t >= tm[0]) & (t <= tm[-1]) & np.isfinite(h) & np.isfinite(la) & np.isfinite(lo)
            t, la, lo, h = t[s], la[s], lo[s], h[s]
            if t.size < co.BLOCK:
                continue
            dist, j = tree.query(co.xyz(lo, la))
            j = wet[j]
            s = dist <= co.MAXDIST_FRAC * g.spacing[j]
            for k, v in zip(S, (np.full(int(s.sum()), len(mission)), t[s], la[s], lo[s], h[s], j[s])):
                S[k].append(v)
            mission.append(mis)
    if not mission:
        raise SystemExit("no L3 sample in the period")
    S = {k: np.concatenate(v) for k, v in S.items()}
    print("%d samples within reach of a node" % S["t"].size, flush=True)

    # the chains at the samples, one step of the outputs at a time
    k = np.clip(np.searchsorted(tm, S["t"]) - 1, 0, len(tm) - 2)
    w = (S["t"] - tm[k]) / (tm[k + 1] - tm[k])
    order = np.argsort(k, kind="stable")
    cut = np.searchsorted(k[order], np.arange(len(tm)))
    model = {}
    for name in names:
        if name in kept:
            z = kept[name]
            if not all(np.array_equal(z[q], S[q]) for q in ("t", "node", "obs")):
                raise SystemExit("%s: its samples are not those of this call" % dict(runs)[name])
            model[name] = z["m_" + name]
            print("%s: defined at %d samples (from %s)" % (name, int(np.isfinite(model[name]).sum()), dict(runs)[name]), flush=True)
            continue
        m = np.full(S["t"].size, np.nan)
        prev = read(files[name][tags[0]], g.n)
        for i in range(len(tags) - 1):
            cur = read(files[name][tags[i + 1]], g.n)
            s = order[cut[i]:cut[i + 1]]
            m[s] = (1 - w[s]) * prev[S["node"][s]] + w[s] * cur[S["node"][s]]
            prev = cur
        model[name] = m
        print("%s: defined at %d samples" % (name, int(np.isfinite(m).sum())), flush=True)

    if a.keep:
        np.savez_compressed(a.keep, tags=np.array(tags), grid=np.array(a.grid), t=S["t"], node=S["node"], obs=S["obs"], lat=S["lat"], lon=S["lon"],
                            track=S["track"], mission=np.array(mission), **{"m_" + n: model[n] for n in names},
                            **{"wet_" + n: np.packbits(wets[n]) for n in names}, **{"dir_" + n: np.array(dict(runs)[n]) for n in names})

    # the samples defined in every chain, in blocks of 7 along each track
    ok = np.logical_and.reduce([np.isfinite(m) for m in model.values()])
    ix = []
    edge = np.searchsorted(S["track"], np.arange(len(mission) + 1))
    for q in range(len(mission)):
        i = edge[q] + np.flatnonzero(ok[edge[q]:edge[q + 1]])
        i = i[: i.size // co.BLOCK * co.BLOCK].reshape(-1, co.BLOCK)
        ix.append(i[(np.diff(S["t"][i], axis=1) < 3.0).all(1)])
    ix = np.concatenate(ix)
    obs, lat, t = S["obs"][ix].mean(1), S["lat"][ix].mean(1), S["t"][ix].mean(1)
    mis = np.array(mission)[S["track"][ix[:, 0]]]
    day = np.array([(co.EPOCH + datetime.timedelta(days=int(x))).strftime("%Y%m%d") for x in t // 86400])
    print("%d samples defined in every chain, %d rows (blocks of %d)" % (int(ok.sum()), len(obs), co.BLOCK), flush=True)

    groups = {"days": [(d, day == d) for d in sorted(set(day))],
              "bands": [("%d..%d" % b, (lat >= b[0]) & (lat < b[1])) for b in BANDS],
              "hs": [("%d-%d" % c if c[1] < 99 else ">%d" % c[0], (obs >= c[0]) & (obs < c[1])) for c in CLASSES],
              "missions": [(m, mis == m) for m in sorted(set(mis))]}
    res = {"start": tags[0], "end": tags[-1], "every_h": a.every, "sigma": a.sigma, "huber": a.huber, "rows": int(len(obs)),
           "runs": {}, "against": names[0], "change": {}}
    r = {n: model[n][ix].mean(1) - obs for n in names}
    for n in names:
        res["runs"][n] = {"dir": dict(runs)[n], "all": stats(r[n], obs, a.sigma, a.huber)}
        for key, sel in groups.items():
            res["runs"][n][key] = {lab: stats(r[n][s], obs[s], a.sigma, a.huber) for lab, s in sel}
        x = res["runs"][n]["all"]
        print("%-10s rows %d  J %.2f  RMSE %.4f m  bias %+.4f m  SI %.4f" % (n, x["n"], x["J"], x["rmse"], x["bias"], x["si"]))
    base = res["runs"][names[0]]
    for n in names[1:]:
        x = res["runs"][n]
        d = np.array([x["days"][q]["J"] - base["days"][q]["J"] for q in x["days"]])
        c = {"dJ": x["all"]["J"] - base["all"]["J"], "dJ_percent": 100 * (x["all"]["J"] / base["all"]["J"] - 1), "days": int(d.size),
             "days_lower": int((d < 0).sum()), "dJ_day_mean": float(d.mean()),
             "dJ_day_se": float(d.std(ddof=1) / np.sqrt(d.size)) if d.size > 1 else None}
        res["change"][n] = c
        print("%s against %s: J %+.2f (%+.3f %%), lower on %d of %d days, per day %+.1f%s"
              % (n, names[0], c["dJ"], c["dJ_percent"], c["days_lower"], c["days"], c["dJ_day_mean"],
                 " +- %.1f" % c["dJ_day_se"] if c["dJ_day_se"] is not None else ""))
    for key in groups:
        print("%-10s %8s" % (key, "rows") + "".join("  %10s J %9s %8s" % (n, "RMSE", "bias") for n in names))
        for lab, _ in groups[key]:
            v = [res["runs"][n][key][lab] for n in names]
            if v[0]["n"]:
                print("%-10s %8d" % (lab, v[0]["n"]) + "".join("  %12.2f %9.4f %+8.4f" % (q["J"], q["rmse"], q["bias"]) for q in v))
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)
    if a.npz:
        np.savez(a.npz, names=np.array(names), obs=obs, lat=lat, lon=S["lon"][ix[:, 3]], t=t, mission=mis, node=S["node"][ix[:, 3]],
                 **{"r_" + n: r[n] for n in names})


if __name__ == "__main__":
    main()

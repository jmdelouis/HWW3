"""Where and when the tangents of the calibration windows on the global
HEALPix grid blow up (the growing mode of the source step, see
docs/wave_results.md), from the hourly fields of the tangent runs of
scripts/hpx_window_hpc.slurm.

    python scripts/tl_spikes.py hours [W ...] [--it DIR] [--grid DIR]
    python scripts/tl_spikes.py modes [W ...] [--it DIR] [--grid DIR] [--iri-it DIR]

W are windows (YYYYMMDD; default the four of January 2019), DIR the
iteration (default S/cal/hpx/it0, S the work directory /scratch/jmdeloui/HWW3,
env S) and the grid directory (default S/src_hpx/grids/glob_hpx1024, whose
raw/ holds lon_geo.f64, lat_geo.f64, depth.f64 and level.u8).

hours: for each window, the tangent along BETAMAX and the next one hour by
hour (dhs_YYYYMMDDHH.f64 of DIR/W/tl_P): its largest magnitude, where
(node, position, depth, level of the grid, H_s), the nodes above 10, 1e3
and 1e6, the values that are not finite, the part of the split run (a to
18 h after the start of the window, b after) and the growth of the largest
value from the hour before.

modes: at hour 12 and at the end of each window, the nodes above 10 along
BETAMAX (with H_s = 0, poleward of 60 degrees, with H_s > 0.1 m), then at the
sea nodes above 1e3 and 1e6 the ratios of the tangents of SDSC2, NLPROP and
BJGAM to that of BETAMAX (one ratio for all: one growing mode) and the
15-degree boxes that hold them; then, per window, the screen D = 10 of the
eval.npz of DIR against that of the IRI grids (--iri-it, default
S/cal/iri/it0) and the dJ/dln p of the kept rows.
"""
import argparse
import datetime
import glob
import os

import numpy as np

S = os.environ.get("S", "/scratch/jmdeloui/HWW3")
WINDOWS = ["20190101", "20190109", "20190117", "20190125"]
PARS = ("BETAMAX", "SDSC2", "NLPROP", "BJGAM")


def hours(a, g):
    lon, lat, dep, lev = g
    for w in a.windows:
        done = 0
        for p in PARS:
            d = "%s/%s/tl_%s" % (a.it, w, p)
            fs = sorted(glob.glob(d + "/dhs_*.f64"))
            if not fs:
                continue
            print("== %s %s: %d hours" % (w, p, len(fs)))
            prev = None
            w0 = datetime.datetime.strptime(w, "%Y%m%d")
            for f in fs:
                h = os.path.basename(f)[4:14]
                x = np.fromfile(f)
                assert x.size == lon.size, (f, x.size)
                ax = np.abs(x)
                bad = ~np.isfinite(x)
                i = int(np.nanargmax(np.where(bad, -1, ax)))
                hs = np.fromfile(d + "/hs_%s.f64" % h)
                part = "a" if datetime.datetime.strptime(h, "%Y%m%d%H") - w0 <= datetime.timedelta(hours=18) else "b"
                line = "%s %s max %.2e at %d (%.2fE %.2fN, depth %.0f m, lvl %d, Hs %.2f)  n>10 %d  n>1e3 %d  n>1e6 %d  nonfinite %d" % (
                    h, part, ax[i], i, lon[i], lat[i], dep[i], lev[i], hs[i],
                    int((ax > 10).sum()), int((ax > 1e3).sum()), int((ax > 1e6).sum()), int(bad.sum()))
                if prev:
                    line += "  growth x%.2g" % (ax[i] / prev)
                prev = ax[i]
                print(line)
            done += 1
            if done == 2:
                break


def modes(a, g):
    lon, lat, _, _ = g
    for w in a.windows:
        print("==== %s" % w)
        end = (datetime.datetime.strptime(w, "%Y%m%d") + datetime.timedelta(hours=36)).strftime("%Y%m%d%H")
        for h in (w + "12", end):
            d = {p: np.fromfile("%s/%s/tl_%s/dhs_%s.f64" % (a.it, w, p, h)) for p in PARS}
            hs = np.fromfile("%s/%s/tl_BETAMAX/hs_%s.f64" % (a.it, w, h))
            ax = np.abs(d["BETAMAX"])
            big = ax > 10
            print(" %s: %d nodes above 10 along BETAMAX: Hs == 0 at %d (Hs == 0 at %d nodes overall), |lat|>60 at %d; above 10 with Hs > 0.1: %d"
                  % (h, big.sum(), int((big & (hs == 0)).sum()), int((hs == 0).sum()), int((big & (np.abs(lat) > 60)).sum()), int((big & (hs > 0.1)).sum())))
            sea = hs > 0.1
            for thr in (1e3, 1e6):
                m = sea & (ax > thr)
                if not m.any():
                    continue
                r = {p: d[p][m] / d["BETAMAX"][m] for p in PARS[1:]}
                print("   %d nodes with Hs > 0.1 and |dHs/dlnBETAMAX| > %.0e: ratios to BETAMAX median (p5, p95): %s" % (m.sum(), thr, "; ".join(
                    "%s %+.4f (%+.4f, %+.4f)" % (p, np.median(v), np.percentile(v, 5), np.percentile(v, 95)) for p, v in r.items())))
                blat = 15 * np.floor(lat[m] / 15)
                blon = 15 * np.floor(((lon[m] + 180) % 360) / 15) - 180
                u, c = np.unique(np.stack([blat, blon], 1), axis=0, return_counts=True)
                o = np.argsort(-c)[:8]
                print("     in %d boxes of 15 deg; largest: %s" % (u.shape[0], ", ".join(
                    "%d at lat %+d lon %+d" % (c[i], u[i, 0], u[i, 1]) for i in o)))
    print("\n==== the screen per window (D=10), IRI against the HEALPix grid")
    for w in a.windows:
        for c, it in (("iri", a.iri_it), ("hpx", a.it)):
            f = "%s/%s/eval.npz" % (it, w)
            if not os.path.exists(f):
                print("%s %s: no %s" % (w, c, f))
                continue
            e = np.load(f)
            names = [str(n) for n in e["names"]]
            sa, sb, st = e["sigma"]
            sig = {"alt": sa, "bhs": sb, "btm": st}
            delta = float(e["huber"])
            tot = {n: 0.0 for n in names}
            out = []
            for k in ("alt", "bhs", "btm"):
                raw = np.stack([e["d_%s_%s" % (k, n)] for n in names], 1)
                mx = np.abs(raw).max(1)
                keep = mx <= 10
                z = e["r_" + k] / sig[k]
                for i, n in enumerate(names):
                    tot[n] += float((2 * np.clip(z, -delta, delta) * raw[:, i] / sig[k])[keep].sum())
                out.append("%s %d of %d (max %.1e)" % (k, int((~keep).sum()), mx.size, mx.max()))
            print("%s %s: above 10: %s; kept-row dJ/dln %s" % (w, c, ", ".join(out), " ".join("%s %+.3e" % kv for kv in tot.items())))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("hours", "modes"))
    p.add_argument("windows", nargs="*", default=WINDOWS)
    p.add_argument("--it", default=S + "/cal/hpx/it0")
    p.add_argument("--iri-it", default=S + "/cal/iri/it0")
    p.add_argument("--grid", default=S + "/src_hpx/grids/glob_hpx1024")
    a = p.parse_args()
    r = a.grid + "/raw"
    g = (np.fromfile(r + "/lon_geo.f64"), np.fromfile(r + "/lat_geo.f64"), np.fromfile(r + "/depth.f64"), np.fromfile(r + "/level.u8", dtype=np.uint8))
    print("%s: %d nodes, depth %.1f to %.1f m, levels %s" % (a.grid, g[0].size, g[2].min(), g[2].max(), np.unique(g[3]).tolist()))
    (hours if a.what == "hours" else modes)(a, g)


if __name__ == "__main__":
    main()

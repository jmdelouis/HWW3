"""One calibration window on the IRI grids against the same window on the
global HEALPix grid, under the same cost (scripts/cal_obs_iri.py).

    python scripts/hpx_iri_compare.py W [--iri DIR] [--hpx DIR] [--op-iri OP.npz] [--op-hpx OP.npz] [--out DIR]

W is the window (YYYYMMDD); the defaults are the iteration it0 of the work
directory S (/scratch/jmdeloui/HWW3): S/cal/iri/it0/W and S/cal/hpx/it0/W
(eval.json and eval.npz of the tangents), S/cal/iri/op_W.npz and
S/cal/hpx/op_W.npz, and the steps written in S/cal/hpx/chk. It prints:
- per grid and kind of row (alt, bhs, btm): the rows, their cost, bias and
  RMSE, the rows whose derivative exceeds 10 along any tangent, and dJ/dln p
  of each parameter over all rows and over the rows kept by the screen D = 10;
- the rows by their largest derivative, and the share of the rows below 10
  in the diagonal of A^T A;
- the window's own screened Gauss-Newton step from p0 (scripts/cal_gn.py,
  D = 3, 5, 10, 20): factors, step scale, predicted cost, correlation of
  BETAMAX and SDSC2, rows left out;
- the buoy hours and altimeter blocks the two operators share (same buoy
  and hour; same mission, time and position): residuals of each grid and
  their difference, by latitude band and mission, and those found in one
  operator only;
- where the rows above 10 of the HEALPix grid are: buoys and hours, and the
  altimeter blocks by 6 h of the window.
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

S = os.environ.get("S", "/scratch/jmdeloui/HWW3")
EDGES = [0, 0.3, 1, 3, 5, 10, 100, 1e4, 1e300]


def sigmas(e):
    sa, sb, st = e["sigma"]
    if "s_bhs" in e:
        sb, st = e["s_bhs"], e["s_btm"]
    return {"alt": sa, "bhs": sb, "btm": st}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("window")
    p.add_argument("--iri")
    p.add_argument("--hpx")
    p.add_argument("--op-iri")
    p.add_argument("--op-hpx")
    p.add_argument("--out", default=S + "/cal/hpx/chk")
    a = p.parse_args()
    w = a.window
    cases = {"iri": (a.iri or "%s/cal/iri/it0/%s" % (S, w), a.op_iri or "%s/cal/iri/op_%s.npz" % (S, w)),
             "hpx": (a.hpx or "%s/cal/hpx/it0/%s" % (S, w), a.op_hpx or "%s/cal/hpx/op_%s.npz" % (S, w))}
    os.makedirs(a.out, exist_ok=True)
    gn = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cal_gn.py")
    ev = {c: np.load(d + "/eval.npz") for c, (d, _) in cases.items()}
    op = {c: np.load(o) for c, (_, o) in cases.items()}

    print("==== rows, cost and derivatives")
    for c, e in ev.items():
        names = [str(n) for n in e["names"]]
        sig = sigmas(e)
        delta = float(e["huber"]) if "huber" in e else 0.0

        def rho(z):
            az = np.abs(z)
            return np.where(az <= delta, z * z, 2 * delta * az - delta * delta) if delta > 0 else z * z

        def psi(z):
            return np.clip(z, -delta, delta) if delta > 0 else z

        tot = 0.0
        raw = {}
        for k in ("alt", "bhs", "btm"):
            r = e["r_" + k]
            jk = float(np.sum(rho(r / sig[k])))
            tot += jk
            raw[k] = np.stack([e["d_%s_%s" % (k, n)] for n in names], 1)
            m = np.abs(raw[k]).max(1)
            print("%s %s: %d rows, J %.1f, bias %+.3f, rmse %.3f; rows with a derivative above 10: %d (by tangent %s), largest %.3g"
                  % (c, k, r.size, jk, r.mean(), np.sqrt((r * r).mean()), int((m > 10).sum()),
                     " ".join("%s %d" % (n, int((np.abs(raw[k][:, i]) > 10).sum())) for i, n in enumerate(names)), m.max()))
        print("%s J %.3f (Huber %.2f)" % (c, tot, delta))
        keep = {k: (np.abs(raw[k]) <= 10).all(1) for k in raw}
        for i, n in enumerate(names):
            ga = gk = 0.0
            for k in raw:
                t = 2 * psi(e["r_" + k] / sig[k]) * raw[k][:, i] / sig[k]
                ga += float(t.sum())
                gk += float(t[keep[k]].sum())
            print("%s dJ/dln %-8s all rows %+.4e  kept rows (D=10) %+.4e" % (c, n, ga, gk))

    print("\n==== rows below the screen and the window's own step from p0")
    for c, (d, _) in cases.items():
        e = ev[c]
        names = [str(n) for n in e["names"]]
        sig = sigmas(e)
        A = np.concatenate([np.stack([e["d_%s_%s" % (k, n)] / sig[k] for n in names], 1) for k in ("alt", "bhs", "btm")])
        raw = np.concatenate([np.stack([e["d_%s_%s" % (k, n)] for n in names], 1) for k in ("alt", "bhs", "btm")])
        m = np.abs(raw).max(1)
        print("== %s: rows by largest derivative [0,.3) [.3,1) [1,3) [3,5) [5,10) [10,1e2) [1e2,1e4) >1e4: %s" % (
            c, " ".join(str(x) for x in np.histogram(np.minimum(m, 1e299), EDGES)[0])))
        keep = m <= 10
        H = A[keep].T @ A[keep]
        for lo, hi in ((0, 1), (1, 3), (3, 10)):
            b = keep & (m > lo) & (m <= hi)
            Hb = A[b].T @ A[b]
            print("   rows in (%g,%g]: %d; share of diag(A^T A) %s" % (lo, hi, b.sum(), " ".join(
                "%s %.0f%%" % (n, 100 * Hb[i, i] / H[i, i]) for i, n in enumerate(names))))
        for md in (3, 5, 10, 20):
            out = "%s/gn_%s_%s_md%d.json" % (a.out, w, c, md)
            subprocess.run([sys.executable, gn, d + "/eval.npz", a.out + "/none.json", out, "--max-deriv", str(md)],
                           check=True, stdout=subprocess.DEVNULL)
            g = json.load(open(out))
            cr = np.array(g["corr"])
            ib, isd = names.index("BETAMAX"), names.index("SDSC2")
            print("   D=%-3d %s; scale %.2f; predicted %.1f %%; corr BETAMAX-SDSC2 %+.2f; left out %s" % (
                md, ", ".join("%s x%.3f" % (n, f) for n, f in zip(g["names"], g["factor_new"])), g["step_scale"],
                100 * (g["J_pred"] / g["J"] - 1), cr[ib, isd], g["left_out"]))

    print("\n==== buoy hours in both")
    keyb = {}
    for c in ev:
        o = op[c]
        bn = np.array([str(x) for x in o["buoys"]])
        cost = o["bt_cost"]
        bt = bn[o["bt_b"][cost]]
        keyb[c] = {"bhs": dict(zip(zip(bn[o["bh_b"]], o["bh_k"].tolist()), range(o["bh_b"].size))),
                   "btm": dict(zip(zip(bt, o["bt_k"][cost].tolist()), range(bt.size)))}
    for k in ("bhs", "btm"):
        common = sorted(set(keyb["iri"][k]) & set(keyb["hpx"][k]))
        ii = np.array([keyb["iri"][k][x] for x in common])
        hh = np.array([keyb["hpx"][k][x] for x in common])
        ri, rh = ev["iri"]["r_" + k][ii], ev["hpx"]["r_" + k][hh]
        print("%s: %d common hours (%d buoys; iri %d, hpx %d rows): model-obs iri bias %+.3f rmse %.3f | hpx bias %+.3f rmse %.3f | hpx-iri mean %+.3f sd %.3f"
              % (k, len(common), len(set(x[0] for x in common)), len(keyb["iri"][k]), len(keyb["hpx"][k]), ri.mean(),
                 np.sqrt((ri ** 2).mean()), rh.mean(), np.sqrt((rh ** 2).mean()), (rh - ri).mean(), (rh - ri).std()))
        only_h = set(str(x[0]) for x in keyb["hpx"][k]) - set(str(x[0]) for x in keyb["iri"][k])
        only_i = set(str(x[0]) for x in keyb["iri"][k]) - set(str(x[0]) for x in keyb["hpx"][k])
        print("   buoys only in hpx: %d %s; only in iri: %d %s" % (len(only_h), sorted(only_h)[:12], len(only_i), sorted(only_i)[:12]))

    print("\n==== altimeter blocks in both (mission, time, position)")
    ka = {c: {(m, round(float(t), 3), round(float(x), 4), round(float(y), 4)): i
              for i, (m, t, x, y) in enumerate(zip(op[c]["alt_mission"], op[c]["alt_t"], op[c]["alt_lon"] % 360, op[c]["alt_lat"]))}
          for c in ev}
    common = sorted(set(ka["iri"]) & set(ka["hpx"]))
    ii = np.array([ka["iri"][x] for x in common])
    hh = np.array([ka["hpx"][x] for x in common])
    ri, rh = ev["iri"]["r_alt"][ii], ev["hpx"]["r_alt"][hh]
    oi, oh = op["iri"]["alt_obs"][ii], op["hpx"]["alt_obs"][hh]
    print("%d common blocks (iri %d, hpx %d); obs identical: %s (max diff %.3g)" % (
        len(common), len(ka["iri"]), len(ka["hpx"]), bool(np.array_equal(oi, oh)), np.abs(oi - oh).max()))
    print("model-obs iri bias %+.4f rmse %.4f | hpx bias %+.4f rmse %.4f | hpx-iri mean %+.4f sd %.4f" % (
        ri.mean(), np.sqrt((ri ** 2).mean()), rh.mean(), np.sqrt((rh ** 2).mean()), (rh - ri).mean(), (rh - ri).std()))
    lat = op["iri"]["alt_lat"][ii]
    for lo, hi in ((-90, -50), (-50, -20), (-20, 20), (20, 50), (50, 90)):
        m = (lat >= lo) & (lat < hi)
        if m.any():
            print("  lat %+3d..%+3d: %5d blocks, iri bias %+.3f rmse %.3f | hpx bias %+.3f rmse %.3f" % (
                lo, hi, m.sum(), ri[m].mean(), np.sqrt((ri[m] ** 2).mean()), rh[m].mean(), np.sqrt((rh[m] ** 2).mean())))
    mis = op["iri"]["alt_mission"][ii]
    for m in sorted(set(mis)):
        k = mis == m
        print("  %-12s %5d blocks: iri bias %+.3f rmse %.3f | hpx bias %+.3f rmse %.3f" % (
            m, k.sum(), ri[k].mean(), np.sqrt((ri[k] ** 2).mean()), rh[k].mean(), np.sqrt((rh[k] ** 2).mean())))
    for nm, lst in (("hpx only", sorted(set(ka["hpx"]) - set(ka["iri"]))), ("iri only", sorted(set(ka["iri"]) - set(ka["hpx"])))):
        la = np.array([x[3] for x in lst])
        print("  %s: %d blocks; |lat|>60: %d, |lat|<=60: %d" % (nm, len(lst), int((np.abs(la) > 60).sum()), int((np.abs(la) <= 60).sum())))

    print("\n==== where the rows above 10 of the HEALPix grid are")
    e, o = ev["hpx"], op["hpx"]
    names = [str(n) for n in e["names"]]
    bn = np.array([str(x) for x in o["buoys"]])
    for k, bk, kk in (("bhs", o["bh_b"], o["bh_k"]), ("btm", o["bt_b"][o["bt_cost"]], o["bt_k"][o["bt_cost"]])):
        m = np.abs(np.stack([e["d_%s_%s" % (k, n)] for n in names], 1)).max(1) > 10
        u, cnt = np.unique(bn[bk[m]], return_counts=True)
        print("%s: %d hours above 10, buoys %s; hours of the operator %s" % (k, m.sum(), dict(zip(u.tolist(), cnt.tolist())), np.unique(kk[m]).tolist()))
    ma = np.abs(np.stack([e["d_alt_%s" % n] for n in names], 1)).max(1) > 10
    ka0 = o["alt_k"][:, 0]
    print("alt above 10 by 6 h of the operator: " + " ".join(
        "%d-%d:%d" % (h, h + 5, int((ma & (ka0 >= h) & (ka0 < h + 6)).sum())) for h in range(0, int(ka0.max()) + 1, 6)))


if __name__ == "__main__":
    main()

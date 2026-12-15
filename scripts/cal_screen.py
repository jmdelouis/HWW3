"""The screen of the tangents of an eval.npz (one window, or windows merged by
scripts/cal_iri.py merge), tangent by tangent, then the screened Gauss-Newton
steps of scripts/cal_gn.py for several thresholds.

    python scripts/cal_screen.py EVAL.npz OUTDIR [X.json] [--max-deriv 3,5,10,20] [--gn "OPTIONS"]

For each tangent and each kind of row (altimeter blocks alt, buoy H_s hours
bhs, buoy T_m02 hours btm): the rows whose derivative exceeds 10 (in m or s
per unit ln p), their share of the sum of the squared derivatives in
observation errors, the rows in (5, 10] and the largest derivative; then the
rows above 10 along any tangent. Then scripts/cal_gn.py EVAL.npz X.json
OUTDIR/gn_mdD.json --max-deriv D for each D (X.json missing: the step from
x = 0, the parameters of the runs of EVAL), with the options of --gn (for
instance "--names A+B --smooth 0.3"). Used for the global HEALPix grid by
scripts/hpx_gn_step.sh.
"""
import os
import subprocess
import sys

import numpy as np


def main():
    a = sys.argv[1:]
    ds = [3, 5, 10, 20]
    if "--max-deriv" in a:
        i = a.index("--max-deriv")
        ds = [int(x) for x in a[i + 1].split(",")]
        del a[i:i + 2]
    gnopt = []
    if "--gn" in a:
        i = a.index("--gn")
        gnopt = a[i + 1].split()
        del a[i:i + 2]
    if len(a) < 2:
        sys.exit(__doc__)
    ev, out = a[0], a[1]
    x = a[2] if len(a) > 2 else os.path.join(out, "none.json")
    e = np.load(ev)
    names = [str(n) for n in e["names"]]
    sa, sb, st = e["sigma"]
    kinds = (("alt", sa, "m"), ("bhs", sb, "m"), ("btm", st, "s"))
    print("%s: tangents %s; rows alt %d, bhs %d, btm %d" % (ev, "+".join(names), e["r_alt"].size, e["r_bhs"].size, e["r_btm"].size))
    union = {k: np.zeros(e["r_" + k].size, bool) for k, _, _ in kinds}
    for n in names:
        parts = []
        for k, s, u in kinds:
            d = np.abs(e["d_%s_%s" % (k, n)])
            big = d > 10
            union[k] |= big
            a2 = (d / s) ** 2
            parts.append("%s: %d above 10 (%.1f %% of sum A^2), %d in (5,10], max %.2e %s" % (
                k, int(big.sum()), 100 * a2[big].sum() / max(a2.sum(), 1e-300), int(((d > 5) & (d <= 10)).sum()), d.max() if d.size else 0.0, u))
        print("%-8s %s" % (n, "; ".join(parts)))
    print("union of the tangents: " + ", ".join("%s %d of %d" % (k, int(union[k].sum()), union[k].size) for k, _, _ in kinds))
    gn = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cal_gn.py")
    for md in ds:
        print("== --max-deriv %d" % md, flush=True)
        subprocess.run([sys.executable, gn, ev, x, os.path.join(out, "gn_md%d.json" % md), "--max-deriv", str(md)] + gnopt, check=True)


if __name__ == "__main__":
    main()

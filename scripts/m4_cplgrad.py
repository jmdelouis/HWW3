"""The check of the gradient of the coupled grids by the adjoint
(hww3-prop adj-grad-multi), part cplgrad of scripts/m4_proto_hpc.slurm.

same CONF A B: the hourly H_s and T_m02 (f64) of two runs of the coupled
    grids of the configuration CONF (A/NAME, B/NAME), file by file: identical
    to the bit, or the largest difference.
seeds CONF VAL SEEDS: random derivatives of a cost with respect to the
    hourly H_s and T_m02 of the value run VAL (VAL/NAME/hs_, t02_TAG.f64 on
    the whole grid), zero where the field is undefined, written for the
    adjoint at the sea points of each grid in the order of raw/sea_ij.u32
    (SEEDS/NAME/hsb_, t02b_TAG.f64), every hour but the first.
samegrad A.json B.json: the gradients of two runs of adj-grad-multi (the
    JSON line of each), to the bit.
dot CONF SEEDS TL ADJ.json PAR: the cost is linear in the fields, so its
    derivative along the tangent run TL (TL/NAME/dhs_, dt02_TAG.f64 of
    hww3-prop multi --f64 --out64 --tangent PAR) is the sum of the seeds
    times the tangents over the grids, hours and points; against dJ/dln PAR
    of the adjoint (the JSON line of adj-grad-multi in ADJ.json).
"""
import glob
import json
import os
import sys

import numpy as np

UNDEF = -999.0


def grids(conf):
    c = json.load(open(conf))
    return [(g["name"], g["dir"]) for g in c["grids"]]


def same(conf, a, b):
    for name, _ in grids(conf):
        fs = sorted(os.path.basename(f) for f in glob.glob(os.path.join(a, name, "*.f64")))
        fs = [f for f in fs if f.startswith(("hs_", "t02_"))]
        n_same, worst = 0, (0.0, "")
        for f in fs:
            x = np.fromfile(os.path.join(a, name, f), "<f8")
            y = np.fromfile(os.path.join(b, name, f), "<f8")
            if x.tobytes() == y.tobytes():
                n_same += 1
                continue
            d = float(np.max(np.abs(x - y)))
            if d > worst[0]:
                worst = (d, f)
        msg = f"{name}: {n_same} of {len(fs)} files identical"
        if worst[1]:
            msg += f", largest difference {worst[0]:.3e} in {worst[1]}"
        print(msg)


def seeds(conf, val, out):
    rng = np.random.default_rng(2031)
    for name, d in grids(conf):
        sea = np.fromfile(os.path.join(d, "raw", "sea_ij.u32"), "<u4").astype(np.int64)
        tags = sorted(os.path.basename(f)[3:13] for f in glob.glob(os.path.join(val, name, "hs_*.f64")))
        os.makedirs(os.path.join(out, name), exist_ok=True)
        for tag in tags[1:]:
            for fld, sd in (("hs", "hsb"), ("t02", "t02b")):
                v = np.fromfile(os.path.join(val, name, f"{fld}_{tag}.f64"), "<f8")
                r = rng.uniform(-1.0, 1.0, v.size)
                r[~(v > UNDEF)] = 0.0
                r[sea].astype("<f8").tofile(os.path.join(out, name, f"{sd}_{tag}.f64"))
        print(f"{name}: seeds of {len(tags) - 1} hours at {sea.size} sea points")


def last_json(path):
    rep = None
    for line in open(path):
        if line.startswith("{"):
            rep = json.loads(line)
    return rep


def samegrad(a, b):
    ra, rb = last_json(a), last_json(b)
    for k in ("BETAMAX", "SDSC2", "NLPROP", "BJGAM"):
        tag = "identical" if ra[k] == rb[k] else "DIFFERENT"
        print(f"{k:8s} {ra[k]:.17e} {rb[k]:.17e} {tag}")


def dot(conf, sdir, tl, adj, par):
    tot = 0.0
    for name, d in grids(conf):
        sea = np.fromfile(os.path.join(d, "raw", "sea_ij.u32"), "<u4").astype(np.int64)
        part = 0.0
        for f in sorted(glob.glob(os.path.join(sdir, name, "hsb_*.f64"))):
            tag = os.path.basename(f)[4:14]
            for fld, sd in (("dhs", "hsb"), ("dt02", "t02b")):
                s = np.fromfile(os.path.join(sdir, name, f"{sd}_{tag}.f64"), "<f8")
                t = np.fromfile(os.path.join(tl, name, f"{fld}_{tag}.f64"), "<f8")
                full = np.zeros(t.size)
                full[sea] = s
                ok = t > UNDEF
                part += float(np.dot(full[ok], t[ok]))
        print(f"{name}: <seeds, tl> {part:.12e}")
        tot += part
    a = last_json(adj)[par]
    rel = abs(a - tot) / max(abs(tot), 1e-300)
    print(f"dJ/dln {par}: adjoint {a:.12e}, tangent {tot:.12e}, relative difference {rel:.2e}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "same":
        same(*sys.argv[2:5])
    elif cmd == "seeds":
        seeds(*sys.argv[2:5])
    elif cmd == "samegrad":
        samegrad(*sys.argv[2:4])
    elif cmd == "dot":
        dot(*sys.argv[2:7])
    else:
        sys.exit(__doc__)

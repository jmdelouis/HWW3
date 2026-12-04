"""The windows of the calibration on the coupled IRI grids (item 6) taken
together.

merge OUT.npz EVAL1.npz EVAL2.npz ...: the residuals and their derivatives
    along the tangents of several windows (cal_obs_iri.py eval --npz, one per
    window, the same tangents and sigmas) in one file for scripts/cal_gn.py,
    whose Gauss-Newton step then covers every window.
cost EVAL1.json EVAL2.json ...: the cost of the windows (cal_obs_iri.py
    eval --json), each and summed, with the derivatives along the tangents.
check EVAL.json GRAD.json: dJ/dln p of a window from its tangents (eval
    --json, 2 sum psi(z) dz) against the adjoint (adj-grad-multi, the JSON
    line of its log or file GRAD.json), for each parameter in both.
"""
import json
import sys

import numpy as np

PARS = ("BETAMAX", "SDSC2", "NLPROP", "BJGAM")


def merge(out, evals):
    es = [np.load(e) for e in evals]
    names = [str(x) for x in es[0]["names"]]
    for e, f in zip(es[1:], evals[1:]):
        if [str(x) for x in e["names"]] != names:
            sys.exit("%s: tangents %s, not %s" % (f, list(e["names"]), names))
        if not np.array_equal(e["sigma"], es[0]["sigma"]):
            sys.exit("%s: other sigmas" % f)
        if ("huber" in e) != ("huber" in es[0]) or ("huber" in e and float(e["huber"]) != float(es[0]["huber"])):
            sys.exit("%s: another Huber threshold" % f)
    keys = [k for k in es[0].files if k.startswith(("r_", "d_", "s_"))]
    for e, f in zip(es[1:], evals[1:]):
        if sorted(k for k in e.files if k.startswith(("r_", "d_", "s_"))) != sorted(keys):
            sys.exit("%s: other arrays" % f)
    cat = {k: np.concatenate([e[k] for e in es]) for k in keys}
    extra = {"huber": es[0]["huber"]} if "huber" in es[0] else {}
    np.savez(out, names=np.array(names), sigma=es[0]["sigma"], windows=np.array(evals), **cat, **extra)
    print("%d windows, %d altimeter blocks, %d buoy hours of H_s, %d of T_m02, tangents %s -> %s"
          % (len(es), cat["r_alt"].size, cat["r_bhs"].size, cat["r_btm"].size, "+".join(names), out))


def cost(evals):
    tot, dj = 0.0, {}
    for f in evals:
        r = json.load(open(f))
        tot += r["J"]
        for k, v in r.get("dJ", {}).items():
            dj[k] = dj.get(k, 0.0) + v
        print("%s: J %.6e  %s" % (f, r["J"], "  ".join("dJ/dln %s %.6e" % kv for kv in r.get("dJ", {}).items())))
    print("all %d windows: J %.6e  %s" % (len(evals), tot, "  ".join("dJ/dln %s %.6e" % kv for kv in dj.items())))


def last_json(path):
    rep = None
    for line in open(path):
        if line.startswith("{"):
            rep = json.loads(line)
    if rep is None:
        sys.exit("%s: no JSON line" % path)
    return rep


def check(ev, grad):
    e = json.load(open(ev))["dJ"]
    g = last_json(grad)
    for p in PARS:
        if p in e and p in g:
            rel = abs(e[p] - g[p]) / max(abs(e[p]), 1e-300)
            print("dJ/dln %-8s tangent %.12e  adjoint %.12e  relative difference %.2e" % (p, e[p], g[p], rel))


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a or a[0] not in ("merge", "cost", "check"):
        sys.exit(__doc__)
    if a[0] == "merge":
        merge(a[1], a[2:])
    elif a[0] == "cost":
        cost(a[1:])
    else:
        check(a[1], a[2])

"""L-BFGS on the parameters of the calibration on the global HEALPix grid,
with the gradient of the cost from the adjoint of the windows
(scripts/hpx_adjwin_hpc.slurm) in place of one tangent per parameter.

The cost is that of scripts/cal_gn.py, summed over the windows:
    J(x) = sum_w sum_kept rho(r / sigma) + sum (x / SIGMA_P)^2
with x = ln p - ln p0 for the constants (BETAMAX, SDSC2, NLPROP, BJGAM) and
x = d_k for the coefficients BETADU<k> of BETAMAX(dU/dt), rho the Huber loss
of the operators (z^2 without one) over all the rows or, with a screen, over
the rows that the screen --max-deriv D of the tangents of an earlier
evaluation of the window keeps (SCREEN.npz:D, the rows of the seeds of
hpx_adjwin_hpc.slurm SCREENF), the same at every point so that the gradient
and the line search see one cost. The value of J at a point comes from the value runs of its windows
(eval_value.npz, cal_obs_iri.py eval --npz without tangents), its gradient
from the adjoint of each window (the JSON line of COT_DIR/part0.log:
dJ/dln p of the constants and dJ/dd_k, the gradient of the seeds of the kept
rows, rho'(z) / sigma) plus 2 x / SIGMA_P^2.

The steps are those of L-BFGS (two-loop recursion over the last M pairs
s = x_new - x, y = g_new - g, a pair kept when s.y > 0), from the base H0
scaled by s.y / y.H0.y of the last pair. With --gn GN.json (cal_gn.py),
H0 is half the inverse of its H (cal_gn.py's H is half the Hessian of J)
for the constants it has, and for the others (BETADU<k>) half the variance
of ln BETAMAX in it (as well determined as BETAMAX alone), or --h0-d;
without it, H0 = SIGMA_P^2 / 2 (the inverse Hessian of the prior). The trial
point is x + alpha p, alpha = 1 limited so that no component moves by more
than MAX_STEP; it is accepted when J(trial) <= J(x) + C1 alpha g.p
(Armijo), else alpha is cut (the minimum of the quadratic through J(x),
g.p and J(trial), kept in [0.1, 0.5] alpha) and the trial run again: a
rejected trial costs the value runs of its windows, an accepted one the
adjoint runs too. Parameters not controlled stay at their x of X.json (BJGAM
held), BETADU<k> not controlled at 0 (the one at dU/dt = 0). The loop stops
when an accepted step lowers J by less than TOL (relative) and moves no
component by more than XTOL (J is flat along the weakly determined d_k, which
a test on J alone would leave short of the minimum), not before MIN_ITER
accepted steps (the pairs learn the curvature along the d_k, small in the
first steps from an H0 as tight as BETAMAX), after MAX_ITER accepted
steps, or after MAX_BACK cuts of one step (the line search failed).

usage:
    python scripts/cal_lbfgs.py init STATE.json X.json --names A+B+.. --windows W1+W2+..
        [--gn GN.json] [--h0-d H] [--sigma-p 0.25] [--max-step 0.3] [--m 5] [--c1 1e-4]
        [--tol 0.003] [--xtol 0.02] [--min-iter 3] [--max-iter 6] [--max-back 3] [--p0 1.57] [--knots -1.2/-0.6/0/0.6/1.2]
    python scripts/cal_lbfgs.py observe STATE.json [--j W:VAL.npz:SCREEN.npz:D ...] [--grad W:COT_DIR ...]
    python scripts/cal_lbfgs.py export STATE.json [OUT]
    python scripts/cal_lbfgs.py show STATE.json
init starts at the point of X.json ({"names", "x"}; a name missing: 0); the
first point needs its value and its gradient (observe with --j and --grad,
in one call or two). Then each trial needs --j of every window, and once
accepted --grad. export prints the variables of the pending point for
scripts/hpx_window_hpc.slurm and hpx_adjwin_hpc.slurm (BETAMAX absolute,
FSDSC2, FNLPROP, FBJGAM factors of p0, BETADU=KNOTS:COEFS with / between the
values), 6 decimals, the point of the state being that of the rounded values.
"""
import json
import os
import re
import sys

import numpy as np

CONST = ("BETAMAX", "SDSC2", "NLPROP", "BJGAM")


def opts_of(a, spec):
    """Remove the options of SPEC (name: default) from A, those of a list
    (default []) taken as many times as they come."""
    out = {k: (list(v) if isinstance(v, list) else v) for k, v in spec.items()}
    i = 0
    while i < len(a):
        if a[i] in spec:
            if isinstance(spec[a[i]], list):
                out[a[i]].append(a[i + 1])
            else:
                out[a[i]] = a[i + 1]
            del a[i:i + 2]
        else:
            i += 1
    return out


def rho(z, delta):
    az = np.abs(z)
    return np.where(az <= delta, z * z, 2 * delta * az - delta * delta) if delta > 0 else z * z


def window_cost(val, screen=None, md=0.0):
    """J of the value run of a window over the rows kept by the screen (and
    over all the rows): the eval npz VAL, the screen the tangents of SCREEN
    with threshold MD (cal_obs.screen_keep)."""
    e = np.load(val)
    sa, sb, st = e["sigma"]
    if "s_bhs" in e:
        sb, st = e["s_bhs"], e["s_btm"]
    delta = float(e["huber"]) if "huber" in e else 0.0
    keep = None
    if screen:
        s = np.load(screen)
        names = [str(n) for n in s["names"]]
        keep = {k: np.all([np.abs(s["d_%s_%s" % (k, n)]) <= md for n in names], axis=0) for k in ("alt", "bhs", "btm")}
    j, jall, n, nall = 0.0, 0.0, 0, 0
    for k, sk in (("alt", sa), ("bhs", sb), ("btm", st)):
        r = e["r_" + k]
        if r.size == 0:
            continue
        if not np.isfinite(r).all():
            sys.exit("%s: undefined residuals of %s" % (val, k))
        v = rho(r / sk, delta)
        jall += float(v.sum())
        nall += r.size
        if keep is not None:
            if keep[k].size != r.size:
                sys.exit("the screen %s has %d rows of %s against %d in %s" % (screen, keep[k].size, k, r.size, val))
            v = v[keep[k]]
        j += float(v.sum())
        n += v.size
    return {"J": j, "J_all": jall, "n": n, "n_all": nall, "huber": delta}


def window_grad(cot):
    """The gradient of the window: the last JSON line of COT/part0.log."""
    p = os.path.join(cot, "part0.log") if os.path.isdir(cot) else cot
    for line in reversed(open(p).read().splitlines()):
        if line.startswith("{"):
            return json.loads(line)
    sys.exit("%s: no gradient line" % p)


def h0_base(names, sp, gn=None, h0d=None):
    """The base of the inverse Hessian (see the module doc)."""
    n = len(names)
    H0 = np.eye(n) * sp ** 2 / 2
    if gn:
        g = json.load(open(gn))
        gnames = list(g["names"])
        C = np.linalg.inv(np.array(g["H"]))
        idx = [(i, gnames.index(nm)) for i, nm in enumerate(names) if nm in gnames]
        for i, a in idx:
            for j, b in idx:
                H0[i, j] = C[a, b] / 2
        if h0d is None and "BETAMAX" in gnames:
            h0d = C[gnames.index("BETAMAX"), gnames.index("BETAMAX")] / 2
        for i, nm in enumerate(names):
            if nm not in gnames and h0d is not None:
                H0[i, :] = 0.0
                H0[:, i] = 0.0
                H0[i, i] = h0d
    elif h0d is not None:
        for i, nm in enumerate(names):
            if nm.startswith("BETADU"):
                H0[i, i] = h0d
    return H0


def direction(g, pairs, H0):
    """-H g by the two-loop recursion over the pairs (oldest first)."""
    q = g.copy()
    keep = []
    for s, y in reversed(pairs):
        r = 1.0 / (y @ s)
        a = r * (s @ q)
        q -= a * y
        keep.append((r, a, s, y))
    gam = 1.0
    if pairs:
        s, y = pairs[-1]
        gam = (s @ y) / (y @ H0 @ y)
    r_ = gam * (H0 @ q)
    for r, a, s, y in reversed(keep):
        b = r * (y @ r_)
        r_ += s * (a - b)
    return -r_


def values(st, x):
    """The variables of the runs at X (dict name -> string, 6 decimals) and
    the x of those rounded values."""
    xa = dict(st["fixed"])
    xa.update(zip(st["names"], x))
    out = {"BETAMAX": "%.6f" % (st["p0"] * np.exp(xa.get("BETAMAX", 0.0)))}
    for nm in ("SDSC2", "NLPROP", "BJGAM"):
        out["F" + nm] = "%.6f" % np.exp(xa.get(nm, 0.0))
    kn = st["knots"].split("/")
    bd = [k for k in xa if k.startswith("BETADU")]
    if bd:
        if max(int(k[6:]) for k in bd) >= len(kn):
            sys.exit("BETADU beyond the %d knots %s" % (len(kn), st["knots"]))
        out["BETADU"] = "%s:%s" % ("/".join(kn), "/".join("%.6f" % xa.get("BETADU%d" % k, 0.0) for k in range(len(kn))))
    xr = []
    for nm in st["names"]:
        if nm == "BETAMAX":
            xr.append(float(np.log(float(out["BETAMAX"]) / st["p0"])))
        elif nm in CONST:
            xr.append(float(np.log(float(out["F" + nm]))))
        else:
            k = int(nm[6:])
            xr.append(float(out["BETADU"].split(":")[1].split("/")[k]))
    return out, np.array(xr)


def trial(st, alpha=None):
    """The trial point from the current one along the L-BFGS direction (or
    the cut ALPHA of the pending trial)."""
    x, g = np.array(st["x"]), np.array(st["g"])
    if alpha is None:
        H0 = np.array(st["H0"])
        pairs = [(np.array(p["s"]), np.array(p["y"])) for p in st["pairs"]]
        p = direction(g, pairs, H0)
        if g @ p >= 0:
            print("not a descent direction (g.p %.3e): the pairs are dropped" % (g @ p))
            st["pairs"] = []
            p = -H0 @ g
        alpha = min(1.0, st["max_step"] / max(np.abs(p).max(), 1e-300))
        back = 0
    else:
        p = np.array(st["pending"]["p"])
        back = st["pending"]["back"] + 1
    _, xt = values(st, x + alpha * p)
    st["pending"] = {"kind": "trial", "x": xt.tolist(), "p": p.tolist(), "alpha": alpha, "gp": float(g @ p),
                     "back": back, "windows": {}}
    print("trial %d.%d: alpha %.4g, g.p %.4e, predicted dJ (linear) %.4e; step %s" % (
        st["iter"] + 1, back, alpha, g @ p, alpha * (g @ p),
        " ".join("%s %+.5f" % (nm, d) for nm, d in zip(st["names"], xt - x))))


def total(st, pend):
    """J and its gradient at the pending point once every window is in."""
    ws = st["windows"]
    have_j = all(w in pend["windows"] and "J" in pend["windows"][w] for w in ws)
    have_g = all(w in pend["windows"] and "g" in pend["windows"][w] for w in ws)
    x = np.array(pend["x"])
    sp = st["sigma_p"]
    J = g = None
    if have_j:
        jd = sum(pend["windows"][w]["J"] for w in ws)
        J = jd + float(np.sum((x / sp) ** 2))
        pend["J_data"], pend["J"] = jd, J
        pend["J_all"] = sum(pend["windows"][w]["J_all"] for w in ws)
    if have_g:
        g = sum(np.array(pend["windows"][w]["g"]) for w in ws) + 2 * x / sp ** 2
        pend["g"] = g.tolist()
    return J, g


def take(st, pend, J, g):
    """The pending point becomes the current one, with the pair of the step."""
    if st["x"] is not None and st["g"] is not None:
        s = np.array(pend["x"]) - np.array(st["x"])
        y = g - np.array(st["g"])
        if s @ y > 1e-12 * np.linalg.norm(s) * np.linalg.norm(y):
            st["pairs"] = (st["pairs"] + [{"s": s.tolist(), "y": y.tolist()}])[-st["m"]:]
        else:
            print("pair left out: s.y %.3e <= 0" % (s @ y))
    old = st["J"]
    move = float(np.abs(np.array(pend["x"]) - np.array(st["x"])).max()) if st["x"] is not None else 0.0
    st["x"], st["J"], st["g"] = pend["x"], J, g.tolist()
    st["J_data"], st["J_all"] = pend["J_data"], pend["J_all"]
    st["history"].append(dict({k: pend.get(k) for k in ("x", "alpha", "back", "J", "J_data", "J_all", "g", "windows")},
                              kind="start" if pend["kind"] == "start" else "step", accepted=True))
    if pend["kind"] != "start":
        st["iter"] += 1
        dec = (old - J) / old
        print("step %d accepted: J %.6e -> %.6e (%.3f %%), largest move %.4f" % (st["iter"], old, J, -100 * dec, move))
        if dec < st["tol"] and move < st["xtol"] and st["iter"] >= st["min_iter"]:
            st["status"] = "converged (the step lowered J by %.3g %% < %.3g %% and moved x by %.3g < %.3g)" % (
                100 * dec, 100 * st["tol"], move, st["xtol"])
        elif st["iter"] >= st["max_iter"]:
            st["status"] = "done (%d steps)" % st["iter"]
    if st["status"] == "running":
        trial(st)
    else:
        st["pending"] = None
        print("stop: " + st["status"])


def observe(st, a):
    o = opts_of(a, {"--j": [], "--grad": []})
    pend = st.get("pending")
    if not pend:
        sys.exit("nothing pending (%s)" % st["status"])
    for item in o["--j"]:
        # W:VAL.npz[:SCREEN.npz:D]
        w, rest = item.split(":", 1)
        if w not in st["windows"]:
            sys.exit("window %s not in %s" % (w, st["windows"]))
        md = 0.0
        head, _, tail = rest.rpartition(":")
        if head and re.fullmatch(r"[0-9.eE+-]+", tail):
            rest, md = head, float(tail)
        val, sep, scr = rest.partition(".npz:")
        c = window_cost(val + ".npz" if sep else val, scr or None, md)
        pend["windows"].setdefault(w, {}).update(c)
        print("%s: J %.6e over %d rows (all %d rows: %.6e)" % (w, c["J"], c["n"], c["n_all"], c["J_all"]))
    for item in o["--grad"]:
        w, d = item.split(":", 1)
        if w not in st["windows"]:
            sys.exit("window %s not in %s" % (w, st["windows"]))
        js = window_grad(d)
        missing = [nm for nm in st["names"] if nm not in js]
        if missing:
            sys.exit("%s: no %s in the gradient of %s" % (d, missing, w))
        pend["windows"].setdefault(w, {})["g"] = [float(js[nm]) for nm in st["names"]]
        print("%s: gradient %s" % (w, " ".join("%s %+.4e" % (nm, js[nm]) for nm in st["names"])))
    J, g = total(st, pend)
    if pend["kind"] == "start":
        if J is not None and g is not None:
            print("start: J %.6e (data %.6e, all rows %.6e)" % (J, pend["J_data"], pend["J_all"]))
            take(st, pend, J, g)
    elif pend["kind"] == "trial" and J is not None:
        J0, ok = st["J"], J <= st["J"] + st["c1"] * pend["alpha"] * pend["gp"]
        print("trial %d.%d: J %.6e against %.6e (Armijo bound %.6e): %s" % (
            st["iter"] + 1, pend["back"], J, J0, J0 + st["c1"] * pend["alpha"] * pend["gp"], "accepted" if ok else "rejected"))
        if ok:
            pend["kind"] = "accepted"
            if g is not None:
                take(st, pend, J, g)
            else:
                print("the adjoint of the windows at the trial point next (observe --grad)")
        else:
            st["history"].append(dict({k: pend.get(k) for k in ("x", "alpha", "back", "J", "J_data", "J_all", "windows")},
                                      kind="trial", accepted=False))
            if pend["back"] + 1 > st["max_back"]:
                st["status"] = "failed (the line search cut the step %d times)" % (pend["back"] + 1)
                st["pending"] = None
                print("stop: " + st["status"])
            else:
                al, gp = pend["alpha"], pend["gp"]
                den = 2 * (J - J0 - gp * al)
                aq = -gp * al * al / den if den > 0 else 0.5 * al
                trial(st, min(max(aq, 0.1 * al), 0.5 * al))
    elif pend["kind"] == "accepted" and g is not None:
        take(st, pend, pend["J"], g)


def init(path, a):
    o = opts_of(a, {"--names": "", "--windows": "", "--gn": "", "--h0-d": "", "--sigma-p": "0.25", "--max-step": "0.3",
                    "--m": "5", "--c1": "1e-4", "--tol": "0.003", "--xtol": "0.02", "--min-iter": "3", "--max-iter": "6", "--max-back": "3", "--p0": "1.57",
                    "--knots": "-1.2/-0.6/0/0.6/1.2"})
    if not o["--names"] or not o["--windows"] or not a:
        sys.exit(__doc__)
    names = o["--names"].split("+")
    bad = [nm for nm in names if nm not in CONST and not re.fullmatch(r"BETADU\d+", nm)]
    if bad:
        sys.exit("unknown parameters %s" % bad)
    try:
        xs = json.load(open(a[0]))
        x0 = dict(zip(xs["names"], xs["x"]))
    except FileNotFoundError:
        x0 = {}
    sp = float(o["--sigma-p"])
    H0 = h0_base(names, sp, o["--gn"] or None, float(o["--h0-d"]) if o["--h0-d"] else None)
    st = {"names": names, "windows": o["--windows"].split("+"), "fixed": {k: v for k, v in x0.items() if k not in names},
          "p0": float(o["--p0"]), "knots": o["--knots"], "sigma_p": sp, "max_step": float(o["--max-step"]),
          "m": int(o["--m"]), "c1": float(o["--c1"]), "tol": float(o["--tol"]), "xtol": float(o["--xtol"]), "min_iter": int(o["--min-iter"]), "max_iter": int(o["--max-iter"]),
          "max_back": int(o["--max-back"]), "H0": H0.tolist(), "gn": o["--gn"], "x0_from": a[0],
          "x": None, "J": None, "g": None, "pairs": [], "iter": 0, "status": "running", "history": []}
    _, xr = values(st, np.array([x0.get(nm, 0.0) for nm in names]))
    st["pending"] = {"kind": "start", "x": xr.tolist(), "windows": {}}
    json.dump(st, open(path, "w"), indent=1)
    print("H0 (sd %s)" % " ".join("%s %.4g" % (nm, np.sqrt(2 * H0[i, i])) for i, nm in enumerate(names)))
    print("start at %s; held %s" % (" ".join("%s %+.5f" % (nm, v) for nm, v in zip(names, xr)), st["fixed"]))


def show(st):
    print("%s; %d steps, %d pairs; windows %s" % (st["status"], st["iter"], len(st["pairs"]), "+".join(st["windows"])))
    for h in st["history"]:
        print("%-8s %s alpha %-8s J %.6e (data %.6e, all rows %.6e) x %s" % (
            h["kind"], "accepted" if h["accepted"] else "rejected", "%.4g" % h["alpha"] if h.get("alpha") else "-", h["J"],
            h["J_data"], h["J_all"], " ".join("%+.5f" % v for v in h["x"])))
    if st.get("pending"):
        p = st["pending"]
        print("pending %s at %s; windows in: %s" % (p["kind"], " ".join("%+.5f" % v for v in p["x"]),
                                                    {w: sorted(v) for w, v in p["windows"].items()}))


def main():
    a = sys.argv[1:]
    if len(a) < 2 or a[0] not in ("init", "observe", "export", "show"):
        sys.exit(__doc__)
    cmd, path = a[0], a[1]
    a = a[2:]
    if cmd == "init":
        init(path, a)
        return
    st = json.load(open(path))
    if cmd == "show":
        show(st)
        return
    if cmd == "export":
        if not st.get("pending"):
            sys.exit("nothing pending (%s)" % st["status"])
        v, _ = values(st, np.array(st["pending"]["x"]))
        line = ",".join("%s=%s" % kv for kv in v.items())
        if a:
            open(a[0], "w").write(line + "\n")
        print(line)
        return
    observe(st, a)
    json.dump(st, open(path, "w"), indent=1)


if __name__ == "__main__":
    main()

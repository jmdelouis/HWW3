"""One Gauss-Newton (Levenberg-Marquardt) step of the calibration of the
GPU model (docs/differentiable.md, section 9.5).

EVAL.npz (cal_obs.py eval --npz) holds the residuals r of the observations
at the current parameters and their derivatives along the tangents of
ln p, one per parameter. With x = ln p - ln p0, the cost is
    J(x) = sum (r / sigma)^2 + sum (x / SIGMA_P)^2
and the step solves (H + L diag H) dx = -g with H = A^T A + I / SIGMA_P^2,
g = A^T r + x / SIGMA_P^2, A the derivatives of r / sigma; each component
of dx is limited to MAX_STEP. H^-1 is the posterior covariance of ln p for
Gaussian independent errors of the given sigmas; since the errors of
neighbouring altimeter blocks and buoy hours are correlated, it is also
given scaled by the reduced chi-square J_data / (N - n). If EVAL.npz holds a
Huber threshold (third cost, cal_obs.py), the data term is
sum rho(r / sigma) with rho(z) = z^2 for |z| <= delta and 2 delta |z| -
delta^2 beyond, and the step is that of iteratively reweighted least
squares: H = A^T W A + I / SIGMA_P^2, g = A^T W r + x / SIGMA_P^2 with the
weights W = min(1, delta / |r / sigma|) at the current residuals.

With --max-deriv D, the observations whose derivative along any controlled
parameter exceeds D (metres for H_s, seconds for T_m02, per unit of ln p)
are left out of the step: the tangent of the model grows by orders of
magnitude where the source step amplifies it (young wind seas under swell,
docs/wave_results.md), and those few rows would otherwise make the whole
of A^T A. The tangents stay exact; the cost of the value runs, which
accepts or refuses the step, keeps every observation. J_data is given over
all the residuals and over the kept ones; the step and the predicted cost
use the kept ones.

BETAMAX(U): the coefficients BETAU0, BETAU1, .. of ln BETAMAX on the knots
of the wind speed (hww3-prop --betau) are already logarithms, x = c_k, and
their tangents are for a change of 1 of c_k; with --smooth S the prior adds
the second differences of consecutive coefficients,
sum_k ((c_{k-1} - 2 c_k + c_{k+1}) / S)^2, to keep the curve smooth. The same
holds for the coefficients BETADU0, BETADU1, .. of BETAMAX(dU/dt) (hww3-prop
--betadu), a curve of its own; a coefficient left out between controlled
ones (the one held at 0 at dU/dt = 0, which BETAMAX would otherwise
duplicate, the hat functions adding up to 1) enters the differences as 0.
A parameter missing from X.json starts at x = 0.

usage:
    python scripts/cal_gn.py EVAL.npz X.json OUT.json [--lambda L] [--sigma-p S] [--max-step M] [--names A+B+C] [--smooth S]
        [--max-deriv D]
With --names only those parameters are controlled (the others stay at p0:
BJGAM was frozen at 0.73 after the first step).
X.json: {"names": [...], "x": [...]} (missing: x = 0); OUT.json gets the
step, the new x and factors exp(x), the predicted cost, H, the covariance
and the correlations.
"""
import json
import sys

import numpy as np


def prior(names, sp, smooth=0.0):
    """Inverse prior covariance: I / SP^2, plus the second differences of the
    coefficients of each curve (BETAU<k>, BETADU<k>) over SMOOTH^2, a
    coefficient missing between two controlled ones counting as 0."""
    P = np.eye(len(names)) / sp ** 2
    if smooth <= 0:
        return P
    for pre in ("BETAU", "BETADU"):
        col = {int(n[len(pre):]): i for i, n in enumerate(names) if n.startswith(pre) and n[len(pre):].isdigit()}
        if not col:
            continue
        ks = range(min(col), max(col) + 1)
        if len(ks) < 3:
            continue
        D = np.zeros((len(ks) - 2, len(names)))
        for r, k in enumerate(list(ks)[:-2]):
            for j, w in ((k, 1.0), (k + 1, -2.0), (k + 2, 1.0)):
                if j in col:
                    D[r, col[j]] = w
        P = P + D.T @ D / smooth ** 2
    return P


def main():
    a = sys.argv[1:]
    opts = {"--lambda": "0", "--sigma-p": "0.25", "--max-step": "0.3", "--names": "", "--smooth": "0", "--max-deriv": "0"}
    for k in list(opts):
        if k in a:
            i = a.index(k)
            opts[k] = a[i + 1]
            del a[i:i + 2]
    lam, sp, mx = float(opts["--lambda"]), float(opts["--sigma-p"]), float(opts["--max-step"])
    e = np.load(a[0])
    names = [str(n) for n in e["names"]]
    if opts["--names"]:
        sub = opts["--names"].split("+")
        missing = [n for n in sub if n not in names]
        if missing:
            sys.exit("no tangent for %s in %s" % (missing, a[0]))
        names = sub
    try:
        xs = json.load(open(a[1]))
        x0 = dict(zip(xs["names"], xs["x"]))
        x = np.array([x0.get(n, 0.0) for n in names])
    except FileNotFoundError:
        x = np.zeros(len(names))
    sa, sb, st = e["sigma"]
    if "s_bhs" in e:
        # observation errors per buoy hour (representativeness)
        sb, st = e["s_bhs"], e["s_btm"]
    r = np.concatenate([e["r_alt"] / sa, e["r_bhs"] / sb, e["r_btm"] / st])
    A = np.stack([np.concatenate([e["d_alt_" + n] / sa, e["d_bhs_" + n] / sb, e["d_btm_" + n] / st]) for n in names], 1)
    P = prior(names, sp, float(opts["--smooth"]))
    delta = float(e["huber"]) if "huber" in e else 0.0
    if delta > 0:
        def rho(z):
            az = np.abs(z)
            return np.where(az <= delta, z * z, 2 * delta * az - delta * delta)
    else:
        def rho(z):
            return z * z
    jd_all, n_all = float(np.sum(rho(r))), len(r)
    md = float(opts["--max-deriv"])
    kind = np.concatenate([np.zeros(len(e["r_alt"]), int), np.ones(len(e["r_bhs"]), int), np.full(len(e["r_btm"]), 2)])
    keep = np.ones(n_all, bool)
    if md > 0:
        raw = np.stack([np.concatenate([e["d_alt_" + n], e["d_bhs_" + n], e["d_btm_" + n]]) for n in names], 1)
        keep = (np.abs(raw) <= md).all(1)
        r, A = r[keep], A[keep]
    left = {k: int(((kind == i) & ~keep).sum()) for i, k in enumerate(("alt", "bhs", "btm"))}
    if md > 0:
        print("left out of the step (a derivative above %g m or s per unit of ln p): %d altimeter blocks of %d, %d buoy H_s hours of %d, "
              "%d T_m02 hours of %d; J_data %.6e over all the residuals" % (md, left["alt"], int((kind == 0).sum()), left["bhs"],
                                                                             int((kind == 1).sum()), left["btm"], int((kind == 2).sum()), jd_all))
    wt = np.minimum(1.0, delta / np.maximum(np.abs(r), 1e-12)) if delta > 0 else np.ones(len(r))
    H = A.T @ (wt[:, None] * A) + P
    g = A.T @ (wt * r) + P @ x
    jd, jp = float(np.sum(rho(r))), float(x @ P @ x)
    dx = -np.linalg.solve(H + lam * np.diag(np.diag(H)), g)
    scale = min(1.0, mx / np.abs(dx).max()) if np.abs(dx).max() > 0 else 1.0
    dx *= scale
    xn = x + dx
    rp = r + A @ dx
    jpred = float(np.sum(rho(rp)) + xn @ P @ xn)
    C = np.linalg.inv(H)
    n = len(r)
    chi = jd / max(n - len(names), 1)
    sd = np.sqrt(np.diag(C))
    corr = C / np.outer(sd, sd)
    out = {"names": names, "x": x.tolist(), "J": jd + jp, "J_data": jd, "J_prior": jp, "n_obs": n,
           "max_deriv": md, "left_out": left, "J_data_all": jd_all, "n_obs_all": n_all,
           "lambda": lam, "sigma_p": sp, "smooth": float(opts["--smooth"]), "max_step": mx, "step_scale": scale, "huber": delta,
           "share_beyond_huber": float(np.mean(np.abs(r) > delta)) if delta > 0 else 0.0,
           "dx": dx.tolist(), "x_new": xn.tolist(), "factor_new": np.exp(xn).tolist(), "J_pred": jpred,
           "gradient": g.tolist(), "H": H.tolist(), "cov": C.tolist(), "sd_ln": sd.tolist(),
           "reduced_chi2": chi, "sd_ln_scaled": (sd * np.sqrt(chi)).tolist(), "corr": corr.tolist()}
    json.dump(out, open(a[2], "w"), indent=1)
    print("J %.6e (data %.6e, prior %.3e) over %d residuals%s" % (jd + jp, jd, jp, n,
          ", Huber delta %.2f (%.1f %% beyond)" % (delta, 100 * np.mean(np.abs(r) > delta)) if delta > 0 else ""))
    for i, nm in enumerate(names):
        print("%-8s x %+.5f  grad %+.4e  dx %+.5f  -> factor %.5f  (sd %.4f, scaled %.4f)"
              % (nm, x[i], g[i], dx[i], np.exp(xn[i]), sd[i], sd[i] * np.sqrt(chi)))
    print("predicted J %.6e (%.3e relative change); step scale %.3f" % (jpred, jpred / (jd + jp) - 1, scale))
    print("correlations:\n" + "\n".join("  " + " ".join("%+.3f" % v for v in row) for row in corr))


if __name__ == "__main__":
    main()

#!/bin/bash
# A Gauss-Newton step of the calibration on the global HEALPix grid: the
# windows W of the iteration I (eval.json and eval.npz of their tangents, from
# scripts/hpx_window_hpc.slurm) merged, their cost, the screened steps from the
# point X (cal_gn.py; X.json missing: x = 0, the step from p0) for D = 3, 5,
# 10, 20 (scripts/cal_screen.py), then the parameters of the step of D
# (default 10) as the variables of scripts/hpx_window_hpc.slurm in
# I/step_mdD.export (BETAMAX absolute, from P0 the BETAMAX of the parameter
# file of the grid, default 1.57; FSDSC2, FNLPROP, FBJGAM factors of p0).
# GNOPT: options of cal_gn.py for every D (for instance --names A+B+C,
# --smooth S). With tangents BETADU<k> (BETAMAX(dU/dt)), the export gets
# BETADU=KNOTS:COEFS for hww3-prop --betadu (/ between the values), the knots
# BDU_KNOTS (default -1.2/-0.6/0/0.6/1.2) and the coefficients d_k = x of the
# step, 0 for those not controlled (the one held at dU/dt = 0). A parameter
# left out of the step (--names) keeps its value of X (x of X.json, 0 when
# X.json or the name is missing).
#   I=cal/hpx/it0 bash scripts/hpx_gn_step.sh [D]
# Run from the work directory (default /scratch/jmdeloui/HWW3, env S) on the
# login node; the scripts are those of S/scripts (env SC).
S=${S:-/scratch/jmdeloui/HWW3}
cd $S || exit 1
I=${I:-cal/hpx/it0}
SC=${SC:-scripts}
P=${PY:-pyenv/bin/python}
D=${1:-10}
W=${W:-20190101 20190109 20190117 20190125}
X=${X:-$I/none.json}
P0=${P0:-1.57}
for w in $W; do
  [ -f $I/$w/eval.npz ] || { echo "no $I/$w/eval.npz yet"; exit 1; }
  echo "$w: tangents $(ls -d $I/$w/tl_*/ | sed 's|/$||; s|.*/tl_||' | tr '\n' ' ')"
done
nice -n 10 $P $SC/cal_iri.py cost $(for w in $W; do echo $I/$w/eval.json; done) || exit 1
nice -n 10 $P $SC/cal_iri.py merge $I/merged.npz $(for w in $W; do echo $I/$w/eval.npz; done) || exit 1
nice -n 10 $P $SC/cal_screen.py $I/merged.npz $I $X ${GNOPT:+--gn "$GNOPT"} || exit 1
nice -n 10 $P - $I/gn_md$D.json $I/step_md$D.export $P0 "${BDU_KNOTS:--1.2/-0.6/0/0.6/1.2}" $X <<'PY'
import json, math, sys
g = json.load(open(sys.argv[1]))
try:
    x0 = json.load(open(sys.argv[5]))
    xall = dict(zip(x0["names"], x0["x"]))
except FileNotFoundError:
    xall = {}
held = sorted(n for n in xall if n not in g["names"])
xall.update(zip(g["names"], g["x_new"]))
f = {n: math.exp(x) for n, x in xall.items()}
p0 = float(sys.argv[3])
for n, x, sd in zip(g["names"], g["x_new"], g["sd_ln"]):
    if n.startswith("BETADU"):
        print("%-8s d %+.5f (sd %.4f)" % (n, x, sd))
        continue
    print("%-8s ln p %+.5f (sd %.4f) -> factor of p0 %.5f%s" % (n, x, sd, math.exp(x), "  (BETAMAX %.5f)" % (p0 * math.exp(x)) if n == "BETAMAX" else ""))
print("J_data kept %.1f -> predicted %.1f (%.1f %%), all rows %.1f; step scale %.3f; left out %s" % (
    g["J_data"], g["J_pred"], 100 * (g["J_pred"] / g["J"] - 1), g["J_data_all"], g["step_scale"], g["left_out"]))
print("correlations " + " | ".join(" ".join("%+.2f" % v for v in r) for r in g["corr"]))
if held:
    print("held at X: " + ", ".join("%s x %+.5f" % (n, xall[n]) for n in held))
v = ["BETAMAX=%.5f" % (p0 * f.get("BETAMAX", 1.0))] + ["F%s=%.5f" % (n, f.get(n, 1.0)) for n in ("SDSC2", "NLPROP", "BJGAM")]
xd = {int(n[6:]): x for n, x in xall.items() if n.startswith("BETADU")}
if xd:
    kn = sys.argv[4].split("/")
    if max(xd) >= len(kn):
        sys.exit("BETADU%d beyond the %d knots %s" % (max(xd), len(kn), sys.argv[4]))
    v.append("BETADU=%s:%s" % ("/".join(kn), "/".join("%.5f" % xd.get(k, 0.0) for k in range(len(kn)))))
open(sys.argv[2], "w").write(",".join(v) + "\n")
print("export of the step: " + ",".join(v) + "  (" + sys.argv[2] + ")")
PY

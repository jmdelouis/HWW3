#!/bin/bash
#SBATCH -J hww3_gqmloop
#SBATCH -p gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH -t 01:20:00
#SBATCH -o /scratch/jmdeloui/HWW3/logs/gqmloop_%j.log
# The loop 2 of the GQM (hww3-prop --gqm-alg, the default) in the coupled IRI
# run, with the build BIN:
#   1. the default run (DIA) unchanged: scripts/iri_speed_gpu_hpc.slurm (byte
#      for byte against REF, f32 and f64);
#   2. HOURS hours from the restarts of 06h with the namelists of NMLS
#      (GQMDIA = 2, then GQMDIA = 1), the loops 2 and 0: the time of the
#      steps, H_s of one against the other, non-finite values;
#   3. hww3-src check-gpu on the nodes of HARN repeated REPL times with the
#      parameters LOW (GQMDIA = 1 with low thresholds) and the three loops.
S=/scratch/jmdeloui/HWW3
A=$S/struct/agent_uq
BIN=${BIN:-$S/target_gqmcpu/release}
HARN=${HARN:-$S/m2/harness/src_8jan_full.bin}
NMLDIR=${NMLDIR:-$S/src_gqm/nml}
NMLS=${NMLS:-"colleague colleague_gqmdia1"}
LOW=${LOW:-$S/snltime/params_9430771/colleague_gqmdia1_low.params}
HOURS=${HOURS:-1}
REPL=${REPL:-55}
SCR=${SCR:-$S/src_gqm/scripts}
O=$S/src_gqm/runs/gqmloop_$SLURM_JOB_ID
source /etc/profile.d/modules.sh
module load cuda/13.0.0
export CUDA_PATH=$(dirname $(dirname $(which nvcc)))
export RAYON_NUM_THREADS=$SLURM_CPUS_PER_TASK
mkdir -p $O
bad=0
echo "== 1. default results, $BIN"
BIN=$BIN VARIANTS="" HOURS=2 bash $SCR/iri_speed_gpu_hpc.slurm || bad=1
echo "== 2. coupled IRI run, $HOURS h"
RST=$A/runs/mchain_4715277/rst_06
for n in $NMLS; do
  N=$NMLDIR/$n.nml
  [ -f $N ] || { echo "FAIL: no $N"; exit 1; }
  C=$O/$n.json
  echo '{"grids": [' > $C
  sep=""
  for g in IRIGLOB-7M ARC-15KM ANTARC-15KM; do
    $BIN/hww3-src build-params $A/grids/${g}_uq $N $O/${n}_$g.params > /dev/null || exit 1
    F="\"wind\": \"$A/forcing/wind_$g.ww3\", \"current\": \"$A/forcing/current_$g.ww3\""
    [ -f $A/forcing/ice_$g.ww3 ] && F="$F, \"ice\": \"$A/forcing/ice_$g.ww3\""
    echo "$sep{\"name\": \"$g\", \"dir\": \"$A/grids/${g}_uq\", \"restart\": \"$RST/restart_$g.ww3\", $F, \"sources\": \"$O/${n}_$g.params\", \"ice_ref\": \"$N\"}" >> $C
    sep=","
  done
  echo "], \"restart_struct\": true, \"scrip\": [\"$A/scrip/002_001\", \"$A/scrip/003_001\"]}" >> $C
  for a in 2 0; do
    echo "-- $n, loop $a"
    t0=$(date +%s)
    $BIN/hww3-prop multi $C --hours $HOURS --wcor 21:0.6 --gqm-alg $a --out $O/${n}_$a > $O/${n}_$a.log 2>&1 || { echo "FAIL: run"; tail -5 $O/${n}_$a.log; bad=1; }
    tail -3 $O/${n}_$a.log | cut -c1-300
    echo "   $(( $(date +%s) - t0 )) s with the set-up"
  done
  $S/pyenv/bin/python - $O/${n}_2 $O/${n}_0 <<'P' || bad=1
import sys, os, numpy as np
a, b = sys.argv[1:3]
n = 0
ok = True
for g in sorted(d for d in os.listdir(a) if os.path.isdir(os.path.join(a, d))):
    for f in sorted(os.listdir(os.path.join(a, g))):
        if not f.startswith("hs_"):
            continue
        x = np.fromfile(os.path.join(a, g, f), "<f4").astype(np.float64)
        y = np.fromfile(os.path.join(b, g, f), "<f4").astype(np.float64)
        m = (x != -999.0) & (y != -999.0)
        d = x[m] - y[m]
        fin = bool(np.isfinite(x[m]).all() and np.isfinite(y[m]).all())
        ok &= fin and bool(((x == -999.0) == (y == -999.0)).all())
        n += 1
        print(f"  {g} {f}: finite {fin}, mean H_s {x[m].mean():.4f} m, loop 2 - loop 0: mean {d.mean():.2e} m, "
              f"rms {np.sqrt((d * d).mean()):.2e} m, max |.| {np.abs(d).max():.2e} m, above 1 cm at {(np.abs(d) > 0.01).sum()} of {m.sum()} points")
if not n:
    print("FAIL: no hs_ file")
sys.exit(0 if ok and n else 1)
P
done
echo "== 3. low thresholds, each node $REPL times"
if [ -f $LOW ]; then
  for a in 0 1 2; do
    echo "-- loop $a"
    $BIN/hww3-src check-gpu $HARN --replicate $REPL --params $LOW --gqm-alg $a 2>&1 | grep -v ww3 | cut -c1-220 || bad=1
  done
else
  echo "FAIL: no $LOW"; bad=1
fi
echo "== end, failures: $bad"
exit $bad
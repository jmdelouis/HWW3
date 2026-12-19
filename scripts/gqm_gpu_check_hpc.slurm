#!/bin/bash
#SBATCH -J hww3_gqmchk
#SBATCH -p gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH -t 01:20:00
#SBATCH -o /scratch/jmdeloui/HWW3/struct/agent_uq/logs/gqmchk_%j.log
# GPU checks of the GQM (&SNL1 IQTYPE <= 0) and of TAUWBUG = 0 in the
# source kernel (hww3_wave::srce), with the build BIN (default
# target_gqm/release) and the build BASE without them (default
# target_gqm_base/release):
#   1. the default results unchanged: scripts/iri_speed_gpu_hpc.slurm with
#      BIN (the default IRI run against REF byte for byte, f32 and f64, and
#      --dia-unit-dn);
#   2. hww3-src check-gpu on the first NODES nodes of the harness HARN with
#      its own parameters (BIN and BASE, which print the same numbers), then
#      with TAUWBUG = 0, the GQM of NML, and both (hww3-src params --gqm
#      --tauwbug): the spectrum after the step of the GPU kernel against
#      the CPU W3SRCE (hww3_wave::sources::srce) in f64 and f32;
#   3. the coupled IRI run of HOURS hours with the namelists NML (GQM and
#      TAUWBUG = 0 for the source terms and the ice) from the restarts of
#      06h, its time per hour and its H_s against the default run of step 1.
S=/scratch/jmdeloui/HWW3
A=$S/struct/agent_uq
BIN=${BIN:-$S/target_gqm/release}
BASE=${BASE:-$S/target_gqm_base/release}
HARN=${HARN:-$S/m2/harness/src_8jan_full.bin}
NML=${NML:-$S/src_gqm/nml/namelists_gqm_iri.nml}
NODES=${NODES:-400}
HOURS=${HOURS:-1}
O=$S/src_gqm/runs/gqmchk_$SLURM_JOB_ID
SCR=${SCR:-$S/src_gqm/scripts}
source /etc/profile.d/modules.sh
module load cuda/13.0.0
export CUDA_PATH=$(dirname $(dirname $(which nvcc)))
export RAYON_NUM_THREADS=$SLURM_CPUS_PER_TASK
mkdir -p $O
echo "== 1. default results, $BIN"
BIN=$BIN VARIANTS="--dia-unit-dn" HOURS=2 bash $SCR/iri_speed_gpu_hpc.slurm
D=$A/runs/irispeed_$SLURM_JOB_ID/out_f32_default
echo "== 2. source kernel against the CPU, $NODES nodes of $HARN"
for b in BASE BIN; do
  echo "-- $b, own parameters"
  for x in --f64 ""; do ${!b}/hww3-src check-gpu $HARN $x --nodes $NODES; done
done
$BIN/hww3-src params $HARN.params $O/tb0.params --tauwbug 0 | tail -2
$BIN/hww3-src params $HARN.params $O/gqm.params --gqm $NML | tail -2
$BIN/hww3-src params $HARN.params $O/gqm_tb0.params --gqm $NML --tauwbug 0 | tail -2
for v in tb0 gqm gqm_tb0; do
  echo "-- $v"
  for x in --f64 ""; do $BIN/hww3-src check-gpu $HARN $x --nodes $NODES --params $O/$v.params; done
done
echo "== 3. IRI run with $NML, $HOURS h"
RST=$A/runs/mchain_4715277/rst_06
echo '{"grids": [' > $O/conf.json
sep=""
for g in IRIGLOB-7M ARC-15KM ANTARC-15KM; do
  $BIN/hww3-src build-params $A/grids/${g}_uq $NML $O/$g.params | grep -v "^ " | tail -2 || exit 1
  F="\"wind\": \"$A/forcing/wind_$g.ww3\", \"current\": \"$A/forcing/current_$g.ww3\""
  [ -f $A/forcing/ice_$g.ww3 ] && F="$F, \"ice\": \"$A/forcing/ice_$g.ww3\""
  echo "$sep{\"name\": \"$g\", \"dir\": \"$A/grids/${g}_uq\", \"restart\": \"$RST/restart_$g.ww3\", $F, \"sources\": \"$O/$g.params\", \"ice_ref\": \"$NML\"}" >> $O/conf.json
  sep=","
done
echo "], \"restart_struct\": true, \"scrip\": [\"$A/scrip/002_001\", \"$A/scrip/003_001\"]}" >> $O/conf.json
t0=$(date +%s)
$BIN/hww3-prop multi $O/conf.json --hours $HOURS --out $O/out_gqm 2>&1 | tail -4
echo "run: $(( $(date +%s) - t0 )) s for $HOURS h"
$S/pyenv/bin/python - $O/out_gqm $D <<'P'
import sys, os, numpy as np
a, b = sys.argv[1:3]
for g in sorted(d for d in os.listdir(a) if os.path.isdir(os.path.join(a, d))):
    for f in sorted(os.listdir(os.path.join(a, g))):
        if not f.startswith("hs_") or not os.path.exists(os.path.join(b, g, f)):
            continue
        x = np.fromfile(os.path.join(a, g, f), "<f4").astype(np.float64)
        y = np.fromfile(os.path.join(b, g, f), "<f4").astype(np.float64)
        m = (x > -999) & (y > -999)
        fin = np.isfinite(x[m]).all()
        d = x[m] - y[m]
        print(f"  {g} {f}: finite {fin}, mean H_s {x[m].mean():.4f} m (default {y[m].mean():.4f} m), "
              f"GQM - default: mean {d.mean():.2e} m, rms {np.sqrt((d * d).mean()):.2e} m, max |.| {np.abs(d).max():.2e} m")
P

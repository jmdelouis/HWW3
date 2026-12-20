#!/bin/bash
#SBATCH -J hww3_gqmdia
#SBATCH -p gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH -t 01:00:00
#SBATCH -o /scratch/jmdeloui/HWW3/struct/agent_uq/logs/gqmdia_%j.log
# GPU checks of &SNL1 GQMDIA (the GQMDIA branch of Ifremer's WW3: 0 the
# DIA, 1 the DIA and the GQM blended by H_s and U10, 2 the GQM) with the
# build BIN (default target_gqm/release):
#   1. the default results unchanged: scripts/iri_speed_gpu_hpc.slurm (the
#      default IRI run against REF byte for byte, f32 and f64);
#   2. hww3-src check-gpu on the nodes of the harness HARN with its own
#      parameters given the &SNL1 records of the namelists NMLDIR/*.nml by
#      hww3-src params --gqm (the harness has 32 frequencies, IRIGLOB-7M
#      36; TAUWBUG = 0 for the colleague's) (GQMDIA = 1 with the default thresholds and
#      with low ones, so that the nodes fall in every regime, and WW3's
#      regression test T707 with GQMDIA = 2): the GPU kernel against the
#      CPU W3SRCE in f64 and f32, with the nodes counted by regime;
#   3. the coupled IRI run of HOURS hours with NMLDIR/colleague_gqmdia1.nml
#      (GQMDIA = 1, default thresholds) and WCOR2 of the namelist from the
#      restarts of 06h: its time per hour and its H_s against the default
#      run of step 1.
# STEPS (default "1 2 3") selects the steps.
S=/scratch/jmdeloui/HWW3
A=$S/struct/agent_uq
BIN=${BIN:-$S/target_gqm/release}
HARN=${HARN:-$S/m2/harness/src_8jan_full.bin}
NMLDIR=${NMLDIR:-$S/src_gqm/nml}
HOURS=${HOURS:-1}
STEPS=${STEPS:-"1 2 3"}
O=$S/src_gqm/runs/gqmdia_$SLURM_JOB_ID
SCR=${SCR:-$S/src_gqm/scripts}
source /etc/profile.d/modules.sh
module load cuda/13.0.0
export CUDA_PATH=$(dirname $(dirname $(which nvcc)))
export RAYON_NUM_THREADS=$SLURM_CPUS_PER_TASK
mkdir -p $O
if [[ " $STEPS " == *" 1 "* ]]; then
echo "== 1. default results, $BIN"
BIN=$BIN VARIANTS="" HOURS=2 bash $SCR/iri_speed_gpu_hpc.slurm
fi
D=$A/runs/irispeed_$SLURM_JOB_ID/out_f32_default
if [[ " $STEPS " == *" 2 "* ]]; then
echo "== 2. source kernel against the CPU, $HARN"
for v in colleague_gqmdia1 colleague_gqmdia1_low t707_gqmdia2; do
  echo "-- $v"
  tb=""; [[ $v == colleague* ]] && tb="--tauwbug 0"
  $BIN/hww3-src params $HARN.params $O/$v.params --gqm $NMLDIR/$v.nml $tb | tail -2 || exit 1
  for x in --f64 ""; do $BIN/hww3-src check-gpu $HARN $x --params $O/$v.params; done
done
fi
[[ " $STEPS " == *" 3 "* ]] || exit 0
echo "== 3. IRI run with $NMLDIR/colleague_gqmdia1.nml, $HOURS h"
N=$NMLDIR/colleague_gqmdia1.nml
RST=$A/runs/mchain_4715277/rst_06
echo '{"grids": [' > $O/conf.json
sep=""
for g in IRIGLOB-7M ARC-15KM ANTARC-15KM; do
  $BIN/hww3-src build-params $A/grids/${g}_uq $N $O/$g.params > /dev/null || exit 1
  F="\"wind\": \"$A/forcing/wind_$g.ww3\", \"current\": \"$A/forcing/current_$g.ww3\""
  [ -f $A/forcing/ice_$g.ww3 ] && F="$F, \"ice\": \"$A/forcing/ice_$g.ww3\""
  echo "$sep{\"name\": \"$g\", \"dir\": \"$A/grids/${g}_uq\", \"restart\": \"$RST/restart_$g.ww3\", $F, \"sources\": \"$O/$g.params\", \"ice_ref\": \"$N\"}" >> $O/conf.json
  sep=","
done
echo "], \"restart_struct\": true, \"scrip\": [\"$A/scrip/002_001\", \"$A/scrip/003_001\"]}" >> $O/conf.json
t0=$(date +%s)
$BIN/hww3-prop multi $O/conf.json --hours $HOURS --wcor 21:0.6 --out $O/out_gqmdia1 2>&1 | tail -4
echo "run: $(( $(date +%s) - t0 )) s for $HOURS h"
$S/pyenv/bin/python - $O/out_gqmdia1 $D <<'P'
import sys, os, numpy as np
a, b = sys.argv[1:3]
for g in sorted(d for d in os.listdir(a) if os.path.isdir(os.path.join(a, d))):
    for f in sorted(os.listdir(os.path.join(a, g))):
        if not f.startswith("hs_") or not os.path.exists(os.path.join(b, g, f)):
            continue
        x = np.fromfile(os.path.join(a, g, f), "<f4").astype(np.float64)
        y = np.fromfile(os.path.join(b, g, f), "<f4").astype(np.float64)
        m = (x > -999) & (y > -999)
        d = x[m] - y[m]
        print(f"  {g} {f}: finite {np.isfinite(x[m]).all()}, mean H_s {x[m].mean():.4f} m (default {y[m].mean():.4f} m), "
              f"points above 6 m {(x[m] > 6).sum()}, GQMDIA 1 - default: mean {d.mean():.2e} m, rms {np.sqrt((d * d).mean()):.2e} m, max |.| {np.abs(d).max():.2e} m")
P

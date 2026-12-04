#!/bin/bash
#SBATCH -J hww3_optchk
#SBATCH -p gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH -t 00:59:00
#SBATCH -o /scratch/jmdeloui/HWW3/struct/agent_uq/logs/optchk_%j.log
# GPU checks of the IRI speed-ups (the extremes of the currents once per
# step, --uq-weights, the diagonal of the DIA kept by each unit of the
# source kernel, option --dia-unit-dn), this build (BIN) against the build
# of main (BASE), and this build with --dia-unit-dn:
#   1. the value source kernel against the CPU transcription (hww3-src
#      check-gpu on the M2 harness, single and double precision, both builds);
#   2. the tangent kernel (hww3-src check-tl, h 1e-4, both builds);
#   3. the DIA of milestone M4 (value, tangent, adjoint: hww3-src adj-dia
#      --only cubecl), whose value kernel shares snl1;
#   4. the default path: 2 h of grid v5 K=4 (as scripts/st4_romero_gpu_hpc.slurm)
#      with BASE then this build (identical to the bit expected), then this
#      build with --dia-unit-dn (round-off differences, job 5353446),
#      compared hour by hour in double-precision outputs (opt_compare.py),
#      single and double precision.
# The IRI runs themselves: scripts/iri_speed_gpu_hpc.slurm (bit check of the
# coupled run against job 5273209 and the timings of the options) and
# scripts/iri_profile_gpu_hpc.slurm; the coupled tangent with a step small
# enough for the source sub-steps: sbatch --export=ALL,H=1e-6
# scripts/multi_tl_gpu_hpc.slurm, then with EXTRA=--uq-weights.
S=/scratch/jmdeloui/HWW3
B=${BIN:-$S/struct/target_gpu/release}
BASE=${BASE:-$S/struct/target_main/release}
M2=$S/m2/harness/src_8jan_full.bin
J=$SLURM_JOB_ID
O=$S/struct/agent_uq/runs/optchk_$J
PY=$S/pyenv/bin/python
source /etc/profile.d/modules.sh
module load cuda/13.0.0
export CUDA_PATH=$(dirname $(dirname $(which nvcc)))
export RAYON_NUM_THREADS=$SLURM_CPUS_PER_TASK
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
mkdir -p $O
for bx in "$BASE|" "$B|" "$B|--dia-unit-dn"; do
  b=${bx%%|*}; o=${bx#*|}
  echo "== check-gpu f32, $b $o"
  $b/hww3-src check-gpu $M2 $o 2>&1 | tail -12
  echo "== check-gpu f64, $b $o"
  $b/hww3-src check-gpu $M2 --f64 $o 2>&1 | tail -12
  echo "== check-tl, $b $o"
  $b/hww3-src check-tl $M2 --units 128 --h 1e-4 $o 2>&1 | grep -vE "^\s*$"
  echo "== adj-dia, $b $o"
  $b/hww3-src adj-dia $M2 --units 128 --only cubecl $o 2>&1 | grep -vE "^\s*$" | tail -20
done
D=$S/m2/forcing
ARGS="$S/grids/natl_v5k4 --restart $S/m1/v5k4/restart001.ww3 --current $D/current.ww3 --level $D/level.ww3 --ice $D/ice.ww3 --nest $D/nest.ww3 --wind $D/wind.ww3 --sources $M2.params --betamax 1.75 --scale-par SDSC2:1+NLPROP:1+BJGAM:1 --hours ${HOURS:-2} --out64 --units 128"
for p in 32 64; do
  x=""; [ $p = 64 ] && x="--f64"
  echo "== default path, f$p, BASE then this build"
  $BASE/hww3-prop run $ARGS $x --out $O/base$p 2>&1 | grep -E "steps in|rror|panicked"
  $B/hww3-prop run $ARGS $x --out $O/new$p 2>&1 | grep -E "steps in|rror|panicked"
  $PY $S/scripts/opt_compare.py $O/base$p $O/new$p --prefix hs,t02
  echo "== f$p, this build with --dia-unit-dn against BASE"
  $B/hww3-prop run $ARGS $x --dia-unit-dn --out $O/unit$p 2>&1 | grep -E "steps in|rror|panicked"
  $PY $S/scripts/opt_compare.py $O/base$p $O/unit$p --prefix hs,t02
done

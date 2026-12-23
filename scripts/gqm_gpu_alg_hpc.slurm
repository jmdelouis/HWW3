#!/bin/bash
#SBATCH -J hww3_gqmalg
#SBATCH -p gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH -t 00:15:00
#SBATCH -o /scratch/jmdeloui/HWW3/logs/gqmalg_%j.log
# The three loops of the GQM of the GPU source kernel (hww3-src check-gpu
# --gqm-alg 0|1|2): the spectrum after the step against the CPU W3SRCE and
# the time, on the nodes of HARN repeated REPL times (REPS launches of the
# program each), with the parameters of PDIR (colleague: the GQM everywhere;
# colleague_gqmdia1: GQMDIA = 1; written by scripts/gqmdia_time_hpc.sh). The
# DIA and the loop 0 are also run with the build BASE, without the option:
# the same accuracy lines are expected.
S=/scratch/jmdeloui/HWW3
BIN=${BIN:-$S/target_gqmcpu/release}
BASE=${BASE:-$S/target_gqm/release}
HARN=${HARN:-$S/m2/harness/src_8jan_full.bin}
PDIR=${PDIR:-$S/snltime/params_9430771}
REPL=${REPL:-55}
REPS=${REPS:-3}
source /etc/profile.d/modules.sh
module load cuda/13.0.0
export CUDA_PATH=$(dirname $(dirname $(which nvcc)))
export RAYON_NUM_THREADS=$SLURM_CPUS_PER_TASK
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
run() { # title, build, arguments
  local t="$1" b="$2"
  shift 2
  echo "== $t"
  "$b"/hww3-src check-gpu "$HARN" "$@" 2>&1 | grep -v -e '^  spectrum.*ww3' | cut -c1-220
}
echo "#### accuracy, each node once"
for x in "" --f64; do
  run "DIA, base $x" $BASE $x
  run "DIA $x" $BIN $x
  run "GQM, base $x" $BASE $x --params $PDIR/colleague.params
  for g in 0 1 2; do
    run "GQM, loop $g $x" $BIN $x --params $PDIR/colleague.params --gqm-alg $g
  done
done
echo "#### time, each node $REPL times"
for r in $(seq $REPS); do
  run "DIA" $BIN --replicate $REPL | grep -e == -e ^GPU
  for g in 0 1 2; do
    for v in colleague colleague_gqmdia1; do
      run "$v, loop $g" $BIN --replicate $REPL --params $PDIR/$v.params --gqm-alg $g | grep -e == -e ^GPU
    done
  done
done
for u in 64 256; do
  run "colleague, loop 2, $u units" $BIN --replicate $REPL --params $PDIR/colleague.params --gqm-alg 2 --units $u | grep -e == -e ^GPU
done

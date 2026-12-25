#!/bin/bash
# Time of the nonlinear interactions with &SNL1 GQMDIA = 0 (DIA), 1 (blend by
# H_s and U10) and 2 (GQM) in WW3 (Fortran), HWW3 on the CPU and HWW3 on the
# GPU, on the same spectra (the source-term harness HARN). Two jobs, with
# S=/scratch/jmdeloui/HWW3:
#   sbatch -p cpu --exclusive -n 1 -c 32 --mem=64G -t 00:50:00 -J hww3_gqmdiat \
#     -o $S/logs/gqmdia_time_%j.log scripts/gqmdia_time_hpc.sh cpu
#   sbatch -p gpu --gres=gpu:a100:1 -c 4 --mem=96G -t 00:40:00 -J hww3_gqmdiat \
#     -o $S/logs/gqmdia_time_%j.log scripts/gqmdia_time_hpc.sh gpu
# cpu: scripts/snl_time_hpc.slurm (the routines of WW3, with the thresholds
# of GQMDIA = 1) then hww3-wave/examples/snl_time.rs, for the thread counts
# of THREADS, in one job so on the same cores. gpu: hww3-src check-gpu (f32)
# on the nodes repeated REPL times. TAUWBUG keeps the value of the harness,
# so that only the nonlinear term changes between the variants. BOUND=0, the
# default here, gives GQMDIA = 1 the weights of the branch of WW3, as in the
# Fortran harness, and BOUND=1 the weight of the GQM bounded to [0, 1].
S=/scratch/jmdeloui/HWW3
SRC=${SRC:-$S/src_gqmt}
BIN=${BIN:-$S/target_gqm/release}
EX=${EX:-$S/target_gqmt/release/examples/snl_time}
HARN=${HARN:-$S/m2/harness/src_8jan_full.bin}
NMLDIR=${NMLDIR:-$S/src_gqm/nml}
REPL=${REPL:-55}
P=$S/snltime/params_$SLURM_JOB_ID
source /etc/profile.d/modules.sh
module load cuda/13.0.0
mkdir -p $P
for v in colleague_gqmdia1 colleague_gqmdia1_low colleague; do
  $BIN/hww3-src params $HARN.params $P/$v.params --gqm $NMLDIR/$v.nml --gqmdia-bound ${BOUND:-0} | tail -1 || exit 1
done
FILES="$HARN.params $P/colleague_gqmdia1.params $P/colleague_gqmdia1_low.params $P/colleague.params"
case $1 in
cpu)
  T=${THREADS:-"1 32"}
  echo "== WW3 routines (Fortran)"
  SRC=$SRC/hww3-wave REPS=3 THREADS="$T" GQM="11 6 6 5E-5 0.05 1. 0.0022 2. 1. -5.0 6. 15. 1.5 8." \
    bash $SRC/scripts/snl_time_hpc.slurm
  echo "== HWW3 on the CPU (f64)"
  for t in $T; do
    r=3; [ $t = 1 ] && r=1
    RAYON_NUM_THREADS=$t $EX $HARN $r $FILES
  done
  ;;
gpu)
  export CUDA_PATH=$(dirname $(dirname $(which nvcc)))
  export RAYON_NUM_THREADS=$SLURM_CPUS_PER_TASK
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
  for f in $FILES; do
    echo "== $f"
    $BIN/hww3-src check-gpu $HARN --replicate $REPL --params $f 2>&1 | grep -e '^GPU' -e 'cpu f64' -e GQMDIA
  done
  ;;
*)
  echo "usage: $0 cpu|gpu"
  exit 1
  ;;
esac

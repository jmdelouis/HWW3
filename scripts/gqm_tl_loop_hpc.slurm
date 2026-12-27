#!/bin/bash
#SBATCH -J hww3_gqmtll
#SBATCH -p gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH -t 00:30:00
#SBATCH -o /scratch/jmdeloui/HWW3/logs/gqmtll_%j.log
# The two loops of the GQM of the tangent kernel (srce_tl) on the nodes of
# the source-term harness: the first one, which exchanges the interactions
# in four passes (HWW3_TL_GQM = 0), and the default one by gathering
# (srce_gqm::snl_gqm_pull_tl). hww3-src check-tl of BIN for the parameter
# files of the directory PARAMS (written by scripts/gqm_adj_check_hpc.slurm,
# PARTS=src): the tangent against the central differences of the value
# kernel, a diagnostic only, and the time per direction (the first direction
# includes the compilation). The DIA (HARN.params) gives the reference.
S=/scratch/jmdeloui/HWW3
BIN=${BIN:-$S/target_gtl/release}
HARN=${HARN:-$S/m2/harness/src_8jan_full.bin}
PARAMS=${PARAMS:-$S/src_gqm/runs/gqmadj_9760159}
source /etc/profile.d/modules.sh
module load cuda/13.0.0
export CUDA_PATH=$(dirname $(dirname $(which nvcc)))
export RAYON_NUM_THREADS=$SLURM_CPUS_PER_TASK
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
fail=0
O=$(mktemp)
for v in dia ${VARS:-t707_gqmdia2 colleague_gqmdia1_low colleague_gqmdia1}; do
  p=$PARAMS/$v.params
  [ $v = dia ] && p=$HARN.params
  for l in 1 0; do
    [ $v = dia ] && [ $l = 0 ] && continue
    echo "== $v, $([ $l = 0 ] && echo 'first loop' || echo 'by gathering')"
    HWW3_TL_GQM=$l $BIN/hww3-src check-tl $HARN --params $p > $O 2>&1 || fail=1
    grep -qE "rror|panicked" $O && { fail=1; grep -E "rror|panicked" $O | head -5; }
    grep -vE "^ *$|^harness" $O
  done
done
rm -f $O
echo "== end, failures: $fail"

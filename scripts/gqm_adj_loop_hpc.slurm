#!/bin/bash
#SBATCH -J hww3_gqmadjl
#SBATCH -p gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH -t 00:30:00
#SBATCH -o /scratch/jmdeloui/HWW3/logs/gqmadjl_%j.log
# The two loops of the GQM of the CUDA C kernels (value and adjoint) on the
# nodes of the source-term harness, each repeated REP times: the first one,
# which exchanges the interactions through the scratch (HWW3_ADJ_GQM = 0), and
# the default one by gathering. hww3-src adj-src of BIN for the parameter
# files of the directory PARAMS (written by scripts/gqm_adj_check_hpc.slurm,
# PARTS=src): the value kernel against CubeCL, the dot products of the adjoint
# against the tangent and the times. The DIA (HARN.params) gives the
# reference.
S=/scratch/jmdeloui/HWW3
BIN=${BIN:-$S/target_gadj/release}
HARN=${HARN:-$S/m2/harness/src_8jan_full.bin}
PARAMS=${PARAMS:-$S/src_gqm/runs/gqmadj_9760159}
REP=${REP:-8}
source /etc/profile.d/modules.sh
module load cuda/13.0.0
export CUDA_PATH=$(dirname $(dirname $(which nvcc)))
export RAYON_NUM_THREADS=$SLURM_CPUS_PER_TASK
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
fail=0
O=$(mktemp)
for v in dia ${VARS:-colleague_gqmdia1 colleague_gqmdia1_low t707_gqmdia2}; do
  p=$PARAMS/$v.params
  [ $v = dia ] && p=$HARN.params
  for l in 0 1; do
    [ $v = dia ] && [ $l = 0 ] && continue
    echo "== $v, $([ $l = 0 ] && echo 'first loop' || echo 'by gathering')"
    # the mask 0 twice: the second one without the compilation and the first launch
    HWW3_ADJ_GQM=$l $BIN/hww3-src adj-src $HARN --params $p --replicate $REP --masks 0,0 > $O 2>&1 || fail=1
    grep -qE "rror|panicked" $O && { fail=1; grep -E "rror|panicked" $O | head -5; }
    grep -E "^CUDA C|adjoint kernel|^ +0 " $O
  done
done
rm -f $O
echo "== end, failures: $fail"

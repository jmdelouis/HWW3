#!/bin/bash
#SBATCH -J hww3_gqmscale
#SBATCH -p gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH -t 00:50:00
#SBATCH -o /scratch/jmdeloui/HWW3/struct/agent_uq/logs/gqmscale_%j.log
# How the source kernel of the GPU scales with the number of nodes, with the
# DIA (the parameters of the harness) and with the GQM (PGQM, the params of
# the colleague's IRI namelist written by scripts/gqm_gpu_check_hpc.slurm):
# hww3-src check-gpu on the first NODES nodes of HARN, each repeated R times
# for R in REPL, in f32.
S=/scratch/jmdeloui/HWW3
BIN=${BIN:-$S/target_gqm/release}
HARN=${HARN:-$S/m2/harness/src_8jan_full.bin}
PGQM=${PGQM:-$S/src_gqm/runs/gqmchk_8713115/gqm.params}
NODES=${NODES:-400}
REPL=${REPL:-"1 4 16 64 256"}
source /etc/profile.d/modules.sh
module load cuda/13.0.0
export CUDA_PATH=$(dirname $(dirname $(which nvcc)))
export RAYON_NUM_THREADS=$SLURM_CPUS_PER_TASK
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
for r in $REPL; do
  echo "== DIA, $NODES x $r"
  $BIN/hww3-src check-gpu $HARN --nodes $NODES --replicate $r 2>&1 | grep -e '^GPU'
  echo "== GQM, $NODES x $r"
  $BIN/hww3-src check-gpu $HARN --nodes $NODES --replicate $r --params $PGQM 2>&1 | grep -e '^GPU'
done

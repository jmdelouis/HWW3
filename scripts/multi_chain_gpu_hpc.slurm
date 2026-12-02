#!/bin/bash
#SBATCH -J hww3_mchain
#SBATCH -p gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH -t 00:50:00
#SBATCH -o /scratch/jmdeloui/HWW3/struct/agent_uq/logs/mchain_%j.log
# The coupled IRI run of multi_iri.slurm made as the chain of the ww3_multi
# reference: 00-01h from calm, then 01-02h, 02-04h, 04-06h and 06-07h, each
# from the restarts (WW3's layout) of the previous part; what a restart does
# not hold (the floe diameter of IS2, as in WW3) starts again at each part.
S=/scratch/jmdeloui/HWW3
A=$S/struct/agent_uq
B=${BIN:-$S/struct/target_agent_uq/release}
N=$S/struct/iri/work/namelists_IRIGLOB-7M.nml
O=$A/runs/mchain_$SLURM_JOB_ID
source /etc/profile.d/modules.sh
module load cuda/13.0.0
export CUDA_PATH=$(dirname $(dirname $(which nvcc)))
export RAYON_NUM_THREADS=$SLURM_CPUS_PER_TASK
mkdir -p $O/out
conf() { # conf FILE RESTART_DIR|calm
  echo '{"grids": [' > $1
  sep=""
  for g in IRIGLOB-7M ARC-15KM ANTARC-15KM; do
    F="\"wind\": \"$A/forcing/wind_$g.ww3\", \"current\": \"$A/forcing/current_$g.ww3\""
    [ -f $A/forcing/ice_$g.ww3 ] && F="$F, \"ice\": \"$A/forcing/ice_$g.ww3\""
    if [ "$2" = calm ]; then RS=calm; else RS=$2/restart_$g.ww3; fi
    echo "$sep{\"name\": \"$g\", \"dir\": \"$A/grids/${g}_uq\", \"restart\": \"$RS\", $F, \"sources\": \"$O/$g.params\", \"ice_ref\": \"$N\"}" >> $1
    sep=","
  done
  if [ "$2" = calm ]; then st=false; else st=true; fi
  echo "], \"restart_struct\": $st, \"scrip\": [\"$A/scrip/002_001\", \"$A/scrip/003_001\"]}" >> $1
}
for g in IRIGLOB-7M ARC-15KM ANTARC-15KM; do $B/hww3-src build-params $A/grids/${g}_uq $N $O/$g.params > /dev/null || exit 1; done
prev=calm
for seg in "00 01" "01 02" "02 04" "04 06" "06 07"; do
  set -- $seg
  conf $O/conf_$1.json $prev
  st=""; [ $prev = calm ] && st="--start 20190101000000"
  echo "== part $1h to $2h"
  $B/hww3-prop multi $O/conf_$1.json $st --stop 20190101${2}0000 --out $O/p$1 --restart-out $O/rst_$2 2>&1 | grep -E "sync intervals|rror|panick"
  for g in IRIGLOB-7M ARC-15KM ANTARC-15KM; do mkdir -p $O/out/$g; cp $O/p$1/$g/* $O/out/$g/; done
  prev=$O/rst_$2
done
bash $A/jobs/multi_cmp.sh $O/out

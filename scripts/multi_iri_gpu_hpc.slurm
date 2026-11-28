#!/bin/bash
#SBATCH -J hww3_miri
#SBATCH -p gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH -t 00:50:00
#SBATCH -o /scratch/jmdeloui/HWW3/struct/agent_uq/logs/miri_%j.log
# The three IRI grids coupled as ww3_multi does (hww3-prop multi), in UQ
# mode, from calm on 1 January 2019 00h for 7 h, with WW3's own forcing of
# each grid (ww3_prnc files picked at the sea points, forcing/), the source
# terms and the ice and reflection step of the IRI namelists, the global
# steps of ww3_multi, the SCRIP feedback weights of the reference run;
# single precision; then the comparison with the ww3_multi reference
# (jobs/multi_cmp.sh, rerun it when more hours of the reference arrive).
S=/scratch/jmdeloui/HWW3
A=$S/struct/agent_uq
B=${BIN:-$S/struct/target_agent_uq/release}
N=$S/struct/iri/work/namelists_IRIGLOB-7M.nml
O=$A/runs/miri_$SLURM_JOB_ID
source /etc/profile.d/modules.sh
module load cuda/13.0.0
export CUDA_PATH=$(dirname $(dirname $(which nvcc)))
export RAYON_NUM_THREADS=$SLURM_CPUS_PER_TASK
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
mkdir -p $O
echo '{"grids": [' > $O/conf.json
sep=""
for g in IRIGLOB-7M ARC-15KM ANTARC-15KM; do
  D=$A/grids/${g}_uq
  $B/hww3-src build-params $D $N $O/$g.params > /dev/null || exit 1
  F="\"wind\": \"$A/forcing/wind_$g.ww3\", \"current\": \"$A/forcing/current_$g.ww3\""
  [ -f $A/forcing/ice_$g.ww3 ] && F="$F, \"ice\": \"$A/forcing/ice_$g.ww3\""
  echo "$sep{\"name\": \"$g\", \"dir\": \"$D\", \"restart\": \"calm\", $F, \"sources\": \"$O/$g.params\", \"ice_ref\": \"$N\"}" >> $O/conf.json
  sep=","
done
echo "], \"restart_struct\": false, \"scrip\": [\"$A/scrip/002_001\", \"$A/scrip/003_001\"]}" >> $O/conf.json
cat $O/conf.json
nvidia-smi --query-gpu=memory.used --format=csv,noheader &
$B/hww3-prop multi $O/conf.json --start 20190101000000 --hours ${HOURS:-7} --out $O/out --restart-out $O/rst 2>&1 | grep -vE "^\s*$|^sources:|^ice and"
nvidia-smi --query-gpu=memory.used --format=csv,noheader
bash $A/jobs/multi_cmp.sh $O/out

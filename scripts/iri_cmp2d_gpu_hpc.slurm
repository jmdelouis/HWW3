#!/bin/bash
#SBATCH -J hww3_cmp2d
#SBATCH -p gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH -t 01:30:00
#SBATCH -o /scratch/jmdeloui/HWW3/struct/agent_uq/logs/cmp2d_%j.log
# GPU side of the two-day check of the coupled IRI run against ww3_multi
# (scripts/iri_cmp2d_ref.pbs): the three grids coupled with all the IRI
# physics, from the restarts the GPU chain wrote at 9 January 2019 00h
# (runs/irilong/rst_20190109, WW3's layout, without --icef-in: the floe
# diameter of IS2 starts again as in ww3_multi from the same restarts),
# the forcing of forcing_long (the IRI run's ww3_prnc at the sea points), to
# 11 January 00h, H_s, T_m02 and the mean direction every OUTH hours
# (default 3) in runs/cmp2d_<prec>_<job>/out; PREC=--f64 for double
# precision. The comparison: scripts/iri_cmp2d.py.
#   sbatch --nice=100 scripts/iri_cmp2d_gpu_hpc.slurm
#   sbatch --nice=100 --export=ALL,PREC=--f64 scripts/iri_cmp2d_gpu_hpc.slurm
S=/scratch/jmdeloui/HWW3
A=$S/struct/agent_uq
B=${BIN:-$S/struct/target_dev/release}
N=$S/struct/iri/work/namelists_IRIGLOB-7M.nml
FORCING=${FORCING:-$A/forcing_long}
RST=${RST:-$A/runs/irilong/rst_20190109}
STOP=${STOP:-20190111000000}
OUTH=${OUTH:-3}
PREC=${PREC:-}
p=f32; [ "$PREC" = --f64 ] && p=f64
O=$A/runs/cmp2d_${p}_$SLURM_JOB_ID
source /etc/profile.d/modules.sh
module load cuda/13.0.0
export CUDA_PATH=$(dirname $(dirname $(which nvcc)))
export RAYON_NUM_THREADS=$SLURM_CPUS_PER_TASK
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
mkdir -p $O
echo '{"grids": [' > $O/conf.json
sep=""
for g in IRIGLOB-7M ARC-15KM ANTARC-15KM; do
  $B/hww3-src build-params $A/grids/${g}_uq $N $O/$g.params > /dev/null || exit 1
  F="\"wind\": \"$FORCING/wind_$g.ww3\", \"current\": \"$FORCING/current_$g.ww3\""
  [ -f $FORCING/ice_$g.ww3 ] && F="$F, \"ice\": \"$FORCING/ice_$g.ww3\""
  echo "$sep{\"name\": \"$g\", \"dir\": \"$A/grids/${g}_uq\", \"restart\": \"$RST/restart_$g.ww3\", $F, \"sources\": \"$O/$g.params\", \"ice_ref\": \"$N\"}" >> $O/conf.json
  sep=","
done
echo "], \"restart_struct\": true, \"scrip\": [\"$A/scrip/002_001\", \"$A/scrip/003_001\"]}" >> $O/conf.json
echo "== $p from $RST to $STOP"
$B/hww3-prop multi $O/conf.json $PREC --stop $STOP --out $O/out --out-every $OUTH --out-dir 2>&1 \
  | grep -E "sync intervals|mean H_s|rror|panick"
ls $O/out/IRIGLOB-7M | grep -c "^hs_"

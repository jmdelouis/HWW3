#!/bin/bash
#SBATCH -J hww3_irilong
#SBATCH -p gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH -t 03:00:00
#SBATCH -o /scratch/jmdeloui/HWW3/struct/agent_uq/logs/irilong_%j.log
# One part of the long coupled run of the IRI configuration (IRIGLOB-7M,
# ARC-15KM, ANTARC-15KM on one A100) that is compared with the IRI run of
# WW3: from calm on 12 December 2018 00h as WW3 (20 days of spin-up), to
# 1 May 2019 00h, in parts of DAYS days (default 5, about 1 h 10 min each
# in single precision), each from the restarts and floe diameters of IS2
# written at the end of the previous one (--restart-out, --icef-in).
#   sbatch --export=ALL,SEG0=20181212 scripts/iri_long_gpu_hpc.slurm
#   sbatch --export=ALL,SEG0=20181217 --dependency=afterok:<job> ...
# (scripts/iri_long_chain.sh prints the whole chain.) The forcing: the
# files of ww3_prnc of the IRI namelists picked at the sea points
# (scripts/iri_long_prep.pbs) in FORCING. H_s and T_m02 every OUTH hours
# (default 3) from 1 January 2019 00h, in L/part_<SEG0>/out; the comparison
# with WW3: scripts/iri_long_compare.py.
S=/scratch/jmdeloui/HWW3
A=$S/struct/agent_uq
B=${BIN:-$S/struct/target_gpu/release}
N=$S/struct/iri/work/namelists_IRIGLOB-7M.nml
FORCING=${FORCING:-$A/forcing_long}
L=${L:-$A/runs/irilong}
SEG0=${SEG0:-20181212}
DAYS=${DAYS:-5}
STOP=${STOP:-20190501}
OUTH=${OUTH:-3}
PREC=${PREC:-}
SEG1=$(date -u -d "$SEG0 +$DAYS days" +%Y%m%d)
[ $SEG1 -gt $STOP ] && SEG1=$STOP
O=$L/part_$SEG0
source /etc/profile.d/modules.sh
module load cuda/13.0.0
export CUDA_PATH=$(dirname $(dirname $(which nvcc)))
export RAYON_NUM_THREADS=$SLURM_CPUS_PER_TASK
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
mkdir -p $O
for g in IRIGLOB-7M ARC-15KM ANTARC-15KM; do
  [ -f $L/$g.params ] || $B/hww3-src build-params $A/grids/${g}_uq $N $L/$g.params > /dev/null || exit 1
done
# the restarts of the previous part (none: calm at SEG0)
PREV=$L/rst_$SEG0
if [ -d $PREV ]; then st=true; else st=false; fi
echo '{"grids": [' > $O/conf.json
sep=""
for g in IRIGLOB-7M ARC-15KM ANTARC-15KM; do
  F="\"wind\": \"$FORCING/wind_$g.ww3\", \"current\": \"$FORCING/current_$g.ww3\""
  [ -f $FORCING/ice_$g.ww3 ] && F="$F, \"ice\": \"$FORCING/ice_$g.ww3\""
  if [ $st = true ]; then RS=$PREV/restart_$g.ww3; else RS=calm; fi
  echo "$sep{\"name\": \"$g\", \"dir\": \"$A/grids/${g}_uq\", \"restart\": \"$RS\", $F, \"sources\": \"$L/$g.params\", \"ice_ref\": \"$N\"}" >> $O/conf.json
  sep=","
done
echo "], \"restart_struct\": $st, \"scrip\": [\"$A/scrip/002_001\", \"$A/scrip/003_001\"]}" >> $O/conf.json
X=""
if [ $st = true ]; then X="--icef-in $PREV"; else X="--start ${SEG0}000000"; fi
echo "== part $SEG0 to $SEG1 (restarts: $([ $st = true ] && echo $PREV || echo calm))"
$B/hww3-prop multi $O/conf.json $PREC $X --stop ${SEG1}000000 --out $O/out --out-from 20190101000000 --out-every $OUTH \
  --restart-out $L/rst_$SEG1 2>&1 | grep -vE "^\s*$|^sources:|^ice and|^UQ scheme|boundary points|receivers|corners never|coupling tables"
ls $L/rst_$SEG1/restart_IRIGLOB-7M.ww3 > /dev/null || exit 1

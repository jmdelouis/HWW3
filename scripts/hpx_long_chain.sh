#!/bin/bash
# The sbatch commands of the chain of scripts/hpx_long_gpu_hpc.slurm, each
# part after the previous one ends well. The parts run DAYS days each, from
# 12 December 2018 to STOP (default 1 March 2019). The commands are printed,
# not submitted:
#   bash scripts/hpx_long_chain.sh [DAYS] > chain.sh   (then review and run it)
# Variables of the parts (GRID, BIN, FORCING, L, OUTH, OUTFROM, KEEP) can be
# added to EXPORT.
DAYS=${1:-4}
STOP=${STOP:-20190301}
EXPORT=${EXPORT:-ALL}
J=/scratch/jmdeloui/HWW3/src_hpx/scripts/hpx_long_gpu_hpc.slurm
d=20181212
prev=""
i=0
echo "set -e"
while [ $d -lt $STOP ]; do
  dep=""
  [ -n "$prev" ] && dep="--dependency=afterok:\$j$prev"
  echo "j$i=\$(sbatch --parsable --nice=100 $dep --export=$EXPORT,SEG0=$d,DAYS=$DAYS,STOP=$STOP $J); echo part $d: \$j$i"
  prev=$i
  i=$((i + 1))
  d=$(date -u -d "$d +$DAYS days" +%Y%m%d)
done

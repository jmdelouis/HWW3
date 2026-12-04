#!/bin/bash
# The sbatch commands of the chain of scripts/iri_long_gpu_hpc.slurm (parts
# of DAYS days from 12 December 2018 to 1 May 2019, each after the previous
# one ends well), printed, not submitted:
#   bash scripts/iri_long_chain.sh [DAYS] > chain.sh   (then review and run it)
# Variables of the parts (BIN, FORCING, L, OUTH, PREC) can be added to EXPORT.
DAYS=${1:-5}
EXPORT=${EXPORT:-ALL}
J=/scratch/jmdeloui/HWW3/struct/agent_uq/jobs/iri_long_gpu_hpc.slurm
d=20181212
prev=""
i=0
echo "set -e"
while [ $d -lt 20190501 ]; do
  dep=""
  [ -n "$prev" ] && dep="--dependency=afterok:\$j$prev"
  echo "j$i=\$(sbatch --parsable --nice=100 $dep --export=$EXPORT,SEG0=$d,DAYS=$DAYS $J); echo part $d: \$j$i"
  prev=$i
  i=$((i + 1))
  d=$(date -u -d "$d +$DAYS days" +%Y%m%d)
done

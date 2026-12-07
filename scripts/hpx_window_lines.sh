#!/bin/bash
# The sbatch commands of the windows of scripts/hpx_window_hpc.slurm, printed,
# not submitted:
#   bash scripts/hpx_window_lines.sh TAG [W0 ...] > win.sh   (then review and run it)
# For each window W0 (default the four of January: 20190101 20190109
# 20190117 20190125) and each tangent of PARS (default BETAMAX SDSC2 NLPROP
# BJGAM): part a, then part b after it ends well. With VALUE=1, the value
# run of each window first (not needed at the first iteration: the tangent
# runs write the values too). Variables of the windows (BETAMAX, FSDSC2,
# FNLPROP, FBJGAM, BETAU, EXTRA, EXCLUDE, HUBER, GRID, BIN, CHAIN) can be
# added to EXPORT, as EXPORT=ALL,BETAMAX=1.52.
TAG=${1:?TAG needed (it0, it1, ...)}
shift
WINDOWS=${*:-20190101 20190109 20190117 20190125}
PARS=${PARS:-BETAMAX SDSC2 NLPROP BJGAM}
EXPORT=${EXPORT:-ALL}
J=/scratch/jmdeloui/HWW3/src_hpx/scripts/hpx_window_hpc.slurm
echo "set -e"
for w in $WINDOWS; do
  if [ "${VALUE:-0}" = 1 ]; then
    echo "v=\$(sbatch --parsable --nice=100 --export=$EXPORT,TAG=$TAG,W0=$w,MODE=value $J); echo $w value: \$v"
  fi
  for p in $PARS; do
    echo "a=\$(sbatch --parsable --nice=100 --export=$EXPORT,TAG=$TAG,W0=$w,MODE=tangent,TANGENT=$p,PART=a $J); echo $w $p a: \$a"
    echo "b=\$(sbatch --parsable --nice=100 --dependency=afterok:\$a --export=$EXPORT,TAG=$TAG,W0=$w,MODE=tangent,TANGENT=$p,PART=b $J); echo $w $p b: \$b"
  done
done

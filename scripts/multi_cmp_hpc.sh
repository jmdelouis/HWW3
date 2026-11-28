#!/bin/bash
# H_s of a coupled run (OUT, the --out directory of hww3-prop multi) against
# the ww3_multi reference of struct/multi_ref (all its parts present), per
# grid and exchange zone, hours 01 to 07: OUT/cmp.txt and OUT/cmp.json.
#   bash jobs/multi_cmp.sh runs/miri_<job>/out
S=/scratch/jmdeloui/HWW3
A=$S/struct/agent_uq
R=$S/struct/multi_ref
O=$1
args=""
for g in IRIGLOB-7M ARC-15KM ANTARC-15KM; do
  for d in test w01_02 w02_04 w04_06 w06_07; do
    f=$R/$d/ww3.$g.201901.nc
    [ -f $f ] && args="$args $g:$f"
  done
done
echo "reference files:$args"
$S/pyenv/bin/python $A/scripts/multi_compare.py $O $A/grids $args --hours 1-7 --json $O/cmp.json 2>&1 | tee $O/cmp.txt

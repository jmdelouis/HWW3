#!/bin/bash
#SBATCH -J hww3_gqmiri
#SBATCH -p gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH -t 01:30:00
#SBATCH -o /scratch/jmdeloui/HWW3/struct/agent_uq/logs/gqmiri_%j.log
# One part of the coupled IRI run (IRIGLOB-7M, ARC-15KM, ANTARC-15KM) with a
# GQM namelist NML (default the colleague's, GQMDIA = 2, TAUWBUG = 0) and
# WCOR2 = 0.60 (--wcor 21:0.6, the uq_params.nml of the grids holding 0.5),
# from START to STOP (yyyymmddHHMMSS): from calm if RST is "calm", else from
# the restarts RST/restart_<grid>.ww3 and the floe diameters of IS2 of the
# previous part (WW3's layout, --icef-in; the first part can start from
# those of the IRI long chain, runs/irilong/rst_20190101), with the forcing
# of the long chain (FORC, default forcing_long, 12 December 2018 to
# 1 May 2019); it writes H_s and T_m02 every OUTH hours (default 3, as the
# long chain) to OUT/p_START and its restarts to OUT/rst_STOP. The
# parts are made by scripts/gqm_iri_parts.sh. With the GQM a model day takes
# about 4 h of an A100, so a part of 6 h takes about 1 h.
S=/scratch/jmdeloui/HWW3
A=$S/struct/agent_uq
B=${BIN:-$S/target_gqm/release}
NML=${NML:-$S/src_gqm/nml/colleague.nml}
FORC=${FORC:-$A/forcing_long}
OUTH=${OUTH:-3}
WCOR=${WCOR:-21:0.6}
: ${START:?} ${STOP:?} ${RST:?} ${OUT:?}
source /etc/profile.d/modules.sh
module load cuda/13.0.0
export CUDA_PATH=$(dirname $(dirname $(which nvcc)))
export RAYON_NUM_THREADS=$SLURM_CPUS_PER_TASK
mkdir -p $OUT
C=$OUT/conf_$START.json
echo '{"grids": [' > $C
sep=""
for g in IRIGLOB-7M ARC-15KM ANTARC-15KM; do
  [ -f $OUT/$g.params ] || $B/hww3-src build-params $A/grids/${g}_uq $NML $OUT/$g.params > /dev/null || exit 1
  F="\"wind\": \"$FORC/wind_$g.ww3\", \"current\": \"$FORC/current_$g.ww3\""
  [ -f $FORC/ice_$g.ww3 ] && F="$F, \"ice\": \"$FORC/ice_$g.ww3\""
  if [ "$RST" = calm ]; then RS=calm; else RS=$RST/restart_$g.ww3; fi
  echo "$sep{\"name\": \"$g\", \"dir\": \"$A/grids/${g}_uq\", \"restart\": \"$RS\", $F, \"sources\": \"$OUT/$g.params\", \"ice_ref\": \"$NML\"}" >> $C
  sep=","
done
if [ "$RST" = calm ]; then st=false; o="--start $START"; else st=true; o="--icef-in $RST"; fi
echo "], \"restart_struct\": $st, \"scrip\": [\"$A/scrip/002_001\", \"$A/scrip/003_001\"]}" >> $C
echo "== $NML, $START to $STOP from $RST, --wcor $WCOR"
t0=$(date +%s)
$B/hww3-prop multi $C $o --stop $STOP --wcor $WCOR --out $OUT/p_$START --out-every $OUTH --restart-out $OUT/rst_$STOP 2>&1 | grep -E "sync intervals|mean H_s|rror|panick"
r=${PIPESTATUS[0]}
[ $r = 0 ] && { ls $OUT/rst_$STOP/restart_IRIGLOB-7M.ww3 > /dev/null || r=1; }
echo "part: $(( $(date +%s) - t0 )) s, exit $r"
exit $r

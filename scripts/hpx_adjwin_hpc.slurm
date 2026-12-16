#!/bin/bash
#SBATCH -J hww3_hpxadjw
#SBATCH -p gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=320G
#SBATCH -t 01:30:00
#SBATCH -o /scratch/jmdeloui/HWW3/cal/hpx/logs/hpxadjw_%j.log
#
# The gradient of the cost of a window of the calibration on a global
# HEALPix grid by the adjoint (milestone M4), in parts that each fit a job,
# at the point of the parameters of scripts/hpx_window_hpc.slurm (BETAMAX,
# FSDSC2, FNLPROP, FBJGAM):
#   MODE=value  the value run of the window in double precision (LEAD h of
#               lead-in, COST h of cost) as hpx_window_hpc.slurm runs it,
#               writing the state every SEG h and at the end (run
#               --state-every SEG --state-out $O/states), compared file by
#               file with the outputs of the same point in $C/$CMP/$W0/val
#               when CMP is set (the iteration of the tangents); then the
#               cost of the run (cal_obs_iri.py eval: $O/eval_value.json and
#               the residuals in $O/eval_value.npz, for scripts/cal_lbfgs.py),
#               the seeds of the cost (cal_obs_iri.py seed: $O/seeds) and those
#               of the rows of the screen --max-deriv D of the tangents of
#               SCREENF (default $C/$CMP/$W0/eval.npz; $O/seeds_mdD, D in
#               SCREEN, default 10);
#   MODE=seeds  the seeds alone, from the outputs $O/val of a value run;
#   MODE=adj    PART j (0 for the first SEG h): adj-grad from the state at
#               the start of the part (part 0: the restart of the chain) to
#               its end, with the cotangents at its end from part j + 1
#               ($O/cot_$SEEDS/<end>, none for the last part), writing those
#               at its start ($O/cot_$SEEDS/<start>; part 0 prints the
#               gradient of the window) and the gradient per node so far in
#               $O/cot_$SEEDS/fields (that of the window after part 0, for
#               scripts/cal_ctrl.py), the seeds $O/$SEEDS (default seeds).
#   MODE=windtl PART=a then PART=b: the check of the gradient per node of
#               the adjoint (checkpoint d of the field controls): the f64
#               tangent along a relative change of the forcing wind in the
#               box BOX (LAT0,LAT1,LON0,LON1, default the North Atlantic
#               30,65,-80,10; run --tangent WIND --wind-mask, the mask of
#               scripts/cal_ctrl.py mask in $O/mask_wind.f64), in two jobs
#               cut at SPLIT h (default 18) through the state of the
#               tangent run ($O/state_WINDR, about 64 GB, deleted after part
#               b), then the derivative of the cost along it
#               (cal_obs_iri.py eval on $O/val: $O/eval_windr.json) against
#               the sum of g_WIND of the adjoint over the box
#               (cal_ctrl.py on $O/cot_seeds/fields: $O/ctrl_windr.json).
# ROWS=alt makes the seeds of the altimeter part of J alone (cal_obs_iri.py
# seed --alt-only: $O/seeds_alt and $O/seeds_alt_mdD), and OPN names the
# operator in $C (default op_$W0.npz, as hpx_window_hpc.slurm builds it).
# BETADU (KNOTS:COEFS of hww3-prop --betadu, /, + or commas between the
# values, as sbatch --export splits at commas; with BIN a build that has
# it) makes BETAMAX depend on the trend of the forcing wind speed in the
# runs of the window; adj then prints dJ/dd_k (BETADU<k>). COT names the
# directory of the cotangents in $O (default cot_$SEEDS). MODE=clean
# removes the states and the cotangents of the spectra, and keeps the
# gradient fields per node and the logs of the parts.
# The parts go from the last to the first, each after the one before it:
#   v=$(sbatch --parsable --nice=100 --export=ALL,TAG=it1,W0=20190101,CMP=it1,MODE=value scripts/hpx_adjwin_hpc.slurm)
#   p=$(sbatch --parsable --nice=100 --dependency=afterok:$v --export=ALL,TAG=it1,W0=20190101,MODE=adj,PART=5 scripts/hpx_adjwin_hpc.slurm)
#   p=$(sbatch --parsable --nice=100 --dependency=afterok:$p --export=ALL,TAG=it1,W0=20190101,MODE=adj,PART=4 scripts/hpx_adjwin_hpc.slurm)
#   ... down to PART=0 (SEG divides 24: the states are written every SEG h
#   from 00h).
# The states (about 31 GB each) and the cotangents (31 GB each) stay in
# $O until the chain is done; MODE=clean removes them.
S=/scratch/jmdeloui/HWW3
G=${GRID:-$S/src_hpx/grids/glob_hpx1024}
B=${BIN:-$S/target_adj/release}
N=$S/struct/iri/work/namelists_IRIGLOB-7M.nml
FO=${FORCING:-$G/forcing}
CHAIN=${CHAIN:-$S/src_hpx/runs/hpxlong}
LEAD=${LEAD:-12}
COST=${COST:-24}
SEG=${SEG:-6}
: ${TAG:?set TAG} ${W0:?set W0 (YYYYMMDD)} ${MODE:?set MODE (value, seeds, adj, windtl or clean)}
PY=$S/pyenv/bin/python
SC=${SCRIPTS:-$S/src_adj/scripts}
C=$S/cal/hpx
O=$C/adj/$TAG/$W0
RST=$CHAIN/rst_$W0
H=$((LEAD + COST))
T0=$(date -u -d "$W0 +$LEAD hours" +%Y%m%d%H)
OP=$C/${OPN:-op_$W0.npz}
SEEDS=${SEEDS:-seeds}
SCREENF=${SCREENF:-${CMP:+$C/$CMP/$W0/eval.npz}}
SPLIT=${SPLIT:-18}
BOX=${BOX:-30,65,-80,10}
BETADU=$(echo "$BETADU" | tr "/+" ",,")
source /etc/profile.d/modules.sh
module load cuda/13.0.0
export CUDA_PATH=$(dirname $(dirname $(which nvcc)))
export RAYON_NUM_THREADS=$SLURM_CPUS_PER_TASK
export CAL_COLD_START=${CAL_COLD_START:-2018121200}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
mkdir -p $O $C/logs
cd $S
PAR="${BETAMAX:+--betamax $BETAMAX} --scale-par SDSC2:${FSDSC2:-1}+NLPROP:${FNLPROP:-1}+BJGAM:${FBJGAM:-1}${BETADU:+ --betadu $BETADU}"
W1=$(grep -io 'WCOR1 *= *[-+0-9.eEdD]*' $N | head -1 | sed 's/.*= *//; s/[dD]/e/; s/\.$//')
W2=$(grep -io 'WCOR2 *= *[-+0-9.eEdD]*' $N | head -1 | sed 's/.*= *//; s/[dD]/e/; s/\.$//')
[ -n "$W1" ] && [ -n "$W2" ] || { echo "no WCOR1, WCOR2 in $N"; exit 1; }
F="--wind $FO/wind.ww3 --current $FO/current.ww3 --ice $FO/ice.ww3 --sources $G/iri.params --ice-ref $N --ref1-ug --wcor $W1:$W2"
IN="--restart $RST.ww3 --itstep0 $(cat $RST.itstep 2>/dev/null) --icef-in $RST.icef.f64 $F"
tag() { date -u -d "$W0 +$1 hours" +%Y%m%d%H; }
echo "== $TAG window $W0 on $(basename $G): $LEAD h of lead-in, cost from $T0, $H h in parts of $SEG h; $PAR; MODE $MODE ${PART:+(part $PART, $SEEDS)}"
case $MODE in
  value)
    SECONDS=0
    $B/hww3-prop run $G $IN $PAR --f64 --out64 --out-from ${T0}0000 --hours $H --out $O/val --state-every $SEG --state-out $O/states > $O/val.log 2>&1
    grep -E "per model day|^state|ICEF|rror|panick" $O/val.log | grep -v "ice update" | tail -12
    echo "value run: $SECONDS s"
    if [ -n "$CMP" ]; then
      n=0; d=0
      for f in $O/val/hs_* $O/val/t02_*; do
        n=$((n + 1)); cmp -s "$f" "$C/$CMP/$W0/val/$(basename "$f")" || { d=$((d + 1)); echo "differs from $CMP: $(basename "$f")"; }
      done
      echo "against $C/$CMP/$W0/val: $n files, $d differ"
    fi ;&
  seeds)
    [ -d $O/val ] || { echo "no outputs $O/val (MODE=value first)"; exit 1; }
    set -o pipefail
    SX=""; SF=""
    if [ "$ROWS" = alt ]; then SX=_alt; SF=--alt-only; fi
    $PY $SC/cal_obs_iri.py eval $OP $G $O/val --json $O/eval_value.json --npz $O/eval_value.npz > $O/eval_value.log 2>&1 || { tail -3 $O/eval_value.log; exit 1; }
    grep -m1 '"J"' $O/eval_value.log
    $PY $SC/cal_obs_iri.py seed $OP $G $O/val $O/seeds$SX $SF | tail -3 || exit 1
    if [ -n "$SCREENF" ] && [ -f "$SCREENF" ]; then
      for d in $(echo ${SCREEN:-10} | tr "+," "  "); do
        $PY $SC/cal_obs_iri.py seed $OP $G $O/val $O/seeds${SX}_md$d --screen $SCREENF:$d $SF | tail -3 || exit 1
      done
    fi
    du -sh $O/states $O/seeds* ;;
  adj)
    : ${PART:?set PART}
    NP=$(( (H + SEG - 1) / SEG ))
    [ $PART -lt $NP ] || { echo "PART $PART: the window has $NP parts"; exit 1; }
    A=$((PART * SEG)); Z=$(( (PART + 1) * SEG )); [ $Z -gt $H ] && Z=$H
    TA=$(tag $A); TZ=$(tag $Z)
    CO=$O/${COT:-cot_$SEEDS}
    if [ $PART -eq 0 ]; then FROM="$IN"; else FROM="--state-in $O/states/$TA $F"; fi
    X=""
    [ $Z -lt $H ] && X="--ab-in $CO/$TZ"
    [ $PART -gt 0 ] && X="$X --ab-out $CO/$TA"
    mkdir -p $CO
    SECONDS=0
    $B/hww3-prop adj-grad $G $FROM $PAR --stop ${TZ}0000 --seeds $O/$SEEDS ${K1:+--k1 $K1} --fields-out $CO/fields $X > $CO/part$PART.log 2>&1
    rc=$?
    grep -vE "^\s*$|ice update" $CO/part$PART.log | tail -16
    echo "part $PART ($TA to $TZ): $SECONDS s, exit $rc"
    # the cotangents at the end of this part are no longer needed
    [ $rc -eq 0 ] && [ $Z -lt $H ] && rm -rf "${CO:?}/$TZ"
    exit $rc ;;
  windtl)
    : ${PART:?set PART (a or b)}
    M=$O/mask_wind.f64
    D=$O/tl_WINDR
    ST=$O/state_WINDR
    OUT="--f64 --out64 --out-from ${T0}0000 --tangent WIND --wind-mask $M"
    SECONDS=0
    case $PART in
      a)
        $PY $SC/cal_ctrl.py mask $G box:$BOX $M || exit 1
        rm -rf "${ST:?}"
        $B/hww3-prop run $G $IN $PAR $OUT --hours $SPLIT --out $D --state-out $ST > $O/tl_WINDR_a.log 2>&1
        rc=$?
        grep -E "per model day|^state|wind-mask|weighted|ICEF|rror|panick" $O/tl_WINDR_a.log | grep -v "ice update" | tail -8
        echo "part a: $SECONDS s, exit $rc"
        [ $rc = 0 ] && [ -f $ST/state.json ] || exit 1 ;;
      b)
        [ -f $ST/state.json ] || { echo "no state $ST (PART=a first)"; exit 1; }
        $B/hww3-prop run $G --state-in $ST $F $PAR $OUT --hours $((H - SPLIT)) --out $D > $O/tl_WINDR_b.log 2>&1
        rc=$?
        grep -E "per model day|^state|weighted|rror|panick" $O/tl_WINDR_b.log | grep -v "ice update" | tail -8
        echo "part b: $SECONDS s, exit $rc"
        [ $rc = 0 ] || exit 1
        rm -rf "${ST:?}"
        $PY $SC/cal_obs_iri.py eval $OP $G $O/val WINDR:$D --json $O/eval_windr.json | tail -3
        if [ -d $O/cot_seeds/fields ]; then
          $PY $SC/cal_ctrl.py $O/cot_seeds/fields $G mask:$M WIND --json $O/ctrl_windr.json
        else
          echo "no gradient fields $O/cot_seeds/fields yet (MODE=adj down to PART=0)"
        fi ;;
      *) echo "PART: a or b"; exit 1 ;;
    esac ;;
  clean)
    rm -rf "${O:?}/states" "${O:?}/state_WINDR"
    for c in "${O:?}"/cot_*; do
      rm -rf "${c:?}"/20[0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]
    done
    du -sh $O ;;
esac

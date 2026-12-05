#!/bin/bash
#SBATCH -J hww3_calw
#SBATCH -p gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH -t 02:00:00
#SBATCH -o /scratch/jmdeloui/HWW3/cal/iri/logs/calw_%j.log
# One window of the calibration of the ST4 parameters on the coupled IRI
# grids (IRIGLOB-7M, ARC-15KM, ANTARC-15KM on one A100, item 6), in double
# precision: from the restarts of the f32 chain of
# scripts/iri_long_gpu_hpc.slurm at W0 (YYYYMMDD, 00h: CHAIN/rst_W0 with the
# floe diameters of IS2), LEAD hours without observations (default 12),
# then COST hours of cost (default 24), with the parameters BETAMAX, FSDSC2,
# FNLPROP, FBJGAM, BETAU as scripts/cal_run_hpc.slurm, in
# $S/cal/iri/TAG/W0:
#   MODE=value: the value run of the adjoint (hww3-prop adj-grad-multi
#     --value-out, the run the adjoint takes back), the operators of the
#     window if none yet ($S/cal/iri/op_W0.npz, built once from the first
#     value run and kept, as cal_obs.py), and the cost (eval.json);
#     without L3 files in L3 yet, the run only: the operators and the cost
#     are then made on CPU from $O/val (the lines printed by the job);
#   MODE=tangent: the tangent run along TANGENT (multi --f64 --tangent,
#     outputs of the cost window only), then the derivatives of the cost
#     along every tangent of the window run so far (eval.json, eval.npz for
#     scripts/cal_iri.py merge and scripts/cal_gn.py), the value run of
#     MODE=value of the same TAG being there (the derivatives only once the
#     operators of the window exist);
#   MODE=adjoint: the seeds from that value run (cal_obs_iri.py seed), then
#     adj-grad-multi with the first level of checkpoints on disk ($O/ckpt,
#     removed at the end) every K1 intervals (default 6): dJ/dln p of
#     BETAMAX, SDSC2, NLPROP, BJGAM (grad.json), and the check against the
#     tangents of the same TAG where they were run (cal_iri.py check).
# EXTRA: options of multi for every run of the window, the same in all of
# them, e.g. EXTRA="--srce-cuda --dia-unit-dn --uq-weights" (958 s per model
# day against 1,676 for the value run in double precision, job 5655743;
# --srce-cuda acts on the value runs and the value runs of the adjoint, whose
# source adjoint replays that same CUDA C value kernel).
# EXCLUDE (CSV of buoys left out) and HUBER (threshold of the Huber loss in
# observation errors): options of cal_obs_iri.py build for the operators.
# Memory: value and tangent runs within 96 GB of host memory; the adjoint
# of a window of 36 h about 180 GB of host memory with K1 = 6 and 260 GB of
# disk (sbatch --mem=200G).
#   sbatch --nice=100 --export=ALL,TAG=it0,W0=20190101,MODE=value scripts/cal_iri_window_hpc.slurm
#   sbatch --nice=100 --export=ALL,TAG=it0,W0=20190101,MODE=tangent,TANGENT=BETAMAX scripts/cal_iri_window_hpc.slurm
#   sbatch --nice=100 --time=06:00:00 --mem=200G --export=ALL,TAG=it0,W0=20190101,MODE=adjoint scripts/cal_iri_window_hpc.slurm
S=/scratch/jmdeloui/HWW3
A=$S/struct/agent_uq
B=${BIN:-$S/opt/bin_cpl4}
N=$S/struct/iri/work/namelists_IRIGLOB-7M.nml
FORCING=${FORCING:-$A/forcing_long}
CHAIN=${CHAIN:-$A/runs/irilong}
L3=${L3:-$S/obs/l3_2019}
BUOYS=${BUOYS:-$S/obs/insitu_2019/janfeb}
LEAD=${LEAD:-12}
COST=${COST:-24}
: ${TAG:?set TAG} ${W0:?set W0 (YYYYMMDD)} ${MODE:?set MODE (value, tangent or adjoint)}
PY=$S/pyenv/bin/python
C=$S/cal/iri
O=$C/$TAG/$W0
RST=$CHAIN/rst_$W0
H=$((LEAD + COST))
T0=$(date -u -d "$W0 +$LEAD hours" +%Y%m%d%H)
T1=$(date -u -d "$W0 +$((H - 1)) hours" +%Y%m%d%H)
OP=$C/op_$W0.npz
source /etc/profile.d/modules.sh
module load cuda/13.0.0
export CUDA_PATH=$(dirname $(dirname $(which nvcc)))
export RAYON_NUM_THREADS=$SLURM_CPUS_PER_TASK
export CAL_COLD_START=${CAL_COLD_START:-2018121200}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
mkdir -p $O $C/logs
cd $S
[ -f $RST/restart_IRIGLOB-7M.ww3 ] || { echo "no restarts in $RST"; exit 1; }
PAR="${BETAMAX:+--betamax $BETAMAX} --scale-par SDSC2:${FSDSC2:-1}+NLPROP:${FNLPROP:-1}+BJGAM:${FBJGAM:-1}"
[ -n "$BETAU" ] && PAR="$PAR --betau $(echo $BETAU | tr / ,) ${BETAU_GRID:+--betau-grid $BETAU_GRID}"
X="${EXTRA:-}"
echo "== $TAG window $W0: $LEAD h of lead-in, cost $T0 to $T1; $PAR $X; MODE $MODE ${TANGENT:+($TANGENT)}"
echo '{"grids": [' > $O/conf.json
sep=""
for g in IRIGLOB-7M ARC-15KM ANTARC-15KM; do
  [ -f $C/$g.params ] || $B/hww3-src build-params $A/grids/${g}_uq $N $C/$g.params > /dev/null || exit 1
  F="\"wind\": \"$FORCING/wind_$g.ww3\", \"current\": \"$FORCING/current_$g.ww3\""
  [ -f $FORCING/ice_$g.ww3 ] && F="$F, \"ice\": \"$FORCING/ice_$g.ww3\""
  echo "$sep{\"name\": \"$g\", \"dir\": \"$A/grids/${g}_uq\", \"restart\": \"$RST/restart_$g.ww3\", $F, \"sources\": \"$C/$g.params\", \"ice_ref\": \"$N\"}" >> $O/conf.json
  sep=","
done
echo "], \"restart_struct\": true, \"scrip\": [\"$A/scrip/002_001\", \"$A/scrip/003_001\"]}" >> $O/conf.json
OBSOPT="--l3 $L3 --buoys $BUOYS ${EXCLUDE:+--exclude $EXCLUDE} ${HUBER:+--huber $HUBER}"
case $MODE in
  value)
    $B/hww3-prop adj-grad-multi $O/conf.json --hours $H --value-out $O/val --icef-in $RST $PAR $X 2>&1 | grep -E "value run|ICEF|rror"
    if [ ! -f $OP ] && [ -z "$(find $L3 -name '*.nc' -print -quit 2>/dev/null)" ]; then
      echo "no L3 files in $L3 yet: operators and cost later, on CPU:"
      echo "  $PY scripts/cal_obs_iri.py build $OP $O/conf.json $O/val $T0 $T1 $OBSOPT"
      echo "  $PY scripts/cal_obs_iri.py eval $OP $O/conf.json $O/val --json $O/eval_value.json"
      exit 0
    fi
    [ -f $OP ] || $PY scripts/cal_obs_iri.py build $OP $O/conf.json $O/val $T0 $T1 $OBSOPT || exit 1
    $PY scripts/cal_obs_iri.py eval $OP $O/conf.json $O/val --json $O/eval_value.json | head -40
    ;;
  tangent)
    : ${TANGENT:?set TANGENT}
    [ -d $O/val ] || { echo "no value run in $O/val (MODE=value first)"; exit 1; }
    $B/hww3-prop multi $O/conf.json --f64 --out64 --hours $H --tangent $TANGENT --icef-in $RST --out-from ${T0}0000 \
      --out $O/tl_$TANGENT $PAR $X 2>&1 | grep -E "sync intervals|ICEF|rror"
    TL=""
    for d in $O/tl_*; do TL="$TL ${d##*/tl_}:$d"; done
    [ -f $OP ] || { echo "no operators $OP yet: the derivatives later, on CPU:"
                    echo "  $PY scripts/cal_obs_iri.py eval $OP $O/conf.json $O/val$TL --json $O/eval.json --npz $O/eval.npz"; exit 0; }
    $PY scripts/cal_obs_iri.py eval $OP $O/conf.json $O/val $TL --json $O/eval.json --npz $O/eval.npz | tail -8
    ;;
  adjoint)
    [ -d $O/val ] || { echo "no value run in $O/val (MODE=value first)"; exit 1; }
    $PY scripts/cal_obs_iri.py seed $OP $O/conf.json $O/val $O/seeds || exit 1
    $B/hww3-prop adj-grad-multi $O/conf.json --hours $H --seeds $O/seeds --icef-in $RST --ckpt-dir $O/ckpt --k1 ${K1:-6} $PAR $X \
      > $O/grad.txt 2>&1
    grep -E "adj-grad-multi from|dJ/d|ICEF|rror|least free" $O/grad.txt
    rm -rf "${O:?}/ckpt"
    [ -f $O/eval.json ] && $PY scripts/cal_iri.py check $O/eval.json $O/grad.txt
    ;;
  *) echo "MODE: value, tangent or adjoint"; exit 1 ;;
esac

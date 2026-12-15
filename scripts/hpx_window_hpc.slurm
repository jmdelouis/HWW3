#!/bin/bash
#SBATCH -J hww3_hpxwin
#SBATCH -p gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH -t 01:30:00
#SBATCH -o /scratch/jmdeloui/HWW3/cal/hpx/logs/hpxwin_%j.log
#
# One window of the calibration of the ST4 parameters on a global HEALPix
# grid (default glob_hpx1024), in double precision, the counterpart of
# scripts/cal_iri_window_hpc.slurm: from the restart of the f32 chain of
# scripts/hpx_long_gpu_hpc.slurm at W0 (YYYYMMDD, 00h: CHAIN/rst_W0.ww3 with
# its .itstep and the floe diameters of IS2, .icef.f64), LEAD hours without
# observations (default 12), then COST hours of cost (default 24), with the
# parameters BETAMAX, FSDSC2, FNLPROP, FBJGAM, BETAU as
# scripts/cal_iri_window_hpc.slurm, in $S/cal/hpx/TAG/W0:
#   MODE=value: the value run (hww3-prop run --f64 --out64, outputs of the
#     cost window only, in $O/val; about 55 min at 2,173 s per model day,
#     job 5832412), then the cost (eval_value.json) if the operators of the
#     window exist ($S/cal/hpx/op_W0.npz). They are built once, on the login
#     node, from the first run of the window that holds the values of the
#     cost window (the build line the job prints, with EXCLUDE and HUBER),
#     and kept for every later run;
#   MODE=tangent, TANGENT=P, PART=a then PART=b: the tangent run along P
#     (--f64 --tangent P) in two jobs of about 50 min (3,629 s per model
#     day, job 5832509): part a runs the first SPLIT hours (default 18)
#     from the restart and writes the state of the run at its end
#     (--state-out $O/state_P, about 64 GB: spectra, tangent and the rest
#     in double precision); part b continues from it (--state-in) to the
#     end of the window, bit for bit as one run, then deletes the state and
#     computes the derivatives of the cost along every complete tangent of
#     the window (eval.json, eval.npz for scripts/cal_iri.py merge and
#     scripts/cal_gn.py), once the operators exist.
# The values of the cost (and of the operators' build) are those of $O/val
# when it is complete, else those of the first complete tangent run (an f64
# tangent run writes the values too, hs_ and t02_), so that the first
# iteration needs no value run.
# OPN: the operators of the cost in $S/cal/hpx (default op_W0.npz; for
# instance opalt_W0.npz, built with BUOYS empty); SCRIPTS: the directory of
# the Python scripts (default src_hpx/scripts).
# BETADU: BETAMAX(dU/dt), hww3-prop --betadu KNOTS:COEFS with / between the
# values (sharing BETAU_GRID; TANGENT=BETADU<k> for its coefficients), with
# BIN a build that has it (target_bdu).
# EXTRA: options of run for every run of the window, the same in all.
# EXCLUDE (CSV of buoys left out, default configs/buoy_exclude_iri.csv) and
# HUBER (threshold of the Huber loss in observation errors, default 1.5):
# options of cal_obs_iri.py build, the cost of the IRI windows; build takes
# the grid directory in place of the configuration of multi. The Python
# scripts are those of SCRIPTS (cal_obs_iri.py, cal_obs.py,
# validate_buoys.py).
# Disk: about 3.6 GB per tangent run and 1.8 GB per value run (f64 and f32
# fields of 25 hours), plus the state of a tangent between its parts.
#   sbatch --nice=100 --export=ALL,TAG=it0,W0=20190101,MODE=value scripts/hpx_window_hpc.slurm
#   a=$(sbatch --parsable --nice=100 --export=ALL,TAG=it0,W0=20190101,MODE=tangent,TANGENT=BETAMAX,PART=a scripts/hpx_window_hpc.slurm)
#   sbatch --nice=100 --dependency=afterok:$a --export=ALL,TAG=it0,W0=20190101,MODE=tangent,TANGENT=BETAMAX,PART=b scripts/hpx_window_hpc.slurm
# scripts/hpx_window_lines.sh prints the lines of whole windows.
S=/scratch/jmdeloui/HWW3
G=${GRID:-$S/src_hpx/grids/glob_hpx1024}
B=${BIN:-$S/target_hpx/release}
N=$S/struct/iri/work/namelists_IRIGLOB-7M.nml
FO=${FORCING:-$G/forcing}
CHAIN=${CHAIN:-$S/src_hpx/runs/hpxlong}
L3=${L3:-$S/obs/l3_2019}
BUOYS=${BUOYS-$S/obs/insitu_2019/janfeb}  # BUOYS= (empty): a cost of the altimeters alone
LEAD=${LEAD:-12}
COST=${COST:-24}
SPLIT=${SPLIT:-18}
: ${TAG:?set TAG} ${W0:?set W0 (YYYYMMDD)} ${MODE:?set MODE (value or tangent)}
EXCLUDE=${EXCLUDE-$S/configs/buoy_exclude_iri.csv}
HUBER=${HUBER-1.5}
PY=$S/pyenv/bin/python
SC=${SCRIPTS:-$S/src_hpx/scripts}
C=$S/cal/hpx
O=$C/$TAG/$W0
RST=$CHAIN/rst_$W0
H=$((LEAD + COST))
T0=$(date -u -d "$W0 +$LEAD hours" +%Y%m%d%H)
T1=$(date -u -d "$W0 +$((H - 1)) hours" +%Y%m%d%H)
OP=$C/${OPN:-op_$W0.npz}
source /etc/profile.d/modules.sh
module load cuda/13.0.0
export CUDA_PATH=$(dirname $(dirname $(which nvcc)))
export RAYON_NUM_THREADS=$SLURM_CPUS_PER_TASK
export CAL_COLD_START=${CAL_COLD_START:-2018121200}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
mkdir -p $O $C/logs
cd $S
PAR="${BETAMAX:+--betamax $BETAMAX} --scale-par SDSC2:${FSDSC2:-1}+NLPROP:${FNLPROP:-1}+BJGAM:${FBJGAM:-1}"
[ -n "$BETAU" ] && PAR="$PAR --betau $(echo $BETAU | tr / ,) ${BETAU_GRID:+--betau-grid $BETAU_GRID}"
[ -n "$BETADU" ] && PAR="$PAR --betadu $(echo $BETADU | tr / ,)${BETAU_GRID:+ --betau-grid $BETAU_GRID}"
X="${EXTRA:-}"
# WCOR of the IRI namelists (W3UWND: UA + (UA - WCOR1) WCOR2 where UA >=
# WCOR1), as the UQ grids of multi read it; run applies it on an
# unstructured grid only with --wcor
W1=$(grep -io 'WCOR1 *= *[-+0-9.eEdD]*' $N | head -1 | sed 's/.*= *//; s/[dD]/e/; s/\.$//')
W2=$(grep -io 'WCOR2 *= *[-+0-9.eEdD]*' $N | head -1 | sed 's/.*= *//; s/[dD]/e/; s/\.$//')
[ -n "$W1" ] && [ -n "$W2" ] || { echo "no WCOR1, WCOR2 in $N"; exit 1; }
F="--wind $FO/wind.ww3 --current $FO/current.ww3 --ice $FO/ice.ww3 --sources $G/iri.params --ice-ref $N --ref1-ug --wcor $W1:$W2"
IN="--restart $RST.ww3 --itstep0 $(cat $RST.itstep 2>/dev/null) --icef-in $RST.icef.f64 $F"
OUT="--f64 --out64 --out-from ${T0}0000"
OBSOPT="--l3 $L3 ${BUOYS:+--buoys $BUOYS} ${EXCLUDE:+--exclude $EXCLUDE} ${HUBER:+--huber $HUBER}"
echo "== $TAG window $W0 on $(basename $G): $LEAD h of lead-in, cost $T0 to $T1; $PAR $X; MODE $MODE ${TANGENT:+($TANGENT, part $PART)}"
start_files() {
  for f in $RST.ww3 $RST.itstep $RST.icef.f64; do
    [ -f $f ] || { echo "missing $f (the chain of scripts/hpx_long_gpu_hpc.slurm first)"; exit 1; }
  done
}
# the cost, and the derivatives along the complete tangents, once the operators exist
evaluate() {
  local val="" tl="" d
  [ -f $O/val/hs_$T1.f64 ] && val=$O/val
  for d in $O/tl_*; do
    [ -f $d/dhs_$T1.f64 ] || continue
    tl="$tl ${d##*/tl_}:$d"
    [ -z "$val" ] && val=$d
  done
  [ -n "$val" ] || { echo "no complete run of the window yet"; return 0; }
  echo "values of the cost: $val"
  if [ ! -f $OP ]; then
    echo "no operators $OP yet: build them on the login node, then the cost:"
    echo "  $PY $SC/cal_obs_iri.py build $OP $G $val $T0 $T1 $OBSOPT"
    echo "  $PY $SC/cal_obs_iri.py eval $OP $G $val$tl --json $O/eval.json --npz $O/eval.npz"
    return 0
  fi
  if [ -z "$tl" ]; then
    $PY $SC/cal_obs_iri.py eval $OP $G $val --json $O/eval_value.json | head -40
  else
    $PY $SC/cal_obs_iri.py eval $OP $G $val $tl --json $O/eval.json --npz $O/eval.npz | tail -8
  fi
}
SECONDS=0
case $MODE in
  value)
    start_files
    $B/hww3-prop run $G $IN $OUT --hours $H --out $O/val $PAR $X > $O/val.log 2>&1
    rc=$?
    grep -E "per model day|ICEF|rror|panick" $O/val.log | grep -v "ice update" | tail -8
    echo "value run: $SECONDS s, exit $rc"
    [ $rc = 0 ] || exit 1
    evaluate
    ;;
  tangent)
    : ${TANGENT:?set TANGENT} ${PART:?set PART (a or b)}
    D=$O/tl_$TANGENT
    ST=$O/state_$TANGENT
    case $PART in
      a)
        start_files
        rm -rf "${ST:?}"
        $B/hww3-prop run $G $IN $OUT --tangent $TANGENT --hours $SPLIT --out $D --state-out $ST $PAR $X > $O/tl_${TANGENT}_a.log 2>&1
        rc=$?
        grep -E "per model day|^state|ICEF|rror|panick" $O/tl_${TANGENT}_a.log | grep -v "ice update" | tail -8
        du -sh $ST 2>/dev/null
        echo "part a: $SECONDS s, exit $rc"
        [ $rc = 0 ] && [ -f $ST/state.json ] || exit 1
        ;;
      b)
        [ -f $ST/state.json ] || { echo "no state $ST (PART=a first)"; exit 1; }
        $B/hww3-prop run $G --state-in $ST $F $OUT --tangent $TANGENT --hours $((H - SPLIT)) --out $D $PAR $X > $O/tl_${TANGENT}_b.log 2>&1
        rc=$?
        grep -E "per model day|^state|rror|panick" $O/tl_${TANGENT}_b.log | grep -v "ice update" | tail -8
        echo "part b: $SECONDS s, exit $rc"
        [ $rc = 0 ] && [ -f $D/dhs_$T1.f64 ] || exit 1
        rm -rf "${ST:?}"
        evaluate
        ;;
      *) echo "PART: a or b"; exit 1 ;;
    esac
    ;;
  *) echo "MODE: value or tangent"; exit 1 ;;
esac
df -h $C | tail -1

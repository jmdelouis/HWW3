#!/bin/bash
# The jobs of a point of scripts/cal_lbfgs.py on the global HEALPix grid,
# printed (not submitted): one line of sbatch arguments per job of
# scripts/hpx_adjwin_hpc.slurm, or the arguments of cal_lbfgs.py observe.
#   bash scripts/hpx_lbfgs_lines.sh value TAG EXPORT [W0 ...]  the value run of each window at the point
#        of EXPORT (cal_lbfgs.py export STATE EXPORT), with its cost and its seeds
#   bash scripts/hpx_lbfgs_lines.sh adj TAG EXPORT [W0 ...]    the parts of the adjoint of each window,
#        from the last to the first (once cal_lbfgs.py has accepted the point)
#   bash scripts/hpx_lbfgs_lines.sh j TAG [W0 ...]             --j of observe (the cost of the value runs)
#   bash scripts/hpx_lbfgs_lines.sh grad TAG [W0 ...]          --grad of observe (the gradient of the adjoint)
# The windows are those of January by default, the runs in
# $S/cal/hpx/adj/TAG/W0; the operators are OPN_W0.npz (default opalt, the
# altimeters alone) and the cost is the Huber loss of all their rows (the
# seeds seeds_alt, ROWS=alt); with D > 0 (default 0), the rows of the screen
# --max-deriv D of the tangents of $S/cal/hpx/SCR/W0/eval.npz (default
# it1alt) alone, the same at every point (the seeds seeds_mdD). BIN (default
# target_bdu2) and SCRIPTS (default src_bdu/scripts) as in
# hpx_adjwin_hpc.slurm. After the adjoint (or a rejected value run),
# MODE=clean of each window removes its states.
S=/scratch/jmdeloui/HWW3
STAGE=${1:?value, adj, j or grad}
TAG=${2:?TAG}
shift 2
case $STAGE in
  value|adj) EXP=${1:?EXPORT (cal_lbfgs.py export)}; shift; V=$(head -1 "$EXP") ;;
esac
WINDOWS=${*:-20190101 20190109 20190117 20190125}
OPN=${OPN:-opalt}
SCR=${SCR:-it1alt}
D=${D:-0}
BIN=${BIN:-$S/target_bdu2/release}
SB=${SCRIPTS:-$S/src_bdu/scripts}
NP=$(( (${LEAD:-12} + ${COST:-24} + ${SEG:-6} - 1) / ${SEG:-6} ))
for w in $WINDOWS; do
  if [ "$D" = 0 ]; then
    SD=seeds_alt; X="ROWS=alt"; JS=""
  else
    SD=seeds_md$D; X="SCREENF=$S/cal/hpx/$SCR/$w/eval.npz,SCREEN=$D"; JS=":$S/cal/hpx/$SCR/$w/eval.npz:$D"
  fi
  E="--export=ALL,$V,TAG=$TAG,W0=$w,BIN=$BIN,SCRIPTS=$SB,OPN=${OPN}_$w.npz,$X"
  case $STAGE in
    value) echo "$E,MODE=value $SB/hpx_adjwin_hpc.slurm" ;;
    adj)
      for p in $(seq $((NP - 1)) -1 0); do
        echo "$E,MODE=adj,PART=$p,SEEDS=$SD $SB/hpx_adjwin_hpc.slurm"
      done ;;
    j) printf -- "--j %s:%s%s " $w $S/cal/hpx/adj/$TAG/$w/eval_value.npz "$JS" ;;
    grad) printf -- "--grad %s:%s " $w $S/cal/hpx/adj/$TAG/$w/cot_$SD ;;
    *) echo "STAGE: value, adj, j or grad"; exit 1 ;;
  esac
done
case $STAGE in j|grad) echo ;; esac

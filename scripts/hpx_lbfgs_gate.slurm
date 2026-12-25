#!/bin/bash
#SBATCH -J hww3_lbgate
#SBATCH -p cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH -t 00:20:00
#SBATCH -o /scratch/jmdeloui/HWW3/cal/hpx/logs/lbgate_%j.log
#
# The test of a trial of the L-BFGS loop (scripts/cal_lbfgs.py observe) as a
# job of the queue, so that a whole step can be queued at once: the value runs
# of the trial, this job, and the parts of the adjoint as files .job.hold,
# which the runner of the queue ignores. If the trial is accepted, the parts
# are released (.job.hold to .job); if it is rejected, they stay held and the
# state holds the next, shorter trial.
#   STATE     the state of the loop, in $S/cal/hpx/adj (it2bdu/lbfgs3.json)
#   TAG       the trial, in $S/cal/hpx/adj (it2bdu/k2t0), with TAG.export
#   WINDOWS   the windows of the state, with + between them
#   GROUP     the parts are *_GROUP-*_part?.job.hold in the lanes QUEUES
#   CHECK     a window outside the cost (none by default) whose J is only
#             watched: with REFS (tags, + between them), the parts stay held
#             if its J is more than CHECKMAX percent (default 0.3) above that
#             of one of them, whatever the test of the trial says
#   SCR, D    the screen of the rows, as for scripts/hpx_lbfgs_lines.sh
# One such job goes after the value runs of each lane: that which finds a
# value run missing does nothing, the last one does the test, and once the
# test is made the others do nothing.
S=/scratch/jmdeloui/HWW3
C=$S/cal/hpx/adj
PY=$S/pyenv/bin/python
SB=${SCRIPTS:-$S/src_bdu/scripts}
QUEUES=${QUEUES:-$S/src_hpx/logs/gpuq $S/src_hpx/logs/gpuqb}
: ${STATE:?set STATE} ${TAG:?set TAG} ${WINDOWS:?set WINDOWS} ${GROUP:?set GROUP}
export SCR=${SCR:-it1alt} D=${D:-0}
ST=$C/$STATE
W=$(echo "$WINDOWS" | tr "+" " ")
cd $S
exec 9> $ST.lock
flock 9
[ "$($PY -I $SB/cal_lbfgs.py export $ST)" = "$(head -1 $C/$TAG.export)" ] || { echo "the pending point of $STATE is not $TAG: nothing to do"; exit 0; }
grep -q '"kind": "trial"' <<< "$($PY -I -c 'import json, sys; print(json.dumps({"kind": json.load(open(sys.argv[1]))["pending"]["kind"]}))' $ST)" || { echo "$TAG is already tested: nothing to do"; exit 0; }
for w in $W $CHECK; do
  $PY -I -c 'import sys, numpy as np; e = np.load(sys.argv[1]); [e[k] for k in e.files]' $C/$TAG/$w/eval_value.npz 2> /dev/null || { echo "$TAG: no cost of $w yet: nothing to do"; exit 0; }
done
cp -p $ST $ST.$(basename $TAG)_pending
$PY -I $SB/cal_lbfgs.py observe $ST $(bash $SB/hpx_lbfgs_lines.sh j $TAG $W) || { cp -p $ST.$(basename $TAG)_pending $ST; echo "observe failed: the state is put back"; exit 1; }
$PY -I - "$SB" "$ST" "$C" "$TAG" "$CHECK" "$REFS" "${CHECKMAX:-0.3}" "$S/cal/hpx/$SCR" "$D" <<'PY'
import json
import sys

sb, st, c, tag, check, refs, mx, scr, md = sys.argv[1:]
sys.path.insert(0, sb)
sys.dont_write_bytecode = True
from cal_lbfgs import window_cost

s = json.load(open(st))
ok = bool(s["pending"]) and s["pending"]["kind"] == "accepted"
print("trial %s: %s" % (tag, "accepted" if ok else "rejected"))
rise = False
if check:
    screen = "%s/%s/eval.npz" % (scr, check) if float(md) > 0 else None
    cost = lambda t: window_cost("%s/%s/%s/eval_value.npz" % (c, t, check), screen, float(md))
    j = cost(tag)
    for r in [r for r in refs.split("+") if r]:
        j0 = cost(r)
        pc = 100 * (j["J"] / j0["J"] - 1)
        up = pc > float(mx)
        rise = rise or up
        print("check %s: J %.2f against %.2f at %s: %+.3f %% (all rows %+.3f %%), limit %+.3g %%: %s" % (
            check, j["J"], j0["J"], r, pc, 100 * (j["J_all"] / j0["J_all"] - 1), float(mx), "ABOVE" if up else "ok"))
sys.exit(0 if ok and not rise else 3)
PY
case $? in
  0) ;;
  3) echo "the parts of $GROUP stay held"; exit 0 ;;
  *) echo "the check failed: the parts of $GROUP stay held"; exit 1 ;;
esac
n=0
for q in $QUEUES; do
  for f in $q/*_$GROUP-*_part[0-9].job.hold; do
    [ -f "$f" ] && mv "$f" "${f%.hold}" && n=$((n + 1))
  done
done
echo "$n parts of $GROUP released"

#!/bin/bash
#SBATCH -J hww3_hpxadj
#SBATCH -p gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=400G
#SBATCH -t 01:30:00
#SBATCH -o /scratch/jmdeloui/HWW3/cal/hpx/logs/hpxadj_%j.log
#
# The adjoint of the steps of a global HEALPix grid in double precision
# (the lean plan of the memory of hww3-prop adj-step, milestone M4), part
# by part (PARTS, default "aqua regress lean step", or joined by + as in
# PARTS=lean+step):
#   aqua    on the aquaplanet (grids/aqua128, ring triangles, no coast, no
#           ice): the dot tests of the kernels of the lean plan (adj-lean:
#           one W3KTP3 call taken back in batches of 20,000 nodes, the
#           geographic adjoint of frequencies 1, 21 and 36 with all the
#           states of the sub-steps kept and with the fewest slots), then
#           adj-step over 2 steps with the plan by default (roomy), the same
#           with the build before the lean plan (BASE: the same table) and
#           with --lean --batch 20000;
#   regress grid v5 K=4 and the aquaplanet against BASE: 2 h of value and
#           1 h of the f64 tangent along BETAMAX, file by file (the options
#           of run now shared with the adjoint commands);
#   lean    adj-lean on GRID from the restart of the chain at W0 (the
#           window's inputs: the ice step, REF1 on the unstructured grid,
#           WCOR): W3KTP3 in batches, the geographic adjoint of frequencies
#           1, 21 and 36, and the shoreline reflection with the scalars of
#           the run and with REFFREQ 1;
#   step    adj-step on GRID over STEPS steps (default 1) from the same
#           restart, in the lean plan (taken by default with --ref1-ug): the
#           dot products for the spectra, BETAMAX, SDSC2, NLPROP, BJGAM and
#           ICEF, with the times of each part and the peak of the GPU memory;
#   src     hww3-src adj-src on the harness of 8 January (m2) with
#           BETAMAX(dU/dt) (BDU), alone and with BETAMAX(U): the CUDA C
#           adjoint of the source terms against the CubeCL tangent, the
#           direction BETADU included;
#   trend   a 6 h run on GRID from the restart with BETAMAX(dU/dt) (BDU),
#           its trend of the forcing wind speed (udot_*.f32) against the
#           definition of scripts/p0_compare.py --wind at every node
#           (scripts/wind_trend_check.py);
#   split   the f64 tangent along STL (default BETADU3) on GRID from the
#           restart with BETAMAX(dU/dt) (BDU), 3 h in one run against 2 h
#           with --state-out then 1 h with --state-in, as the parts a and b
#           of scripts/hpx_window_hpc.slurm: the files of both, bit for bit
#           (the trend of the wind speed taken up from the state).
# With BDU (KNOTS:COEFS of hww3-prop --betadu, + or commas between the
# values, as sbatch --export splits at commas), adj-step on the aquaplanet
# (with BIN) and on GRID runs with BETAMAX(dU/dt): two more directions, the
# coefficients of its curve and the forcing wind at every node.
#   sbatch --nice=100 --export=ALL,W0=20190101 scripts/hpx_adj_hpc.slurm
# BIN (default target_adj), BASE (default target_hpx), SCRIPTS (default
# src_adj/scripts), GRID (default
# src_hpx/grids/glob_hpx1024), CHAIN (default src_hpx/runs/hpxlong),
# BETAMAX, FSDSC2, FNLPROP, FBJGAM as in scripts/hpx_window_hpc.slurm.
S=/scratch/jmdeloui/HWW3
G=${GRID:-$S/src_hpx/grids/glob_hpx1024}
B=${BIN:-$S/target_adj/release}
BASE=${BASE:-$S/target_hpx/release}
N=$S/struct/iri/work/namelists_IRIGLOB-7M.nml
FO=${FORCING:-$G/forcing}
CHAIN=${CHAIN:-$S/src_hpx/runs/hpxlong}
W0=${W0:-20190101}
RST=$CHAIN/rst_$W0
A=$S/src_hpx/grids/aqua128
O=$S/cal/hpx/adj/$SLURM_JOB_ID
PY=$S/pyenv/bin/python
SC=${SCRIPTS:-$S/src_adj/scripts}
BDU=${BDU//+/,}
XB=${BDU:+--betadu $BDU}
source /etc/profile.d/modules.sh
module load cuda/13.0.0
export CUDA_PATH=$(dirname $(dirname $(which nvcc)))
export RAYON_NUM_THREADS=$SLURM_CPUS_PER_TASK
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
mkdir -p $O
cd $S
W1=$(grep -io 'WCOR1 *= *[-+0-9.eEdD]*' $N | head -1 | sed 's/.*= *//; s/[dD]/e/; s/\.$//')
W2=$(grep -io 'WCOR2 *= *[-+0-9.eEdD]*' $N | head -1 | sed 's/.*= *//; s/[dD]/e/; s/\.$//')
[ -n "$W1" ] && [ -n "$W2" ] || { echo "no WCOR1, WCOR2 in $N"; exit 1; }
PAR="${BETAMAX:+--betamax $BETAMAX} --scale-par SDSC2:${FSDSC2:-1}+NLPROP:${FNLPROP:-1}+BJGAM:${FBJGAM:-1}"
F="--wind $FO/wind.ww3 --current $FO/current.ww3 --ice $FO/ice.ww3 --sources $G/iri.params --ice-ref $N --ref1-ug --wcor $W1:$W2"
IN="--restart $RST.ww3 --itstep0 $(cat $RST.itstep 2>/dev/null) --icef-in $RST.icef.f64 $F $PAR"
AQ="--restart $A/smooth1m.ww3 --start 20190101000000 --wind $A/wind.ww3 --sources $A/iri.params"
peak() {
  # peak TAG CMD...: run CMD with the GPU memory sampled, print the peak above the start
  local tag=$1
  shift
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 200 > $O/mem_$tag.txt &
  local mp=$!
  sleep 1
  "$@"
  local rc=$?
  sleep 1
  kill $mp
  awk -v t=$tag 'NR == 1 {b = $1} {if ($1 > m) m = $1} END {printf "== GPU memory %s: %d MiB at the start, peak %d MiB (+%d MiB)\n", t, b, m, m - b}' $O/mem_$tag.txt
  return $rc
}
for part in $(echo ${PARTS:-aqua regress lean step} | tr "+" " "); do
  SECONDS=0
  echo "== part $part ($(date +%H:%M:%S))"
  case $part in
    aqua)
      $B/hww3-prop adj-lean $A $AQ --iks 0,20,35 --batch 20000 2>&1 | grep -vE "^\s*$|^\{" | tail -20
      for c in new base lean; do
        bin=$B; X=""
        [ $c = base ] && bin=$BASE
        [ $c = lean ] && X="--lean --batch 20000"
        [ $c = base ] || X="$X $XB"
        echo "-- adj-step on the aquaplanet: $c"
        $bin/hww3-prop adj-step $A $AQ --steps 2 --k1 1 $X 2>&1 | grep -vE "^\s*$|^\{" | tail -12
      done ;;
    regress)
      V=$S/grids/natl_v5k4
      W="--wind $S/m2/forcing/wind.ww3 --sources $S/m2/harness/src_8jan_full.bin.params"
      for b in new base; do
        bin=$B; [ $b = base ] && bin=$BASE
        $bin/hww3-prop run $V --restart $S/m1/v5k4/restart001.ww3 $W --hours 2 --out $O/regress_$b | tail -1
        $bin/hww3-prop run $V --restart $S/m1/v5k4/restart001.ww3 $W --hours 1 --f64 --tangent BETAMAX --out $O/regtl_$b | tail -1
        $bin/hww3-prop run $A $AQ --hours 1 --f64 --tangent BETAMAX --out $O/aqtl_$b | tail -1
      done
      for r in regress regtl aqtl; do
        n=0; d=0
        shopt -s nullglob
        for f in $O/${r}_new/*hs_* $O/${r}_new/*t02_*; do
          n=$((n + 1)); cmp -s "$f" "$O/${r}_base/$(basename "$f")" || { d=$((d + 1)); echo "differs: $r $(basename "$f")"; }
        done
        shopt -u nullglob
        echo "$r: $n files, $d differ"
        [ $n -gt 0 ] || echo "$r: FAILED, no outputs"
      done ;;
    lean)
      for f in $RST.ww3 $RST.itstep $RST.icef.f64; do
        [ -f $f ] || { echo "missing $f"; exit 1; }
      done
      peak lean $B/hww3-prop adj-lean $G $IN --iks 0,20,35 2>&1 | grep -vE "^\s*$|^\{|ice update" | tail -24 ;;
    step)
      peak step $B/hww3-prop adj-step $G $IN $XB --steps ${STEPS:-1} --k1 1 2>&1 | grep -vE "^\s*$|^\{|ice update" | tail -26 ;;
    src)
      : ${BDU:?set BDU (KNOTS:COEFS)}
      HS=$S/m2/harness/src_8jan_full.bin
      echo "-- BETAMAX(dU/dt)"
      $B/hww3-src adj-src $HS --betadu $BDU --masks 0,157
      echo "-- BETAMAX(U) and BETAMAX(dU/dt)"
      $B/hww3-src adj-src $HS --betau 0,5,10,15,20,30:0.1,-0.05,0.08,-0.1,0.05,0.02 --betadu $BDU --masks 0,157 ;;
    trend)
      : ${BDU:?set BDU (KNOTS:COEFS)}
      $B/hww3-prop run $G $IN $XB --hours 6 --out $O/trend > $O/trend.log 2>&1 || { tail -5 $O/trend.log; exit 1; }
      grep -E "per model day|rror|panick" $O/trend.log | tail -3
      $PY $SC/wind_trend_check.py $FO/wind.ww3 $O/trend --json $O/trend_check.json ;;
    split)
      : ${BDU:?set BDU (KNOTS:COEFS)}
      TL="--f64 --out64 --tangent ${STL:-BETADU3}"
      $B/hww3-prop run $G $IN $XB $TL --hours 3 --out $O/split_one > $O/split_one.log 2>&1 || { tail -5 $O/split_one.log; exit 1; }
      $B/hww3-prop run $G $IN $XB $TL --hours 2 --out $O/split_two --state-out $O/split_state > $O/split_a.log 2>&1 || { tail -5 $O/split_a.log; exit 1; }
      $B/hww3-prop run $G --state-in $O/split_state $F $PAR $XB $TL --hours 1 --out $O/split_two > $O/split_b.log 2>&1 || { tail -5 $O/split_b.log; exit 1; }
      grep -hE "per model day|^state|rror|panick" $O/split_one.log $O/split_a.log $O/split_b.log | tail -6
      n=0; d=0
      for f in $O/split_one/*.f32 $O/split_one/*.f64; do
        [ -f "$f" ] || continue
        n=$((n + 1))
        cmp -s "$f" "$O/split_two/$(basename "$f")" || { d=$((d + 1)); echo "differs: $(basename "$f")"; }
      done
      echo "split along ${STL:-BETADU3}: $d of $n files differ (in one run against two)" ;;
  esac
  echo "part $part: $SECONDS s"
done
du -sh $O
rm -rf "${O:?}"/regress_* "${O:?}"/regtl_* "${O:?}"/aqtl_* "${O:?}"/trend "${O:?}"/split_*

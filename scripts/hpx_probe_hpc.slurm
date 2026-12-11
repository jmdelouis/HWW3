#!/bin/bash
#SBATCH -J hww3_hpxprobe
#SBATCH -p gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH -t 01:00:00
#SBATCH -o /scratch/jmdeloui/HWW3/src_hpx/logs/hpx_probe_%j.log
#
# GPU probe of a global HEALPix grid before its chain, with the inputs of
# scripts/hpx_forcing_hpc.slurm (direction frames, GRID/iri.params, the IRI
# forcing in GRID/forcing) and the ice step and the reflection REF1 of the
# IRI namelists (--ice-ref, --ref1-ug), from calm at T0 (default 12 December
# 2018 00h, the cold start of the IRI chain), with the global steps of the
# grid (DTMAX 2,520 s: 2 x 1,800 s per hour, DTKTH 210 s):
#   f32     HOURS32 h (default 6), writing a restart at the end (its time to
#           disk; deleted at the end of the job);
#   prof    f32 over HOURSPROF h (default 2) from that restart with
#           --profile (each part of the steps timed after a device
#           synchronisation: without it, the time of the device is counted
#           where the host waits for it, mostly in "iter", the download of
#           the sub-step counts);
#   f64     HOURS64 h (default 3);
#   tl      the f64 tangent along BETAMAX over HOURSTL h (default 1), from
#           the restart of part f32 with --profile and the memory report
#           when that restart is there, otherwise from calm;
#   prof64  f64 over HOURSPROF h from the restart of part f32 with --profile,
#           and the memory of the device after the setup and the first step
#           (HWW3_MEMREPORT: totals in the log, pools in prof64/memory_*.json);
# each with its speed (s per model day), the peak of the GPU memory and the
# hourly H_s checked for non-finite values; then
#   regress grid v5 K=4 (DTMAX 600 s, fixed steps) against the build before
#           the direction frames (BASE): 6 h of value and 1 h of the f64
#           tangent along BETAMAX, file by file;
#   ringcmp GRID against a previous build (PRE, default src_hpx/bin_pre_a1,
#           the build before the coefficients per frequency): 1 h of f32 on
#           GRID from the restart of part f32 (or from calm), and 1 h of the
#           f64 tangent along BETAMAX on the aquaplanet (grids/aqua128, ring
#           triangles too; the previous build cannot hold it on GRID), file
#           by file;
#   split   an f64 tangent run along BETAMAX of 2 h against the same run in
#           two jobs of 1 h, the second continuing from the state the first
#           wrote (--state-out, --state-in: spectra, tangent and the rest of
#           the state in double precision), file by file, on grid v5 K=4 and
#           on GRID (from the restart of part f32, or from calm), with the
#           size and the times of the state, deleted after;
#   adj     the dot products of two steps of adj-step on the aquaplanet
#           (grids/aqua128, smooth sea state of 1 m, idealised wind), as MODE
#           adjfinal of scripts/hpx_frames_test_hpc.slurm, with the whole table.
#   sbatch --export=ALL,GRID=/scratch/jmdeloui/HWW3/src_hpx/grids/glob_hpx1024 scripts/hpx_probe_hpc.slurm
# PARTS (default "f32 prof f64 tl regress adj", or joined by + as in
# PARTS=f64+tl+regress+adj), BIN (default target_hpx),
# BASE (default target_hpx_base), PRE (default src_hpx/bin_pre_a1).
S=/scratch/jmdeloui/HWW3
G=${GRID:?GRID needed}
B=${BIN:-$S/target_hpx/release}
BASE=${BASE:-$S/target_hpx_base/release}
PRE=${PRE:-$S/src_hpx/bin_pre_a1}
N=$S/struct/iri/work/namelists_IRIGLOB-7M.nml
FO=${FORCING:-$G/forcing}
T0=${T0:-20181212000000}
O=$S/src_hpx/runs/hpxprobe_$SLURM_JOB_ID
PY=$S/pyenv/bin/python
source /etc/profile.d/modules.sh
module load cuda/13.0.0
export CUDA_PATH=$(dirname $(dirname $(which nvcc)))
export RAYON_NUM_THREADS=$SLURM_CPUS_PER_TASK
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
mkdir -p $O
for f in $G/raw/frame.u8 $G/iri.params $FO/wind.ww3 $FO/current.ww3 $FO/ice.ww3; do
  [ -f $f ] || { echo "missing $f (scripts/hpx_forcing_hpc.slurm first)"; exit 1; }
done
# WCOR of the IRI namelists (W3UWND: UA + (UA - WCOR1) WCOR2 where UA >=
# WCOR1), as the UQ grids of multi read it; run applies it on an
# unstructured grid only with --wcor
W1=$(grep -io 'WCOR1 *= *[-+0-9.eEdD]*' $N | head -1 | sed 's/.*= *//; s/[dD]/e/; s/\.$//')
W2=$(grep -io 'WCOR2 *= *[-+0-9.eEdD]*' $N | head -1 | sed 's/.*= *//; s/[dD]/e/; s/\.$//')
[ -n "$W1" ] && [ -n "$W2" ] || { echo "no WCOR1, WCOR2 in $N"; exit 1; }
F="--wind $FO/wind.ww3 --current $FO/current.ww3 --ice $FO/ice.ww3 --sources $G/iri.params --ice-ref $N --ref1-ug --wcor $W1:$W2"
IN="--restart calm --start $T0 $F"
peak() {
  # peak TAG CMD...: run CMD with the GPU memory sampled, print the peak above the start
  local tag=$1
  shift
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 100 > $O/mem_$tag.txt &
  local mp=$!
  sleep 1
  "$@"
  local rc=$?
  sleep 1
  kill $mp
  awk -v t=$tag 'NR == 1 {b = $1} {if ($1 > m) m = $1} END {printf "== GPU memory %s: %d MiB at the start, peak %d MiB (+%d MiB)\n", t, b, m, m - b}' $O/mem_$tag.txt
  return $rc
}
finite() {
  # finite DIR PATTERN: non-finite values and largest H_s of each hourly file
  $PY -c "import numpy as np, glob, sys; fs = sorted(glob.glob('$1/$2'))
for f in fs:
    v = np.fromfile(f, '<f8' if f.endswith('.f64') else '<f4'); v = v[v > -900]
    print(f.split('/')[-1], 'non-finite', int((~np.isfinite(v)).sum()), 'max', float(np.nanmax(v)) if v.size else 'none', 'mean', float(np.nanmean(v)) if v.size else 'none')"
}
for part in $(echo ${PARTS:-f32 prof f64 tl regress adj} | tr "+" " "); do
  SECONDS=0
  echo "== part $part ($(date +%H:%M:%S))"
  case $part in
    f32)
      peak f32 $B/hww3-prop run $G $IN --hours ${HOURS32:-6} --out $O/f32 --restart-out $O/rst_f32.ww3 2>&1 | tee $O/f32.log
      ls -la $O/rst_f32.ww3
      finite $O/f32 "hs_*" ;;
    prof)
      [ -f $O/rst_f32.ww3 ] || { echo "prof needs the restart of part f32"; continue; }
      IT=$(grep -o "continue with --itstep0 [0-9]*" $O/f32.log | awk '{print $4}')
      peak prof $B/hww3-prop run $G --restart $O/rst_f32.ww3 --itstep0 $IT $F --hours ${HOURSPROF:-2} --profile --out $O/prof ;;
    prof64)
      [ -f $O/rst_f32.ww3 ] || { echo "prof64 needs the restart of part f32"; continue; }
      IT=$(grep -o "continue with --itstep0 [0-9]*" $O/f32.log | awk '{print $4}')
      peak prof64 env HWW3_MEMREPORT=1 $B/hww3-prop run $G --restart $O/rst_f32.ww3 --itstep0 $IT $F --f64 --hours ${HOURSPROF:-2} --profile --out $O/prof64 ;;
    f64)
      peak f64 $B/hww3-prop run $G $IN --f64 --hours ${HOURS64:-3} --out $O/f64
      finite $O/f64 "hs_*" ;;
    tl)
      RS="$IN"; X=""
      if [ -f $O/rst_f32.ww3 ]; then
        IT=$(grep -o "continue with --itstep0 [0-9]*" $O/f32.log | awk '{print $4}')
        RS="--restart $O/rst_f32.ww3 --itstep0 $IT $F"; X="--profile"
      fi
      peak tl env HWW3_MEMREPORT=1 $B/hww3-prop run $G $RS --f64 --tangent BETAMAX --hours ${HOURSTL:-1} $X --out $O/tl
      finite $O/tl "dhs_*" ;;
    ringcmp)
      RS="$IN"
      if [ -f $O/rst_f32.ww3 ]; then
        IT=$(grep -o "continue with --itstep0 [0-9]*" $O/f32.log | awk '{print $4}')
        RS="--restart $O/rst_f32.ww3 --itstep0 $IT $F"
      fi
      for b in new pre; do
        bin=$B; [ $b = pre ] && bin=$PRE
        $bin/hww3-prop run $G $RS --hours 1 --out $O/ring_$b | tail -1
        A=$S/src_hpx/grids/aqua128
        $bin/hww3-prop run $A --restart $A/smooth1m.ww3 --start 20190101000000 --wind $A/wind.ww3 --sources $A/iri.params --hours 1 --f64 --tangent BETAMAX --out $O/ringtl_$b | tail -1
      done
      for r in ring ringtl; do
        n=0; d=0
        for f in $O/${r}_new/*hs_* $O/${r}_new/*t02_*; do
          n=$((n + 1)); cmp -s $f $O/${r}_pre/$(basename $f) || { d=$((d + 1)); echo "differs: $r $(basename $f)"; }
        done
        echo "$r: $n files, $d differ"
      done ;;
    regress)
      V=$S/grids/natl_v5k4
      W="--wind $S/m2/forcing/wind.ww3 --sources $S/m2/harness/src_8jan_full.bin.params"
      for b in new base; do
        bin=$B; [ $b = base ] && bin=$BASE
        $bin/hww3-prop run $V --restart $S/m1/v5k4/restart001.ww3 $W --hours 6 --out $O/regress_$b | tail -1
        $bin/hww3-prop run $V --restart $S/m1/v5k4/restart001.ww3 $W --hours 1 --f64 --tangent BETAMAX --out $O/regtl_$b | tail -1
      done
      for r in regress regtl; do
        n=0; d=0
        for f in $O/${r}_new/*hs_* $O/${r}_new/*t02_*; do
          n=$((n + 1)); cmp -s $f $O/${r}_base/$(basename $f) || { d=$((d + 1)); echo "differs: $r $(basename $f)"; }
        done
        echo "$r: $n files, $d differ"
      done ;;
    split)
      RG="$IN"; FG="$F"
      if [ -f $O/rst_f32.ww3 ]; then
        IT=$(grep -o "continue with --itstep0 [0-9]*" $O/f32.log | awk '{print $4}')
        RG="--restart $O/rst_f32.ww3 --itstep0 $IT $F"
      fi
      W5="--wind $S/m2/forcing/wind.ww3 --sources $S/m2/harness/src_8jan_full.bin.params"
      for c in v5 grid; do
        if [ $c = v5 ]; then
          GG=$S/grids/natl_v5k4; RS="--restart $S/m1/v5k4/restart001.ww3 $W5"; IS="$W5"
        else
          GG=$G; RS="$RG"; IS="$FG"
        fi
        X="--f64 --tangent BETAMAX"
        $B/hww3-prop run $GG $RS $X --hours 2 --out $O/split_${c}_full | grep -E "per model day"
        $B/hww3-prop run $GG $RS $X --hours 1 --out $O/split_${c}_a --state-out $O/state_$c | grep -E "^state|per model day"
        du -sh $O/state_$c
        $B/hww3-prop run $GG $IS --state-in $O/state_$c $X --hours 1 --out $O/split_${c}_b | grep -E "^state|per model day"
        n=0; d=0; na=0; nb=0
        shopt -s nullglob
        for f in $O/split_${c}_a/*hs_* $O/split_${c}_a/*t02_* $O/split_${c}_b/*hs_* $O/split_${c}_b/*t02_*; do
          n=$((n + 1)); case $f in */split_${c}_a/*) na=$((na + 1)) ;; *) nb=$((nb + 1)) ;; esac
          cmp -s "$f" "$O/split_${c}_full/$(basename "$f")" || { d=$((d + 1)); echo "differs: $c $(basename "$(dirname "$f")")/$(basename "$f")"; }
        done
        shopt -u nullglob
        echo "split $c: $n files ($na of part a, $nb of part b), $d differ"
        [ $na -gt 0 ] && [ $nb -gt 0 ] || echo "split $c: FAILED, a part wrote no outputs"
        rm -rf "${O:?}/state_$c"
      done ;;
    adj)
      A=$S/src_hpx/grids/aqua128
      $B/hww3-prop adj-step $A --restart $A/smooth1m.ww3 --start 20190101000000 --wind $A/wind.ww3 --sources $A/iri.params --steps 2 --k1 1 2>&1 | grep -vE "^\s*$" | tail -30 ;;
  esac
  echo "part $part: $SECONDS s"
done
rm -f $O/rst_f32.ww3
du -sh $O

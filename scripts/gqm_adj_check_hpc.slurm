#!/bin/bash
#SBATCH -J hww3_gqmadj
#SBATCH -p gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH -t 01:30:00
#SBATCH -o /scratch/jmdeloui/HWW3/struct/agent_uq/logs/gqmadj_%j.log
# GPU checks of the tangent (CubeCL, srce_tl) and of the CUDA C adjoint of
# the source terms with the GQM (&SNL1 IQTYPE <= 0), GQMDIA = 1 and
# TAUWBUG = 0, with the build BIN (default target_gqm/release, features
# cubecl and cuda-c) against the reference build REF of the commit before
# them (default target_main_4fc5be6/release).
# PARTS (default "src") selects:
#   src: on the harness HARN (1,869 nodes, 32 frequencies):
#     1. the default results unchanged: hww3-src check-tl and adj-src with
#        BIN and REF, their outputs compared once the times are taken out;
#     2. for each parameter file of hww3-src params --gqm (the &SNL1 records
#        of NMLDIR/*.nml; TAUWBUG = 0 for the colleague's): the colleague's
#        GQMDIA = 1 with its thresholds and with low ones (all regimes
#        populated), WW3's T707 (GQMDIA = 2, the GQM alone) and the
#        harness's own parameters with TAUWBUG = 0: check-tl (the GPU
#        tangent against central differences of the GPU f64 value kernel)
#        and adj-src (the CUDA C value kernel against CubeCL, then the
#        dot products of the adjoint kernel against the tangent per freeze
#        mask);
#   step: the adjoint of STEPS whole steps (default 2) of ARC-15KM on the UQ
#     scheme from the restart of 1 January 2019 00 h of the IRI long chain
#     (RST, WW3's layout) with the wind, currents and ice of forcing_long,
#     the source terms, the ice step and the reflection, against their
#     tangent (hww3-prop adj-step): with the parameters of the IRI namelist
#     for BIN and REF (the default unchanged), then with NMLS of NMLDIR (the
#     colleague's with GQMDIA = 1, with low thresholds and with GQMDIA = 2;
#     TAUWBUG = 0) with SINTABLE = 1 in place of their 0, which the CUDA C
#     kernels do not have. A tangent with the GQM takes minutes per step:
#     ONLY (directions separated by "+") and STEPS split the test over jobs,
#     IRI=0 leaves the IRI namelist out, and YOPT=--y-rat-pos leaves the
#     nodes with a negative weight of the GQM out of y.
# A name of SRCV or NMLS ending in _branch is the namelist without this suffix
# with GQMDIA_BOUND = 0 (the weights of the GQMDIA branch of WW3 in place of
# the weight of the GQM bounded to [0, 1]). OLD, the output directory of a job
# made before the bound, compares the src outputs of SRCV with those of that
# job, but for GQMDIA = 1 with the bound, which it did not have. The src part
# also runs check-gpu (the GPU value kernel against the CPU).
# Fails unless every check passes.
S=/scratch/jmdeloui/HWW3
A=$S/struct/agent_uq
BIN=${BIN:-$S/target_gqm/release}
REF=${REF:-$S/target_main_4fc5be6/release}
HARN=${HARN:-$S/m2/harness/src_8jan_full.bin}
NMLDIR=${NMLDIR:-$S/src_gqm/nml}
O=$S/src_gqm/runs/gqmadj_$SLURM_JOB_ID
source /etc/profile.d/modules.sh
module load cuda/13.0.0
export CUDA_PATH=$(dirname $(dirname $(which nvcc)))
export RAYON_NUM_THREADS=$SLURM_CPUS_PER_TASK
mkdir -p $O
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
# the namelist of a variant, with the branch's weights for *_branch
nml() {
  local b=${1%_branch}
  if [ $b = $1 ]; then echo $NMLDIR/$1.nml; return; fi
  sed -E 's/GQMDIA *= *1 *,/GQMDIA = 1, GQMDIA_BOUND = 0,/' $NMLDIR/$b.nml > $O/$1.nml
  [ $(grep -c 'GQMDIA_BOUND = 0' $O/$1.nml) = 1 ] || echo "$1: GQMDIA = 1 not found once" >&2
  echo $O/$1.nml
}
# the outputs of BIN and REF without the times and the kernels' local memory
same() {
  local a=$1 b=$2
  if grep -qE "rror|panicked" $a $b; then
    echo "-- $(basename $a): FAILED (an error in the run or in the reference)"
    grep -hE "rror|panicked" $a $b | head -5
    fail=1
    return
  fi
  # the times: with a unit, as ratios, and those of adj-step (text and JSON)
  local t='s/\(value run [^)]*\)/(T)/; s/restore [^(]*\(source adjoint/T (source adjoint/'
  t="$t"'; s/"(parts|secs|secs_runs|srce)":\[[^]]*\],?//g; s/"(t_adj|t_tl|wait)":[^,}]*,?//g'
  t="$t"'; s/[0-9]+(\.[0-9]+)?(e[-+]?[0-9]+)? ?(ms|us|s)\b/T/g; s/\([0-9.]+ times [^)]*\)/(R)/g'
  # the stack that the compiler gives a kernel, which is not a result
  t="$t"'; s/[0-9]+ B of local memory per thread/M of local memory per thread/g'
  if diff <(sed -E "$t" $a) <(sed -E "$t" $b) > $a.diff; then
    echo "-- $(basename $a): identical to the reference apart from the times and the local memory ($(wc -l < $a) lines)"
  else
    echo "-- $(basename $a): DIFFERS from the reference"
    head -40 $a.diff
    fail=1
  fi
}
# a run that ended in an error
ok() {
  if grep -qE "rror|panicked" $1; then echo "-- $(basename $1): FAILED"; fail=1; fi
}
# the directions of an adj-step (its JSON line): <adj(y), x> against
# <y, tl(x)> within 1e-8 (or both zero)
dots() {
  grep '^{' $1 | grep -oE '\{"adj":[^}]*\}' | sed -E 's/[{}"]//g; s/,/ /g; s/(adj|direction|rel|tl)://g' |
    awk '{n++; if ($1 + 0 == 0 && $4 + 0 == 0) {z = z " " $2; next}
          if ($3 !~ /^[0-9]/ || $3 + 0 > 1e-8) {bad = bad " " $2} if ($3 + 0 > m) m = $3 + 0}
         END {printf "   %d directions, largest relative difference %.2e; zero in both:%s; above 1e-8:%s\n", n, m, z ? z : " none", bad ? bad : " none"
              exit !(n > 0 && bad == "")}' || { echo "-- $(basename $1): FAILED (dot products)"; fail=1; }
}
fail=0
for part in ${PARTS:-src}; do
  case $part in
    src)
      echo "== 1. default results: $BIN against $REF on $HARN"
      t0=$(date +%s)
      $BIN/hww3-src check-tl $HARN > $O/tl_new.txt 2>&1
      t1=$(date +%s)
      $REF/hww3-src check-tl $HARN > $O/tl_ref.txt 2>&1
      echo "check-tl: $((t1 - t0)) s"
      same $O/tl_new.txt $O/tl_ref.txt
      $BIN/hww3-src adj-src $HARN > $O/adj_new.txt 2>&1
      $REF/hww3-src adj-src $HARN > $O/adj_ref.txt 2>&1
      same $O/adj_new.txt $O/adj_ref.txt
      grep -E "^CUDA C|adjoint kernel|tangent kernel|value kernel" $O/adj_new.txt | head -8
      echo "== 2. the GQM, GQMDIA and TAUWBUG = 0"
      $BIN/hww3-src params $HARN.params $O/default_tw0.params --tauwbug 0 | tail -1 || exit 1
      for v in ${SRCV:-colleague_gqmdia1 colleague_gqmdia1_low colleague_gqmdia1_branch colleague_gqmdia1_low_branch t707_gqmdia2 default_tw0}; do
        if [ $v != default_tw0 ]; then
          tb=""; [[ $v == colleague* ]] && tb="--tauwbug 0"
          $BIN/hww3-src params $HARN.params $O/$v.params --gqm $(nml $v) $tb | tail -1 || exit 1
        fi
        echo "-- $v: check-tl"
        t0=$(date +%s)
        $BIN/hww3-src check-tl $HARN --params $O/$v.params 2>&1 | tee $O/tl_$v.txt | grep -vE "^ *$" | tail -25
        ok $O/tl_$v.txt
        echo "   ($(( $(date +%s) - t0 )) s)"
        echo "-- $v: adj-src"
        t0=$(date +%s)
        $BIN/hww3-src adj-src $HARN --params $O/$v.params 2>&1 | tee $O/adj_$v.txt | grep -vE "^ *$" | tail -40
        ok $O/adj_$v.txt
        w=${v%_branch}
        if [ -n "$OLD" ] && { [ $w != $v ] || [[ $v != *gqmdia1* ]]; }; then
          same $O/adj_$v.txt $OLD/adj_$w.txt
          same $O/tl_$v.txt $OLD/tl_$w.txt
        fi
        echo "-- $v: check-gpu"
        $BIN/hww3-src check-gpu $HARN --params $O/$v.params --f64 2>&1 | tee $O/gpu_$v.txt | tail -8
        ok $O/gpu_$v.txt
        echo "   ($(( $(date +%s) - t0 )) s)"
      done
      ;;
    step)
      NM=$S/struct/iri/work/namelists_IRIGLOB-7M.nml
      G=$A/grids/ARC-15KM_uq
      FL=$A/forcing_long
      FA="--wind $FL/wind_ARC-15KM.ww3 --current $FL/current_ARC-15KM.ww3 --ice $FL/ice_ARC-15KM.ww3"
      RS=${RST:-$A/runs/irilong/rst_20190101}/restart_ARC-15KM.ww3
      ls $RS $FL/wind_ARC-15KM.ww3 $FL/current_ARC-15KM.ww3 $FL/ice_ARC-15KM.ww3 > /dev/null || exit 1
      RA="$G --restart $RS --restart-struct $FA"
      if [ ${IRI:-1} = 1 ]; then
      $BIN/hww3-src build-params $G $NM $O/arc_iri.params > /dev/null || exit 1
      echo "== the adjoint of ${STEPS:-2} steps of ARC-15KM against their tangent, IRI namelist: $BIN"
      t0=$(date +%s)
      $BIN/hww3-prop adj-step $RA --sources $O/arc_iri.params --ice-ref $NM --steps ${STEPS:-2} --k1 1 > $O/step_new.txt 2>&1
      echo "   ($(( $(date +%s) - t0 )) s)"
      $REF/hww3-prop adj-step $RA --sources $O/arc_iri.params --ice-ref $NM --steps ${STEPS:-2} --k1 1 > $O/step_ref.txt 2>&1
      grep -vE "^ *$" $O/step_new.txt | tail -25
      dots $O/step_new.txt
      same $O/step_new.txt $O/step_ref.txt
      fi
      # the CUDA C kernels need the stress tables: the colleague's namelists
      # with SINTABLE = 1 and nothing else changed
      for v in ${NMLS:-colleague_gqmdia1 colleague_gqmdia1_low colleague}; do
        N=$O/${v}_sintable1.nml
        N0=$(nml $v)
        sed -E 's/SINTABLE *= *0/SINTABLE = 1/' $N0 > $N
        [ $(diff $N0 $N | grep -c '^>') = 1 ] || { echo "$v: SINTABLE = 0 not found once"; exit 1; }
        echo "== the same with $v.nml and SINTABLE = 1, ${STEPS:-2} steps, directions ${ONLY:-all}: $(grep -oE '(GQMDIA[A-Z_]*|TAUWBUG|SINTABLE) *= *[0-9.]+' $N | tr '\n' ' ')"
        $BIN/hww3-src build-params $G $N $O/arc_$v.params > /dev/null || exit 1
        t0=$(date +%s)
        $BIN/hww3-prop adj-step $RA --sources $O/arc_$v.params --ice-ref $N --steps ${STEPS:-2} --k1 1 ${ONLY:+--only ${ONLY//+/,}} $YOPT > $O/step_$v.txt 2>&1
        grep -vE "^ *$" $O/step_$v.txt | tail -30
        ok $O/step_$v.txt
        dots $O/step_$v.txt
        echo "   ($(( $(date +%s) - t0 )) s)"
      done
      ;;
  esac
done
[ $fail = 0 ] || { echo "== some checks FAILED"; exit 1; }
echo "== all checks passed"

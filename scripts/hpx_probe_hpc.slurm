#!/bin/bash
#SBATCH -J hww3_hpxprobe
#SBATCH -p gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH -t 01:00:00
#SBATCH -o /scratch/jmdeloui/HWW3/src_hpx/logs/hpx_probe_%j.log
#
# GPU probe of a global HEALPix grid before its chain, with the inputs of
# scripts/hpx_forcing_hpc.slurm (direction frames, GRID/iri.params, the IRI
# forcing in GRID/forcing) and the ice step and the reflection REF1 of the
# IRI namelists (--ice-ref, --ref1-ug), from calm at T0 (default 12 December
# 2018 00h, the cold start of the IRI chain):
#   f32   HOURS32 h (default 6), writing a restart at the end (its time to
#         disk, then deleted);
#   f64   HOURS64 h (default 3);
#   tl    the f64 tangent along BETAMAX over HOURSTL h (default 1);
# each with its speed (s per model day), the peak of the GPU memory and the
# hourly H_s checked for non-finite values; then
#   adj   the dot products of two steps of adj-step on the aquaplanet
#         (grids/aqua128, smooth sea state of 1 m, idealised wind), as MODE
#         adjfinal of scripts/hpx_frames_test_hpc.slurm, with the whole table.
#   sbatch --export=ALL,GRID=/scratch/jmdeloui/HWW3/src_hpx/grids/glob_hpx1024 scripts/hpx_probe_hpc.slurm
# PARTS (default "f32 f64 tl adj"), BIN (default target_hpx).
S=/scratch/jmdeloui/HWW3
G=${GRID:?GRID needed}
B=${BIN:-$S/target_hpx/release}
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
IN="--restart calm --start $T0 --wind $FO/wind.ww3 --current $FO/current.ww3 --ice $FO/ice.ww3 --sources $G/iri.params --ice-ref $N --ref1-ug"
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
for part in ${PARTS:-f32 f64 tl adj}; do
  SECONDS=0
  echo "== part $part ($(date +%H:%M:%S))"
  case $part in
    f32)
      peak f32 $B/hww3-prop run $G $IN --hours ${HOURS32:-6} --out $O/f32 --restart-out $O/rst_f32.ww3
      ls -la $O/rst_f32.ww3 && rm -f $O/rst_f32.ww3
      finite $O/f32 "hs_*" ;;
    f64)
      peak f64 $B/hww3-prop run $G $IN --f64 --hours ${HOURS64:-3} --out $O/f64
      finite $O/f64 "hs_*" ;;
    tl)
      peak tl $B/hww3-prop run $G $IN --f64 --tangent BETAMAX --hours ${HOURSTL:-1} --out $O/tl
      finite $O/tl "dhs_*" ;;
    adj)
      A=$S/src_hpx/grids/aqua128
      $B/hww3-prop adj-step $A --restart $A/smooth1m.ww3 --start 20190101000000 --wind $A/wind.ww3 --sources $A/iri.params --steps 2 --k1 1 2>&1 | grep -vE "^\s*$" | tail -30 ;;
  esac
  echo "part $part: $SECONDS s"
done
du -sh $O

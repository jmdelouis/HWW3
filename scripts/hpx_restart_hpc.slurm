#!/bin/bash
#SBATCH -J hww3_hpxrst
#SBATCH -p cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH -t 00:45:00
#SBATCH -o /scratch/jmdeloui/HWW3/src_hpx/logs/hpx_restart_%j.log
#
# The restart of the f32 chain on glob_hpx1024 at DATE (default 29 January
# 2019 00h, the start of the forward runs of February) carried onto the
# grid glob_hpx (nside 512 to 4096) on the CPU partition (hww3-pre
# restart-remap, hww3_wave::regrid): the spectra, levels, ice, masks and the
# floe diameters of IS2 (.icef.f64), with the ITSTEP of the chain, in
# L/rst_DATE.ww3, then scripts/hpx_restart_check.py on a sample of nodes.
# The direction frames of the grid must be there (stage frames of
# scripts/hpx_forcing_hpc.slurm first).
#   sbatch --export=ALL scripts/hpx_restart_hpc.slurm
# FROM (default glob_hpx1024), GRID (default glob_hpx), CHAIN (default the
# chain of scripts/hpx_long_gpu_hpc.slurm), RESTART (default
# CHAIN/rst_DATE.ww3), L (default src_hpx/runs/hpx4096), BIN (CPU build of
# hww3-pre, default target_hpx_cpu).
# With TEST=1, before the transfer, the restart carried onto FROM itself
# (every node from the same HEALPix pixel), which must give the same file
# after its header record; the test outputs are deleted after.
# Memory: about 35 GB (the two restarts in single precision, 15.6 GB and
# 18.5 GB, and the first one's records while it is read).
S=/scratch/jmdeloui/HWW3
FROM=${FROM:-$S/src_hpx/grids/glob_hpx1024}
G=${GRID:-$S/src_hpx/grids/glob_hpx}
B=${BIN:-$S/src_hpx/target_hpx_cpu/release}
CHAIN=${CHAIN:-$S/src_hpx/runs/hpxlong}
DATE=${DATE:-20190129}
IN=${RESTART:-$CHAIN/rst_$DATE.ww3}
L=${L:-$S/src_hpx/runs/hpx4096}
PY=$S/pyenv/bin/python
export RAYON_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
mkdir -p $L
[ -f $IN ] || { echo "no restart $IN"; exit 1; }
[ -f $G/raw/frame.u8 ] || { echo "no direction frames in $G (stage frames of scripts/hpx_forcing_hpc.slurm first)"; exit 1; }
ICEF=${IN%.ww3}.icef.f64
IC=""
[ -f $ICEF ] && IC="--icef-in $ICEF"
echo "restart $IN ($(du -h $IN | cut -f1)) from $FROM onto $G ${IC:-(no floe diameters)}, $(date)"
df -h $L | tail -1
if [ "${TEST:-0}" = 1 ]; then
  SECONDS=0
  T=$L/selftest_$SLURM_JOB_ID.ww3
  $B/hww3-pre restart-remap $FROM --from $FROM --restart $IN --out $T $IC || exit 1
  LR=$((4 * $(od -An -j74 -N4 --endian=big -t d4 $IN | tr -d ' ')))
  if cmp -s -i $LR $IN $T; then echo "self test: identical after the header record ($SECONDS s)"; else echo "self test: FILES DIFFER"; cmp -i $LR $IN $T | head -3; fi
  [ -n "$IC" ] && { cmp -s $ICEF ${T%.ww3}.icef.f64 && echo "self test: floe diameters identical" || echo "self test: FLOE DIAMETERS DIFFER"; }
  rm -f "${T:?}" "${T%.ww3}.icef.f64"
fi
SECONDS=0
O=$L/rst_$DATE.ww3
$B/hww3-pre restart-remap $G --from $FROM --restart $IN --out $O $IC > $L/restart_remap.log 2> $L/restart_remap.err
rc=$?
cat $L/restart_remap.log; tail -5 $L/restart_remap.err
echo "restart-remap: $SECONDS s, exit $rc"
[ $rc = 0 ] || exit 1
[ -f ${IN%.ww3}.itstep ] && cp ${IN%.ww3}.itstep ${O%.ww3}.itstep && echo "ITSTEP $(cat ${O%.ww3}.itstep)"
ls -la ${O%.ww3}.*
$PY $S/src_hpx/scripts/hpx_restart_check.py $FROM $G $IN $O

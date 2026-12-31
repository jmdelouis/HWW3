#!/bin/bash
#SBATCH -J hww3_hpxlong
#SBATCH -p gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 01:30:00
#SBATCH -o /scratch/jmdeloui/HWW3/src_hpx/logs/hpxlong_%j.log
#
# One part of the f32 chain on a global HEALPix grid (default glob_hpx1024),
# the counterpart of the IRI chain (scripts/iri_long_gpu_hpc.slurm). It runs
# from calm on 12 December 2018 00h, as the IRI run of WW3, to STOP (default
# 1 March 2019 00h), in parts of DAYS days (default 4).
#
# Inputs:
# - the forcing, direction frames and source parameters of
#   scripts/hpx_forcing_hpc.slurm;
# - the ice step and the reflection REF1 of the IRI namelists (--ice-ref,
#   --ref1-ug), as in scripts/hpx_probe_hpc.slurm.
#
# Each part starts from what the previous one wrote at its end: the
# restart, its ITSTEP and the floe diameters of IS2 (--restart-out,
# --itstep0, --icef-in). A part of 4 days takes about 45 min at about
# 620 s per model day; the first, from calm, about 1 h.
#   sbatch --export=ALL,SEG0=20181212 scripts/hpx_long_gpu_hpc.slurm
#   sbatch --export=ALL,SEG0=20181216 --dependency=afterok:<job> ...
# scripts/hpx_long_chain.sh prints the whole chain.
#
# Outputs: H_s and T_m02 every OUTH hours (default 3) from OUTFROM (default
# 1 January 2019 00h), in L/part_<SEG0>/out.
#
# Restarts: L/rst_<date>.ww3 (15.6 GB each), with .icef.f64 and .itstep.
# Those at the dates of KEEP are kept: the starts of the calibration
# windows, of the February validation, of the forward runs on glob_hpx (29
# January) and the end. The others are deleted once the next part has read
# them.
#
# The forward runs of February on glob_hpx use the same parts: GRID=glob_hpx,
# L=a directory holding rst_20190129.ww3 with its .icef.f64 and .itstep
# (scripts/hpx_restart_hpc.slurm, or links to them), SEG0=20190129,
# OUTFROM=20190201, KEEP=20190129+20190301 (the dates of KEEP separated by
# spaces or by +, which --export allows; scripts/hpx_long_chain.sh with
# START=20190129). The parameters BETAMAX, FSDSC2, FNLPROP, FBJGAM, BETAU and
# BETADU (with BIN a build that has it) of scripts/hpx_window_hpc.slurm and
# the options EXTRA are passed to the run when set (none by default: the
# parameters of GRID/iri.params).
S=/scratch/jmdeloui/HWW3
G=${GRID:-$S/src_hpx/grids/glob_hpx1024}
B=${BIN:-$S/target_hpx/release}
N=$S/struct/iri/work/namelists_IRIGLOB-7M.nml
FO=${FORCING:-$G/forcing}
L=${L:-$S/src_hpx/runs/hpxlong}
SEG0=${SEG0:?SEG0 needed (YYYYMMDD)}
DAYS=${DAYS:-4}
STOP=${STOP:-20190301}
OUTH=${OUTH:-3}
OUTFROM=${OUTFROM:-20190101}
KEEP=${KEEP:-"20190101 20190109 20190117 20190125 20190129 20190202 20190210 20190218 20190226 20190301"}
KEEP=$(echo $KEEP | tr + ' ')
PY=$S/pyenv/bin/python
SEG1=$(date -u -d "$SEG0 +$DAYS days" +%Y%m%d)
[ $SEG1 -gt $STOP ] && SEG1=$STOP
O=$L/part_$SEG0
source /etc/profile.d/modules.sh
module load cuda/13.0.0
export CUDA_PATH=$(dirname $(dirname $(which nvcc)))
export RAYON_NUM_THREADS=$SLURM_CPUS_PER_TASK
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
mkdir -p $O
# WCOR of the IRI namelists (W3UWND: UA + (UA - WCOR1) WCOR2 where UA >=
# WCOR1), as the UQ grids of multi read it; run applies it on an
# unstructured grid only with --wcor
W1=$(grep -io 'WCOR1 *= *[-+0-9.eEdD]*' $N | head -1 | sed 's/.*= *//; s/[dD]/e/; s/\.$//')
W2=$(grep -io 'WCOR2 *= *[-+0-9.eEdD]*' $N | head -1 | sed 's/.*= *//; s/[dD]/e/; s/\.$//')
[ -n "$W1" ] && [ -n "$W2" ] || { echo "no WCOR1, WCOR2 in $N"; exit 1; }
F="--wind $FO/wind.ww3 --current $FO/current.ww3 --ice $FO/ice.ww3 --sources $G/iri.params --ice-ref $N --ref1-ug --wcor $W1:$W2"
PAR="${BETAMAX:+--betamax $BETAMAX}"
[ -n "$FSDSC2$FNLPROP$FBJGAM" ] && PAR="$PAR --scale-par SDSC2:${FSDSC2:-1}+NLPROP:${FNLPROP:-1}+BJGAM:${FBJGAM:-1}"
[ -n "$BETAU" ] && PAR="$PAR --betau $(echo $BETAU | tr / ,) ${BETAU_GRID:+--betau-grid $BETAU_GRID}"
[ -n "$BETADU" ] && PAR="$PAR --betadu $(echo $BETADU | tr / ,)${BETAU_GRID:+ --betau-grid $BETAU_GRID}"
F="$F $PAR ${EXTRA:-}"
PREV=$L/rst_$SEG0.ww3
if [ -f $PREV ]; then
  RS="--restart $PREV --itstep0 $(cat $L/rst_$SEG0.itstep)"
  [ -f $L/rst_$SEG0.icef.f64 ] && RS="$RS --icef-in $L/rst_$SEG0.icef.f64"
elif [ $SEG0 = 20181212 ]; then
  RS="--restart calm --start ${SEG0}000000"
else
  echo "no restart $PREV"; exit 1
fi
echo "== part $SEG0 to $SEG1 on $(basename $G) ($RS)${PAR:+; $PAR}${EXTRA:+; $EXTRA}"
SECONDS=0
$B/hww3-prop run $G $RS $F --stop ${SEG1}000000 --out $O/out --out-from ${OUTFROM}000000 --out-every $OUTH \
  --restart-out $L/rst_$SEG1.ww3 > $O/run.log 2>&1
rc=$?
grep -vE "ice update" $O/run.log | tail -25
echo "part $SEG0: $SECONDS s, exit $rc"
[ $rc = 0 ] && [ -f $L/rst_$SEG1.ww3 ] || exit 1
grep -o "continue with --itstep0 [0-9]*" $O/run.log | awk '{print $4}' > $L/rst_$SEG1.itstep
[ -s $L/rst_$SEG1.itstep ] || { echo "no ITSTEP for the next part"; exit 1; }
# the restart this part started from, unless kept
case " $KEEP " in
  *" $SEG0 "*) ;;
  *) [ -f $PREV ] && rm -f "${PREV:?}" "${L:?}/rst_$SEG0.icef.f64" "${L:?}/rst_$SEG0.itstep" ;;
esac
# the outputs of the part: non-finite values and range of H_s
ls $O/out/hs_*.f32 > /dev/null 2>&1 && $PY -c "import numpy as np, glob
fs = sorted(glob.glob('$O/out/hs_*.f32')); bad = 0
for f in fs:
    v = np.fromfile(f, '<f4'); v = v[v > -900]; bad += int((~np.isfinite(v)).sum())
v = np.fromfile(fs[-1], '<f4'); v = v[v > -900]
print('%d outputs, %d non-finite values; last %s: mean %.4f m, max %.3f m' % (len(fs), bad, fs[-1].split('/')[-1], v.mean(), v.max()))"
ls -la $L/rst_$SEG1.*
df -h $L | tail -1

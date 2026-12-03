#!/bin/bash
#SBATCH -J hww3_wcortl
#SBATCH -p gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH -t 00:30:00
#SBATCH -o /scratch/jmdeloui/HWW3/struct/agent_uq/logs/wcortl_%j.log
# The tangent of ARC-15KM for a relative change of the wind (--tangent
# WIND) through the WCOR correction (UA + (UA - WCOR1) WCOR2 where UA >=
# WCOR1, WCOR1 = 21 m/s, WCOR2 = 0.5 of the IRI namelists), against central
# differences of --wind-factor 1 +- H, over the hour (the global steps of
# ww3_shel, two of 1,800 s) from
# 1 January 2019 T0 (06h by default), the restart of the GPU chain (job
# 4715277, its parts end at 01, 02, 04, 06 and 07h) in WW3's
# layout, with WW3's own wind, currents and ice, the sources and the ice and
# reflection step of the IRI namelists, in double precision; then the same
# with --wcor off, so that the points above WCOR1 show what the correction
# changes in the tangent. With H = 1e-4 the switches of the number of
# dynamic source steps (a jump on one side or both) hide the comparison in
# strong winds; H = 1e-6 makes them rare. scripts/wcor_cmp.py goes to
# agent_uq/jobs.
S=/scratch/jmdeloui/HWW3
A=$S/struct/agent_uq
B=${BIN:-$S/struct/target_gpu/release}
G=ARC-15KM
D=$A/grids/${G}_uq
N=$S/struct/iri/work/namelists_IRIGLOB-7M.nml
T0=${T0:-06}
T1=$(printf %02d $((10#$T0 + 1)))
R=${R:-$A/runs/mchain_4715277/rst_$T0/restart_$G.ww3}
O=$A/runs/wcortl_$SLURM_JOB_ID
H=${H:-1e-6}
STOP=20190101${T1}0000
source /etc/profile.d/modules.sh
module load cuda/13.0.0
export CUDA_PATH=$(dirname $(dirname $(which nvcc)))
export RAYON_NUM_THREADS=$SLURM_CPUS_PER_TASK
mkdir -p $O
$B/hww3-src build-params $D $N $O/src.params > /dev/null || exit 1
run() { # run OUT [options]
  local o=$1; shift
  $B/hww3-prop run $D --restart $R --restart-struct --wind $A/forcing/wind_$G.ww3 --current $A/forcing/current_$G.ww3 \
    --ice $A/forcing/ice_$G.ww3 --sources $O/src.params --ice-ref $N --stop $STOP --f64 --out64 --out $o "$@" 2>&1 \
    | grep -E "steps in|rror|panick|UQ scheme"
}
for w in on off; do
  x=""; [ $w = off ] && x="--wcor off"
  echo "== WCOR $w: tangent, then wind factors 1 + H and 1 - H"
  run $O/$w/tl --tangent WIND $x
  run $O/$w/p --wind-factor $(python3 -c "print(1+$H)") $x
  run $O/$w/m --wind-factor $(python3 -c "print(1-$H)") $x
done
$S/pyenv/bin/python $A/jobs/wcor_cmp.py $O $H $A/forcing/wind_$G.ww3 $D $T0

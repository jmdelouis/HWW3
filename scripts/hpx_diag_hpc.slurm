#!/bin/bash
#SBATCH -J hww3_hpxdiag
#SBATCH -p gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH -t 01:15:00
#SBATCH -o /scratch/jmdeloui/HWW3/src_hpx/logs/hpx_diag_%j.log
#
# Which process makes H_s grow on glob_hpx (job 9314298: mean H_s 5.3 m after
# 6 h and 6.9 m after 12 h, against 2.05 m on glob_hpx1024): the run of
# scripts/hpx_long_gpu_hpc.slurm from the restart of 29 January, HOURS hours,
# with one process switched off at a time (VARIANTS: base, noref1, nocth,
# nock, nosrc), and the nodes of largest H_s of each, with their nside, depth
# and coast flag and the growth from the restart's values.
S=/scratch/jmdeloui/HWW3
G=${GRID:-$S/src_hpx/grids/glob_hpx}
L=${L:-$S/src_hpx/runs/hpx4096}
B=${BIN:-$S/target_hpx/release}
N=$S/struct/iri/work/namelists_IRIGLOB-7M.nml
HOURS=${HOURS:-1}
VARIANTS=${VARIANTS:-"base noref1 nocth nock nosrc"}
O=$S/src_hpx/runs/hpxdiag_$SLURM_JOB_ID
source /etc/profile.d/modules.sh
module load cuda/13.0.0
export CUDA_PATH=$(dirname $(dirname $(which nvcc)))
export RAYON_NUM_THREADS=$SLURM_CPUS_PER_TASK
F="--wind $G/forcing/wind.ww3 --current $G/forcing/current.ww3 --ice $G/forcing/ice.ww3 --wcor 21:0.5"
SRC="--sources $G/iri.params --ice-ref $N --betamax 1.17804 --scale-par SDSC2:0.85507+NLPROP:1.07328+BJGAM:1.10291 --icef-in $L/rst_20190129.icef.f64"
RS="--restart $L/rst_20190129.ww3 --itstep0 $(cat $L/rst_20190129.itstep)"
for v in $VARIANTS; do
  case $v in
    base) X="$SRC --ref1-ug" ;;
    noref1) X="$SRC" ;;
    nocth) X="$SRC --ref1-ug --no-cth" ;;
    nock) X="$SRC --ref1-ug --no-ck" ;;
    nosrc) X="" ;;
  esac
  mkdir -p $O/$v
  SECONDS=0
  $B/hww3-prop run $G $RS $F $X --hours $HOURS --out $O/$v > $O/$v.log 2>&1
  echo "== $v: exit $?, $SECONDS s"
  grep -E 'steps,|rror' $O/$v.log | tail -3
  $S/pyenv/bin/python - $G/raw $O/$v <<'P'
import glob, sys, numpy as np
raw, out = sys.argv[1:3]
lat = np.fromfile(raw + "/lat_geo.f64"); lon = np.fromfile(raw + "/lon_geo.f64")
dep = np.fromfile(raw + "/depth.f64"); lev = np.fromfile(raw + "/level.u8", "u1")
dt = np.fromfile(raw + "/dt_explicit.f64")
for f in sorted(glob.glob(out + "/hs_*.f32")):
    h = np.fromfile(f, "<f4").astype(float)
    ok = h > -900
    print(f"{f.split('/')[-1]}: mean {h[ok].mean():.4f} m, max {h[ok].max():.2f} m, non-finite {(~np.isfinite(h)).sum()}, "
          f"above 15 m {(h > 15).sum()}, above 50 m {(h > 50).sum()}")
    for l in np.unique(lev):
        m = ok & (lev == l)
        print(f"  nside {2 ** int(l)}: {m.sum()} nodes, mean {h[m].mean():.3f} m, max {h[m].max():.2f} m, above 15 m {(h[m] > 15).sum()}")
    for i in np.argsort(-np.where(ok, h, -1))[:12]:
        print(f"    node {i} {lat[i]:8.3f} {lon[i]:9.3f} nside {2 ** int(lev[i])} depth {dep[i]:.1f} m, dt {dt[i]:.1f} s, H_s {h[i]:.2f} m")
P
done

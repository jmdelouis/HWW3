#!/bin/bash
#SBATCH -J hww3_index64
#SBATCH -p gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH -t 00:50:00
#SBATCH -o /scratch/jmdeloui/HWW3/src_hpx/logs/hpx_index64_%j.log
#
# The kernels on whole spectra with 64-bit indices on a grid of more than
# 2^32 spectral values (hww3_wave::prop, address):
# 1. glob_hpx1024 (3.89e9 values, 32-bit indices) for H1 hours from the
#    restart of 29 January with the reference build REF and with BIN: the
#    outputs and the restarts must be identical byte for byte;
# 2. glob_hpx (4.62e9 values) for H2 hours from the same restart carried onto
#    it: H_s of the start against that of the restart file at 3,000 nodes in
#    deep water, H_s at the nodes of the same HEALPix pixel in both grids
#    against glob_hpx1024 at each common hour, and the speed.
S=/scratch/jmdeloui/HWW3
H=$S/src_hpx
REF=${REF:-$S/target_main_4fc5be6/release}
B=${BIN:-$S/target_index64/release}
N=$S/struct/iri/work/namelists_IRIGLOB-7M.nml
H1=${H1:-2}
H2=${H2:-3}
O=$H/runs/index64_$SLURM_JOB_ID
source /etc/profile.d/modules.sh
module load cuda/13.0.0
export CUDA_PATH=$(dirname $(dirname $(which nvcc)))
export RAYON_NUM_THREADS=$SLURM_CPUS_PER_TASK
PAR="--betamax 1.17804 --scale-par SDSC2:0.85507+NLPROP:1.07328+BJGAM:1.10291"
run() { # name, binary dir, grid, restart dir, hours
  local G=$H/grids/$3 L=$H/runs/$4
  mkdir -p $O/$1
  SECONDS=0
  $2/hww3-prop run $G --restart $L/rst_20190129.ww3 --itstep0 $(cat $L/rst_20190129.itstep) --icef-in $L/rst_20190129.icef.f64 \
    --wind $G/forcing/wind.ww3 --current $G/forcing/current.ww3 --ice $G/forcing/ice.ww3 --sources $G/iri.params --ice-ref $N \
    --ref1-ug --wcor 21:0.5 $PAR --hours $5 --out $O/$1 --restart-out $O/$1.ww3 > $O/$1.log 2>&1
  echo "== $1: exit $?, $SECONDS s"
  grep -E 'steps|rror|panick' $O/$1.log | tail -3
}
run ref1024 $REF glob_hpx1024 hpxlong $H1
run new1024 $B glob_hpx1024 hpxlong $H1
n=0; d=0
for f in $O/ref1024/* $O/ref1024.ww3; do n=$((n + 1)); cmp -s $f ${f/ref1024/new1024} || { d=$((d + 1)); echo "DIFFERS: $f"; }; done
echo "glob_hpx1024: $n files compared, $d differ"
rm -f "${O:?}"/ref1024.ww3 "${O:?}"/new1024.ww3
run new4096 $B glob_hpx hpx4096 $H2
$S/pyenv/bin/python - $H $O <<'P'
import glob, os, sys, numpy as np
H, O = sys.argv[1:3]
sys.path.insert(0, H + "/scripts")
import hpx_restart_check as c
g, o = H + "/grids/glob_hpx", H + "/grids/glob_hpx1024"
dep = np.fromfile(g + "/raw/depth.f64")
nk, nth, f1, xfr, _ = c.grid(g)["spec"]
sig = 2 * np.pi * f1 * xfr ** np.arange(nk); dth = 2 * np.pi / nth
ds = 0.5 * sig * (xfr - 1 / xfr); ds[0] = 0.5 * sig[0] * (xfr - 1); ds[-1] = 0.5 * sig[-1] * (xfr - 1) / xfr
fac = dth * ds * sig / (9.81 / (2 * sig)); fac[-1] += 0.25 * sig[-1] * dth * sig[-1] / (9.81 / (2 * sig[-1]))
rd = lambda f: np.fromfile(f, "<f4").astype(float)
fs = sorted(glob.glob(O + "/new4096/hs_*.f32"))
h = rd(fs[0])
i = np.random.default_rng(0).choice(np.flatnonzero((h > 0) & (dep > 1000)), 3000, replace=False)
s = c.spectra(H + "/runs/hpx4096/rst_20190129.ww3", i, nk * nth)[0].reshape(-1, nk, nth)
e = 4 * np.sqrt((s * fac[None, :, None]).sum((1, 2)))
print(f"start of glob_hpx: H_s of the run against the restart file at {i.size} nodes: rms {np.sqrt(np.mean((h[i] - e) ** 2)):.4f} m, max {np.abs(h[i] - e).max():.4f} m")
un, uo = (np.fromfile(d + "/raw/uniq.u64", "<u8") for d in (g, o))
_, a, b = np.intersect1d(un, uo, return_indices=True)
for f in fs:
    h = rd(f); ok = h > -900
    t = f"{os.path.basename(f)}: mean {h[ok].mean():.4f} m, max {h[ok].max():.2f} m, non-finite {(~np.isfinite(h)).sum()}"
    r = f.replace("new4096", "new1024")
    if os.path.exists(r):
        q = rd(r); k = (h[a] > -900) & (q[b] > -900); d = h[a][k] - q[b][k]
        t += f"; glob_hpx1024 mean {q[q > -900].mean():.4f} m; at {k.sum()} common nodes: bias {d.mean():+.4f} m, rms {np.sqrt(np.mean(d ** 2)):.4f} m"
    print(t)
P
rm -f "${O:?}"/new4096.ww3

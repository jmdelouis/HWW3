#!/bin/bash
#SBATCH -J hww3_irispeed
#SBATCH -p gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH -t 00:40:00
#SBATCH -o /scratch/jmdeloui/HWW3/struct/agent_uq/logs/irispeed_%j.log
# Speed and bit check of the coupled IRI run (IRIGLOB-7M, ARC-15KM,
# ANTARC-15KM on one A100) over HOURS hours from 1 January 2019 T0, with
# the configuration of scripts/iri_profile_gpu_hpc.slurm, in f32 and f64:
# the default run, then with each option of VARIANTS. The hourly H_s and
# T_m02 of each run are compared with those of the run without --profile
# of a profile job (REF, default job 5273209, main 1a50fe0): identical
# byte for byte, or the largest and median |dH_s| over the sea points.
# The variants: --uq-weights (the weights of the UQ averaging once per
# frequency and step, the same results to the bit), --dia-unit-dn (the
# diagonal of the DIA kept by each unit of the source kernel: more cubes
# per multiprocessor, round-off differences), both, and the units per cube.
# Job 5353445 ran before --dia-unit-dn was an option, with the diagonal
# kept by the units in every run.
S=/scratch/jmdeloui/HWW3
A=$S/struct/agent_uq
B=${BIN:-$S/struct/target_gpu/release}
N=$S/struct/iri/work/namelists_IRIGLOB-7M.nml
T0=${T0:-06}
HOURS=${HOURS:-2}
REF=${REF:-$A/runs/iriprof_5273209}
VARIANTS=${VARIANTS:-"--uq-weights|--dia-unit-dn|--dia-unit-dn --uq-weights|--units 64"}
RST=$A/runs/mchain_4715277/rst_$T0
O=$A/runs/irispeed_$SLURM_JOB_ID
source /etc/profile.d/modules.sh
module load cuda/13.0.0
export CUDA_PATH=$(dirname $(dirname $(which nvcc)))
export RAYON_NUM_THREADS=$SLURM_CPUS_PER_TASK
mkdir -p $O
echo '{"grids": [' > $O/conf.json
sep=""
for g in IRIGLOB-7M ARC-15KM ANTARC-15KM; do
  $B/hww3-src build-params $A/grids/${g}_uq $N $O/$g.params > /dev/null || exit 1
  F="\"wind\": \"$A/forcing/wind_$g.ww3\", \"current\": \"$A/forcing/current_$g.ww3\""
  [ -f $A/forcing/ice_$g.ww3 ] && F="$F, \"ice\": \"$A/forcing/ice_$g.ww3\""
  echo "$sep{\"name\": \"$g\", \"dir\": \"$A/grids/${g}_uq\", \"restart\": \"$RST/restart_$g.ww3\", $F, \"sources\": \"$O/$g.params\", \"ice_ref\": \"$N\"}" >> $O/conf.json
  sep=","
done
echo "], \"restart_struct\": true, \"scrip\": [\"$A/scrip/002_001\", \"$A/scrip/003_001\"]}" >> $O/conf.json
nvidia-smi --query-gpu=name,clocks.max.sm --format=csv,noheader
# compare the outputs of run $1 with the reference directory $2
cmp_out() {
  $S/pyenv/bin/python - "$1" "$2" <<'P'
import sys, os, numpy as np
a, b = sys.argv[1:3]
for g in sorted(d for d in os.listdir(b) if os.path.isdir(os.path.join(b, d))):
    same, diffs = 0, []
    for f in sorted(os.listdir(os.path.join(b, g))):
        if not f.endswith(".f32"):
            continue
        x = np.fromfile(os.path.join(a, g, f), "<f4")
        y = np.fromfile(os.path.join(b, g, f), "<f4")
        if x.tobytes() == y.tobytes():
            same += 1
        elif f.startswith("hs_"):
            m = (x > -999) & (y > -999)
            d = np.abs(x[m].astype(np.float64) - y[m])
            diffs.append(f"{f[3:13]} max {d.max():.2e} m, median {np.median(d):.2e} m")
    print(f"  {g}: {same} files identical" + ("; H_s " + "; ".join(diffs) if diffs else ""))
P
}
for p in f32 f64; do
  x=""; [ $p = f64 ] && x="--f64"
  echo "== $p default"
  $B/hww3-prop multi $O/conf.json $x --hours $HOURS --out $O/out_${p}_default 2>&1 | grep "sync intervals"
  cmp_out $O/out_${p}_default $REF/nsys_out_$p
  i=0
  IFS='|' read -ra VS <<< "$VARIANTS"
  for v in "${VS[@]}"; do
    i=$((i + 1))
    echo "== $p $v"
    $B/hww3-prop multi $O/conf.json $x --hours $HOURS $v --out $O/out_${p}_$i 2>&1 | grep -E "sync intervals|weights of the averaging"
    cmp_out $O/out_${p}_$i $O/out_${p}_default
  done
done

#!/bin/bash
#SBATCH -J hww3_devchk
#SBATCH -p gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH -t 00:40:00
#SBATCH -o /scratch/jmdeloui/HWW3/struct/agent_uq/logs/devchk_%j.log
# GPU check of a development build (BIN, default struct/target_dev) of the
# coupled IRI run:
#   1. scripts/iri_speed_gpu_hpc.slurm with VARIANTS (default --uq-weights):
#      the default run against job 5273209 byte for byte, the times;
#   2. the run cut in parts (single precision, from the 06h restarts): 06h
#      to 08h in one run (A), then 06h to 07h with --restart-out and 07h to
#      08h from those restarts with --icef-in (B) and without it (C), B and
#      C with --out-from 08h and --out-every 1; the outputs written (only
#      08h expected in B and C) and the H_s and T_m02 of 08h of B and C
#      against A, byte for byte or the largest difference.
S=/scratch/jmdeloui/HWW3
A=$S/struct/agent_uq
export BIN=${BIN:-$S/struct/target_dev/release}
export VARIANTS=${VARIANTS:-"--uq-weights"}
B=$BIN
N=$S/struct/iri/work/namelists_IRIGLOB-7M.nml
RST=$A/runs/mchain_4715277/rst_06
O=$A/runs/devchk_$SLURM_JOB_ID
PY=$S/pyenv/bin/python
echo "== 1. speed and bit check, $BIN, variants: $VARIANTS"
bash $A/jobs/iri_speed_gpu_hpc.slurm
source /etc/profile.d/modules.sh
module load cuda/13.0.0
export CUDA_PATH=$(dirname $(dirname $(which nvcc)))
export RAYON_NUM_THREADS=$SLURM_CPUS_PER_TASK
mkdir -p $O
conf() { # conf FILE RESTART_DIR
  echo '{"grids": [' > $1
  sep=""
  for g in IRIGLOB-7M ARC-15KM ANTARC-15KM; do
    F="\"wind\": \"$A/forcing/wind_$g.ww3\", \"current\": \"$A/forcing/current_$g.ww3\""
    [ -f $A/forcing/ice_$g.ww3 ] && F="$F, \"ice\": \"$A/forcing/ice_$g.ww3\""
    echo "$sep{\"name\": \"$g\", \"dir\": \"$A/grids/${g}_uq\", \"restart\": \"$2/restart_$g.ww3\", $F, \"sources\": \"$O/$g.params\", \"ice_ref\": \"$N\"}" >> $1
    sep=","
  done
  echo "], \"restart_struct\": true, \"scrip\": [\"$A/scrip/002_001\", \"$A/scrip/003_001\"]}" >> $1
}
for g in IRIGLOB-7M ARC-15KM ANTARC-15KM; do $B/hww3-src build-params $A/grids/${g}_uq $N $O/$g.params > /dev/null || exit 1; done
F="sync intervals|ICEF|rror|panick"
echo "== 2. parts: A, 06h to 08h in one run"
conf $O/c06.json $RST
$B/hww3-prop multi $O/c06.json --stop 20190101080000 --out $O/a 2>&1 | grep -E "$F"
echo "== B and C: 06h to 07h with --restart-out"
$B/hww3-prop multi $O/c06.json --stop 20190101070000 --out $O/p1 --restart-out $O/rst07 2>&1 | grep -E "$F"
ls $O/rst07
conf $O/c07.json $O/rst07
echo "== B: 07h to 08h with --icef-in"
$B/hww3-prop multi $O/c07.json --stop 20190101080000 --out $O/b --icef-in $O/rst07 --out-from 20190101080000 --out-every 1 2>&1 | grep -E "$F"
echo "== C: 07h to 08h without it"
$B/hww3-prop multi $O/c07.json --stop 20190101080000 --out $O/c --out-from 20190101080000 --out-every 1 2>&1 | grep -E "$F"
$PY - $O <<'P'
import sys, os, numpy as np
o = sys.argv[1]
for run in "bc":
    for g in ["IRIGLOB-7M", "ARC-15KM", "ANTARC-15KM"]:
        files = sorted(f for f in os.listdir(os.path.join(o, run, g)) if f.endswith(".f32"))
        out = []
        for v in ["hs", "t02"]:
            x = np.fromfile(os.path.join(o, run, g, f"{v}_2019010108.f32"), "<f4")
            y = np.fromfile(os.path.join(o, "a", g, f"{v}_2019010108.f32"), "<f4")
            if x.tobytes() == y.tobytes():
                out.append(f"{v} identical")
            else:
                m = (x > -999) & (y > -999)
                d = np.abs(x[m].astype(np.float64) - y[m])
                out.append(f"{v} max {d.max():.2e}, {np.count_nonzero(d)} points differ")
        print(f"  {run.upper()} {g}: outputs {files}; at 08h against A: {', '.join(out)}")
P

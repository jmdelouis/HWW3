#!/bin/bash
#SBATCH -J hww3_iriprof
#SBATCH -p gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH -t 00:40:00
#SBATCH -o /scratch/jmdeloui/HWW3/struct/agent_uq/logs/iriprof_%j.log
# Profile of the coupled IRI run (IRIGLOB-7M, ARC-15KM, ANTARC-15KM on one
# A100) over HOURS hours from 1 January 2019 T0 (the restarts of the GPU
# chain, job 4715277), with WW3's forcing, the sources, the ice and
# reflection step and the SCRIP feedback, in f32 and f64: first with
# --profile (each part timed after a device synchronisation, per grid; the
# source sub-steps by wind class), then without it under nsys (the time of
# each kernel, of the copies and of the host synchronisations, the run
# itself as in production).
S=/scratch/jmdeloui/HWW3
A=$S/struct/agent_uq
B=${BIN:-$S/struct/target_gpu/release}
N=$S/struct/iri/work/namelists_IRIGLOB-7M.nml
T0=${T0:-06}
HOURS=${HOURS:-2}
RST=$A/runs/mchain_4715277/rst_$T0
O=$A/runs/iriprof_$SLURM_JOB_ID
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
f() { grep -vE "^\s*$|^sources|^ice and|^restart /|mean H_s"; }
nvidia-smi --query-gpu=name,clocks.max.sm --format=csv,noheader
for p in f32 f64; do
  x=""; [ $p = f64 ] && x="--f64"
  echo "== $p --profile"
  $B/hww3-prop multi $O/conf.json $x --hours $HOURS --profile --out $O/prof_$p 2>&1 | f
  echo "== $p under nsys"
  nsys profile -t cuda,osrt -s none --cpuctxsw=none -o $O/nsys_$p -f true \
    $B/hww3-prop multi $O/conf.json $x --hours $HOURS --out $O/nsys_out_$p 2>&1 | f | grep -v "^Collecting\|^Generating\|^Processing\|nsys-rep"
  nsys stats -q --report cuda_gpu_kern_sum --format csv -o $O/kern_$p $O/nsys_$p.nsys-rep > /dev/null 2>&1
  nsys stats -q --report cuda_api_sum --format csv -o $O/api_$p $O/nsys_$p.nsys-rep > /dev/null 2>&1
  nsys stats -q --report cuda_gpu_mem_time_sum --format csv -o $O/mem_$p $O/nsys_$p.nsys-rep > /dev/null 2>&1
  for r in kern api mem; do echo "-- $r ($p), top 25"; head -26 $O/${r}_${p}_*.csv | cut -c1-220; done
  rm -f $O/nsys_$p.sqlite
done

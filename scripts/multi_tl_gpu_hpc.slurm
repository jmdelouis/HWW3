#!/bin/bash
#SBATCH -J hww3_mtl
#SBATCH -p gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=120G
#SBATCH -t 00:45:00
#SBATCH -o /scratch/jmdeloui/HWW3/struct/agent_uq/logs/mtl_%j.log
# The tangent of one coupled sync interval (2,520 s) in double precision
# along the spectra of the start of the three grids (--tangent INIT),
# against central differences with --init-factor 1 +- H, with WW3's own
# forcing (wind with the WCOR correction, currents, ice), the sources, the
# ice and reflection step of the IRI namelists and the SCRIP feedback, from
# the restarts at 1 January 2019 06h of the GPU chain (job 4715277).
S=/scratch/jmdeloui/HWW3
A=$S/struct/agent_uq
B=${BIN:-$S/struct/target_gpu/release}
N=$S/struct/iri/work/namelists_IRIGLOB-7M.nml
RST=${RST:-$A/runs/mchain_4715277/rst_06}
O=$A/runs/mtl_$SLURM_JOB_ID
H=${H:-1e-4}
# options of all three runs, e.g. EXTRA=--uq-weights
EXTRA=${EXTRA:-}
STOP=20190101064200
source /etc/profile.d/modules.sh
module load cuda/13.0.0
export CUDA_PATH=$(dirname $(dirname $(which nvcc)))
export RAYON_NUM_THREADS=$SLURM_CPUS_PER_TASK
mkdir -p $O
echo '{"grids": [' > $O/conf.json
sep=""
for g in IRIGLOB-7M ARC-15KM ANTARC-15KM; do
  D=$A/grids/${g}_uq
  $B/hww3-src build-params $D $N $O/$g.params > /dev/null || exit 1
  F="\"wind\": \"$A/forcing/wind_$g.ww3\", \"current\": \"$A/forcing/current_$g.ww3\""
  [ -f $A/forcing/ice_$g.ww3 ] && F="$F, \"ice\": \"$A/forcing/ice_$g.ww3\""
  echo "$sep{\"name\": \"$g\", \"dir\": \"$D\", \"restart\": \"$RST/restart_$g.ww3\", $F, \"sources\": \"$O/$g.params\", \"ice_ref\": \"$N\"}" >> $O/conf.json
  sep=","
done
echo "], \"restart_struct\": true, \"scrip\": [\"$A/scrip/002_001\", \"$A/scrip/003_001\"]}" >> $O/conf.json
f() { grep -vE "^\s*$|^sources|^ice and|^restart /"; }
echo "== tangent"
$B/hww3-prop multi $O/conf.json --f64 $EXTRA --stop $STOP --tangent INIT --out64 --out $O/tl 2>&1 | f
echo "== +H"
$B/hww3-prop multi $O/conf.json --f64 $EXTRA --stop $STOP --init-factor $(python3 -c "print(1+$H)") --out64 --out $O/p 2>&1 | f | tail -3
echo "== -H"
$B/hww3-prop multi $O/conf.json --f64 $EXTRA --stop $STOP --init-factor $(python3 -c "print(1-$H)") --out64 --out $O/m 2>&1 | f | tail -3
$S/pyenv/bin/python $A/jobs/mtl_cmp.py $O $H

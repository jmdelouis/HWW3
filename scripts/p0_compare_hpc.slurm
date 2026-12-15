#!/bin/bash
#SBATCH -J hww3_p0cmp
#SBATCH -p cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH -t 01:30:00
#SBATCH -o /scratch/jmdeloui/HWW3/src_hpx/logs/p0_compare_%j.log
#
# scripts/p0_compare.py on hpc: the IRI run of WW3 (H_s of FIELD_NC), the
# coupled GPU chain on the IRI grids (scripts/iri_long_gpu_hpc.slurm) and
# the GPU chain on glob_hpx1024 (scripts/hpx_long_gpu_hpc.slurm), all from
# calm on 12 December 2018 with the IRI source parameters, against each
# other and against the altimeters, every 3 h from 1 January to 28 February
# 2019. Outputs in OUT (default S/cal/p0cmp).
S=/scratch/jmdeloui/HWW3
I=${IRI:-$S/struct/agent_uq/runs/irilong}
H=${HPX:-$S/src_hpx/runs/hpxlong}
OUT=${OUT:-$S/cal/p0cmp}
SC=$(dirname $(readlink -f $0))
[ -f $SC/p0_compare.py ] || SC=$S/src_hpx/scripts
mkdir -p $OUT
SECONDS=0
$S/pyenv/bin/python $SC/p0_compare.py --ww3 ${WW3:-$S/struct/agent_uq/runs/ww3_iri_ref} \
  --iri-conf $(ls $I/part_*/conf.json | head -1) --iri-out $(ls -d $I/part_*/out | paste -sd,) \
  --hpx-grid ${GRID:-$S/src_hpx/grids/glob_hpx1024} --hpx-out $(ls -d $H/part_*/out | paste -sd,) \
  --l3 ${L3:-$S/obs/l3_2019} --out $OUT ${ARGS:-}
echo "exit $?, $SECONDS s"

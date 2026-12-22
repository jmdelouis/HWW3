#!/bin/bash
# Writes the job files of the GPU queue (src_hpx/logs/hpc_gpuq2.sh) for the
# coupled IRI run with a GQM namelist of scripts/gqm_iri_part_gpu_hpc.slurm,
# cut into parts of HOURS model hours (default 6), into the directory DIR
# (default src_gqm/jobs_pending, not the queue: move them to the queue
# directory to run them):
#   gqm_iri_parts.sh START STOP [RST]
# START and STOP as yyyymmddHH, RST the restart directory of START (default
# calm). The files are named PREFIXnnn_QGROUP_START.job (defaults 066 and
# gqmiri) so that they sort in run order, one group so that a failed part
# skips the rest; --dependency=singleton keeps two lanes of the queue from
# running two parts at once (each waits for the end of the one before). The other variables of the part script (NML, FORC, WCOR, BIN, OUTH) are
# passed through when set.
S=/scratch/jmdeloui/HWW3
DIR=${DIR:-$S/src_gqm/jobs_pending}
HOURS=${HOURS:-6}
PREFIX=${PREFIX:-066}
QGROUP=${QGROUP:-gqmiri}
SCRIPT=${SCRIPT:-$S/src_gqm/scripts/gqm_iri_part_gpu_hpc.slurm}
start=${1:?START yyyymmddHH}; stop=${2:?STOP yyyymmddHH}; rst=${3:-calm}
OUT=${OUT:-$S/src_gqm/runs/gqmiri_${start}_${stop}}
mkdir -p $DIR
ex=""
for v in NML FORC WCOR BIN OUTH; do [ -n "${!v}" ] && ex="$ex,$v=${!v}"; done
t=$(date -u -d "${start:0:8} ${start:8:2}" +%s); te=$(date -u -d "${stop:0:8} ${stop:8:2}" +%s)
i=0
while [ $t -lt $te ]; do
  n=$(( t + HOURS * 3600 )); [ $n -gt $te ] && n=$te
  a=$(date -u -d @$t +%Y%m%d%H%M%S); b=$(date -u -d @$n +%Y%m%d%H%M%S)
  f=$DIR/${PREFIX}$(printf "%03d" $i)_${QGROUP}_${a:0:10}.job
  echo "--dependency=singleton --export=ALL,START=$a,STOP=$b,RST=$rst,OUT=$OUT$ex $SCRIPT" > $f
  echo "$f: $a to $b from $rst"
  rst=$OUT/rst_$b; t=$n; i=$((i + 1))
done

#!/bin/bash
#SBATCH -J hww3_snltime
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --exclusive
#SBATCH --mem=32G
#SBATCH -t 00:45:00
#SBATCH -o /scratch/jmdeloui/HWW3/logs/snltime_%j.log
#
# CPU time of the nonlinear interactions of WW3, DIA (W3SNL1) and GQM
# (W3SNLGQM), and how they scale with cores: copies the routines of the WW3
# source unchanged into dia_ww3.inc and gqm_ww3.inc (the GQM part as
# scripts/gqm_ref_hpc.sh), compiles hww3-wave/harness/snl_time_harness.F90
# with the optimisation flags of the WW3 build of hpc plus OpenMP, and times
# both schemes on the spectra of the source-term harness HARN (its .params
# gives the DIA tables and the spectral grid) with the GQM parameters GQM
# (default those of the colleague's IRI namelist) for each thread count of
# THREADS.
#   sbatch scripts/snl_time_hpc.slurm
S=/scratch/jmdeloui/HWW3
W3=${W3:-$S/src/WW3/model/src/w3snl1md.F90}
SRC=${SRC:-$S/src_gqm/hww3-wave}
HARN=${HARN:-$S/m2/harness/src_8jan_full.bin}
REPS=${REPS:-3}
GQM=${GQM:-"11 6 6 5E-5 0.05 1. 0.0022 2. 1. -5.0"}
THREADS=${THREADS:-"1 2 4 8 16 32"}
D=$S/snltime/$SLURM_JOB_ID
source /etc/profile.d/modules.sh
module purge
module load oneapi/2025.2.1
set -e
mkdir -p $D
cd $D
{
  awk '/^ *INTEGER *:: *NCONF/ {f = 1} f && /^ *CONTAINS/ {exit} f' $W3 | grep -v '^ *!/ *$'
  echo "CONTAINS"
  awk '/^ *SUBROUTINE W3SNLGQM/ {f = 1} f; f && /^ *END SUBROUTINE INSNLGQM/ {exit}' $W3
} > gqm_ww3.inc
awk '/^ *SUBROUTINE W3SNL1 *\(/ {f = 1} f; f && /^ *END SUBROUTINE W3SNL1/ {exit}' $W3 > dia_ww3.inc
echo "$W3 ($(md5sum < $W3 | cut -c1-12)): gqm_ww3.inc $(wc -l < gqm_ww3.inc) lines, dia_ww3.inc $(wc -l < dia_ww3.inc) lines"
cp $SRC/harness/snl_time_harness.F90 .
ifx -fpp -qopenmp -no-fma -fp-model precise -O3 -I$D snl_time_harness.F90 -o snl_time_harness
lscpu | grep -e 'Model name' -e '^CPU(s)' -e 'Thread(s) per core'
export OMP_PROC_BIND=close OMP_PLACES=cores
for t in $THREADS; do
  echo "== $t threads"
  OMP_NUM_THREADS=$t ./snl_time_harness $HARN $HARN.params $REPS $GQM
done

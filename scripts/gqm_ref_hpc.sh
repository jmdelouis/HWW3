#!/bin/bash
# The GQM nonlinear interactions of hww3-wave (src/gqm.rs) against those of
# WW3 (INSNLGQM and W3SNLGQM of w3snl1md.F90, switch NL1, IQTYPE <= 0):
# copies the GQM module variables and routines of the WW3 source unchanged
# into gqm_ww3.inc, compiles hww3-wave/harness/gqm_harness.F90 with the
# flags of the WW3 builds of hpc, runs it on the IRI spectral grid (NK =
# NTH = 36, FR1 = 0.0339, XFR = 1.1) for several sets of GQM parameters, and
# checks each output with `hww3-src check-gqm`. Runs in a few seconds on
# the login node.
#   bash scripts/gqm_ref_hpc.sh SRC_DIR HWW3_SRC_BIN OUT_DIR
# SRC_DIR: the hww3-wave copy (for the harness), HWW3_SRC_BIN: hww3-src.
S=/scratch/jmdeloui/HWW3
W3=${W3:-$S/src/WW3/model/src/w3snl1md.F90}
SRC=${1:?hww3-wave directory}
BIN=${2:?hww3-src binary}
D=${3:?output directory}
source /etc/profile.d/modules.sh
module purge
module load oneapi/2025.2.1
set -e
mkdir -p $D
cd $D
# the module variables of the GQM (from NCONF to the last DOUBLE PRECISION
# line before CONTAINS), then CONTAINS and the routines from W3SNLGQM to the
# end of INSNLGQM
{
  awk '/^ *INTEGER *:: *NCONF/ {f = 1} f && /^ *CONTAINS/ {exit} f' $W3 | grep -v '^ *!/ *$'
  echo "CONTAINS"
  awk '/^ *SUBROUTINE W3SNLGQM/ {f = 1} f; f && /^ *END SUBROUTINE INSNLGQM/ {exit}' $W3
} > gqm_ww3.inc
echo "gqm_ww3.inc: $(wc -l < gqm_ww3.inc) lines from $W3 ($(md5sum < $W3 | cut -c1-12))"
ifx -fpp -no-fma -fp-model precise -O2 -traceback -I$D $SRC/harness/gqm_harness.F90 -o $D/gqm_harness
# NAME NF1 NT1 NQ THRSAT THRCOU AMP1 AMP2 AMP3 AMP4 TAILNL (GQMNF1 = 40 is
# left out: WW3 builds its tables with NaN, which hww3-wave refuses)
st=0
while read name args; do
  ./gqm_harness $D/gqm_$name.bin 36 36 0.0339 1.1 $args
  $BIN check-gqm $D/gqm_$name.bin > $D/check_$name.txt 2>&1 && r=OK || { r=FAIL; st=1; }
  echo "== $name ($args): $r"; tail -n 1 $D/check_$name.txt
done <<'CASES'
colleague 11 6 6 5E-5 0.05 1. 0.0022 2. 1. -5.0
t707 11 6 6 5E-5 0.05 1. 0.0022 1. 1. -5.0
defaults 14 8 8 0. 0.015 1. 0.002 1. 1. -5.0
nf26 26 8 8 0. 0.015 1. 0.002 1. 1. -4.5
nf20 20 6 6 0. 0.015 1. 0.002 1. 1. -5.0
CASES
exit $st

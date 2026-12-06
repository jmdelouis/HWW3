#!/bin/bash
#SBATCH -J hww3_hpxforc
#SBATCH -p cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH -t 01:30:00
#SBATCH -o /scratch/jmdeloui/HWW3/src_hpx/logs/hpx_forcing_%j.log
#
# Inputs of a run on a global HEALPix grid on the CPU partition, the forcing
# being that of the IRI run (forcing_long: the ERA5 wind and ice and the
# CMEMS currents interpolated by ww3_prnc on IRIGLOB-7M, ARC-15KM and
# ANTARC-15KM, at their sea points):
#   frames  hww3-pre frames GRID (split 45), when raw/frame.u8 is missing;
#   params  hww3-src build-params GRID with the IRI namelists of IRIGLOB-7M,
#           written as GRID/iri.params when missing;
#   forcing hww3-pre remap of the wind, the currents and the ice (each node
#           takes the field of the IRI grid that owns its place, bilinear in
#           that grid, vectors turned into the frame of the node; ice 0 where
#           IRIGLOB-7M owns it), the three fields at once, in OUT/wind.ww3,
#           current.ww3, ice.ww3, with OUT/owner.u8;
#   check   scripts/hpx_forcing_check.py on the first time of the wind.
#   sbatch --export=ALL,GRID=/scratch/jmdeloui/HWW3/src_hpx/grids/glob_hpx1024 scripts/hpx_forcing_hpc.slurm
# GRID (required); OUT (default GRID/forcing); STAGES (default all four);
# T0, T1 (YYYYMMDDHHMMSS, default the whole files: 12 December 2018 00h to 1
# March 2019 00h); BIN (CPU build of hww3-pre and hww3-src, default
# target_hpx_cpu).
S=/scratch/jmdeloui/HWW3
G=${GRID:?GRID needed}
O=${OUT:-$G/forcing}
B=${BIN:-$S/src_hpx/target_hpx_cpu/release}
U=$S/struct/agent_uq/grids
F=$S/struct/agent_uq/forcing_long
N=$S/struct/iri/work/namelists_IRIGLOB-7M.nml
PY=$S/pyenv/bin/python
GR=$U/IRIGLOB-7M_uq,$U/ARC-15KM_uq,$U/ANTARC-15KM_uq
W=""
[ -n "$T0" ] && W="$W --start $T0"
[ -n "$T1" ] && W="$W --stop $T1"
export RAYON_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
mkdir -p $S/src_hpx/logs
echo "grid $G, out $O, window${W:- whole files}, $(date)"
for s in ${STAGES:-frames params forcing check}; do
  SECONDS=0
  case $s in
    frames)
      if [ -f $G/raw/frame.u8 ]; then echo "frames: present"; else $B/hww3-pre frames $G --split 45 || exit 1; fi ;;
    params)
      if [ -f $G/iri.params ]; then echo "params: present"; else $B/hww3-src build-params $G $N $G/iri.params || exit 1; fi ;;
    forcing)
      [ -f $G/raw/frame.u8 ] || { echo "no direction frames in $G (stage frames first)"; exit 1; }
      mkdir -p $O
      df -h $O | tail -1
      $B/hww3-pre remap $G --field wind --grids $GR --files $F/wind_IRIGLOB-7M.ww3,$F/wind_ARC-15KM.ww3,$F/wind_ANTARC-15KM.ww3 \
        --out $O/wind.ww3 --owner $O/owner.u8 $W > $O/remap_wind.log 2>&1 &
      p1=$!
      $B/hww3-pre remap $G --field current --grids $GR --files $F/current_IRIGLOB-7M.ww3,$F/current_ARC-15KM.ww3,$F/current_ANTARC-15KM.ww3 \
        --out $O/current.ww3 $W > $O/remap_current.log 2>&1 &
      p2=$!
      $B/hww3-pre remap $G --field ice --grids $GR --files -,$F/ice_ARC-15KM.ww3,$F/ice_ANTARC-15KM.ww3 \
        --out $O/ice.ww3 $W > $O/remap_ice.log 2>&1 &
      p3=$!
      rc=0
      for p in $p1 $p2 $p3; do wait $p || rc=1; done
      for f in wind current ice; do echo "== $f"; cat $O/remap_$f.log; done
      ls -la $O
      [ $rc = 0 ] || exit 1 ;;
    check)
      $PY $S/src_hpx/scripts/hpx_forcing_check.py $G $U $F $O 4000 || exit 1 ;;
  esac
  echo "stage $s: $SECONDS s"
done

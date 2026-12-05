#!/bin/bash
# The reprocessed altimeter wave heights of January and February 2019 for the
# calibration on the coupled IRI grids (item 6, docs/differentiable.md 9.11):
# product WAVE_GLO_PHY_SWH_L3_MY_014_005 of the Copernicus Marine Service,
# dataset cci_obs-wave_glo_phy-swh_my_l3_PT1S-i, version 202607 ("All data":
# the ESA Sea State CCI L3 of every mission, 1991 to 2023, one file a day,
# ESACCI-SEASTATE-L3-SWH-MULTI_1D-YYYYMMDD-fv01.nc; in January and February
# 2019 Jason-3, Jason-2, CryoSat-2, SARAL and Sentinel-3A, 3B). The datasets
# of one mission each (cci_obs-wave_glo_phy-swh_my_<mission>-l3_PT1S_202112,
# cmems_obs-..._cfo-l3_PT1S_202112 for CFOSAT) were retired on 11 August 2026.
# 59 files, about 1.04 GB (catalogue of the dataset, 4 December 2026; 768 MB
# on disk), in OUT/WAVE_GLO_PHY_SWH_L3_MY_014_005/<dataset>_202607/2019/01
# and 02 (the toolbox adds the version to the directory only, not to the
# dataset id), which scripts/cal_obs_iri.py finds under OUT.
#
# This script holds no credentials: it needs the Copernicus Marine toolbox
# (copernicusmarine, version 2) and a login done beforehand with
# `copernicusmarine login`, which keeps them in ~/.copernicusmarine.
# Run it on the hpc login node (internet through the proxy):
#   python3 -m venv /scratch/jmdeloui/HWW3/cmenv                                   (once)
#   /scratch/jmdeloui/HWW3/cmenv/bin/pip install --no-cache-dir "copernicusmarine>=2,<3"  (once)
#   /scratch/jmdeloui/HWW3/cmenv/bin/copernicusmarine login                         (once, asks for the login)
#   bash /scratch/jmdeloui/HWW3/obs/get_l3_my_2019.sh
# CM: the toolbox (default the one of /scratch/jmdeloui/HWW3/cmenv, else the
# one in PATH); OUT: the directory (default /scratch/jmdeloui/HWW3/obs/l3_2019).
set -e
OUT=${OUT:-/scratch/jmdeloui/HWW3/obs/l3_2019}
if [ -z "$CM" ]; then
  if [ -x /scratch/jmdeloui/HWW3/cmenv/bin/copernicusmarine ]; then
    CM=/scratch/jmdeloui/HWW3/cmenv/bin/copernicusmarine
  else
    CM=copernicusmarine
  fi
fi
DS=cci_obs-wave_glo_phy-swh_my_l3_PT1S-i
command -v $CM > /dev/null || { echo "no copernicusmarine toolbox ($CM): see the install lines at the top of $0"; exit 1; }
echo "toolbox: $CM ($($CM --version 2>&1 | tail -1))"
mkdir -p $OUT
$CM get --dataset-id $DS --dataset-version 202607 --filter "*2019/0[12]/*" --output-directory $OUT
n=$(find $OUT -path "*2019/0[12]/*" -name "*.nc" | wc -l)
echo "$n files of January and February 2019 in $OUT (59 expected), $(du -sh $OUT | cut -f1)"
[ "$n" -eq 59 ] || { echo "WARNING: $n files, not 59"; exit 1; }

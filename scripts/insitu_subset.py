"""The records of a period cut from the history files of the in-situ TAC
(INSITU_GLO_PHYBGCWAV_DISCRETE_MYNRT_013_030, history/MO: one file per
platform over many years), so that validate_buoys.read_buoys reads a few
weeks instead of whole series: for each file of SRC with VHM0, the same file
in DST with TIME, LATITUDE, LONGITUDE (at those times where they follow
TIME), VHM0, VTM02 and their _QC flags over [START, END), the time selected
on the raw values of TIME (no date conversion of the whole series).

read_buoys rounds each record to the nearest hour, so START is taken one
hour before the first hour wanted (the records of 23:30 count for 00h).

The file of platform P is written as DST/<network>_TS_MO_P_subset.nc:
validate_buoys names a buoy by its file name without its last field (the
month of the monthly files), so the history files, which have none, would
all be named by their network alone (NO_TS_MO, GL_TS_MO, ...), and the
list of buoys left out (configs/buoy_exclude.csv) would not find them.

usage:
    python scripts/insitu_subset.py SRC DST START END     (ISO dates, e.g. 2018-12-31T23:00 2019-03-02)

For the calibration on the coupled IRI grids (4 December 2026): from the 541
history files of the MO platforms with VHM0 covering January and February
2019 (obs/insitu_2019, 2.4 GB), 430 files of 9.3 MB in obs/insitu_2019/janfeb,
read in 10 s instead of more than 10 min, with the same buoys and hours.
"""
import datetime
import glob
import os
import sys

import netCDF4
import numpy as np

KEEP = ("VHM0", "VHM0_QC", "VTM02", "VTM02_QC")


def subset(src, dst, t0, t1):
    with netCDF4.Dataset(src) as d:
        if "VHM0" not in d.variables or "TIME" not in d.variables:
            return 0
        tv = d["TIME"]
        a, b = netCDF4.date2num([t0, t1], tv.units, calendar=getattr(tv, "calendar", "standard"))
        t = np.ma.filled(np.ma.asarray(tv[:], dtype=float), np.nan)
        sel = np.flatnonzero((t >= a) & (t < b))
        if sel.size == 0:
            return 0
        i0, i1 = int(sel[0]), int(sel[-1]) + 1
        tdim = tv.dimensions[0]
        with netCDF4.Dataset(dst, "w", format="NETCDF4") as o:
            for name, dim in d.dimensions.items():
                o.createDimension(name, (i1 - i0) if name == tdim else (None if dim.isunlimited() else len(dim)))
            for name in ("TIME", "LATITUDE", "LONGITUDE") + KEEP:
                if name not in d.variables:
                    continue
                v = d[name]
                fill = getattr(v, "_FillValue", None)
                w = o.createVariable(name, v.dtype, v.dimensions, fill_value=fill, zlib=True)
                w.setncatts({k: v.getncattr(k) for k in v.ncattrs() if k != "_FillValue"})
                if v.dimensions and v.dimensions[0] == tdim:
                    w[:] = v[i0:i1]
                else:
                    w[:] = v[:]
            o.setncatts({"source_file": os.path.basename(src), "subset": "%s to %s" % (t0.date(), t1.date())})
        return i1 - i0


def main():
    src, dst, start, end = sys.argv[1:5]
    t0 = datetime.datetime.fromisoformat(start)
    t1 = datetime.datetime.fromisoformat(end)
    os.makedirs(dst, exist_ok=True)
    n_files, n_rec = 0, 0
    for f in sorted(glob.glob(os.path.join(src, "*.nc"))):
        try:
            n = subset(f, os.path.join(dst, os.path.basename(f)[:-3] + "_subset.nc"), t0, t1)
        except (OSError, KeyError, ValueError) as e:
            print("%s: skipped (%s)" % (os.path.basename(f), e))
            continue
        if n:
            n_files += 1
            n_rec += n
    print("%d files with records from %s to %s (%d records) in %s" % (n_files, start, end, n_rec, dst))


if __name__ == "__main__":
    main()

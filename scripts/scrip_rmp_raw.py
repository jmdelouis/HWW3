"""The SCRIP links of a ww3_multi remapping file as raw arrays for hww3-wave.

    python scripts/scrip_rmp_raw.py rmp_src_to_dst_conserv_002_001.nc OUT_DIR [SRC_NX SRC_NY DST_NX DST_NY]

ww3_multi (switches SCRIP, SCRIPNC) writes the first-order conservative
links from the cells of a higher-ranked grid (source) to those of a
lower-ranked one (destination) in rmp_src_to_dst_conserv_SSS_DDD.nc. This
writes, little endian, for hww3_wave::couple::ScripLinks::read:
  dims.txt           src_grid_dims (nx ny) and dst_grid_dims (nx ny), from
                     the file or, as the files of ww3_multi do not hold
                     them, from the command line (checked against
                     dst_grid_size)
  src_address.i32    1-based source cell of each link (ix fastest)
  dst_address.i32    1-based destination cell of each link
  remap_matrix.f64   first weight of each link
  dst_grid_frac.f64  covered fraction of each destination cell
"""
import os
import sys

import netCDF4
import numpy as np


def main():
    nc, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    ds = netCDF4.Dataset(nc)
    if "src_grid_dims" in ds.variables:
        sd = np.asarray(ds["src_grid_dims"][:], dtype=np.int64)
        dd = np.asarray(ds["dst_grid_dims"][:], dtype=np.int64)
    else:
        if len(sys.argv) < 7:
            sys.exit(f"{nc}: no grid dimensions in the file: give SRC_NX SRC_NY DST_NX DST_NY")
        sd = np.array([int(sys.argv[3]), int(sys.argv[4])])
        dd = np.array([int(sys.argv[5]), int(sys.argv[6])])
    if "dst_grid_size" in ds.dimensions and len(ds.dimensions["dst_grid_size"]) != dd[0] * dd[1]:
        sys.exit(f"{nc}: dst_grid_size {len(ds.dimensions['dst_grid_size'])} against {dd[0]} x {dd[1]}")
    src = np.asarray(ds["src_address"][:], dtype="<i4")
    if src.size and src.max() > sd[0] * sd[1]:
        sys.exit(f"{nc}: source addresses up to {src.max()} for {sd[0]} x {sd[1]}")
    dst = np.asarray(ds["dst_address"][:], dtype="<i4")
    w = np.asarray(ds["remap_matrix"][:], dtype="<f8")
    if w.ndim == 2:
        w = w[:, 0]
    frac = np.asarray(ds["dst_grid_frac"][:], dtype="<f8")
    with open(os.path.join(out, "dims.txt"), "w", newline="\n") as f:
        f.write(f"{sd[0]} {sd[1]} {dd[0]} {dd[1]}\n")
    src.tofile(os.path.join(out, "src_address.i32"))
    dst.tofile(os.path.join(out, "dst_address.i32"))
    np.ascontiguousarray(w).tofile(os.path.join(out, "remap_matrix.f64"))
    frac.tofile(os.path.join(out, "dst_grid_frac.f64"))
    print(f"{nc}: {src.size} links, source {sd[0]} x {sd[1]}, destination {dd[0]} x {dd[1]}, "
          f"weights {w.min():.3e} to {w.max():.3e}, destination fractions above 1e-3: {(frac > 1e-3).sum()}")


if __name__ == "__main__":
    main()

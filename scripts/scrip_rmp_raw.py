"""The SCRIP links of a ww3_multi remapping file as raw arrays for hww3-wave.

    python scripts/scrip_rmp_raw.py rmp_src_to_dst_conserv_002_001.nc OUT_DIR

ww3_multi (switches SCRIP, SCRIPNC) writes the first-order conservative
links from the cells of a higher-ranked grid (source) to those of a
lower-ranked one (destination) in rmp_src_to_dst_conserv_SSS_DDD.nc. This
writes, little endian, for hww3_wave::couple::ScripLinks::read:
  dims.txt           src_grid_dims (nx ny) and dst_grid_dims (nx ny)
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
    sd = np.asarray(ds["src_grid_dims"][:], dtype=np.int64)
    dd = np.asarray(ds["dst_grid_dims"][:], dtype=np.int64)
    src = np.asarray(ds["src_address"][:], dtype="<i4")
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

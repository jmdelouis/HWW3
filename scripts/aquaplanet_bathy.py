"""A global bathymetry of uniform depth (an aquaplanet), in the raw f32 +
meta.json format of hww3-grid, for the propagation tests of the grids with
direction frames (the pole-crossing swell packet).

usage: python aquaplanet_bathy.py OUT_DIR [--depth 4000] [--step 0.25]

The samples cover all longitudes (nlon * step = 360), so hww3-grid treats the
columns as periodic. Only numpy is required.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--depth", type=float, default=4000.0)
    p.add_argument("--step", type=float, default=0.25)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    nlon = int(round(360.0 / a.step))
    nlat = int(round(180.0 / a.step))
    z = np.full((nlat, nlon), -a.depth, dtype="<f4")
    z.tofile(str(out / "elev.f32"))
    meta = {
        "nlon": nlon,
        "nlat": nlat,
        "lon0": -180.0 + 0.5 * a.step,
        "lat0": -90.0 + 0.5 * a.step,
        "dlon": a.step,
        "dlat": a.step,
        "file": "elev.f32",
        "source": "aquaplanet, depth %g m" % a.depth,
        "stride": 1,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()

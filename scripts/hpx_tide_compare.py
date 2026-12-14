"""Buoy and altimeter scores of HEALPix value runs by depth class and region (the effect of the tide).

    python scripts/hpx_tide_compare.py OP.npz GRID_DIR NAME:RUN_DIR [NAME:RUN_DIR ...] [--json OUT]

OP.npz: the operators of scripts/cal_obs_iri.py build for the window (the
buoy hours bh_*, bt_* and the altimeter blocks alt_* with their nodes,
weights and times); GRID_DIR: the grid (raw/depth.f64, the mean depth of
each node, raw/lon_geo.f64, lat_geo.f64); each RUN_DIR a value run with
hs_, t02_YYYYMMDDHH.f64 at the times of the operators (hww3-prop run
--out64). For each run: the number, bias (model - observation) and RMS
difference of the buoy H_s and T_m02 (every buoy hour of the operators,
the T_m02 of the cost and all), by the depth of the node (below 20 m,
20 to 50, 50 to 200, from 200 m) and for the buoys of the Channel, the Bay
of Biscay and the North Sea (boxes of the node position), and of the
altimeter H_s (the weighted model value of each block) by depth class.
"""
import argparse
import json
import os

import numpy as np

CLASSES = [(0, 20), (20, 50), (50, 200), (200, 1e9)]
REGIONS = {  # lon0, lon1, lat0, lat1
    "Channel": (-5.8, 2.0, 48.6, 51.2),
    "Biscay": (-10.0, -1.0, 43.2, 48.6),
    "North Sea": (-4.0, 9.5, 51.2, 61.5),
}


def score(m, o):
    ok = np.isfinite(m) & (m > -900)
    d = m[ok] - o[ok]
    if d.size == 0:
        return {"n": 0}
    return {"n": int(d.size), "bias": float(d.mean()), "rmse": float(np.sqrt(np.mean(d * d)))}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("op")
    ap.add_argument("grid")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    z = np.load(a.op, allow_pickle=True)
    tags = list(z["tags"])
    depth = np.fromfile(os.path.join(a.grid, "raw", "depth.f64"), "<f8")
    lon = np.fromfile(os.path.join(a.grid, "raw", "lon_geo.f64"), "<f8")
    lat = np.fromfile(os.path.join(a.grid, "raw", "lat_geo.f64"), "<f8")
    lon = np.where(lon > 180, lon - 360, lon)
    res = {}
    for item in a.runs:
        name, d = item.split(":", 1)
        hs = np.stack([np.fromfile(os.path.join(d, f"hs_{t}.f64"), "<f8") for t in tags])
        t02 = np.stack([np.fromfile(os.path.join(d, f"t02_{t}.f64"), "<f8") for t in tags])
        r = {}
        for key, k, n, obs, sel in [("buoy_hs", z["bh_k"], z["bh_n"], z["bh_obs"], None),
                                    ("buoy_tm02", z["bt_k"], z["bt_n"], z["bt_obs"], None),
                                    ("buoy_tm02_cost", z["bt_k"], z["bt_n"], z["bt_obs"], z["bt_cost"])]:
            f = hs if key == "buoy_hs" else t02
            m = f[k, n]
            if sel is not None:
                m, obs, nn = m[sel], obs[sel], n[sel]
            else:
                nn = n
            out = {"all": score(m, obs)}
            for c0, c1 in CLASSES:
                s = (depth[nn] >= c0) & (depth[nn] < c1)
                out[f"depth {c0}-{c1 if c1 < 1e9 else 'inf'} m"] = score(m[s], obs[s])
            for reg, (x0, x1, y0, y1) in REGIONS.items():
                s = (lon[nn] >= x0) & (lon[nn] <= x1) & (lat[nn] >= y0) & (lat[nn] <= y1)
                sc = score(m[s], obs[s])
                if key == "buoy_hs":
                    sc["buoys"] = int(np.unique(z["bh_b"][s]).size)
                out[reg] = sc
            r[key] = out
        # altimeter: the weighted model H_s of each block
        ak, an, aw = z["alt_k"], z["alt_n"], z["alt_w"]
        ma = (hs[ak, an] * aw).sum(axis=1) / aw.sum(axis=1)
        dn = depth[an[:, 0]]
        out = {"all": score(ma, z["alt_obs"])}
        for c0, c1 in [(0, 50), (50, 200), (200, 1e9)]:
            s = (dn >= c0) & (dn < c1)
            out[f"depth {c0}-{c1 if c1 < 1e9 else 'inf'} m"] = score(ma[s], z["alt_obs"][s])
        r["alt"] = out
        res[name] = r
    names = list(res)
    for key in ["buoy_hs", "buoy_tm02", "buoy_tm02_cost", "alt"]:
        print(f"== {key} (n, bias, RMS per run: {', '.join(names)})")
        for cls in res[names[0]][key]:
            parts = []
            for nm in names:
                s = res[nm][key][cls]
                parts.append("-" if s["n"] == 0 else f"{s['bias']:+.3f} / {s['rmse']:.3f}")
            n0 = res[names[0]][key][cls]["n"]
            nb = res[names[0]][key][cls].get("buoys")
            print(f"  {cls:22s} n {n0:6d}{'' if nb is None else f' ({nb} buoys)'}: " + "   ".join(parts))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()

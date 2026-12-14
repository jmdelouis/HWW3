"""Water level and currents with the FES2014 tide for a window of a HEALPix run, as WW3 forcing files.

usage: python hpx_tide_forcing.py TIDE_PREFIX ARGS.npz CURRENT.ww3 T0 T1 OUT_DIR [--step-min M]

TIDE_PREFIX.c64/.json: the constants of scripts/fes_nodes.py consts at the
nodes of the grid (elevation, current in the node frames); ARGS.npz the
nodal factors of scripts/fes_nodes.py args; CURRENT.ww3 the current file of
the grid without tide (hww3-pre remap of the IRI currents, daily records,
components in the node frames). From T0 to T1 (YYYYMMDDHH) every M minutes
(default 60), writes OUT_DIR/level.ww3 (LEV: the tidal elevation; the IRI
forcing has no other water level) and OUT_DIR/current.ww3 (CUR: the
current of CURRENT.ww3 interpolated linearly in time, component by
component, plus the tidal current), the same header as CURRENT.ww3 (NX
nodes, NY 1, GTYPE 3), for hww3-prop run --level ... --current ....
The tide at node j is Re(sum_k H[k, j] F_k(t)) (scripts/fes_nodes.py).
"""
import argparse
import datetime as dt
import json
import os
import struct

import numpy as np


def records(f):
    while True:
        h = f.read(4)
        if not h:
            return
        (n,) = struct.unpack(">i", h)
        b = f.read(n)
        t = f.read(4)
        if len(b) != n or struct.unpack(">i", t)[0] != n:
            raise SystemExit("truncated record")
        yield b


def write_record(w, b):
    n = struct.pack(">i", len(b))
    w.write(n)
    w.write(b)
    w.write(n)


def tkey(t):
    """(YYYYMMDD, HHMMSS) -> datetime."""
    return dt.datetime.strptime(f"{t[0]:08d}{t[1]:06d}", "%Y%m%d%H%M%S")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("tide")
    ap.add_argument("args")
    ap.add_argument("current")
    ap.add_argument("t0")
    ap.add_argument("t1")
    ap.add_argument("out")
    ap.add_argument("--step-min", type=int, default=60)
    a = ap.parse_args()
    meta = json.load(open(a.tide + ".json"))
    n, cons = meta["nodes"], meta["constituents"]
    H = np.memmap(a.tide + ".c64", dtype=np.complex64, mode="r", shape=(3, len(cons), n))
    A = np.load(a.args)
    assert list(A["constituents"]) == cons, "constituents of the arguments and of the constants differ"
    t0a = dt.datetime.strptime(str(A["t0"]), "%Y%m%d%H")
    stepa = int(A["step_min"])
    d0 = dt.datetime.strptime(a.t0, "%Y%m%d%H")
    d1 = dt.datetime.strptime(a.t1, "%Y%m%d%H")
    times = []
    t = d0
    while t <= d1:
        times.append(t)
        t += dt.timedelta(minutes=a.step_min)
    idx = []
    for t in times:
        q, r = divmod((t - t0a).total_seconds(), 60 * stepa)
        if r or q < 0 or q >= len(A["F"]):
            raise SystemExit(f"{t}: not a time of the arguments ({A['t0']} every {stepa} min)")
        idx.append(int(q))
    F = A["F"][idx]  # (nt, ncons)
    # the currents without tide around the window
    with open(a.current, "rb") as f:
        recs = records(f)
        hdr = next(recs)
        nx, ny, gtype = struct.unpack(">3i", hdr[16:28])
        assert hdr[13:16] == b"CUR" and nx * ny == n, (hdr[13:16], nx, ny, n)
        base = []
        for tb in recs:
            tt = tkey(struct.unpack(">2i", tb[:8]))
            u = next(recs)
            v = next(recs)
            if tt < d0 and base and base[-1][0] < d0:
                base = []
            base.append((tt, u, v))
            if tt >= d1:
                break
    if not base or base[0][0] > d0 or base[-1][0] < d1:
        raise SystemExit(f"{a.current}: no records around {d0} to {d1}")
    os.makedirs(a.out, exist_ok=True)
    lev = open(os.path.join(a.out, "level.ww3"), "wb")
    cur = open(os.path.join(a.out, "current.ww3"), "wb")
    write_record(lev, b"WAVEWATCH III" + b"LEV" + hdr[16:])
    write_record(cur, hdr)
    mx = {"level": 0.0, "speed": 0.0}
    H0, H1, H2 = (np.ascontiguousarray(H[i]) for i in range(3))
    CH = 24
    for it, t in enumerate(times):
        # tide: Re(F H), by blocks of CH times
        if it % CH == 0:
            fb = F[it:it + CH]
            ETA, TU, TV = ((fb @ h).real.astype(np.float32) for h in (H0, H1, H2))
        eta, tu, tv = ETA[it % CH], TU[it % CH], TV[it % CH]
        # base current, linear in time between the bracketing records
        j = max(i for i, b in enumerate(base) if b[0] <= t)
        j1 = min(j + 1, len(base) - 1)
        tb0, tb1 = base[j][0], base[j1][0]
        w = 0.0 if tb1 == tb0 else (t - tb0).total_seconds() / (tb1 - tb0).total_seconds()
        u0, v0 = np.frombuffer(base[j][1], ">f4"), np.frombuffer(base[j][2], ">f4")
        u1, v1 = np.frombuffer(base[j1][1], ">f4"), np.frombuffer(base[j1][2], ">f4")
        bu = (1 - w) * u0.astype(np.float32) + w * u1.astype(np.float32)
        bv = (1 - w) * v0.astype(np.float32) + w * v1.astype(np.float32)
        tb = struct.pack(">2i", int(t.strftime("%Y%m%d")), int(t.strftime("%H%M%S")))
        write_record(lev, tb)
        write_record(lev, eta.astype(">f4").tobytes())
        write_record(cur, tb)
        write_record(cur, (bu + tu).astype(">f4").tobytes())
        write_record(cur, (bv + tv).astype(">f4").tobytes())
        mx["level"] = max(mx["level"], float(np.abs(eta).max()))
        mx["speed"] = max(mx["speed"], float(np.sqrt(tu * tu + tv * tv).max()))
    lev.close()
    cur.close()
    print(f"{len(times)} times from {d0} to {d1} every {a.step_min} min, {n} nodes: largest |tide| {mx['level']:.2f} m, "
          f"largest tidal current {mx['speed']:.2f} m/s; {a.out}/level.ww3, {a.out}/current.ww3")


if __name__ == "__main__":
    main()

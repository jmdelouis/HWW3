"""Pick a WW3 forcing file of a structured grid at the sea points (as `hww3-pre field-struct`).

    python scripts/field_struct_pick.py SEA_IJ.u32 IN.ww3 OUT.ww3 [--start YYYYMMDDHHMMSS] [--stop YYYYMMDDHHMMSS]

SEA_IJ.u32 is raw/sea_ij.u32 of the UQ grid directory (the index iy NX + ix
of each sea point, little-endian u32); IN.ww3 a file of ww3_prnc on the NX x
NY grid; OUT.ww3 the same times with the fields at the sea points only, a
file of NSEA x 1 points with GTYPE 3 (UNGTYPE), byte for byte what
`hww3-pre field-struct` writes: big-endian Fortran sequential records, the
header (`WAVEWATCH III`, the field identifier, NX, NY, GTYPE, three zero
words), then per time the record of the time (two i32) and one record per
field. For machines without a build of hww3-pre (Datarmor), with numpy only.
"""
import argparse
import struct
import sys

import numpy as np


def records(f):
    """The records of a big-endian Fortran sequential file."""
    while True:
        h = f.read(4)
        if not h:
            return
        (n,) = struct.unpack(">i", h)
        b = f.read(n)
        t = f.read(4)
        if len(b) != n or len(t) != 4 or struct.unpack(">i", t)[0] != n:
            raise SystemExit(f"truncated record of {n} bytes")
        yield b


def write_record(w, b):
    n = struct.pack(">i", len(b))
    w.write(n)
    w.write(b)
    w.write(n)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("sea")
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--start", default="")
    ap.add_argument("--stop", default="")
    a = ap.parse_args()
    sea = np.fromfile(a.sea, dtype="<u4").astype(np.int64)
    key = lambda s: (int(s[:8]), int(s[8:14])) if s else None
    t0, t1 = key(a.start), key(a.stop)
    with open(a.inp, "rb") as f, open(a.out, "wb") as w:
        recs = records(f)
        h = next(recs)
        if h[:13] != b"WAVEWATCH III":
            raise SystemExit(f"{a.inp}: not a WW3 forcing file")
        fid = h[13:16].decode()
        nx, ny, gtype = struct.unpack(">3i", h[16:28])
        nfield = {"CUR": 2, "WND": 2, "LEV": 1, "ICE": 1}[fid]
        if sea.max() >= nx * ny:
            raise SystemExit(f"{a.inp}: {nx} x {ny} fields, sea points up to {sea.max()}")
        write_record(w, b"WAVEWATCH III" + fid.encode() + struct.pack(">6i", sea.size, 1, 3, 0, 0, 0))
        n = 0
        for tb in recs:
            t = struct.unpack(">2i", tb[:8])
            fields = [next(recs) for _ in range(nfield)]
            if t0 and t < t0:
                continue
            if t1 and t > t1:
                break
            write_record(w, tb[:8])
            for b in fields:
                if len(b) != 4 * nx * ny:
                    raise SystemExit(f"field {fid} at {t}: {len(b)} bytes, expected {4 * nx * ny}")
                v = np.frombuffer(b, dtype=">f4")
                write_record(w, v[sea].tobytes())
            n += 1
    print(f"{fid} ({nx} x {ny}, GTYPE {gtype}): {n} times of {sea.size} sea points written to {a.out}")


if __name__ == "__main__":
    sys.exit(main())

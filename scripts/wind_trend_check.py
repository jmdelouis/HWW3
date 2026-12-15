#!/usr/bin/env python3
"""The check of the trend of the forcing wind speed of BETAMAX(dU/dt).

The udot_YYYYMMDDHH.f32 files of a run with hww3-prop run --betadu are
compared, at every node, with the definition of scripts/p0_compare.py
--wind:
- the derivative of the speed is centred at each record of the wind file
  (the records before and after it), in m/s per hour;
- between two records it is linear in time.

    python wind_trend_check.py WIND.ww3 RUN_DIR [--tol T] [--json OUT]

The speeds of the run are the f32 speeds of the records, and its trend is
written in f32, so the two agree to rounding (--tol, default 1e-4 m/s per
hour, against trends of order 1).
"""
import argparse
import datetime
import glob
import json
import os
import struct
import sys

import numpy as np


def wind_records(path):
    """The wind speed of a ww3_prnc forcing file (big endian), record after
    record: (time, speed at every node), as scripts/p0_compare.py reads it."""
    with open(path, "rb") as f:
        def rec():
            h = f.read(4)
            if len(h) < 4:
                return None
            n = struct.unpack(">i", h)[0]
            b = f.read(n)
            f.read(4)
            return b
        rec()
        while True:
            t = rec()
            if t is None:
                return
            d, hms = struct.unpack(">2i", t[:8])
            u, v = rec(), rec()
            when = datetime.datetime(d // 10000, d // 100 % 100, d % 100, hms // 10000, hms // 100 % 100, hms % 100)
            yield when, np.hypot(np.frombuffer(u, ">f4").astype(np.float64), np.frombuffer(v, ">f4").astype(np.float64))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("wind", help="the wind forcing (ww3_prnc format)")
    ap.add_argument("run", help="the outputs of the run (udot_YYYYMMDDHH.f32)")
    ap.add_argument("--tol", type=float, default=1e-4, help="largest difference allowed (m/s per hour)")
    ap.add_argument("--json", default="", help="write the result there")
    a = ap.parse_args()
    files = {}
    for p in sorted(glob.glob(os.path.join(a.run, "udot_*.f32"))):
        tag = os.path.basename(p)[5:15]
        files[datetime.datetime.strptime(tag, "%Y%m%d%H")] = p
    if not files:
        sys.exit("no udot_*.f32 in %s" % a.run)
    rows = []
    held = []
    for when, sp in wind_records(a.wind):
        held.append((when, sp))
        if len(held) > 4:
            held.pop(0)
        if len(held) < 4:
            continue
        (tm, um), (ta, ua), (tb, ub), (tp, up) = held
        hours = lambda x: x.total_seconds() / 3600.0
        da = (ub - um) / hours(tb - tm)
        db = (up - ua) / hours(tp - ta)
        for t in sorted(files):
            if not ta <= t < tb:
                continue
            w = hours(t - ta) / hours(tb - ta)
            ref = (1 - w) * da + w * db
            got = np.fromfile(files[t], "<f4").astype(np.float64)
            if got.size != ref.size:
                sys.exit("%s: %d values against %d nodes in the wind file" % (files[t], got.size, ref.size))
            d = np.abs(got - ref)
            rows.append({"time": t.strftime("%Y%m%d%H"), "nodes": int(ref.size), "max_diff": float(d.max()),
                         "rms_diff": float(np.sqrt(np.mean(d ** 2))), "p01": float(np.percentile(ref, 1)),
                         "p50": float(np.percentile(ref, 50)), "p99": float(np.percentile(ref, 99))})
            r = rows[-1]
            print("%s: %d nodes, dU/dt p01 %.3f p50 %.3f p99 %.3f m/s/h; run against the definition: max %.2e, rms %.2e"
                  % (r["time"], r["nodes"], r["p01"], r["p50"], r["p99"], r["max_diff"], r["rms_diff"]))
        if len(rows) == len(files):
            break
    missed = len(files) - len(rows)
    worst = max(r["max_diff"] for r in rows) if rows else float("nan")
    ok = missed == 0 and worst <= a.tol
    print("%d times checked (%d not between 4 records of the file), largest difference %.2e m/s/h: %s"
          % (len(rows), missed, worst, "OK" if ok else "FAILED"))
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"rows": rows, "missed": missed, "max_diff": worst, "tol": a.tol, "ok": ok}, f, indent=1)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

"""The fixed mask of the calibration with more altimeter rows left out.

The fixed mask is the screen --max-deriv D of the tangents of an eval.npz: a
row is kept when its derivative is at most D along every tangent
(cal_obs.screen_keep for the seeds of cal_obs_iri.py seed --screen
SCREEN.npz:D, cal_lbfgs.py observe --j W:VAL.npz:SCREEN.npz:D for the cost).

    python scripts/cal_mask.py extend SCREEN.npz OP.npz OUT.npz --near LAT,LON,R --from YYYYMMDDHH --to YYYYMMDDHH --reason TEXT [--max-deriv D]

writes OUT.npz: SCREEN.npz with the derivatives of the altimeter rows of the
operators OP.npz that lie within R degrees (great circle) of LAT, LON and
between the two times (UTC, both included) set to infinity along every
tangent, so that every threshold leaves them out, and the record of the
change: extra_alt_rows (the rows of all the extends made on the file) and
extra_notes (one line per extend: region, times, rows, reason). It prints the
rows and, with --max-deriv D, those that the screen of D kept before (the
rows the mask gains). Used where a tangent blows up at a point other than
that of the tangents of SCREEN.npz, around rows the screen keeps.

    python scripts/cal_mask.py show SCREEN.npz [D]

prints the record and, with D, the rows of each kind kept.
"""
import datetime
import sys

import numpy as np

EPOCH = datetime.datetime(2000, 1, 1)
KINDS = ("alt", "bhs", "btm")


def seconds2000(s):
    """YYYYMMDDHH (UTC) in seconds since 2000, as the times of the operators."""
    return (datetime.datetime.strptime(s, "%Y%m%d%H") - EPOCH).total_seconds()


def stamp(t):
    return (EPOCH + datetime.timedelta(seconds=float(t))).strftime("%Y-%m-%d %H:%M")


def keep_rows(e, md):
    """The rows of each kind that the screen of MD keeps (cal_obs.screen_keep)."""
    names = [str(n) for n in e["names"]]
    return {k: np.all([np.abs(e["d_%s_%s" % (k, n)]) <= md for n in names], axis=0) for k in KINDS}


def great_circle(lat, lon, lat0, lon0):
    """Distances in degrees from LAT0, LON0."""
    la, lo, la0, lo0 = np.radians(lat), np.radians(lon), np.radians(lat0), np.radians(lon0)
    c = np.sin(la) * np.sin(la0) + np.cos(la) * np.cos(la0) * np.cos(lo - lo0)
    return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))


def runs(rows):
    """Consecutive rows as (first, last) pairs."""
    if rows.size == 0:
        return []
    cut = np.flatnonzero(np.diff(rows) > 1) + 1
    return [(int(r[0]), int(r[-1])) for r in np.split(rows, cut)]


def extend(a):
    opt = {}
    for key in ("--near", "--from", "--to", "--reason", "--max-deriv"):
        if key in a:
            i = a.index(key)
            opt[key] = a[i + 1]
            del a[i:i + 2]
    if len(a) != 3 or any(k not in opt for k in ("--near", "--from", "--to", "--reason")):
        sys.exit(__doc__)
    src, opn, out = a
    if out == src:
        sys.exit("OUT.npz must differ from SCREEN.npz")
    lat0, lon0, rad = (float(x) for x in opt["--near"].split(","))
    t0, t1 = seconds2000(opt["--from"]), seconds2000(opt["--to"])
    e = np.load(src)
    o = np.load(opn)
    names = [str(n) for n in e["names"]]
    n = e["r_alt"].size
    if o["alt_lat"].size != n:
        sys.exit("%s has %d altimeter rows against %d in %s" % (opn, o["alt_lat"].size, n, src))
    t = o["alt_t"]
    sel = (great_circle(o["alt_lat"], o["alt_lon"], lat0, lon0) <= rad) & (t >= t0) & (t <= t1)
    rows = np.flatnonzero(sel)
    md = float(opt["--max-deriv"]) if "--max-deriv" in opt else None
    before = keep_rows(e, md)["alt"] if md is not None else None
    data = {k: e[k] for k in e.files}
    for name in names:
        d = np.array(e["d_alt_%s" % name], dtype=np.float64)
        d[rows] = np.inf
        data["d_alt_%s" % name] = d
    old = e["extra_alt_rows"] if "extra_alt_rows" in e.files else np.zeros(0, np.int64)
    data["extra_alt_rows"] = np.union1d(old, rows).astype(np.int64)
    gained = "" if md is None else ", %d of them kept by --max-deriv %g before" % (int(before[rows].sum()), md)
    note = "within %g deg of %g N %g E, %s to %s UTC: %d altimeter rows%s; %s" % (
        rad, lat0, lon0, opt["--from"], opt["--to"], rows.size, gained, opt["--reason"])
    notes = [str(x) for x in e["extra_notes"]] if "extra_notes" in e.files else []
    data["extra_notes"] = np.array(notes + [note])
    np.savez(out, **data)
    print("%s -> %s: %s" % (src, out, note))
    mission = o["alt_mission"] if "alt_mission" in o.files else None
    for r0, r1 in runs(rows):
        seg = np.arange(r0, r1 + 1)
        kept = "" if md is None else ", %d kept before" % int(before[seg].sum())
        who = "" if mission is None else " %s" % mission[r0]
        print("  rows %d-%d%s, %s to %s, %.2f..%.2f N%s" % (r0, r1, who, stamp(t[r0]), stamp(t[r1]), o["alt_lat"][seg].min(), o["alt_lat"][seg].max(), kept))
    if md is not None:
        after = keep_rows(np.load(out), md)["alt"]
        print("altimeter rows kept by --max-deriv %g: %d before, %d after (of %d)" % (md, int(before.sum()), int(after.sum()), n))


def show(a):
    if not a:
        sys.exit(__doc__)
    e = np.load(a[0])
    names = [str(n) for n in e["names"]]
    print("%s: tangents %s; rows %s" % (a[0], "+".join(names), ", ".join("%s %d" % (k, e["r_" + k].size) for k in KINDS)))
    for line in (e["extra_notes"] if "extra_notes" in e.files else []):
        print("  extend: %s" % line)
    if "extra_alt_rows" in e.files:
        print("  altimeter rows left out by the extends: %d (%s)" % (e["extra_alt_rows"].size, ", ".join("%d-%d" % r for r in runs(e["extra_alt_rows"]))))
    if len(a) > 1:
        md = float(a[1])
        k = keep_rows(e, md)
        print("  kept by --max-deriv %g: %s" % (md, ", ".join("%s %d of %d" % (x, int(k[x].sum()), k[x].size) for x in KINDS)))


def main():
    a = sys.argv[1:]
    if not a:
        sys.exit(__doc__)
    if a[0] == "extend":
        extend(a[1:])
    elif a[0] == "show":
        show(a[1:])
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()

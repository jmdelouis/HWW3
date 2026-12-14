"""The gradient of the cost for controls that are fields, from the gradient
per node that hww3-prop adj-grad --fields-out writes (milestone M4): any set
of controls theta that changes the inputs of the model linearly, per node,

    ln p_i = ln p + sum_k B_k(i) theta_k     (a parameter p of the sources)
    U_i    = U_i (1 + sum_k B_k(i) theta_k)  (the forcing wind, every step)
    E_i    = E_i (1 + sum_k B_k(i) theta_k)  (the spectrum at the start)
    th_i   = th_i + sum_k B_k(i) theta_k     (the direction of the wind the
                                              sources see, rad)
    f_i    = f_i + sum_k B_k(i) theta_k      (the floe diameter ICEF, m)

has dJ/dtheta_k = sum_i B_k(i) g(i), g the field of the input (g_BETAMAX,
g_SDSC2, g_NLPROP, g_BJGAM, g_WIND, g_INIT, g_WDIR, g_ICEF): a new set of
controls is a new basis B, with no new adjoint code. The bases:

    global              one control, B = 1 (the gradient of the constant);
    lat:E1,E2,...       latitude bands between the edges (degrees; the
                        bands below the first and above the last edge too);
    box:LAT0,LAT1,LON0,LON1
                        one control, 1 in the box of latitudes LAT0 to LAT1
                        and longitudes LON0 to LON1 eastwards (degrees), 0
                        elsewhere;
    regions:FILE        one control per value of an integer label per node
                        (FILE .u8, .i32 or .u32 in the order of the nodes;
                        negative labels left out);
    mask:FILE.f64       one control, B the weights of FILE (one per node);
    basis:FILE.npy      the rows of a matrix K x nodes.

    python scripts/cal_ctrl.py FIELDS_DIR GRID_DIR BASIS [FIELD ...] [--json OUT]
    python scripts/cal_ctrl.py mask GRID_DIR BASIS OUT.f64

FIELD defaults to every g_*.f64 of FIELDS_DIR. GRID_DIR gives the latitudes
and longitudes of the nodes (raw/lat_geo.f64, raw/lon_geo.f64 with direction
frames, else raw/lat.f64, raw/lon.f64), for the bands and the boxes. The sum
of g over the nodes is printed for each field: for the parameters, dJ/dln p
as adj-grad prints it. The second form writes the first row of a basis as
weights per node, for hww3-prop run --wind-mask: the tangent run along that
control, whose derivative of the cost checks the gradient of the adjoint.
"""
import glob
import json
import os
import sys

import numpy as np


def node_coord(grid, name):
    for f in (name + "_geo.f64", name + ".f64"):
        p = os.path.join(grid, "raw", f)
        if os.path.exists(p):
            return np.fromfile(p, "<f8")
    raise FileNotFoundError("no raw/%s_geo.f64 or raw/%s.f64 in %s" % (name, name, grid))


def node_lat(grid):
    return node_coord(grid, "lat")


def basis(spec, grid, n):
    """The basis B (K x n) and the names of its controls."""
    if spec == "global":
        return np.ones((1, n)), ["global"]
    kind, _, arg = spec.partition(":")
    if kind == "lat":
        edges = [float(x) for x in arg.split(",")]
        lat = node_lat(grid)
        if lat.size != n:
            raise ValueError("%d latitudes against %d nodes" % (lat.size, n))
        k = np.searchsorted(edges, lat, side="right")
        lo = [-90.0] + edges
        hi = edges + [90.0]
        b = np.stack([(k == j).astype(float) for j in range(len(edges) + 1)])
        return b, ["lat %g to %g" % (a, z) for a, z in zip(lo, hi)]
    if kind == "box":
        la0, la1, lo0, lo1 = (float(x) for x in arg.split(","))
        lat, lon = node_lat(grid), node_coord(grid, "lon")
        if lat.size != n:
            raise ValueError("%d nodes in the grid against %d" % (lat.size, n))
        inb = (lat >= la0) & (lat <= la1) & ((lon - lo0) % 360.0 <= (lo1 - lo0) % 360.0)
        return inb.astype(float)[None, :], ["box %s" % arg]
    if kind == "mask":
        w = np.fromfile(arg, "<f8")
        if w.size != n:
            raise ValueError("%s: %d weights against %d nodes" % (arg, w.size, n))
        return w[None, :], ["mask %s" % os.path.basename(arg)]
    if kind == "regions":
        dt = {".u8": "u1", ".i32": "<i4", ".u32": "<u4"}[os.path.splitext(arg)[1]]
        lab = np.fromfile(arg, dt).astype(np.int64)
        if lab.size != n:
            raise ValueError("%s: %d labels against %d nodes" % (arg, lab.size, n))
        vals = np.unique(lab[lab >= 0])
        return np.stack([(lab == v).astype(float) for v in vals]), ["region %d" % v for v in vals]
    if kind == "basis":
        b = np.load(arg)
        if b.ndim != 2 or b.shape[1] != n:
            raise ValueError("%s: shape %s against %d nodes" % (arg, b.shape, n))
        return b, ["basis %d" % j for j in range(b.shape[0])]
    raise ValueError("basis %s: global, lat:E1,..., box:LAT0,LAT1,LON0,LON1, regions:FILE, mask:FILE.f64 or basis:FILE.npy" % spec)


def main():
    a = sys.argv[1:]
    out = None
    if "--json" in a:
        i = a.index("--json")
        out = a[i + 1]
        del a[i:i + 2]
    if len(a) < 3:
        sys.exit(__doc__)
    if a[0] == "mask":
        if len(a) != 4:
            sys.exit(__doc__)
        n = node_lat(a[1]).size
        b, labels = basis(a[2], a[1], n)
        b[0].astype("<f8").tofile(a[3])
        print("%s: %s, %d of %d nodes of nonzero weight" % (a[3], labels[0], int((b[0] != 0).sum()), n))
        return
    fdir, grid, spec = a[0], a[1], a[2]
    names = a[3:] or sorted(os.path.basename(f)[2:-4] for f in glob.glob(os.path.join(fdir, "g_*.f64")))
    if not names:
        sys.exit("no g_*.f64 in %s" % fdir)
    fields = {nm: np.fromfile(os.path.join(fdir, "g_%s.f64" % nm), "<f8") for nm in names}
    n = next(iter(fields.values())).size
    b, labels = basis(spec, grid, n)
    res = {"fields": fdir, "basis": spec, "controls": labels, "sum": {}, "grad": {}}
    for nm, g in fields.items():
        if g.size != n:
            raise ValueError("g_%s: %d values against %d" % (nm, g.size, n))
        res["sum"][nm] = float(g.sum())
        res["grad"][nm] = (b @ g).tolist()
        print("%-8s sum over the nodes %.6e" % (nm, g.sum()))
        for lab, v in zip(labels, res["grad"][nm]):
            print("    %-22s %.6e" % (lab, v))
    if out:
        with open(out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()

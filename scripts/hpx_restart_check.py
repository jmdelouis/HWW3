"""Independent check of a restart carried from one unstructured grid onto
another by hww3-pre restart-remap (hww3_wave::regrid).

usage: python hpx_restart_check.py OLD_GRID NEW_GRID OLD.ww3 NEW.ww3 [N]

The spectra of N random nodes of the new grid (default 20000), and of the
nodes within 0.5 degree of latitude 45 N or S whose direction frame differs
from that of their nearest old node (at most 5000), are read from the two
restarts, with those of their nearest old nodes. For each pair:
- at the nodes of the same HEALPix pixel in both grids (raw/uniq.u64), the
  two spectra must be identical to the bit;
- elsewhere, the significant height (deep water: the restart holds the
  action density, turned into energy with the group speed g / 2 sigma) and
  the mean direction, brought back to the geographic frame with the angle
  of each node's frame (raw/angle.f64: a direction at phi from the
  geographic east lies at phi + angle from the east of the frame), are
  compared between the new node and its nearest old node. A spectrum
  turned the wrong way between two frames shows at the ring nodes as
  differences of the mean direction of twice the angle between the frames,
  printed beside the differences found.
The distances of all new nodes to their nearest old node are summed up, with
the places of the farthest (the nodes outside the old mesh take the values
of that node).
Only numpy and scipy are required.
"""

import os
import re
import sys

import numpy as np
from scipy.spatial import cKDTree


def raw(d, name, dt):
    return np.fromfile(os.path.join(d, "raw", name), dt)


def grid(d):
    geo = os.path.exists(os.path.join(d, "raw", "lon_geo.f64"))
    g = {"lon": raw(d, "lon_geo.f64" if geo else "lon.f64", "<f8"), "lat": raw(d, "lat_geo.f64" if geo else "lat.f64", "<f8")}
    n = g["lon"].size
    g["frame"] = raw(d, "frame.u8", "u1") if geo else np.zeros(n, "u1")
    g["angle"] = raw(d, "angle.f64", "<f8") if geo else np.zeros(n)
    u = os.path.join(d, "raw", "uniq.u64")
    g["uniq"] = np.fromfile(u, "<u8") if os.path.exists(u) else None
    txt = open(os.path.join(d, "ww3_grid.nml")).read()

    def val(key, default):
        m = re.search(r"%s\s*=\s*([-+0-9.eEdD]+)" % re.escape(key), txt)
        return float(m.group(1).replace("d", "e").replace("D", "e")) if m else default
    g["spec"] = (int(val("SPECTRUM%NK", 32)), int(val("SPECTRUM%NTH", 36)), val("SPECTRUM%FREQ1", 0.0373), val("SPECTRUM%XFR", 1.1),
                 val("SPECTRUM%THOFF", 0.0))
    return g


def xyz(lon, lat):
    lo, la = np.radians(lon), np.radians(lat)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)


def spectra(path, nodes, nspec):
    """The spectra (action density, NSPEC values) of NODES, from their
    records (record 1 the header, 2 the time, then one per node)."""
    lrecl = 4 * max(nspec, 21)  # restart_lrecl of hww3_wave::ww3io
    out = np.empty((len(nodes), nspec))
    with open(path, "rb") as f:
        head = f.read(78)
        assert head[:26] == b"WAVEWATCH III RESTART FILE", path
        nsea, ns = np.frombuffer(head[70:78], ">i4")
        assert ns == nspec, (path, ns, nspec)
        order = np.argsort(nodes)
        for i in order:
            f.seek(lrecl * (int(nodes[i]) + 2))
            out[i] = np.frombuffer(f.read(4 * nspec), ">f4")
    return out, int(nsea)


def main():
    a = sys.argv[1:]
    if len(a) < 4:
        sys.exit(__doc__)
    og, ng = grid(a[0]), grid(a[1])
    n = int(a[4]) if len(a) > 4 else 20000
    assert og["spec"] == ng["spec"], (og["spec"], ng["spec"])
    nk, nth, f1, xfr, thoff = og["spec"]
    nspec = nk * nth
    rng = np.random.default_rng(1)
    n1 = ng["lon"].size
    chord, near = cKDTree(xyz(og["lon"], og["lat"])).query(xyz(ng["lon"], ng["lat"]))
    km = 2 * np.arcsin(np.minimum(chord / 2, 1)) * 6371
    print("distance of the new nodes to the nearest old node: " + ", ".join("%d beyond %g km" % ((km > d).sum(), d) for d in (5, 10, 25, 50, 100)))
    far = np.argsort(km)[::-1]
    shown = []
    for i in far:
        if len(shown) == 8:
            break
        if all(abs(ng["lat"][i] - ng["lat"][j]) + abs(ng["lon"][i] - ng["lon"][j]) > 3 for j in shown):
            shown.append(i)
    print("  farthest (one per place): " + "; ".join("%.2f %.2f %.0f km" % (ng["lon"][i], ng["lat"][i], km[i]) for i in shown))
    ring = np.flatnonzero((np.abs(np.abs(ng["lat"]) - 45.0) < 0.5) & (ng["frame"] != og["frame"][near]))
    sample = np.unique(np.concatenate([rng.choice(n1, min(n, n1), replace=False), ring[rng.permutation(ring.size)[:5000]]]))
    print("%d new nodes, %d old; %d sampled, of which %d within 0.5 deg of 45 deg in another frame than their nearest old node "
          "(%d such nodes in all)" % (n1, og["lon"].size, sample.size, np.isin(sample, ring).sum(), ring.size))
    sn, nsea_n = spectra(a[3], sample, nspec)
    so, nsea_o = spectra(a[2], near[sample], nspec)
    assert nsea_n == n1 and nsea_o == og["lon"].size, (nsea_n, nsea_o)
    same = np.zeros(sample.size, bool)
    if og["uniq"] is not None and ng["uniq"] is not None:
        same = og["uniq"][near[sample]] == ng["uniq"][sample]
        eq = (sn[same] == so[same]).all(1)
        print("same pixel: %d nodes, %d identical to the bit" % (same.sum(), eq.sum()))
    # deep-water energy, as W3IOGO: the action density times DTH DSII SIG / CG,
    # CG = g / (2 SIG) (the band widths DSII taken as SIG (XFR - 1/XFR) / 2)
    sig = 2 * np.pi * f1 * xfr ** np.arange(nk)
    dsii = 0.5 * sig * (xfr - 1 / xfr)
    dth = 2 * np.pi / nth
    th = (np.arange(nth) + thoff) * dth
    fac = dth * dsii * sig / (9.81 / (2 * sig))

    def hs_dir(s, angle):
        a2 = s.reshape(-1, nk, nth)
        e = a2 * fac[None, :, None]
        hs = 4 * np.sqrt(np.maximum(e.sum((1, 2)), 0))
        c = (e * np.cos(th)).sum((1, 2))
        s_ = (e * np.sin(th)).sum((1, 2))
        return hs, np.degrees(np.arctan2(s_, c)) - angle
    hn, dn = hs_dir(sn, ng["angle"][sample])
    ho, do = hs_dir(so, og["angle"][near[sample]])
    dd = (dn - do + 180) % 360 - 180
    dist = 2 * np.arcsin(np.linalg.norm(xyz(ng["lon"][sample], ng["lat"][sample]) - xyz(og["lon"][near[sample]], og["lat"][near[sample]]), axis=1) / 2) * 6371

    def row(name, m):
        big = m & (np.minimum(hn, ho) > 0.5)
        if not m.any():
            print("%-34s none" % name)
            return
        dh = np.abs(hn - ho)[m]
        print("%-34s %6d nodes, %5.2f km to the old node (median); |dH_s| median %.4f m, p99 %.3f m, max %.3f m; "
              "mean direction (H_s > 0.5 m, %d nodes) |d| median %.2f deg, p99 %.2f deg"
              % (name, m.sum(), np.median(dist[m]), np.median(dh), np.percentile(dh, 99), dh.max(), big.sum(),
                 np.median(np.abs(dd[big])) if big.any() else np.nan, np.percentile(np.abs(dd[big]), 99) if big.any() else np.nan))
    inring = np.isin(sample, ring)
    row("interpolated, same frame", ~same & ~inring)
    row("interpolated, another frame", ~same & inring)
    # the signature of a turn of the wrong sign: twice the angle between the
    # frames (one of the two is geographic at 45 degrees, of angle 0)
    big = ~same & inring & (np.minimum(hn, ho) > 0.5)
    if big.any():
        g = np.abs((ng["angle"][sample] - og["angle"][near[sample]] + 180) % 360 - 180)[big]
        print("%-34s twice the angle between the frames there: median %.1f deg, min %.1f deg" % ("  (a turn of the wrong sign)", np.median(2 * g), np.min(2 * g)))
    print("H_s of the sample: new mean %.4f m, old mean %.4f m (the nearest old nodes)" % (hn.mean(), ho.mean()))


if __name__ == "__main__":
    main()

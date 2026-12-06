"""Independent check of the forcing written by hww3-pre remap (the IRI
forcing_long files remapped onto an unstructured grid with direction
frames), on the first time of the remapped wind.

usage: python hpx_forcing_check.py GRID_DIR UQ_GRIDS FORCING REMAP_DIR [N]

GRID_DIR is the grid directory (raw/lon_geo.f64, lat_geo.f64, lon.f64,
lat.f64, frame.u8 of hww3-pre frames), UQ_GRIDS the directory holding the
grid directories of the UQ scheme of the IRI grids (IRIGLOB-7M_uq,
ARC-15KM_uq, ANTARC-15KM_uq), FORCING the directory of their forcing files
(wind_<grid>.ww3), REMAP_DIR the directory of wind.ww3 and owner.u8 written
by hww3-pre remap --owner.

For a random sample of N nodes (default 4000) that some IRI grid covers (not
flagged far in owner.u8), the remapped wind, given in the frame of each node,
is turned into a vector in three dimensions with the east and north of that
frame, computed here from the coordinates of the node in its frame and the
rotations of hww3_wave::frames (frame 1: the north pole moved to the rotated
point (0, 0); frame 2: the south pole). It is compared with:
- for the nodes of IRIGLOB-7M, the bilinear interpolation in longitude and
  latitude of its regular grid, over the corners that are sea points (the
  remap interpolates in the gnomonic projection: the two agree to second
  order in the cell size);
- for the nodes of the polar grids, the value at their nearest owned point
  (the difference is then the change of the wind over one cell or less).
A wrong turn of the vectors into the frames shows as differences of the
order of the wind itself at the nodes of the polar frames.
Only numpy is required.
"""

import os
import sys

import numpy as np

GRIDS = ["IRIGLOB-7M", "ARC-15KM", "ANTARC-15KM"]


def unit(lon, lat):
    lo, la = np.radians(lon), np.radians(lat)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1)


def east_north(lon, lat):
    lo, la = np.radians(lon), np.radians(lat)
    e = np.stack([-np.sin(lo), np.cos(lo), np.zeros_like(lo)], axis=-1)
    n = np.stack([-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)], axis=-1)
    return e, n


def to_geo(v, frame):
    """Rotated vectors of frame 1 (north) or 2 (south) back to geographic
    (hww3_wave::structgrid::Rotation: north r = (z, y, -x), south r = (-z, y, x))."""
    out = v.copy()
    m1, m2 = frame == 1, frame == 2
    out[m1] = np.stack([-v[m1, 2], v[m1, 1], v[m1, 0]], axis=-1)
    out[m2] = np.stack([v[m2, 2], v[m2, 1], -v[m2, 0]], axis=-1)
    return out


def fields_at(path, want=None):
    """The field identifier, time and fields of a WW3 forcing file at the
    time `want` (YYYYMMDD, HHMMSS), or at its first time."""
    with open(path, "rb") as f:
        def rec(skip=False):
            n = int(np.frombuffer(f.read(4), ">i4")[0])
            if skip:
                f.seek(n + 4, 1)
                return None
            b = f.read(n)
            f.read(4)
            return b
        h = rec()
        fid = h[13:16].decode()
        nf = 2 if fid in ("WND", "CUR") else 1
        while True:
            tb = rec()
            if not tb:
                raise ValueError("%s: no time %s" % (path, want))
            t = tuple(int(x) for x in np.frombuffer(tb, ">i4"))
            if want is None or t == want:
                return fid, t, [np.frombuffer(rec(), ">f4").astype(np.float64) for _ in range(nf)]
            for _ in range(nf):
                rec(skip=True)


def read_uq(d):
    r = os.path.join(d, "raw")
    w = open(os.path.join(r, "uq_grid.txt")).read().split()
    nx, ny, closed = int(w[0]), int(w[1]), w[2] == "1"
    lon = np.fromfile(os.path.join(r, "uq_lon.f64"), "<f8")
    lat = np.fromfile(os.path.join(r, "uq_lat.f64"), "<f8")
    m = np.fromfile(os.path.join(r, "uq_mapsta.u8"), "u1")
    sea = np.fromfile(os.path.join(r, "sea_ij.u32"), "<u4").astype(np.int64)
    gsea = np.full(nx * ny, -1, np.int64)
    gsea[sea] = np.arange(sea.size)
    return dict(nx=nx, ny=ny, closed=closed, lon=lon, lat=lat, mapsta=m[sea], sea=sea, gsea=gsea)


def nearest(p, q):
    """Index of the nearest of the points q for each point p (brute force by chunks)."""
    out = np.empty(len(p), np.int64)
    for i in range(0, len(p), 256):
        d = p[i:i + 256] @ q.T
        out[i:i + 256] = np.argmax(d, axis=1)
    return out


def main():
    gdir, uqd, fdir, rdir = sys.argv[1:5]
    nsamp = int(sys.argv[5]) if len(sys.argv) > 5 else 4000
    raw = os.path.join(gdir, "raw")
    lon_g = np.fromfile(os.path.join(raw, "lon_geo.f64"), "<f8")
    lat_g = np.fromfile(os.path.join(raw, "lat_geo.f64"), "<f8")
    lon_f = np.fromfile(os.path.join(raw, "lon.f64"), "<f8")
    lat_f = np.fromfile(os.path.join(raw, "lat.f64"), "<f8")
    frame = np.fromfile(os.path.join(raw, "frame.u8"), "u1")
    owner = np.fromfile(os.path.join(rdir, "owner.u8"), "u1")
    fid, t, (u, v) = fields_at(os.path.join(rdir, "wind.ww3"))
    n = lon_g.size
    assert u.size == n and owner.size == n, (u.size, owner.size, n)
    rng = np.random.default_rng(0)
    cand = np.flatnonzero(owner < 128)
    s = np.sort(rng.choice(cand, size=min(nsamp, cand.size), replace=False))
    # the remapped wind in three dimensions, from the east and north of each node's frame
    ef, nf = east_north(lon_f[s], lat_f[s])
    wv = u[s, None] * ef + v[s, None] * nf
    wv = to_geo(wv, frame[s])
    # the frames' positions agree with the geographic ones
    pg = unit(lon_g[s], lat_g[s])
    pf = to_geo(unit(lon_f[s], lat_f[s]), frame[s])
    print("time %s, %d nodes, %d covered by a grid, sample %d; frame positions against geographic: max chord %.2e"
          % (t, n, cand.size, s.size, np.abs(pf - pg).max()))
    eg, ng = east_north(lon_g[s], lat_g[s])
    for gi, name in enumerate(GRIDS):
        m = owner[s] == gi
        if not m.any():
            continue
        g = read_uq(os.path.join(uqd, name + "_uq"))
        _, tg, (ue, un) = fields_at(os.path.join(fdir, "wind_%s.ww3" % name), t)
        assert tg == t, (tg, t)
        sm = s[m]
        if gi == 0:
            nx, ny = g["nx"], g["ny"]
            lon0, lat0 = g["lon"][0], g["lat"][0]
            dx, dy = g["lon"][1] - g["lon"][0], g["lat"][nx] - g["lat"][0]
            x = np.mod(lon_g[sm] - lon0, 360.0) / dx
            y = (lat_g[sm] - lat0) / dy
            ix, iy = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
            fx, fy = x - ix, y - iy
            src = np.zeros((sm.size, 2))
            wsum = np.zeros(sm.size)
            for ddx, ddy, w in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
                k = np.clip(iy + ddy, 0, ny - 1) * nx + np.mod(ix + ddx, nx)
                j = g["gsea"][k]
                ok = j >= 0
                src[ok, 0] += w[ok] * ue[j[ok]]
                src[ok, 1] += w[ok] * un[j[ok]]
                wsum[ok] += w[ok]
            good = wsum > 1e-12
            src[good] /= wsum[good, None]
            how = "bilinear in longitude and latitude"
        else:
            own = np.flatnonzero(g["mapsta"] == 1)
            q = unit(g["lon"][g["sea"][own]], g["lat"][g["sea"][own]])
            j = own[nearest(pg[m], q)]
            src = np.stack([ue[j], un[j]], axis=-1)
            good = np.ones(sm.size, bool)
            how = "nearest owned point"
        ws = src[:, 0, None] * eg[m] + src[:, 1, None] * ng[m]
        d = np.linalg.norm(wv[m] - ws, axis=1)[good]
        sp = np.linalg.norm(ws, axis=1)[good]
        polar = frame[sm][good] > 0
        line = "%s (%s): %d nodes, mean speed %.3f m/s, |difference| RMS %.4f, max %.4f m/s" % (
            name, how, good.sum(), sp.mean(), np.sqrt((d ** 2).mean()), d.max())
        if polar.any():
            line += "; in the polar frames: %d nodes, RMS %.4f, max %.4f m/s" % (
                polar.sum(), np.sqrt((d[polar] ** 2).mean()), d[polar].max())
        print(line)


if __name__ == "__main__":
    main()

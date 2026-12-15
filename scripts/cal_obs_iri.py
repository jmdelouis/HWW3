"""Observation operators and cost of the calibration on the coupled IRI grids
(IRIGLOB-7M, ARC-15KM, ANTARC-15KM of hww3-prop multi), item 6: the
operators, cost and seeds of scripts/cal_obs.py on the sea points of the
three grids taken as one list of nodes, each observation matched to the grid
that owns its place.

The same on one unstructured grid (the global HEALPix grids of
scripts/hpx_window_hpc.slurm): CONF is then the grid directory, whose nodes
make the list (raw/lon_geo.f64 and lat_geo.f64 with direction frames, else
raw/lon.f64 and lat.f64), each node owned, its spacing the mean distance to
its four nearest nodes; the runs are directories of hww3-prop run (--out,
with --out64), RUN_DIR/hs_, t02_YYYYMMDDHH.f64 on every node in their order,
and the seeds are written likewise in OUT_DIR.

Ownership: a polar grid owns its active sea points (MAPSTA = 1, not its
boundary points); IRIGLOB-7M owns its active sea points that no active point
of a polar grid covers (none within the spacing of that polar grid), the
receivers of the feedback being overwritten by the polar grids at each sync
time. Each node gets its spacing (the mean distance to the four nearest
points of its grid), and an altimeter sample matches the nearest owned node within 0.75
of that spacing, as cal_obs.py within 0.75 pixel.

Nodes defined at every hour of the window only (the model writes UNDEF on
land, dry and ice nodes, so the ice of the window is left out), altimeter
blocks of 7 samples and buoy hours as cal_obs.py; buoys within 10 km of an
owned wet node.

Altimeters: the L3 files of CMEMS (one mission per file, VAVH) or the
daily multi-mission files of the ESA Sea State CCI that the reprocessed
product WAVE_GLO_PHY_SWH_L3_MY_014_005 now distributes
(ESACCI-SEASTATE-L3-SWH-MULTI_1D-YYYYMMDD-fv01.nc): their samples are
split by the satellite flag, each mission's in time order, before the
blocks of 7 samples are formed, and the wave height read is --l3-var
(default swh_denoised, the bias corrected and denoised H_s, as VAVH is
the filtered and calibrated one; swh_adjusted is the same without the
denoising). The times are read with the units of the files.

The third cost of grid v5 (docs/differentiable.md) in part: --exclude
leaves out the buoys of a list (configs/buoy_exclude.csv, column name: sites
the grid cannot represent, or a wrong position in the file), and --huber
stores the threshold of the Huber loss (in observation errors), which
cal_obs.py eval and cal_gn.py then use. The buoy names are those of
validate_buoys (the file name without its last field), so the history files
of the in-situ TAC go through scripts/insitu_subset.py first.

The runs are directories of hww3-prop multi (--out, with --out64) or of
hww3-prop adj-grad-multi --value-out: RUN_DIR/NAME/hs_, t02_YYYYMMDDHH.f64
(or .f32) on the whole grid of each grid NAME of the configuration; the
tangents dhs_, dt02_ likewise. The seeds of adj-grad-multi are written at the
sea points of each grid in the order of raw/sea_ij.u32:
OUT_DIR/NAME/hsb_, t02b_YYYYMMDDHH.f64. With --screen EVAL.npz:D, the seeds
of the rows that the screen of scripts/cal_gn.py --max-deriv D keeps for the
tangents of EVAL.npz (the eval of the same window and point): the adjoint
then gives the gradient of the screened Gauss-Newton step, the rows frozen
by the tangents of the point. With --alt-only, the buoy rows add nothing
either: the seeds of the altimeter part of J alone.

The spin-up rule of cal_obs.py holds, the cold start of the chain being 12
December 2018 00h (CAL_COLD_START, the calm start of the IRI run of WW3).

usage:
    python scripts/cal_obs_iri.py build OP.npz CONF RUN_DIR START END --l3 DIR [--buoys DIR] [--min-hours N]
        [--exclude LIST.csv] [--huber DELTA] [--l3-var VAR]
    python scripts/cal_obs_iri.py eval OP.npz CONF RUN_DIR [NAME:DIR ...] [--json OUT] [--npz OUT] [--sigma SA+SB+ST]
    python scripts/cal_obs_iri.py seed OP.npz CONF RUN_DIR OUT_DIR [--sigma SA+SB+ST] [--screen EVAL.npz:D] [--alt-only]
CONF is the configuration of multi (the names and directories of the grids,
the regular grid first), or the directory of one unstructured grid; START and END are YYYYMMDDHH, the first and last
hours of the cost window. The L3 files are found under the --l3 directory
by the times in their names (or in their time variable), whatever the
product (NRT or MY) and the layout of the directories.
"""
import csv
import datetime
import functools
import glob
import json
import os
import re
import shutil
import sys

import netCDF4
import numpy as np
from scipy.spatial import cKDTree

os.environ.setdefault("CAL_COLD_START", "2018121200")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cal_obs as co  # noqa: E402
import validate_buoys as vb  # noqa: E402

UNDEF_TOL = 1e-3
GRIDS = []


class Grid:
    """One grid of the configuration: its sea points (raw/sea_ij.u32), their
    longitude, latitude, MAPSTA and the spacing of the grid there, and its
    place in the list of nodes. SUB is the subdirectory of its fields in the
    runs (its name; none for the one grid of an unstructured CONF)."""

    def __init__(self, name, d, offset):
        self.name, self.dir, self.offset, self.sub = name, d, offset, name
        r = os.path.join(d, "raw")
        if not os.path.exists(os.path.join(r, "sea_ij.u32")):
            self.unstructured(r)
            return
        self.sea = np.fromfile(os.path.join(r, "sea_ij.u32"), "<u4").astype(np.int64)
        self.n = self.sea.size
        self.lon = np.fromfile(os.path.join(r, "lon.f64"), "<f8")
        self.lat = np.fromfile(os.path.join(r, "lat.f64"), "<f8")
        self.mapsta = np.fromfile(os.path.join(r, "uq_mapsta.u8"), "u1")[self.sea].astype(int)
        # the spacing: the mean chord to the four nearest other points of the
        # whole grid (the neighbours along both directions of a cell)
        glon = np.fromfile(os.path.join(r, "uq_lon.f64"), "<f8")
        glat = np.fromfile(os.path.join(r, "uq_lat.f64"), "<f8")
        tree = cKDTree(co.xyz(glon, glat))
        d5, _ = tree.query(co.xyz(self.lon, self.lat), k=5)
        self.spacing = d5[:, 1:].mean(1)

    def unstructured(self, r):
        """An unstructured grid: every node, in its order, owned (the model
        writes UNDEF where a node is dry or under ice); geographic positions
        (lon_geo, lat_geo of hww3-pre frames, else lon, lat)."""
        geo = os.path.exists(os.path.join(r, "lon_geo.f64"))
        self.lon = np.fromfile(os.path.join(r, "lon_geo.f64" if geo else "lon.f64"), "<f8")
        self.lat = np.fromfile(os.path.join(r, "lat_geo.f64" if geo else "lat.f64"), "<f8")
        self.lon = np.where(self.lon > 180, self.lon - 360, self.lon)
        self.n = self.lon.size
        self.sea = np.arange(self.n)
        self.mapsta = np.ones(self.n, int)
        self.sub = ""
        d5, _ = cKDTree(co.xyz(self.lon, self.lat)).query(co.xyz(self.lon, self.lat), k=5)
        self.spacing = d5[:, 1:].mean(1)


def load_grids(conf):
    """The grids of the configuration CONF of multi, in order, or the one
    grid of the directory CONF of an unstructured grid."""
    global GRIDS
    if os.path.isdir(conf):
        GRIDS = [Grid(os.path.basename(os.path.normpath(conf)), conf, 0)]
        return GRIDS
    c = json.load(open(conf))
    GRIDS, off = [], 0
    for g in c["grids"]:
        name = g.get("name") or os.path.basename(g["dir"].rstrip("/"))
        GRIDS.append(Grid(name, g["dir"], off))
        off += GRIDS[-1].n
    return GRIDS


@functools.lru_cache(maxsize=96)
def _field_all(d, name, tag):
    parts = []
    for g in GRIDS:
        v = None
        for ext, dt in ((".f64", "<f8"), (".f32", "<f4")):
            p = os.path.join(d, g.sub, "%s_%s%s" % (name, tag, ext))
            if os.path.exists(p):
                v = np.fromfile(p, dt).astype(np.float64)
                break
        if v is None:
            raise FileNotFoundError(os.path.join(d, g.sub, "%s_%s" % (name, tag)))
        if g.sub:
            v = v[g.sea]
        elif v.size != g.n:
            raise ValueError("%s: %d values for the %d nodes of %s" % (p, v.size, g.n, g.dir))
        # the undefined value of hww3-prop only (a tangent may be below -900)
        v[np.abs(v + 999.9) < UNDEF_TOL] = np.nan
        parts.append(v)
    v = np.concatenate(parts)
    v.flags.writeable = False
    return v


def field_iri(d, name, tag, idx=None):
    """The hourly field NAME at TAG of run D on the list of nodes of the grids
    (cal_obs.field for the coupled grids)."""
    v = _field_all(d, name, tag)
    return v.copy() if idx is None else v[idx]


def run_end_iri(d):
    """Last hour of a run: its last hourly H_s file of the regular grid."""
    tags = sorted(os.path.basename(p)[3:13] for p in glob.glob(os.path.join(d, GRIDS[0].sub, "hs_*.f*")))
    if not tags:
        raise FileNotFoundError("%s: no hourly H_s" % os.path.join(d, GRIDS[0].sub))
    return datetime.datetime.strptime(tags[-1], "%Y%m%d%H")


# cal_obs.py on the coupled grids
co.field = field_iri
co.run_end = run_end_iri
co.COLD_START = datetime.datetime.strptime(os.environ["CAL_COLD_START"], "%Y%m%d%H")

_STAMP = re.compile(r"(\d{8}T\d{6})")
_DAY = re.compile(r"[-_](\d{8})-fv\d+\.nc$")
_MISSION = re.compile(r"swh_(?:nrt|my)_([a-z0-9]+)-l3", re.I)
L3_VAR = "swh_denoised"


def seconds2000(v):
    """The times of the netCDF variable V in seconds since 2000, from its units."""
    t = np.ma.filled(np.ma.asarray(v[:], dtype=float), np.nan)
    units = getattr(v, "units", "seconds since 2000-01-01")
    cal = getattr(v, "calendar", "standard")
    if units.split()[0] == "seconds":
        return t - float(netCDF4.date2num(co.EPOCH, units, calendar=cal))
    ok = np.isfinite(t)
    out = np.full(t.shape, np.nan)
    d = netCDF4.num2date(t[ok], units, calendar=cal, only_use_cftime_datetimes=False)
    out[ok] = netCDF4.date2num(d, "seconds since 2000-01-01", calendar=cal)
    return out


def l3_files(t0, t1, root):
    """L3 files under ROOT whose time interval overlaps [t0, t1] (seconds
    since 2000): from the first two times in the name, or the day of a daily
    file, else from the time variable."""
    out = []
    for f in sorted(glob.glob(os.path.join(root, "**", "*.nc"), recursive=True)):
        st = _STAMP.findall(os.path.basename(f))
        day = _DAY.search(os.path.basename(f))
        if len(st) >= 2:
            a = (datetime.datetime.strptime(st[0], "%Y%m%dT%H%M%S") - co.EPOCH).total_seconds()
            b = (datetime.datetime.strptime(st[1], "%Y%m%dT%H%M%S") - co.EPOCH).total_seconds()
        elif day:
            a = (datetime.datetime.strptime(day.group(1), "%Y%m%d") - co.EPOCH).total_seconds()
            b = a + 86400.0
        else:
            with netCDF4.Dataset(f) as d:
                t = seconds2000(d["time"])
            a, b = np.nanmin(t), np.nanmax(t)
        if b >= t0 and a <= t1:
            out.append(f)
    return out


def mission_of(f):
    m = _MISSION.search(f)
    return m.group(1) if m else os.path.basename(os.path.dirname(f))


def l3_tracks(f, var=L3_VAR):
    """The samples of an L3 file per mission: [(mission, t, lat, lon, H_s)],
    each in time order, t in seconds since 2000 and lon in -180..180."""
    with netCDF4.Dataset(f) as a:
        vs = a.variables
        if "VAVH" in vs:
            name = "VAVH"
        elif var in vs:
            name = var
        else:
            raise ValueError("%s: neither VAVH nor %s" % (f, var))
        latn = "latitude" if "latitude" in vs else "lat"
        lonn = "longitude" if "longitude" in vs else "lon"
        t = seconds2000(vs["time"])
        la = np.ma.filled(np.ma.asarray(vs[latn][:], dtype=float), np.nan)
        lo = np.ma.filled(np.ma.asarray(vs[lonn][:], dtype=float), np.nan)
        h = np.ma.filled(np.ma.asarray(vs[name][:], dtype=float), np.nan)
        lo = np.where(lo > 180, lo - 360, lo)
        if name == "VAVH" or "satellite" not in vs:
            return [(mission_of(f), t, la, lo, h)]
        sv = vs["satellite"]
        sat = np.asarray(sv[:])
        names = str(sv.flag_meanings).split()
        values = [int(x) for x in np.atleast_1d(sv.flag_values)]
    out = []
    for k in np.unique(sat):
        m = np.flatnonzero(sat == k)
        m = m[np.argsort(t[m], kind="stable")]
        out.append((names[values.index(int(k))] if int(k) in values else "satellite_%d" % k, t[m], la[m], lo[m], h[m]))
    return out


def nodes_of(grids):
    """The list of nodes: longitude, latitude, grid, spacing and ownership."""
    lon = np.concatenate([g.lon for g in grids])
    lat = np.concatenate([g.lat for g in grids])
    gid = np.concatenate([np.full(g.n, i) for i, g in enumerate(grids)])
    spacing = np.concatenate([g.spacing for g in grids])
    owned = np.concatenate([g.mapsta == 1 for g in grids])
    # the receivers of IRIGLOB-7M: active points of a polar grid within its spacing
    reg = grids[0]
    p = co.xyz(reg.lon, reg.lat)
    covered = np.zeros(reg.n, bool)
    for g in grids[1:]:
        act = np.flatnonzero(g.mapsta == 1)
        if act.size == 0:
            continue
        dist, j = cKDTree(co.xyz(g.lon[act], g.lat[act])).query(p)
        covered |= dist <= g.spacing[act[j]]
    owned[: reg.n] &= ~covered
    return lon, lat, gid, spacing, owned, int(covered.sum())


def build(op, conf, rdir, start, end, l3, bdir, min_hours=24, exclude=None, huber=0.0, l3_var=L3_VAR):
    grids = load_grids(conf)
    times = co.hours_of(start, end)
    tags = [t.strftime("%Y%m%d%H") for t in times]
    co.check_spinup(rdir, tags)
    tm = np.array([(t - co.EPOCH).total_seconds() for t in times])
    lon, lat, gid, spacing, owned, ncov = nodes_of(grids)
    nn = len(lon)
    print("window %s to %s: %d hours; %s%s"
          % (start, end, len(tags), ", ".join("%s %d sea points (%d owned)" % (g.name, g.n, int(owned[g.offset:g.offset + g.n].sum()))
                                                for g in grids),
             "; %d points of %s covered by the polar grids" % (ncov, grids[0].name) if len(grids) > 1 else
             "; spacing %.2f to %.2f km (median %.2f)" % tuple(2 * np.arcsin(np.array([spacing.min(), spacing.max(), np.median(spacing)]) / 2)
                                                         * vb.EARTH_KM)), flush=True)
    defined = np.zeros((len(tags), nn), bool)
    for i, tag in enumerate(tags):
        defined[i] = np.isfinite(field_iri(rdir, "hs", tag))
    # altimeters: owned nodes defined at every hour of the window (no ice)
    ok = owned & defined.all(0)
    idx = np.nonzero(ok)[0]
    tree = cKDTree(co.xyz(lon[idx], lat[idx]))
    maxchord = co.MAXDIST_FRAC * spacing
    chord = maxchord[idx].max()
    t0, t1 = tm[0], tm[-1]
    files = l3_files(t0, t1, l3)
    print(len(files), "L3 files", flush=True)
    if not files:
        raise SystemExit("no L3 file under %s overlaps the window: no operator written" % l3)
    blocks = {"obs": [], "sd": [], "k": [], "n": [], "w": [], "mission": [], "level": [], "lon": [], "lat": [], "t": []}
    tracks = [x for f in files for x in l3_tracks(f, l3_var)]
    for mission, t, la, lo, h in tracks:
        s = (t >= t0) & (t <= t1) & np.isfinite(h) & np.isfinite(la) & np.isfinite(lo)
        if s.sum() < co.BLOCK:
            continue
        t, la, lo, h = t[s], la[s], lo[s], h[s]
        dist, j = tree.query(co.xyz(lo, la), distance_upper_bound=chord)
        s = np.isfinite(dist)
        s[s] = dist[s] <= maxchord[idx[j[s]]]
        if s.sum() < co.BLOCK:
            continue
        t, la, lo, h, n = t[s], la[s], lo[s], h[s], idx[j[s]]
        k = np.clip(np.searchsorted(tm, t) - 1, 0, len(tm) - 2)
        w = (t - tm[k]) / (tm[k + 1] - tm[k])
        nb = len(h) // co.BLOCK
        if nb == 0:
            continue
        cut = nb * co.BLOCK
        r = lambda x: x[:cut].reshape(nb, co.BLOCK)  # noqa: E731
        # a block: consecutive samples (no gap above 3 s) on one grid
        good = (np.diff(r(t), axis=1) < 3.0).all(1) & (r(gid[n]) == r(gid[n])[:, :1]).all(1)
        blocks["obs"].append(r(h).mean(1)[good])
        blocks["sd"].append(r(h).std(1, ddof=1)[good])
        blocks["k"].append(r(k)[good])
        blocks["n"].append(r(n)[good])
        blocks["w"].append(r(w)[good])
        blocks["mission"] += [mission] * int(good.sum())
        blocks["level"].append(r(gid[n])[:, 0][good])
        blocks["lon"].append(r(lo).mean(1)[good])
        blocks["lat"].append(r(la).mean(1)[good])
        blocks["t"].append(r(t).mean(1)[good])
    alt = {k: (np.concatenate(v) if v else np.zeros((0, co.BLOCK) if k in ("k", "n", "w") else 0))
           if k != "mission" else np.array(v) for k, v in blocks.items()}
    print("altimeters: %d blocks (%s); %s" % (len(alt["obs"]), ", ".join("%s %d" % (g.name, int((alt["level"] == i).sum()))
                                                                           for i, g in enumerate(grids)),
                                             ", ".join("%s %d" % (m, int((alt["mission"] == m).sum())) for m in sorted(set(alt["mission"].tolist())))),
          flush=True)
    if len(alt["obs"]) == 0:
        raise SystemExit("no altimeter block in the window: no operator written")
    # buoys (validate_buoys.py), the whole globe
    vb.MIN_HOURS = min_hours
    hrs = tm / 3600.0
    buoys = vb.read_buoys(bdir, hrs, (-180.0, 180.0, -90.0, 90.0)) if bdir else []
    excl = set()
    if exclude:
        excl = {r["name"] for r in csv.DictReader(open(exclude))}
        out = sorted(b["name"] for b in buoys if b["name"] in excl)
        buoys = [b for b in buoys if b["name"] not in excl]
        print("buoys: %d of the list %s left out (%s)" % (len(out), exclude, ", ".join(out)), flush=True)
    dup = len(buoys) - len({b["name"] for b in buoys})
    if dup:
        print("WARNING: %d buoys share a name (history files not cut by insitu_subset.py?): the list of buoys left out "
              "cannot tell them apart" % dup, flush=True)
    wet = owned & (defined.mean(0) > 0.5)
    wi = np.flatnonzero(wet)
    tr = cKDTree(co.xyz(lon[wi], lat[wi]))
    hs_k, hs_n, hs_o, hs_b, t_k, t_n, t_o, t_b, names = [], [], [], [], [], [], [], [], []
    for b in buoys:
        lo = b["lon"] - 360 if b["lon"] > 180 else b["lon"]
        dist, j = tr.query(co.xyz(np.array([lo]), np.array([b["lat"]]))[0])
        if 2 * np.arcsin(min(dist / 2, 1.0)) * vb.EARTH_KM > vb.MAXDIST_KM:
            continue
        node = int(wi[j])
        okh = np.isfinite(b["hs"]) & defined[:, node]
        if okh.sum() < min_hours:
            continue
        ib = len(names)
        names.append(b["name"])
        kk = np.flatnonzero(okh)
        hs_k.append(kk); hs_n.append(np.full(len(kk), node)); hs_o.append(b["hs"][kk]); hs_b.append(np.full(len(kk), ib))
        if b["tm02"] is not None:
            okt = okh & np.isfinite(b["tm02"])
            kt = np.flatnonzero(okt)
            t_k.append(kt); t_n.append(np.full(len(kt), node)); t_o.append(b["tm02"][kt]); t_b.append(np.full(len(kt), ib))
    cat = lambda x, dt: np.concatenate(x).astype(dt) if x else np.zeros(0, dt)  # noqa: E731
    bh = {"k": cat(hs_k, int), "n": cat(hs_n, int), "obs": cat(hs_o, float), "b": cat(hs_b, int)}
    bt = {"k": cat(t_k, int), "n": cat(t_n, int), "obs": cat(t_o, float), "b": cat(t_b, int)}
    mt = co.model_points(rdir, tags, "t02", bt["k"], bt["n"])
    rmse = np.array([np.sqrt(np.nanmean((mt[bt["b"] == i] - bt["obs"][bt["b"] == i]) ** 2)) if (bt["b"] == i).any() else 0.0
                     for i in range(len(names))])
    bt["cost"] = rmse[bt["b"]] <= co.TM02_RMSE_MAX if len(names) else np.zeros(0, bool)
    print("buoys: %d, %d hours of H_s, %d of T_m02 (%d buoys above %.0f s of T_m02 RMSE left out of the cost)"
          % (len(names), len(bh["obs"]), len(bt["obs"]), int((rmse > co.TM02_RMSE_MAX).sum()), co.TM02_RMSE_MAX), flush=True)
    extra = {"bx_excluded": np.array(sorted(excl)), "l3_var": np.array(l3_var)}
    if huber > 0:
        extra["huber_delta"] = np.array(huber)
        print("Huber loss beyond %.2f observation errors" % huber, flush=True)
    np.savez(op, tags=np.array(tags), alt_obs=alt["obs"], alt_k=alt["k"], alt_n=alt["n"], alt_w=alt["w"],
             alt_mission=alt["mission"], alt_level=alt["level"], alt_lon=alt["lon"], alt_lat=alt["lat"], alt_t=alt["t"],
             alt_sd=alt["sd"],
             bh_k=bh["k"], bh_n=bh["n"], bh_obs=bh["obs"], bh_b=bh["b"],
             bt_k=bt["k"], bt_n=bt["n"], bt_obs=bt["obs"], bt_b=bt["b"], bt_cost=bt["cost"],
             buoys=np.array(names), tm02_rmse0=rmse,
             grids=np.array([g.name for g in grids]), offsets=np.array([g.offset for g in grids]), sizes=np.array([g.n for g in grids]),
             **extra)


def seed(op, conf, rdir, outdir, sigma, keep=None, alt_only=False):
    """The seeds of adj-grad-multi: cal_obs.seed on the list of nodes, then
    cut into the sea points of each grid (OUT_DIR/NAME/hsb_, t02b_TAG.f64);
    with KEEP, those of the rows the screen keeps (cal_obs.screen_keep);
    with ALT_ONLY, those of the altimeter rows alone."""
    grids = load_grids(conf)
    o = np.load(op)
    for g, name, off, n in zip(grids, o["grids"], o["offsets"], o["sizes"]):
        if (g.name, g.offset, g.n) != (str(name), int(off), int(n)):
            raise ValueError("%s: the grids of %s differ from those of %s" % (g.name, conf, op))
    tmp = os.path.join(outdir, "_all")
    co.seed(op, rdir, tmp, sigma, keep, alt_only)
    for g in grids:
        os.makedirs(os.path.join(outdir, g.sub), exist_ok=True)
    for f in sorted(glob.glob(os.path.join(tmp, "*.f64"))):
        v = np.fromfile(f, "<f8")
        for g in grids:
            v[g.offset:g.offset + g.n].astype("<f8").tofile(os.path.join(outdir, g.sub, os.path.basename(f)))
    shutil.rmtree(tmp)
    print("seeds of %s written for %s" % (outdir, ", ".join(g.name for g in grids)))


def main():
    a = sys.argv[1:]
    alt_only = "--alt-only" in a
    a = [x for x in a if x != "--alt-only"]
    opts = {}
    for key in ("--json", "--npz", "--sigma", "--l3", "--buoys", "--min-hours", "--exclude", "--huber", "--l3-var", "--screen"):
        if key in a:
            i = a.index(key)
            opts[key] = a[i + 1]
            del a[i:i + 2]
    if not a or a[0] not in ("build", "eval", "seed"):
        sys.exit(__doc__)
    if a[0] == "build":
        if "--l3" not in opts:
            sys.exit("build needs --l3 DIR")
        build(a[1], a[2], a[3], a[4], a[5], opts["--l3"], opts.get("--buoys"), int(opts.get("--min-hours", 24)),
              opts.get("--exclude"), float(opts.get("--huber", 0.0)), opts.get("--l3-var", L3_VAR))
        return
    sigma = tuple(float(x) for x in opts["--sigma"].split("+")) if "--sigma" in opts else co.SIGMA
    load_grids(a[2])
    if a[0] == "seed":
        keep = None
        if "--screen" in opts:
            ev, md = opts["--screen"].rsplit(":", 1)
            keep = co.screen_keep(ev, float(md))
        seed(a[1], a[2], a[3], a[4], sigma, keep, alt_only)
        return
    tans = [tuple(x.split(":", 1)) for x in a[4:]]
    res, r, jac, cost = co.evaluate(a[1], a[3], tans, sigma)
    o = np.load(a[1])
    print(json.dumps({k: res[k] for k in ("J", "J_parts", "scores")}, indent=1))
    for name in res.get("dJ", {}):
        print(name, "dJ/dln %.6e" % res["dJ"][name], json.dumps(res["d_scores"][name]))
    if "--json" in opts:
        json.dump(res, open(opts["--json"], "w"), indent=1)
    if "--npz" in opts:
        names = [t[0] for t in tans]
        extra = {"s_bhs": o["bh_sigma"], "s_btm": o["bt_sigma"][cost]} if "bh_sigma" in o else {}
        if "huber_delta" in o:
            extra["huber"] = float(o["huber_delta"])
        np.savez(opts["--npz"], names=np.array(names), sigma=np.array(sigma), r_alt=r["alt"], r_bhs=r["bhs"], r_btm=r["btm"][cost], **extra,
                 **{"d_%s_%s" % (key, nm): v for nm in names for key, v in zip(("alt", "bhs", "btm"),
                                                                                 (jac[nm][0], jac[nm][1], jac[nm][2][cost]))})


if __name__ == "__main__":
    main()

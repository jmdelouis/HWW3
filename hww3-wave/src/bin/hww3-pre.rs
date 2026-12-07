//! Preprocessing of an HWW3 run in Rust, in place of the WW3 tools.
//!
//! ```text
//! hww3-pre prnc <grid dir> --field wind|current|level|ice --input DIR --out FILE.ww3
//!     [--msh FILE.msh] [--start YYYYMMDDHHMMSS] [--stop YYYYMMDDHHMMSS]
//!     The forcing file of ww3_prnc (hww3_wave::prnc): the netCDF fields of
//!     DIR (written by scripts/prnc_nc.py) interpolated on the nodes of the
//!     grid. With --msh the node coordinates are those of the gmsh file, as
//!     WW3 reads them, instead of the grid's raw arrays (they must agree to
//!     1e-5 degree).
//!     On a mesh of a WW3 structured grid in rotated coordinates (hww3-pre
//!     struct), the fields are interpolated at the geographic positions of
//!     the nodes and vectors turned into the rotated frame.
//! hww3-pre cmp-fields A.ww3 B.ww3
//!     Compare two forcing files time by time: number of values that
//!     differ and largest difference, per field, over the times of A found
//!     in B.
//! hww3-pre bounc <grid dir> --input DIR --out nest.ww3 [--msh FILE.msh] [--interp 2]
//!     The boundary file of ww3_bounc (hww3_wave::bounc): the station
//!     spectra of DIR (written by scripts/bounc_nc.py), and for each
//!     open-boundary node its two nearest stations and their weights.
//! hww3-pre cmp-nest A.ww3 B.ww3
//!     Compare two boundary files: header, boundary points, indices and
//!     weights, and the spectra over the times of A found in B.
//! hww3-pre struct WW3_GRID.nml --data DIR --out GRID_DIR [--rotate auto|none|north|south] [--nml NAMELISTS]
//!     A WW3 structured grid (RECT or CURV, files in DIR) triangulated into
//!     an HWW3 grid directory (hww3_wave::structgrid), with the namelist
//!     copied as GRID_DIR/ww3_grid.nml. The default rotation (auto) moves
//!     the pole onto the equator when a sea point lies within 10° of it.
//!     With --nml (the namelists of the run), also the reflection
//!     geometry of W3SETREF per node (raw/ref1_reflc.f64, ref1_refld.u32,
//!     ref1_delx.f64, ref1_dely.f64, ref1_trnx.f64, ref1_trny.f64), read by
//!     hww3-prop run --ice-ref.
//! hww3-pre struct WW3_GRID.nml --data DIR --out GRID_DIR --scheme uq --nml NAMELISTS
//!     The grid directory of the UQ scheme of WW3 (hww3_wave::uqgrid): every
//!     sea point of the structured grid in WW3's order as a grid without
//!     triangles, the structured grid itself (coordinates, bottom, MAPSTA,
//!     obstructions) and the namelists, for hww3-prop run with the
//!     geographic propagation of W3XYP3 (hww3_wave::prop_uq); with the
//!     reflection geometry of W3SETREF per sea point.
//! hww3-pre restart-uq <mesh dir> --restart IN.ww3 --uq-grid UQ_DIR --out OUT.ww3
//!     A restart of hww3-prop on the mesh of a structured grid (hww3-pre
//!     struct) written for the grid directory of the UQ scheme of the same
//!     grid: one spectrum per sea point in WW3's order, the points left
//!     out of the mesh with zero spectra, levels and ice; MAPSTA that of
//!     the structured grid (1 or 2) with the sign of the node's.
//! hww3-pre field-struct <uq grid dir> IN.ww3 OUT.ww3 [--start T] [--stop T]
//!     A forcing file of ww3_prnc on a structured grid (fields over NX x NY,
//!     GTYPE 1 or 2) turned into one for the grid directory of its UQ
//!     scheme (hww3-pre struct --scheme uq): the values of the sea points
//!     in WW3's order (raw/sea_ij.u32), the times and fields unchanged, so
//!     that the run reads WW3's own forcing.
//! hww3-pre restart-struct <grid dir> --restart IN.ww3 --out OUT.ww3 --grid-nml WW3_GRID.nml --data DIR
//!     A restart of hww3-prop on the mesh of a structured grid (hww3-pre
//!     struct) written in WW3's order of the sea points of the structured
//!     grid (raw/sea_ij.u32), for WW3 programs run on that grid: the points
//!     left out of the mesh get zero spectra, levels and ice, u* 1e-5 and
//!     ASF 1; MAPSTA is that of the nodes (that of the grid, 1 or 2, for the points left out),
//!     written over the whole NX x NY grid as W3IORS does on structured
//!     grids (0 on land, MAPST2 = 1 on the excluded points), from the
//!     structured grid of --grid-nml and --data.
//! hww3-pre ideal-wind <grid dir> --out wind.ww3 --start YYYYMMDDHHMMSS --hours H [--speed U]
//!     An idealised hourly wind on the nodes, for runs without forcing:
//!     westerlies and trade winds of amplitude U (default 10 m/s) with
//!     waves of 3 lows around the globe moving east at 15° per day, turned
//!     into the rotated frame of a rotated mesh.
//! hww3-pre frames <grid dir> [--split 45]
//!     Direction frames for a grid that contains a pole (hww3_wave::frames):
//!     the nodes beyond --split degrees of latitude take the rotated frame
//!     of their hemisphere. Writes raw/frame.u8, raw/lon_geo.f64,
//!     raw/lat_geo.f64, raw/angle.f64 and the coordinates in the frames as
//!     raw/lon.f64, raw/lat.f64, then prints the ring triangles and ITER.
//!     prnc and ideal-wind then interpolate at the geographic positions and
//!     turn vectors into the frame of each node.
//! hww3-pre packet <grid dir> --out RST.ww3 [--lon 0] [--lat 70] [--dir 90]
//!     [--freq 0.08] [--hs 3] [--width 3] [--spread 3] [--time 20190101000000]
//!     [--toward LON,LAT] [--background HS]
//!     A restart at --time holding a swell packet, for propagation tests: in the
//!     frequency band nearest --freq, H_s = hs exp(-d² / 2 width²) with d the
//!     great-circle distance (degrees) from (lon, lat), and the directional
//!     distribution exp(-(θ - dir)² / 2 spread²) around the geographic
//!     direction --dir (degrees, counter-clockwise from east, 90 to the
//!     north), turned into the frame of each node on a grid with direction
//!     frames. VA = E D CG / DDEN, so that the H_s of the model is the
//!     prescribed one. With --toward, each node aims at the point (LON, LAT)
//!     along its great circle instead of the direction --dir (rays that
//!     meet there, as rays going north meet at the pole). With --background,
//!     every node also holds an isotropic sea state of H_s = HS (a Gaussian
//!     in frequency around 0.1 Hz, 0.02 Hz wide, over a floor of 1e-6 of its
//!     peak), so that no bin of any spectrum is zero.
//! hww3-pre remap <grid dir> --field wind|current|ice --grids D1,D2,... --files F1,F2,...
//!     --out FILE.ww3 [--start YYYYMMDDHHMMSS] [--stop YYYYMMDDHHMMSS] [--owner OWNER.u8]
//!     The forcing of the grid taken from the forcing files of the grids of a
//!     ww3_multi run at their sea points (the forcing_long files of the IRI
//!     run, as hww3-pre field-struct writes them; hww3_wave::remap). D1 is
//!     the grid directory of the UQ scheme of the regular grid, the others
//!     those of the polar grids; F1, F2, ... their files in the same order,
//!     '-' for a grid without one (ice 0 where that grid owns the place).
//!     Each node takes the field of the grid that owns its place, as in
//!     scripts/cal_obs_iri.py, interpolated bilinearly in that grid; vectors,
//!     in geographic components in the files, are turned into the frame of
//!     each node on a grid with direction frames (hww3-pre frames first).
//!     --owner writes the owner of each node (the index of its grid in
//!     --grids, plus 128 when no grid lies within its spacing). The times
//!     written are those of the window, with the last time before --start
//!     and the first after --stop when these fall between two times of the
//!     files, so that the run can interpolate over the whole window.
//! hww3-pre restart-remap <grid dir> --from OLD_GRID_DIR --restart IN.ww3 --out OUT.ww3
//!     [--icef-in IN.icef.f64] [--uniq on|off]
//!     A restart of the unstructured grid OLD_GRID_DIR carried onto the grid
//!     (hww3_wave::regrid): each node takes the values of the old node at the
//!     same HEALPix pixel (raw/uniq.u64 in both grids; --uniq off skips this
//!     match), else the barycentric interpolation in the old triangle that
//!     contains it over the corners of the mask of the largest weight, else
//!     those of the nearest old node; the spectra are turned into the
//!     direction frame of each node (hww3-pre frames on both grids first).
//!     The two grids must have the same spectrum. With --icef-in, the floe
//!     diameters of IS2 written beside the old restart (hww3-prop run
//!     --restart-out) are carried the same way into OUT with the extension
//!     .icef.f64, which hww3-prop run --icef-in reads. The run continues
//!     with the ITSTEP of the old restart.
//! ```

use anyhow::{bail, Context, Result};
use hww3_wave::grid::Grid;
use hww3_wave::bounc::{boundary_nodes, station_weights, RawSpectra};
use hww3_wave::prnc::{Field, RawInput};
use hww3_wave::structgrid::{rotate_vector, Mesh, Rotation, StructGrid};
use hww3_wave::ww3io::{FieldFile, FieldWriter, NestFile, NestWriter, Time};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// `GTYPE` of an unstructured grid (`UNGTYPE` of `W3GDATMD`).
const UNGTYPE: i32 = 3;

struct Args {
    cmd: String,
    pos: Vec<String>,
    opts: HashMap<String, String>,
}

fn parse() -> Result<Args> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.is_empty() {
        bail!("usage: hww3-pre prnc|cmp-fields ... (see the source header)");
    }
    let mut pos = vec![];
    let mut opts = HashMap::new();
    let mut i = 1;
    while i < a.len() {
        if a[i].starts_with("--") {
            let v = a.get(i + 1).with_context(|| format!("{} needs a value", a[i]))?;
            opts.insert(a[i].clone(), v.clone());
            i += 2;
        } else {
            pos.push(a[i].clone());
            i += 1;
        }
    }
    Ok(Args { cmd: a[0].clone(), pos, opts })
}

/// Node coordinates of a gmsh 2 file (`$Nodes`), read in double precision
/// as `W3TRIAMD` reads them.
fn msh_nodes(p: &Path) -> Result<(Vec<f64>, Vec<f64>)> {
    let text = std::fs::read_to_string(p).with_context(|| format!("read {}", p.display()))?;
    let mut lines = text.lines();
    while let Some(l) = lines.next() {
        if l.trim() == "$Nodes" {
            let n: usize = lines.next().context("msh: node count")?.trim().parse()?;
            let (mut x, mut y) = (Vec::with_capacity(n), Vec::with_capacity(n));
            for _ in 0..n {
                let l = lines.next().context("msh: end of file in $Nodes")?;
                let mut it = l.split_whitespace().skip(1);
                x.push(it.next().context("msh: x")?.parse::<f64>()?);
                y.push(it.next().context("msh: y")?.parse::<f64>()?);
            }
            return Ok((x, y));
        }
    }
    bail!("{}: no $Nodes section", p.display())
}

/// Node coordinates: those of the gmsh file of `--msh` (checked against
/// the grid's) or the grid's raw arrays.
fn node_coordinates(a: &Args, grid: &Grid) -> Result<(Vec<f64>, Vec<f64>)> {
    Ok(match a.opts.get("--msh") {
        Some(m) => {
            let (x, y) = msh_nodes(Path::new(m))?;
            anyhow::ensure!(x.len() == grid.lon.len(), "{m}: {} nodes, grid {}", x.len(), grid.lon.len());
            let d = x.iter().zip(&grid.lon).chain(y.iter().zip(&grid.lat)).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
            anyhow::ensure!(d < 1e-5, "{m}: coordinates differ from the grid's by {d:.2e} degree");
            println!("node coordinates of {m} (within {d:.1e} degree of the grid's)");
            (x, y)
        }
        None => (grid.lon.clone(), grid.lat.clone()),
    })
}

fn prnc(a: &Args) -> Result<()> {
    let grid_dir = PathBuf::from(a.pos.first().context("prnc needs the grid directory")?);
    let field = Field::parse(a.opts.get("--field").context("prnc needs --field")?)?;
    let inp = RawInput::open(Path::new(a.opts.get("--input").context("prnc needs --input")?))?;
    let out = PathBuf::from(a.opts.get("--out").context("prnc needs --out")?);
    let start = a.opts.get("--start").map(|s| Time::parse(s)).transpose()?;
    let stop = a.opts.get("--stop").map(|s| Time::parse(s)).transpose()?;
    anyhow::ensure!(inp.vars.len() == field.ncomp(), "{} variables in the input for {} components", inp.vars.len(), field.ncomp());
    let t0 = Instant::now();
    let grid = Grid::read(&grid_dir)?;
    // a mesh of a structured grid in rotated coordinates: interpolate at the
    // geographic positions, then turn the vectors into the rotated frame
    let (lon_geo, lat_geo, angle) = Mesh::geographic(&grid_dir, &grid)?;
    let rotated = angle.iter().any(|&v| v != 0.0);
    let (x, y) = if rotated && !a.opts.contains_key("--msh") { (lon_geo, lat_geo) } else { node_coordinates(a, &grid)? };
    let g = &inp.grid;
    let w = g.weights(&x, &y);
    println!(
        "{}: source grid {} x {}, longitudes {} to {}, latitudes {} to {}{}, fill {}, {} times; {} nodes, {} outside or on the last row or column; {:.1} s",
        field.id(),
        g.nxi,
        g.nyi,
        g.x0i,
        g.xni,
        g.y0i,
        g.yni,
        if w.closed { " (closed in longitude)" } else { "" },
        inp.fill,
        inp.times.len(),
        x.len(),
        w.outside,
        t0.elapsed().as_secs_f64()
    );
    let mut fw = FieldWriter::create(&out, field.id(), x.len(), 1, UNGTYPE)?;
    let mut n = 0;
    for (it, &t) in inp.times.iter().enumerate() {
        if start.is_some_and(|s| t < s) {
            continue;
        }
        if stop.is_some_and(|s| t > s) {
            break;
        }
        let xc = inp.field(0, it)?;
        let yc = if field.ncomp() == 2 { Some(inp.field(1, it)?) } else { None };
        let mut f = field.process(&w, g.nxi, &xc, yc.as_deref(), inp.fill);
        if rotated && f.len() == 2 {
            for i in 0..f[0].len() {
                let (u, v) = rotate_vector(f[0][i] as f64, f[1][i] as f64, angle[i]);
                f[0][i] = u as f32;
                f[1][i] = v as f32;
            }
        }
        fw.write(t, &f)?;
        n += 1;
    }
    fw.finish()?;
    println!("{n} times written to {} in {:.1} s", out.display(), t0.elapsed().as_secs_f64());
    Ok(())
}

fn cmp_fields(a: &Args) -> Result<()> {
    let (pa, pb) = match a.pos.as_slice() {
        [p, q] => (Path::new(p), Path::new(q)),
        _ => bail!("cmp-fields needs two files"),
    };
    let mut fa = FieldFile::open(pa)?;
    let mut fb = FieldFile::open(pb)?;
    anyhow::ensure!(
        fa.id == fb.id && fa.nx == fb.nx && fa.ny == fb.ny,
        "headers differ: {} {} x {} against {} {} x {}",
        fa.id,
        fa.nx,
        fa.ny,
        fb.id,
        fb.nx,
        fb.ny
    );
    println!("{}: {} x {}, GTYPE {} and {}", fa.id, fa.nx, fa.ny, fa.gtype, fb.gtype);
    let mut b = fb.next()?;
    let (mut times, mut missing) = (0usize, 0usize);
    let mut ndiff = vec![0usize; fa.nfield];
    let mut worst = vec![(0f32, Time(0, 0), 0usize, 0f32, 0f32); fa.nfield];
    let mut vmax = vec![0f32; fa.nfield];
    while let Some((t, va)) = fa.next()? {
        while b.as_ref().is_some_and(|(tb, _)| *tb < t) {
            b = fb.next()?;
        }
        let vb = match &b {
            Some((tb, vb)) if *tb == t => vb,
            _ => {
                missing += 1;
                continue;
            }
        };
        times += 1;
        for k in 0..fa.nfield {
            for (i, (&x, &y)) in va[k].iter().zip(&vb[k]).enumerate() {
                vmax[k] = vmax[k].max(x.abs());
                if x.to_bits() != y.to_bits() {
                    ndiff[k] += 1;
                    let d = (x - y).abs();
                    if d > worst[k].0 {
                        worst[k] = (d, t, i, x, y);
                    }
                }
            }
        }
    }
    println!("{times} times compared, {missing} times of A not in B");
    for k in 0..fa.nfield {
        let (d, t, i, x, y) = worst[k];
        println!(
            "field {}: {} values differ of {}; largest difference {:.3e} ({:.2e} of the largest value {:.4}) at {t}, node {i}: {x} against {y}",
            k + 1,
            ndiff[k],
            times * fa.nx * fa.ny,
            d,
            d / vmax[k].max(f32::MIN_POSITIVE),
            vmax[k]
        );
    }
    Ok(())
}

fn bounc(a: &Args) -> Result<()> {
    let grid_dir = PathBuf::from(a.pos.first().context("bounc needs the grid directory")?);
    let inp = RawSpectra::open(Path::new(a.opts.get("--input").context("bounc needs --input")?))?;
    let out = PathBuf::from(a.opts.get("--out").context("bounc needs --out")?);
    let interp: i32 = a.opts.get("--interp").map(|s| s.parse()).transpose()?.unwrap_or(2);
    let t0 = Instant::now();
    let grid = Grid::read(&grid_dir)?;
    let (x, y) = node_coordinates(a, &grid)?;
    let s = &grid.spec;
    let (nk, nth) = (s.nk, s.nth);
    let dth = 2.0 * std::f32::consts::PI / nth as f32;
    let (xfr, fr1, th1) = (s.xfr as f32, s.freq1 as f32, s.thoff as f32 * dth);
    if inp.needs_conversion(nk, nth, xfr, fr1, th1, dth) {
        bail!("the station spectra ({} x {}, from {} Hz) are not on the grid of the model: the conversion W3CSPC is not ported", inp.nk, inp.nth, inp.freq[0]);
    }
    let nodes = boundary_nodes(&grid.obc)?;
    let xbpo: Vec<f32> = nodes.iter().map(|&i| x[i] as f32).collect();
    let ybpo: Vec<f32> = nodes.iter().map(|&i| y[i] as f32).collect();
    let (ip, rd) = station_weights(&inp.lons, &inp.lats, &xbpo, &ybpo, interp);
    let mut w = NestWriter::create(&out, nk, nth, xfr, fr1, th1, &xbpo, &ybpo, &ip, &rd)?;
    let spectra: Vec<Vec<Vec<f32>>> = (0..inp.nst).map(|k| inp.station(k)).collect::<Result<_>>()?;
    for (it, &t) in inp.times.iter().enumerate() {
        let at: Vec<Vec<f32>> = spectra.iter().map(|sp| sp[it].clone()).collect();
        w.write(t, &at)?;
    }
    w.finish()?;
    println!(
        "{} boundary nodes from {} stations ({} x {} spectra), {} times ({} to {}) written to {} in {:.1} s",
        nodes.len(),
        inp.nst,
        inp.nk,
        inp.nth,
        inp.times.len(),
        inp.times.first().map_or(String::new(), |t| t.to_string()),
        inp.times.last().map_or(String::new(), |t| t.to_string()),
        out.display(),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

fn cmp_nest(a: &Args) -> Result<()> {
    let (pa, pb) = match a.pos.as_slice() {
        [p, q] => (Path::new(p), Path::new(q)),
        _ => bail!("cmp-nest needs two files"),
    };
    let mut fa = NestFile::open(pa)?;
    let mut fb = NestFile::open(pb)?;
    println!(
        "header: NK {} {}, NTH {} {}, XFR {} {}, FR1 {} {}, TH1 {} {}, NBI {} {}",
        fa.nk, fb.nk, fa.nth, fb.nth, fa.xfr, fb.xfr, fa.fr1, fb.fr1, fa.th1, fb.th1, fa.nbi, fb.nbi
    );
    anyhow::ensure!(fa.nk == fb.nk && fa.nth == fb.nth && fa.nbi == fb.nbi, "the files differ in size");
    let maxdiff = |u: &[f32], v: &[f32]| u.iter().zip(v).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    let ndiff = |u: &[f32], v: &[f32]| u.iter().zip(v).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
    println!(
        "boundary points: XBPI {} differ (max {:.2e}), YBPI {} differ (max {:.2e}), IPBPI {} differ, RDBPI {} differ (max {:.2e})",
        ndiff(&fa.xbpi, &fb.xbpi),
        maxdiff(&fa.xbpi, &fb.xbpi),
        ndiff(&fa.ybpi, &fb.ybpi),
        maxdiff(&fa.ybpi, &fb.ybpi),
        fa.ipbpi.iter().zip(&fb.ipbpi).filter(|(x, y)| x != y).count(),
        ndiff(&fa.rdbpi, &fb.rdbpi),
        maxdiff(&fa.rdbpi, &fb.rdbpi)
    );
    // the times of A found in B (B may hold a part of A's period)
    let (mut times, mut missing, mut nd, mut worst, mut vmax) = (0usize, 0usize, 0usize, 0f32, 0f32);
    let mut b = fb.next()?;
    while let Some((ta, sa)) = fa.next()? {
        while b.as_ref().is_some_and(|(tb, _)| *tb < ta) {
            b = fb.next()?;
        }
        let sb = match &b {
            Some((tb, sb)) if *tb == ta => sb,
            _ => {
                missing += 1;
                continue;
            }
        };
        anyhow::ensure!(sa.len() == sb.len(), "{ta}: {} spectra against {}", sa.len(), sb.len());
        for (u, v) in sa.iter().zip(sb) {
            nd += ndiff(u, v);
            worst = worst.max(maxdiff(u, v));
            vmax = u.iter().fold(vmax, |m, x| m.max(x.abs()));
        }
        times += 1;
    }
    println!(
        "{times} times compared, {missing} times of A not in B: {nd} spectral values differ, largest difference {worst:.3e} ({:.2e} of the largest value {vmax:.4e})",
        worst / vmax.max(f32::MIN_POSITIVE)
    );
    Ok(())
}

fn structured(a: &Args) -> Result<()> {
    let nml = PathBuf::from(a.pos.first().context("struct needs the ww3_grid.nml")?);
    let data = PathBuf::from(a.opts.get("--data").context("struct needs --data")?);
    let out = PathBuf::from(a.opts.get("--out").context("struct needs --out")?);
    let t0 = Instant::now();
    let g = StructGrid::read(&nml, &data)?;
    if a.opts.get("--scheme").map(String::as_str) == Some("uq") {
        return structured_uq(a, &g, &nml, &data, &out, t0);
    }
    let c = g.counts();
    println!(
        "{} ({:?}, {} x {}, closed {}): land {}, sea {}, active boundary {}, excluded {} ({:.1} s)",
        g.name,
        g.gtype,
        g.nx,
        g.ny,
        g.closed,
        c[0],
        c[1],
        c[2],
        c[3],
        t0.elapsed().as_secs_f64()
    );
    let rot = match a.opts.get("--rotate").map(String::as_str).unwrap_or("auto") {
        "auto" => g.auto_rotation(10.0),
        r => Rotation::parse(r)?,
    };
    let m = g.triangulate(rot)?;
    let shallow = m.grid.depth.iter().filter(|&&d| d < g.spec.dmin + 1e-5).count();
    let (lo, hi) = m.grid.lat.iter().fold((90.0f64, -90.0f64), |(l, h), &v| (l.min(v), h.max(v)));
    println!(
        "mesh: rotation {:?}, {} nodes of {} sea points ({} in no triangle), {} triangles, {} open-boundary nodes, {} nodes shallower than DMIN {} (dry for the scheme), mesh latitudes {:.2} to {:.2}",
        rot,
        m.grid.lon.len(),
        m.nsea,
        m.dropped,
        m.grid.tri.len(),
        m.grid.obc.len(),
        shallow,
        g.spec.dmin,
        lo,
        hi
    );
    m.write(&out, &std::fs::read_to_string(&nml)?)?;
    if let Some(rn) = a.opts.get("--nml") {
        use hww3_wave::ref1::{flagtr, read_obstructions, reflection_geometry_trn, Ref1Params};
        use hww3_wave::ww3grid::Namelists;
        let rnl = Namelists::read(Path::new(rn))?;
        let gn = Namelists::read(&nml)?;
        let rp = Ref1Params::from_namelists(&rnl, &g.spec)?;
        let trn = read_obstructions(&gn, flagtr(&rnl)?, &data, g.nx, g.ny)?;
        let geo = reflection_geometry_trn(&g, &rp, trn.as_ref())?;
        // node k -> sea point of the structured grid
        let raw = out.join("raw");
        let (mut reflc, mut refld) = (Vec::with_capacity(4 * m.ij.len()), Vec::with_capacity(6 * m.ij.len()));
        let (mut dx, mut dy, mut tx, mut ty) = (vec![], vec![], vec![], vec![]);
        for &i in &m.ij {
            let s = geo.ij.binary_search(&i).map_err(|_| anyhow::anyhow!("node at {i} not a sea point"))?;
            reflc.extend_from_slice(&geo.reflc[s]);
            refld.extend(geo.refld[s].iter().map(|&v| v.max(0) as u32));
            dx.push(geo.delx[s]);
            dy.push(geo.dely[s]);
            tx.push(geo.trnx[s]);
            ty.push(geo.trny[s]);
        }
        let f64s = |name: &str, v: &[f64]| std::fs::write(raw.join(name), v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
        f64s("ref1_reflc.f64", &reflc)?;
        std::fs::write(raw.join("ref1_refld.u32"), refld.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
        f64s("ref1_delx.f64", &dx)?;
        f64s("ref1_dely.f64", &dy)?;
        f64s("ref1_trnx.f64", &tx)?;
        f64s("ref1_trny.f64", &ty)?;
        let ncoast = (0..m.ij.len()).filter(|&k| reflc[4 * k] > 0.0).count();
        println!("reflection geometry: {} nodes with a coast reflection, REFPARS {:?}", ncoast, rp.refpars);
    }
    println!("written to {} in {:.1} s", out.display(), t0.elapsed().as_secs_f64());
    Ok(())
}

/// `struct --scheme uq`: the grid directory of the UQ scheme.
fn structured_uq(a: &Args, g: &StructGrid, nml: &Path, data: &Path, out: &Path, t0: Instant) -> Result<()> {
    use hww3_wave::ref1::{flagtr, read_obstructions, reflection_geometry_trn, Ref1Params};
    use hww3_wave::uqgrid::{UqSetup, UqTables};
    use hww3_wave::ww3grid::Namelists;
    let rn = a.opts.get("--nml").context("struct --scheme uq needs --nml (the namelists of the run)")?;
    let rnl = Namelists::read(Path::new(rn))?;
    let gn = Namelists::read(nml)?;
    let trn = read_obstructions(&gn, flagtr(&rnl)?, data, g.nx, g.ny)?;
    UqSetup::write(out, g, trn.as_ref(), &std::fs::read_to_string(nml)?, &std::fs::read_to_string(rn)?)?;
    let setup = UqSetup::read(out)?;
    let pg = setup.pro3()?;
    let t = UqTables::new(&pg)?;
    let c = g.counts();
    println!(
        "{} ({:?}, {} x {}, closed {}): land {}, sea {}, active boundary {}, excluded {}; UQ scheme: {} sea points, NCENT {}, W3MAP3 counters {:?}, FLAGTR {}, DTMAX {} s, DTXY {} s, DTKTH {} s",
        g.name,
        g.gtype,
        g.nx,
        g.ny,
        g.closed,
        c[0],
        c[1],
        c[2],
        c[3],
        t.nsea,
        pg.ncent(),
        pg.counts(),
        setup.params.flagtr,
        setup.dtmax,
        setup.params.dtcfl,
        setup.dtkth
    );
    // the reflection geometry of W3SETREF per sea point (hww3-prop run --ice-ref)
    let rp = Ref1Params::from_namelists(&rnl, &g.spec)?;
    let geo = reflection_geometry_trn(g, &rp, trn.as_ref())?;
    let raw = out.join("raw");
    let (mut reflc, mut refld) = (vec![], vec![]);
    let (mut dx, mut dy, mut tx, mut ty) = (vec![], vec![], vec![], vec![]);
    for &i in &pg.sea_ij {
        let s = geo.ij.binary_search(&(i as u32)).map_err(|_| anyhow::anyhow!("point {i} not a sea point of the reflection geometry"))?;
        reflc.extend_from_slice(&geo.reflc[s]);
        refld.extend(geo.refld[s].iter().map(|&v| v.max(0) as u32));
        dx.push(geo.delx[s]);
        dy.push(geo.dely[s]);
        tx.push(geo.trnx[s]);
        ty.push(geo.trny[s]);
    }
    let f64s = |name: &str, v: &[f64]| std::fs::write(raw.join(name), v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
    f64s("ref1_reflc.f64", &reflc)?;
    std::fs::write(raw.join("ref1_refld.u32"), refld.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
    f64s("ref1_delx.f64", &dx)?;
    f64s("ref1_dely.f64", &dy)?;
    f64s("ref1_trnx.f64", &tx)?;
    f64s("ref1_trny.f64", &ty)?;
    println!("written to {} in {:.1} s", out.display(), t0.elapsed().as_secs_f64());
    Ok(())
}

/// `restart-uq`: a restart of the mesh of a structured grid for the grid
/// directory of its UQ scheme.
fn restart_uq(a: &Args) -> Result<()> {
    use hww3_wave::ww3io::Restart;
    let mesh = PathBuf::from(a.pos.first().context("restart-uq needs the mesh directory")?);
    let uqd = PathBuf::from(a.opts.get("--uq-grid").context("restart-uq needs --uq-grid")?);
    let inp = PathBuf::from(a.opts.get("--restart").context("restart-uq needs --restart")?);
    let out = PathBuf::from(a.opts.get("--out").context("restart-uq needs --out")?);
    let t0 = Instant::now();
    let rd = |d: &Path, n: &str| -> Result<Vec<u32>> {
        let b = std::fs::read(d.join("raw").join(n)).with_context(|| format!("{}/raw/{n}", d.display()))?;
        Ok(b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
    };
    let (ij, sea_ij, uq_sea, uq_obc) = (rd(&mesh, "ij.u32")?, rd(&mesh, "sea_ij.u32")?, rd(&uqd, "sea_ij.u32")?, rd(&uqd, "obc.u32")?);
    anyhow::ensure!(sea_ij == uq_sea, "the mesh and the UQ grid do not have the same sea points");
    let r = Restart::read(&inp)?;
    anyhow::ensure!(r.nsea == ij.len(), "restart of {} points, mesh of {} nodes", r.nsea, ij.len());
    let (nspec, nsea) = (r.nspec, sea_ij.len());
    let mut node = vec![usize::MAX; nsea];
    for (k, &i) in ij.iter().enumerate() {
        let s = sea_ij.binary_search(&i).map_err(|_| anyhow::anyhow!("node {k} at {i} is not a sea point"))?;
        node[s] = k;
    }
    let mut base = vec![1i32; nsea];
    for &o in &uq_obc {
        base[o as usize] = 2;
    }
    let pick = |v: &[f32], x: f32| -> Vec<f32> {
        if v.is_empty() {
            return vec![];
        }
        node.iter().map(|&k| if k == usize::MAX { x } else { v[k] }).collect()
    };
    let mut va = vec![0f32; nsea * nspec];
    for (s, &k) in node.iter().enumerate() {
        if k != usize::MAX {
            va[s * nspec..(s + 1) * nspec].copy_from_slice(&r.va[k * nspec..(k + 1) * nspec]);
        }
    }
    let mapsta: Vec<i32> = node.iter().zip(&base).map(|(&k, &b)| if k != usize::MAX && r.mapsta[k] < 0 { -b } else { b }).collect();
    let mapst2: Vec<i32> = node.iter().map(|&k| if k == usize::MAX { 0 } else { r.mapst2[k] }).collect();
    let left = node.iter().filter(|&&k| k == usize::MAX).count();
    let s = Restart {
        nsea,
        va,
        wlv: pick(&r.wlv, 0.0),
        ice: pick(&r.ice, 0.0),
        mapsta,
        mapst2,
        ust: pick(&r.ust, 1e-5),
        ustdir: pick(&r.ustdir, 0.0),
        asf: pick(&r.asf, 1.0),
        fpis: pick(&r.fpis, 0.0),
        tail: vec![],
        map_full: None,
        ..r
    };
    s.write(&out)?;
    println!("{}: {nsea} sea points ({left} out of the mesh, at zero), NSPEC {nspec}, time {}, written in {:.1} s", out.display(), s.time, t0.elapsed().as_secs_f64());
    Ok(())
}

fn field_struct(a: &Args) -> Result<()> {
    let (dir, inp, out) = match a.pos.as_slice() {
        [d, i, o] => (PathBuf::from(d), PathBuf::from(i), PathBuf::from(o)),
        _ => bail!("field-struct needs the grid directory, the input and the output file"),
    };
    let start = a.opts.get("--start").map(|s| Time::parse(s)).transpose()?;
    let stop = a.opts.get("--stop").map(|s| Time::parse(s)).transpose()?;
    let t0 = Instant::now();
    let b = std::fs::read(dir.join("raw").join("sea_ij.u32")).with_context(|| format!("{}/raw/sea_ij.u32", dir.display()))?;
    let sea: Vec<usize> = b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap()) as usize).collect();
    let mut f = FieldFile::open(&inp)?;
    anyhow::ensure!(sea.iter().all(|&i| i < f.nx * f.ny), "{}: {} x {} fields, sea points up to {}", inp.display(), f.nx, f.ny, sea.iter().max().unwrap_or(&0));
    let mut w = FieldWriter::create(&out, &f.id, sea.len(), 1, UNGTYPE)?;
    let mut n = 0;
    while let Some((t, flds)) = f.next()? {
        if start.is_some_and(|s| t < s) {
            continue;
        }
        if stop.is_some_and(|s| t > s) {
            break;
        }
        let picked: Vec<Vec<f32>> = flds.iter().map(|v| sea.iter().map(|&i| v[i]).collect()).collect();
        w.write(t, &picked)?;
        n += 1;
    }
    w.finish()?;
    println!("{} ({} x {}, GTYPE {}): {n} times of {} sea points written to {} in {:.1} s", f.id, f.nx, f.ny, f.gtype, sea.len(), out.display(), t0.elapsed().as_secs_f64());
    Ok(())
}

fn ideal_wind(a: &Args) -> Result<()> {
    let dir = PathBuf::from(a.pos.first().context("ideal-wind needs the grid directory")?);
    let out = PathBuf::from(a.opts.get("--out").context("ideal-wind needs --out")?);
    let start = Time::parse(a.opts.get("--start").context("ideal-wind needs --start")?)?;
    let hours: i64 = a.opts.get("--hours").context("ideal-wind needs --hours")?.parse()?;
    let u0: f64 = a.opts.get("--speed").map(|s| s.parse()).transpose()?.unwrap_or(10.0);
    let grid = Grid::read(&dir)?;
    let (lon, lat, ang) = Mesh::geographic(&dir, &grid)?;
    let np = lon.len();
    let mut w = FieldWriter::create(&out, "WND", np, 1, UNGTYPE)?;
    let d = std::f64::consts::PI / 180.0;
    for h in 0..=hours {
        let t = Time::from_secs(start.secs() + 3600 * h);
        let phase = 15.0 * h as f64 / 24.0;
        let (mut u, mut v) = (vec![0f32; np], vec![0f32; np]);
        for i in 0..np {
            let (l, p) = (lon[i] * d, lat[i] * d);
            // zonal belts (trades below 30°, westerlies above) and three
            // travelling lows on the westerlies
            let s = (3.0 * (lon[i] - phase) * d).sin();
            let ue = u0 * (-(2.0 * p).cos() * 0.8 + 0.5 * s * (2.0 * p).sin().abs());
            let un = u0 * 0.5 * (3.0 * (lon[i] - phase) * d).cos() * (2.0 * p).sin() + 0.1 * u0 * l.sin();
            let (x, y) = rotate_vector(ue, un, ang[i]);
            u[i] = x as f32;
            v[i] = y as f32;
        }
        w.write(t, &[u, v])?;
    }
    w.finish()?;
    println!("{}: {} hourly winds from {start} on {np} nodes", out.display(), hours + 1);
    Ok(())
}

fn restart_struct(a: &Args) -> Result<()> {
    use hww3_wave::ww3io::Restart;
    let dir = PathBuf::from(a.pos.first().context("restart-struct needs the grid directory")?);
    let inp = PathBuf::from(a.opts.get("--restart").context("restart-struct needs --restart")?);
    let out = PathBuf::from(a.opts.get("--out").context("restart-struct needs --out")?);
    let t0 = Instant::now();
    let rd = |n: &str| -> Result<Vec<u32>> {
        let b = std::fs::read(dir.join("raw").join(n)).with_context(|| n.to_string())?;
        Ok(b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
    };
    let (ij, sea_ij, obc) = (rd("ij.u32")?, rd("sea_ij.u32")?, rd("obc.u32")?);
    let r = Restart::read(&inp)?;
    anyhow::ensure!(r.nsea == ij.len(), "restart of {} points, mesh of {} nodes", r.nsea, ij.len());
    let nspec = r.nspec;
    let nsea = sea_ij.len();
    let mut is_obc = vec![false; ij.len()];
    for &o in &obc {
        is_obc[o as usize] = true;
    }
    // node of each sea point (usize::MAX when left out of the mesh)
    let mut node = vec![usize::MAX; nsea];
    for (k, &i) in ij.iter().enumerate() {
        let s = sea_ij.binary_search(&i).map_err(|_| anyhow::anyhow!("node {k} at {i} is not a sea point"))?;
        node[s] = k;
    }
    let pick = |v: &[f32], x: f32| -> Vec<f32> {
        if v.is_empty() {
            return vec![];
        }
        node.iter().map(|&k| if k == usize::MAX { x } else { v[k] }).collect()
    };
    let mut va = vec![0f32; nsea * nspec];
    for (s, &k) in node.iter().enumerate() {
        if k != usize::MAX {
            va[s * nspec..(s + 1) * nspec].copy_from_slice(&r.va[k * nspec..(k + 1) * nspec]);
        }
    }
    let mapsta: Vec<i32> = node.iter().map(|&k| if k != usize::MAX && is_obc[k] { 2 } else { 1 }).collect();
    let mapst2: Vec<i32> = node.iter().map(|&k| if k == usize::MAX { 0 } else { r.mapst2[k] }).collect();
    let g = hww3_wave::structgrid::StructGrid::read(
        Path::new(a.opts.get("--grid-nml").context("restart-struct needs --grid-nml")?),
        Path::new(a.opts.get("--data").context("restart-struct needs --data")?),
    )?;
    anyhow::ensure!(g.counts()[1] + g.counts()[2] == nsea, "{}: {} sea points, mesh directory {nsea}", g.name, g.counts()[1] + g.counts()[2]);
    let mut node_of_point = vec![usize::MAX; g.nx * g.ny];
    for (s, &i) in sea_ij.iter().enumerate() {
        node_of_point[i as usize] = node[s];
    }
    let full: Vec<i32> = (0..g.nx * g.ny)
        .map(|i| match g.mapsta[i] {
            0 => 0,
            3 => 8,
            _ => match node_of_point[i] {
                usize::MAX => g.mapsta[i] as i32,
                k => r.mapsta[k] + 8 * r.mapst2[k],
            },
        })
        .collect();
    let s = Restart {
        nsea,
        gname: g.name.clone(),
        map_full: Some((g.nx, g.ny, full)),
        va,
        wlv: pick(&r.wlv, 0.0),
        ice: pick(&r.ice, 0.0),
        mapsta,
        mapst2,
        ust: pick(&r.ust, 1e-5),
        ustdir: pick(&r.ustdir, 0.0),
        asf: pick(&r.asf, 1.0),
        fpis: pick(&r.fpis, 0.0),
        tail: vec![],
        ..r
    };
    s.write(&out)?;
    println!(
        "{}: {} sea points ({} from the mesh), NSPEC {}, time {}, ice > 0 at {} points, written in {:.1} s",
        out.display(),
        nsea,
        ij.len(),
        nspec,
        s.time,
        s.ice.iter().filter(|&&c| c > 0.0).count(),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

/// `hww3-pre packet`: see the header.
fn packet(a: &Args) -> Result<()> {
    use hww3_wave::spec::{node_wavenumbers, Spec};
    use hww3_wave::ww3io::Restart;
    let dir = PathBuf::from(a.pos.first().context("packet <grid dir>")?);
    let out = PathBuf::from(a.opts.get("--out").context("--out")?);
    let num = |k: &str, d: f64| -> Result<f64> { a.opts.get(k).map_or(Ok(d), |v| v.parse().with_context(|| k.to_string())) };
    let (lon0, lat0, dir0) = (num("--lon", 0.0)?, num("--lat", 70.0)?, num("--dir", 90.0)?);
    let (freq, hs, width, spread) = (num("--freq", 0.08)?, num("--hs", 3.0)?, num("--width", 3.0)?, num("--spread", 3.0)?);
    let g = Grid::read(&dir)?;
    let fr = hww3_wave::frames::Frames::read(&dir)?;
    let (lon, lat, ang) = match &fr {
        Some(f) => (f.lon_geo.clone(), f.lat_geo.clone(), f.angle.clone()),
        None => (g.lon.clone(), g.lat.clone(), vec![0.0; g.lon.len()]),
    };
    let sp = Spec::new(g.spec.nk, g.spec.nth, g.spec.freq1 as f32, g.spec.xfr as f32, g.spec.thoff as f32);
    let (nk, nth, np) = (sp.nk, sp.nth, g.lon.len());
    let k0 = (0..nk)
        .min_by(|&i, &j| {
            let fi = g.spec.freq1 * g.spec.xfr.powi(i as i32);
            let fj = g.spec.freq1 * g.spec.xfr.powi(j as i32);
            (fi - freq).abs().partial_cmp(&(fj - freq).abs()).unwrap()
        })
        .unwrap();
    let rad = std::f64::consts::PI / 180.0;
    let unit = |lo: f64, la: f64| [(la * rad).cos() * (lo * rad).cos(), (la * rad).cos() * (lo * rad).sin(), (la * rad).sin()];
    let c0 = unit(lon0, lat0);
    let toward: Option<[f64; 2]> = match a.opts.get("--toward") {
        Some(v) => {
            let q: Vec<f64> = v.split(',').map(|x| x.parse()).collect::<std::result::Result<_, _>>().context("--toward LON,LAT")?;
            anyhow::ensure!(q.len() == 2, "--toward LON,LAT");
            Some([q[0], q[1]])
        }
        None => None,
    };
    let background = num("--background", 0.0)?;
    let nspec = nk * nth;
    let mut rs = Restart::calm(np, nspec);
    let (mut wn, mut cg) = (vec![0f32; nk + 2], vec![0f32; nk + 2]);
    let mut n_in = 0usize;
    for i in 0..np {
        let c = unit(lon[i], lat[i]);
        let d = (c[0] * c0[0] + c[1] * c0[1] + c[2] * c0[2]).clamp(-1.0, 1.0).acos() / rad;
        let h = hs * (-0.5 * (d / width).powi(2)).exp();
        node_wavenumbers(&sp, g.depth[i] as f32, -g.depth[i] as f32, g.spec.dmin as f32, &mut wn, &mut cg);
        if background > 0.0 {
            // isotropic background: Gaussian in frequency around 0.1 Hz
            let eb = (background / 4.0).powi(2);
            let wf: Vec<f64> = (0..nk)
                .map(|k| {
                    let f = g.spec.freq1 * g.spec.xfr.powi(k as i32);
                    // a floor of 1e-6 of the peak: no bin is zero
                    ((-0.5 * ((f - 0.1) / 0.02).powi(2)).exp() + 1e-6) * sp.dden[k] as f64
                })
                .collect();
            let swf: f64 = wf.iter().sum();
            for k in 0..nk {
                let ek = eb * wf[k] / swf;
                for th in 0..nth {
                    rs.va[i * nspec + k * nth + th] = (ek / nth as f64 * cg[k + 1] as f64 / sp.dden[k] as f64) as f32;
                }
            }
        }
        if h < 1e-3 {
            continue;
        }
        n_in += 1;
        let e = (h / 4.0).powi(2);
        // the geographic direction of the node: --dir, or towards --toward
        let dirg = match toward {
            None => dir0,
            Some([lt, at]) => {
                let (l1, p1, l2, p2) = (lon[i] * rad, lat[i] * rad, lt * rad, at * rad);
                let y = (l2 - l1).sin() * p2.cos();
                let x = p1.cos() * p2.sin() - p1.sin() * p2.cos() * (l2 - l1).cos();
                // bearing from north, clockwise -> direction from east, counter-clockwise
                90.0 - y.atan2(x) / rad
            }
        };
        // weights of the directions of the node's frame: direction θ of the
        // frame is θ - a geographic
        let w: Vec<f64> = (0..nth)
            .map(|k| {
                let th = (k as f64 + g.spec.thoff) * 360.0 / nth as f64 - ang[i];
                let dd = (th - dirg + 540.0).rem_euclid(360.0) - 180.0;
                (-0.5 * (dd / spread).powi(2)).exp()
            })
            .collect();
        let sw: f64 = w.iter().sum();
        for k in 0..nth {
            rs.va[i * nspec + k0 * nth + k] += (e * w[k] / sw * cg[k0 + 1] as f64 / sp.dden[k0] as f64) as f32;
        }
    }
    // a FULL restart at --time, the level and ice times left unread (-1),
    // as after a COLD restart
    rs.time = Time::parse(a.opts.get("--time").map_or("20190101000000", |s| s.as_str()))?;
    rs.tlev = Time(-1, 0);
    rs.tice = Time(-1, 0);
    rs.gname = "packet".into();
    rs.write(&out)?;
    println!(
        "{}: packet of H_s {hs} m at ({lon0}, {lat0}), width {width} deg, band {} ({:.4} Hz), direction {dir0} deg, spread {spread} deg, {} nodes, background H_s {background} m, toward {toward:?}, time {}",
        out.display(),
        k0,
        g.spec.freq1 * g.spec.xfr.powi(k0 as i32),
        n_in,
        rs.time
    );
    Ok(())
}

/// `hww3-pre frames`: see the header.
fn frames(a: &Args) -> Result<()> {
    use hww3_wave::frames::{Frames, SPLIT_DEG};
    let dir = PathBuf::from(a.pos.first().context("frames <grid dir>")?);
    let split: f64 = match a.opts.get("--split") {
        Some(s) => s.parse().context("--split")?,
        None => SPLIT_DEG,
    };
    if Frames::read(&dir)?.is_some() {
        bail!("{} has direction frames already", dir.display());
    }
    let t0 = Instant::now();
    let g = Grid::read(&dir)?;
    let (fr, x, y) = Frames::make(&g.lon, &g.lat, split);
    fr.write(&dir, &x, &y)?;
    let gf = Grid { lon: x, lat: y, ..g };
    let geo = hww3_wave::geom::Geometry::with_frames(&gf, Some(&fr));
    let c = fr.counts();
    let (nr, nn) = geo.ring.as_ref().map_or((0, 0), |r| (r.tris.len(), r.nodes.len()));
    let iters: Vec<u32> = (0..geo.nk).map(|ik| geo.max_iter(ik)).collect();
    println!(
        "{}: split {split} deg, nodes geographic / north / south {} / {} / {}, {} ring triangles of {}, {} ring nodes, ITER per 600 s by frequency {:?}, {:.1} s",
        dir.display(),
        c[0],
        c[1],
        c[2],
        nr,
        geo.ne,
        nn,
        iters,
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

/// The positions of the nodes of a grid directory (geographic, on a grid
/// with direction frames) and the angle of the frame of each node.
fn node_positions(dir: &Path) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let raw = dir.join("raw");
    let rd = |n: &str| -> Result<Vec<f64>> {
        let b = std::fs::read(raw.join(n)).with_context(|| format!("read {}", raw.join(n).display()))?;
        Ok(b.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect())
    };
    if raw.join("angle.f64").exists() {
        Ok((rd("lon_geo.f64")?, rd("lat_geo.f64")?, rd("angle.f64")?))
    } else {
        let lon = rd("lon.f64")?;
        let n = lon.len();
        Ok((lon, rd("lat.f64")?, vec![0.0; n]))
    }
}

fn remap(a: &Args) -> Result<()> {
    use hww3_wave::remap::{unit, How, Remap, SrcGrid};
    let dir = PathBuf::from(a.pos.first().context("remap needs the grid directory")?);
    let field = a.opts.get("--field").context("remap needs --field wind|current|ice")?.as_str();
    let id = match field {
        "wind" => "WND",
        "current" => "CUR",
        "ice" => "ICE",
        f => bail!("remap: field {f} (wind, current or ice)"),
    };
    let gdirs: Vec<&str> = a.opts.get("--grids").context("remap needs --grids")?.split(',').collect();
    let files: Vec<&str> = a.opts.get("--files").context("remap needs --files")?.split(',').collect();
    anyhow::ensure!(gdirs.len() == files.len(), "{} grids for {} files", gdirs.len(), files.len());
    let out = PathBuf::from(a.opts.get("--out").context("remap needs --out")?);
    let start = a.opts.get("--start").map(|s| Time::parse(s)).transpose()?;
    let stop = a.opts.get("--stop").map(|s| Time::parse(s)).transpose()?;
    let t0 = Instant::now();
    let (lon, lat, angle) = node_positions(&dir)?;
    let n = lon.len();
    let rotated = angle.iter().any(|&v| v != 0.0);
    let grids: Vec<SrcGrid> = gdirs.iter().map(|d| SrcGrid::read(Path::new(d))).collect::<Result<_>>()?;
    let nodes: Vec<[f64; 3]> = lon.iter().zip(&lat).map(|(&x, &y)| unit(x, y)).collect();
    let r = Remap::build(&grids, &nodes);
    println!(
        "remap {field}: {n} nodes{}; {:.1} s to build",
        if rotated { " with direction frames" } else { "" },
        t0.elapsed().as_secs_f64()
    );
    for (gi, g) in grids.iter().enumerate() {
        let own = r.owner.iter().filter(|&&o| o as usize == gi).count();
        let far = r.owner.iter().zip(&r.far).filter(|(&o, &f)| o as usize == gi && f).count();
        let near = r.owner.iter().zip(&r.how).filter(|(&o, &h)| o as usize == gi && h == How::Nearest).count();
        let mut d: Vec<f64> = r.owner.iter().zip(&r.dist).filter(|(&o, _)| o as usize == gi).map(|(_, &d)| d).collect();
        d.sort_by(|x, y| x.total_cmp(y));
        let q = |f: f64| if d.is_empty() { f64::NAN } else { d[((d.len() - 1) as f64 * f) as usize] };
        println!(
            "  {} ({} x {}, {} sea points, {} owned{}): {own} nodes, {far} with no grid within its spacing, {near} from the nearest owned point; distance to the nearest owned point in spacings: median {:.2}, 99 % {:.2}, max {:.2}; file {}",
            g.name,
            g.nx,
            g.ny,
            g.sea.len(),
            r.owned[gi].iter().filter(|&&o| o).count(),
            if gi == 0 { format!(", {} active points covered by a polar grid", r.covered) } else { String::new() },
            q(0.5),
            q(0.99),
            q(1.0),
            files[gi]
        );
    }
    if let Some(o) = a.opts.get("--owner") {
        let b: Vec<u8> = r.owner.iter().zip(&r.far).map(|(&o, &f)| o + if f { 128 } else { 0 }).collect();
        std::fs::write(o, b).with_context(|| format!("write {o}"))?;
    }
    let mut ff: Vec<Option<FieldFile>> = vec![];
    for (gi, f) in files.iter().enumerate() {
        if *f == "-" {
            anyhow::ensure!(id == "ICE", "remap {field}: every grid needs a file");
            ff.push(None);
            continue;
        }
        let x = FieldFile::open(Path::new(f))?;
        anyhow::ensure!(x.id == id, "{f}: field {} for {id}", x.id);
        anyhow::ensure!(x.nx * x.ny == grids[gi].sea.len(), "{f}: {} x {} values for {} sea points of {}", x.nx, x.ny, grids[gi].sea.len(), grids[gi].name);
        ff.push(Some(x));
    }
    anyhow::ensure!(ff.iter().any(|f| f.is_some()), "remap: no file");
    let nfield = if id == "ICE" { 1 } else { 2 };
    let mut fw = FieldWriter::create(&out, id, n, 1, UNGTYPE)?;
    let (mut nw, mut first, mut last): (usize, Option<Time>, Option<Time>) = (0, None, None);
    // the times of the window, with the last one before --start and the first
    // one after --stop when those fall between two times of the files, so
    // that the run can interpolate in time over the whole window (the
    // currents are daily)
    let mut prev: Option<(Time, Vec<Option<Vec<Vec<f32>>>>)> = None;
    loop {
        let mut t: Option<Time> = None;
        let mut vals: Vec<Option<Vec<Vec<f32>>>> = vec![];
        let mut end = false;
        for (gi, f) in ff.iter_mut().enumerate() {
            match f {
                None => vals.push(None),
                Some(f) => match f.next()? {
                    None => {
                        end = true;
                        vals.push(None);
                    }
                    Some((ti, v)) => {
                        if let Some(t) = t {
                            anyhow::ensure!(t == ti, "{}: time {ti} where the others are at {t}", files[gi]);
                        }
                        t = Some(ti);
                        vals.push(Some(v));
                    }
                },
            }
        }
        if end {
            anyhow::ensure!(vals.iter().zip(&ff).all(|(v, f)| v.is_none() || f.is_none()), "remap: the files end at different times");
            break;
        }
        let t = t.unwrap();
        if start.is_some_and(|s| t < s) {
            prev = Some((t, vals));
            continue;
        }
        let mut todo = vec![];
        if nw == 0 {
            if let (Some(s), Some(p)) = (start, prev.take()) {
                if t > s {
                    todo.push(p);
                }
            }
        }
        let lastw = todo.last().map(|p| p.0).or(last);
        let past = stop.filter(|&e| t > e);
        match past {
            Some(e) => {
                if lastw.map_or(true, |l| l < e) {
                    todo.push((t, vals));
                }
            }
            None => todo.push((t, vals)),
        }
        for (tw, vw) in todo {
            let mut f: Vec<Vec<f32>> = (0..nfield)
                .map(|c| {
                    let src: Vec<Option<&[f32]>> = vw.iter().map(|v| v.as_ref().map(|v| v[c].as_slice())).collect();
                    r.apply(&src)
                })
                .collect();
            if rotated && nfield == 2 {
                for i in 0..n {
                    let (u, v) = rotate_vector(f[0][i] as f64, f[1][i] as f64, angle[i]);
                    f[0][i] = u as f32;
                    f[1][i] = v as f32;
                }
            }
            if nw == 0 {
                for (c, x) in f.iter().enumerate() {
                    let (mn, mx) = x.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), &v| (a.min(v), b.max(v)));
                    let mean = x.iter().map(|&v| v as f64).sum::<f64>() / n as f64;
                    println!("  {tw} component {c}: min {mn:.4}, mean {mean:.4}, max {mx:.4}");
                }
            }
            fw.write(tw, &f)?;
            first.get_or_insert(tw);
            last = Some(tw);
            nw += 1;
        }
        if past.is_some() {
            break;
        }
    }
    anyhow::ensure!(nw > 0, "remap {field}: no time of the files in the window");
    fw.finish()?;
    println!(
        "{nw} times ({} to {}) written to {} in {:.1} s",
        first.map_or("-".to_string(), |t| t.to_string()),
        last.map_or("-".to_string(), |t| t.to_string()),
        out.display(),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

fn restart_remap(a: &Args) -> Result<()> {
    use hww3_wave::regrid::{transfer, How, NodeMap, UGrid};
    use hww3_wave::ww3io::Restart;
    let new_dir = PathBuf::from(a.pos.first().context("restart-remap needs the grid directory")?);
    let old_dir = PathBuf::from(a.opts.get("--from").context("restart-remap needs --from OLD_GRID_DIR")?);
    let inp = PathBuf::from(a.opts.get("--restart").context("restart-remap needs --restart")?);
    let out = PathBuf::from(a.opts.get("--out").context("restart-remap needs --out")?);
    let use_uniq = match a.opts.get("--uniq").map(String::as_str) {
        None | Some("on") => true,
        Some("off") => false,
        Some(x) => bail!("--uniq {x}: on or off"),
    };
    let t0 = Instant::now();
    let (go, gn) = (Grid::read(&old_dir)?, Grid::read(&new_dir)?);
    let (so, sn) = (&go.spec, &gn.spec);
    anyhow::ensure!(
        (so.nk, so.nth) == (sn.nk, sn.nth) && so.freq1 == sn.freq1 && so.xfr == sn.xfr && so.thoff == sn.thoff,
        "other spectra: {} x {} from {} Hz (XFR {}, THOFF {}) against {} x {} from {} Hz (XFR {}, THOFF {})",
        so.nk, so.nth, so.freq1, so.xfr, so.thoff, sn.nk, sn.nth, sn.freq1, sn.xfr, sn.thoff
    );
    let (old, new) = (UGrid::read(&old_dir)?, UGrid::read(&new_dir)?);
    anyhow::ensure!(old.len() == go.lon.len() && new.len() == gn.lon.len(), "frames and grid arrays of other lengths");
    let map = NodeMap::build(&old, &new, use_uniq)?;
    let c = map.counts();
    let km = |ch: f64| 2.0 * (ch / 2.0).min(1.0).asin() * 6371.0;
    let far = map.how.iter().zip(&map.chord).filter(|(h, _)| **h == How::Nearest).map(|(_, &ch)| km(ch)).fold(0.0, f64::max);
    let fc = |u: &UGrid| [0u8, 1, 2].map(|f| u.frame.iter().filter(|&&x| x == f).count());
    println!(
        "{} nodes from {} nodes of {} (frames geographic / north / south {:?} from {:?}): same pixel {}, triangle {}, nearest {} (farthest {:.2} km), {:.1} s",
        new.len(),
        old.len(),
        old_dir.display(),
        fc(&new),
        fc(&old),
        c[0],
        c[1],
        c[2],
        far,
        t0.elapsed().as_secs_f64()
    );
    let rs = Restart::read(&inp)?;
    let icef = match a.opts.get("--icef-in") {
        Some(p) => {
            let b = std::fs::read(p).with_context(|| format!("read {p}"))?;
            Some(b.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect::<Vec<f64>>())
        }
        None => None,
    };
    let mut base = vec![1i32; new.len()];
    for &o in &gn.obc {
        base[o as usize] = 2;
    }
    let gname = new_dir.file_name().map(|x| x.to_string_lossy().to_string()).unwrap_or_default();
    let (r, h, st) = transfer(&old, &new, &map, &rs, sn.nth, icef.as_deref(), &base, &gname)?;
    let (time, oldmask) = (rs.time, rs.mapsta.iter().filter(|&&m| m < 0).count());
    drop(rs);
    r.write(&out)?;
    println!(
        "{} at {time}: spectra turned at {} nodes, masks apart at {}, MAPSTA < 0 at {} (old grid {}), largest relative error of the energy {:.1e}, {:.1} s",
        out.display(),
        st.turned,
        st.mask_split,
        st.masked,
        oldmask,
        st.energy_err,
        t0.elapsed().as_secs_f64()
    );
    if let Some(h) = h {
        let q = out.with_extension("icef.f64");
        std::fs::write(&q, h.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).with_context(|| format!("write {}", q.display()))?;
        println!("ICEF {} (read with hww3-prop run --icef-in)", q.display());
    }
    Ok(())
}

fn main() -> Result<()> {
    let a = parse()?;
    match a.cmd.as_str() {
        "frames" => frames(&a),
        "packet" => packet(&a),
        "prnc" => prnc(&a),
        "cmp-fields" => cmp_fields(&a),
        "bounc" => bounc(&a),
        "cmp-nest" => cmp_nest(&a),
        "struct" => structured(&a),
        "ideal-wind" => ideal_wind(&a),
        "restart-struct" => restart_struct(&a),
        "restart-uq" => restart_uq(&a),
        "field-struct" => field_struct(&a),
        "remap" => remap(&a),
        "restart-remap" => restart_remap(&a),
        other => bail!("unknown command {other}"),
    }
}

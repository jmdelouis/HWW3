//! End-to-end grid construction.

use crate::bathy::{cell_bathy, Bathy};
use crate::coast::CoastIndex;
use crate::config::{CoastSource, Config};
use crate::geo::{angle, dot, healpix_to_geodetic_deg, lonlat_to_vec, normalize, Earth};
use crate::gshhg;
use crate::mesh::triangulate;
use crate::refine;
use crate::tree;
use crate::validate::{check, MeshReport};
use crate::ww3;
use anyhow::Result;
use cdshealpix::nested;
use rayon::prelude::*;
use serde::Serialize;
use std::path::Path;
use std::time::Instant;

/// Statistics of a grid build, printed as JSON by the `hww3-grid` program
/// and stored in `meta.json`.
#[derive(Debug, Serialize, Clone)]
pub struct Summary {
    /// grid name
    pub name: String,
    /// earth model used
    pub ellipsoid: String,
    /// coarsest nside
    pub nside_min: u32,
    /// finest nside
    pub nside_max: u32,
    /// coastline points kept in the index (after thinning; 0 without distance rules)
    pub n_coast_points: usize,
    /// cells split by the depth and slope criteria
    pub n_bathy_splits: usize,
    /// leaves of the refined and balanced tree (wet and dry)
    pub n_leaves: usize,
    /// leaves split by the 2:1 balance
    pub n_balance_splits: usize,
    /// wet leaves inside the domain
    pub n_wet_leaves: usize,
    /// connected components of the triangulation before keeping the largest
    pub n_components: usize,
    /// triangles dropped to remove pinch nodes
    pub n_pinch_tris_removed: usize,
    /// angle statistics of the triangulation before the quality step
    pub quality_before: QualityBefore,
    /// edge flips made by the Delaunay step
    pub n_flips: usize,
    /// edge flips made to alternate the diagonals of 2×2 blocks
    pub n_alternated: usize,
    /// edge flips made to lengthen the explicit time step
    pub n_cfl_flips: usize,
    /// wet bathymetry blocks whose level was capped by the explicit-scheme
    /// limit (`refine_bathy.cfl_substeps`)
    pub n_cfl_capped_blocks: usize,
    /// rebuilds made by the explicit-scheme limit
    pub cfl_passes: u32,
    /// cells merged into their parent by these rebuilds
    pub n_cfl_merged: usize,
    /// nodes still needing more than `cfl_substeps` sub-steps for the lowest
    /// frequency (0 without the limit): the interior nodes, and the boundary
    /// nodes too with `refine_bathy.cfl_boundary`
    pub n_cfl_above: usize,
    /// bad boundary triangles removed (including pinch removal after trimming)
    pub n_trimmed: usize,
    /// nodes of the final mesh
    pub n_nodes: usize,
    /// open-boundary nodes (wet nodes touching a cell outside the domain)
    pub n_open_boundary: usize,
    /// node count per nside, from nside_min to nside_max
    pub nodes_per_nside: Vec<(u32, usize)>,
    /// validation of the final mesh
    pub mesh: MeshReport,
    /// largest explicit time step of the WW3 schemes
    pub cfl: crate::cfl::CflReport,
    /// wall time of each step (s)
    pub timings_s: Vec<(String, f64)>,
}

/// Angle statistics of the raw triangulation (before flips and trimming).
#[derive(Debug, Serialize, Clone)]
pub struct QualityBefore {
    /// smallest angle (degrees)
    pub min_angle_deg: f64,
    /// largest angle (degrees)
    pub max_angle_deg: f64,
    /// triangles with an angle below 20 degrees
    pub n_angle_below_20: usize,
    /// triangles with an angle above 120 degrees
    pub n_angle_above_120: usize,
}

/// The final grid: one entry per node, nodes in NESTED (Morton) order.
pub struct Grid {
    /// HEALPix NESTED uniq index of each node, as in cdshealpix (`16 * 4^depth + ipix`)
    pub uniq: Vec<u64>,
    /// HEALPix depth of each node (`nside = 2^depth`)
    pub level: Vec<u8>,
    /// longitude (degrees, geodetic, in (-180, 180])
    pub lon: Vec<f64>,
    /// latitude (degrees, geodetic on the chosen ellipsoid)
    pub lat: Vec<f64>,
    /// mean water depth over the wet samples of the cell (m, positive down)
    pub depth: Vec<f64>,
    /// triangles, 0-based node indices, counter-clockwise
    pub tris: Vec<[u32; 3]>,
    /// 0-based indices of the open-boundary nodes
    pub obc: Vec<u32>,
    /// mean bathymetry slope |grad h| of the cell (with `refine_bathy`)
    pub slope: Vec<f64>,
    /// cell size required by the depth and slope criteria, km (with `refine_bathy`)
    pub target_km: Vec<f64>,
    /// largest explicit WW3 time step of the node for the fastest component
    /// (s, infinite on boundary nodes)
    pub dt_explicit: Vec<f64>,
    /// geometric CFL length of the node (m), see [`crate::cfl`]
    pub cfl_length: Vec<f64>,
}

/// Densify chains of (lon, lat) degrees into unit vectors on the HEALPix
/// sphere, with a maximum angular step `step` between consecutive points.
fn densify(chains: &[Vec<(f64, f64)>], earth: &Earth, step: f64) -> Vec<[f64; 3]> {
    chains
        .par_iter()
        .flat_map_iter(|c| {
            let v: Vec<[f64; 3]> = c
                .iter()
                .map(|&(lo, la)| lonlat_to_vec(lo.to_radians(), earth.to_authalic(la.to_radians())))
                .collect();
            let mut out = Vec::with_capacity(v.len());
            for k in 0..v.len() {
                let a = v[k];
                out.push(a);
                if k + 1 == v.len() {
                    break;
                }
                let b = v[k + 1];
                let n = (angle(&a, &b) / step).ceil() as usize;
                for s in 1..n {
                    let t = s as f64 / n as f64;
                    out.push(normalize([
                        a[0] * (1.0 - t) + b[0] * t,
                        a[1] * (1.0 - t) + b[1] * t,
                        a[2] * (1.0 - t) + b[2] * t,
                    ]));
                }
            }
            out
        })
        .collect()
}

fn coast_points(cfg: &Config, earth: &Earth, bathy: &Bathy) -> Result<Vec<[f64; 3]>> {
    let d = &cfg.domain;
    let m = 5.0;
    let (x0, x1, y0, y1) = (d.lon_min - m, d.lon_max + m, d.lat_min - m, d.lat_max + m);
    // densify to half the finest cell size
    let step = 0.5 * (4.0 * std::f64::consts::PI / (12.0 * (cfg.nside_max as f64).powi(2))).sqrt();
    match &cfg.coast {
        CoastSource::Bathy => Ok(bathy.coast_points(earth)),
        CoastSource::Gshhg { path, levels } => {
            let chains: Vec<Vec<(f64, f64)>> = gshhg::read(path, levels, x0, x1, y0, y1)?
                .into_iter()
                .map(|p| {
                    let mut c = p.points;
                    if let Some(&f) = c.first() {
                        c.push(f); // close the polygon
                    }
                    c
                })
                .collect();
            Ok(densify(&chains, earth, step))
        }
        CoastSource::Shapefile { path } => {
            let chains = crate::shapefile::read(path, x0, x1, y0, y1)?;
            Ok(densify(&chains, earth, step))
        }
    }
}

fn find(p: &mut [u32], mut i: u32) -> u32 {
    while p[i as usize] != i {
        p[i as usize] = p[p[i as usize] as usize];
        i = p[i as usize];
    }
    i
}

/// Build the grid described by `cfg` (all steps listed in the crate
/// documentation) and return it with its [`Summary`]. Nothing is written.
///
/// With the explicit-scheme limit (`refine_bathy.cfl_substeps` = K > 0),
/// the cells of the interior nodes (and of the coastal and open-boundary
/// nodes with `refine_bathy.cfl_boundary`) whose explicit step for the lowest
/// model frequency is still below `DTXY / K` are merged into their parent (their
/// parent is no longer split by the criteria) and the grid is rebuilt, at
/// most `cfl_passes` times or until no cell is added. When the parent of
/// such a node was already merged (the 2:1 balance split it again), the
/// cells of its neighbours at the same or a finer level are merged too.
pub fn build(cfg: &Config) -> Result<(Grid, Summary)> {
    let (k, passes) = match &cfg.refine_bathy {
        Some(p) if p.cfl_substeps > 0.0 => (p.cfl_substeps, p.cfl_passes),
        _ => (0.0, 0),
    };
    let dt_min = if k > 0.0 { cfg.ww3.dtxy / k } else { 0.0 };
    let dmin = cfg.dmin();
    let mut nosplit: std::collections::HashSet<u64> = std::collections::HashSet::new();
    let mut pass = 0u32;
    loop {
        let (grid, mut summary) = build_once(cfg, if nosplit.is_empty() { None } else { Some(&nosplit) })?;
        let above: Vec<usize> = (0..grid.uniq.len()).filter(|&i| grid.dt_explicit[i] < dt_min).collect();
        summary.cfl_passes = pass;
        summary.n_cfl_merged = nosplit.len();
        summary.n_cfl_above = above.len();
        if pass >= passes {
            return Ok((grid, summary));
        }
        let mut added = 0;
        let mut stuck = vec![false; grid.uniq.len()];
        let mut n_stuck = 0;
        for &i in &above {
            if grid.level[i] > dmin {
                let (d, h) = nested::from_uniq(grid.uniq[i]);
                if nosplit.insert(tree::uniq(d - 1, h >> 2)) {
                    added += 1;
                } else {
                    // parent already merged but split again by the 2:1 balance
                    stuck[i] = true;
                    n_stuck += 1;
                }
            }
        }
        if n_stuck > 0 {
            // merge the neighbours at the same or a finer level, which force the balance
            for t in &grid.tris {
                for a in 0..3 {
                    let i = t[a] as usize;
                    if !stuck[i] {
                        continue;
                    }
                    for b in 1..3 {
                        let j = t[(a + b) % 3] as usize;
                        if grid.level[j] >= grid.level[i] && grid.level[j] > dmin {
                            let (d, h) = nested::from_uniq(grid.uniq[j]);
                            if nosplit.insert(tree::uniq(d - 1, h >> 2)) {
                                added += 1;
                            }
                        }
                    }
                }
            }
        }
        eprintln!(
            "[hww3-grid] explicit-scheme pass {}: {} nodes above {k} sub-steps ({n_stuck} split again by the balance), {added} cells merged",
            pass + 1,
            above.len()
        );
        if added == 0 {
            return Ok((grid, summary));
        }
        pass += 1;
    }
}

fn build_once(cfg: &Config, nosplit: Option<&std::collections::HashSet<u64>>) -> Result<(Grid, Summary)> {
    let mut timings = Vec::new();
    let mut t0 = Instant::now();
    let mut lap = |name: &str, t0: &mut Instant| {
        timings.push((name.to_string(), t0.elapsed().as_secs_f64()));
        eprintln!("[hww3-grid] {name}: {:.2}s", t0.elapsed().as_secs_f64());
        *t0 = Instant::now();
    };
    let earth = Earth::new(cfg.ellipsoid);
    let (dmin, dmax) = (cfg.dmin(), cfg.dmax());

    let bathy = Bathy::load(&cfg.bathy)?;
    lap("load bathymetry", &mut t0);

    let coast = if cfg.refine.is_empty() {
        None
    } else {
        let cpts = coast_points(cfg, &earth, &bathy)?;
        let bucket_depth = dmax.saturating_sub(2).max(1);
        let thin_depth = (dmax + 2).min(29);
        let c = CoastIndex::new(&cpts, bucket_depth, thin_depth);
        lap("coast index", &mut t0);
        Some(c)
    };
    let br = cfg.refine_bathy.as_ref().map(|p| {
        let cap = (p.cfl_substeps > 0.0).then(|| refine::CflCap {
            freq: cfg.ww3.freq1,
            dt_min: cfg.ww3.dtxy / p.cfl_substeps,
            efficiency: p.cfl_efficiency,
            boundary_efficiency: p.cfl_boundary.then_some(p.cfl_boundary_efficiency),
        });
        refine::bathy_refinement(&bathy, &earth, p, dmin, dmax, cap)
    });
    let n_cfl_capped_blocks = br.as_ref().map_or(0, |b| b.n_cfl_capped);
    if let Some(b) = &br {
        eprintln!(
            "[hww3-grid] bathymetry blocks of {} samples, {} cells to split, {} blocks capped by the explicit-scheme limit",
            b.block,
            b.splits.len(),
            b.n_cfl_capped
        );
        lap("depth and slope criteria", &mut t0);
    }

    let tr = tree::build(cfg, &earth, coast.as_ref(), br.as_ref().map(|b| &b.splits), nosplit);
    let leaves = tr.leaves;
    lap("refinement + 2:1 balance", &mut t0);
    let n_bathy_splits = br.as_ref().map_or(0, |b| b.splits.len());
    let leaf_diag = br.map(|b| refine::leaf_diagnostics(&leaves, &b.blocks, dmin, dmax));

    let cb = cell_bathy(&bathy, &earth, &leaves, dmin, dmax);
    drop(bathy);
    lap("cell bathymetry", &mut t0);

    let n = leaves.len();
    let geo: Vec<([f64; 3], f64, f64)> = leaves
        .par_iter()
        .map(|&(d, h)| {
            let (lo, la) = nested::center(d, h);
            let (lon, lat) = healpix_to_geodetic_deg(&earth, lo, la);
            (lonlat_to_vec(lo, la), lon, lat)
        })
        .collect();
    let centres: Vec<[f64; 3]> = geo.iter().map(|g| g.0).collect();
    let inside: Vec<bool> = geo.iter().map(|g| cfg.domain.contains(g.1, g.2)).collect();
    // with a coastal edge the cells outside the box are land, not open boundary
    let outside: Vec<bool> = match cfg.domain.edge {
        crate::config::DomainEdge::Open => inside.iter().map(|b| !b).collect(),
        crate::config::DomainEdge::Coast => vec![false; n],
    };
    let wet: Vec<bool> = (0..n)
        .map(|i| {
            let c = &cb[i];
            let frac = if c.n > 0 { c.n_wet as f64 / c.n as f64 } else { c.n_wet as f64 };
            inside[i] && frac >= cfg.wet_fraction && c.mean_wet_depth >= cfg.min_depth_m
        })
        .collect();
    let n_wet = wet.iter().filter(|w| **w).count();

    let mut tri = triangulate(&leaves, &centres, &wet, &outside);
    // WW3 needs a single triangle fan around every node
    let n_pinch_tris_removed = crate::mesh::remove_pinches(n, &mut tri.tris);
    lap("triangulation", &mut t0);

    // triangle quality: Delaunay flips, then bad boundary triangles
    let q = &cfg.quality;
    let leaf_levels: Vec<u8> = leaves.iter().map(|l| l.0).collect();
    let before_quality = check(&centres, &leaf_levels, &tri.tris);
    let n_flips = if q.flips {
        crate::mesh::delaunay_flips(&centres, &leaf_levels, q.max_level_jump, &mut tri.tris)
    } else {
        0
    };
    let n_alternated = if q.alternate {
        crate::mesh::alternate_diagonals(
            &centres,
            &leaves,
            q.min_angle_deg.to_radians(),
            q.max_angle_deg.to_radians(),
            q.alternate_max_ratio,
            &mut tri.tris,
        )
    } else {
        0
    };
    let n_cfl_flips = if q.cfl_flips {
        crate::cfl::cfl_flips(
            &centres,
            &leaf_levels,
            cfg.ww3.nth,
            cfg.ww3.dir_offset,
            q.cfl_threshold,
            q.min_angle_deg.to_radians(),
            q.max_angle_deg.to_radians(),
            q.max_level_jump,
            &mut tri.tris,
        )
    } else {
        0
    };
    let n_trimmed = if q.trim_boundary {
        crate::mesh::trim_boundary(
            n,
            &centres,
            q.min_angle_deg.to_radians(),
            q.max_angle_deg.to_radians(),
            &mut tri.tris,
        )
    } else {
        0
    };
    lap("quality (flips, alternation, boundary trim)", &mut t0);

    // connected components over triangle edges
    let mut parent: Vec<u32> = (0..n as u32).collect();
    for t in &tri.tris {
        for k in 0..3 {
            let (a, b) = (find(&mut parent, t[k]), find(&mut parent, t[(k + 1) % 3]));
            if a != b {
                parent[a as usize] = b;
            }
        }
    }
    let mut in_tri = vec![false; n];
    for t in &tri.tris {
        for &v in t {
            in_tri[v as usize] = true;
        }
    }
    let mut comp_size = std::collections::HashMap::new();
    for i in 0..n {
        if in_tri[i] {
            *comp_size.entry(find(&mut parent, i as u32)).or_insert(0usize) += 1;
        }
    }
    let n_components = comp_size.len();
    let keep_root = comp_size.iter().max_by_key(|(_, s)| **s).map(|(r, _)| *r);
    // the regions holding the node nearest to each point of keep_components_at
    let mut extra_roots = std::collections::HashSet::new();
    for p in &cfg.keep_components_at {
        let (lon, lat) = (p[0].to_radians(), earth.to_authalic(p[1].to_radians()));
        let q = lonlat_to_vec(if lon < 0.0 { lon + 2.0 * std::f64::consts::PI } else { lon }, lat);
        let best = (0..n)
            .filter(|&i| in_tri[i])
            .max_by(|&a, &b| dot(&centres[a], &q).partial_cmp(&dot(&centres[b], &q)).unwrap());
        if let Some(i) = best {
            let r = find(&mut parent, i as u32);
            eprintln!(
                "[hww3-grid] region at ({}, {}): {} nodes, nearest node at {:.3} {:.3}",
                p[0], p[1], comp_size[&r], geo[i].1, geo[i].2
            );
            extra_roots.insert(r);
        }
    }
    let keep: Vec<bool> = (0..n)
        .map(|i| {
            if !in_tri[i] {
                return false;
            }
            if !cfg.keep_largest_component {
                return true;
            }
            let r = find(&mut parent, i as u32);
            Some(r) == keep_root || extra_roots.contains(&r)
        })
        .collect();

    // renumber (leaves are already in Morton order)
    let mut new_id = vec![u32::MAX; n];
    let mut grid = Grid {
        uniq: vec![],
        level: vec![],
        lon: vec![],
        lat: vec![],
        depth: vec![],
        tris: vec![],
        obc: vec![],
        slope: vec![],
        target_km: vec![],
        dt_explicit: vec![],
        cfl_length: vec![],
    };
    for i in 0..n {
        if keep[i] {
            new_id[i] = grid.uniq.len() as u32;
            let (d, h) = leaves[i];
            grid.uniq.push(tree::uniq(d, h));
            grid.level.push(d);
            grid.lon.push(geo[i].1);
            grid.lat.push(geo[i].2);
            grid.depth.push(cb[i].mean_wet_depth.max(cfg.ww3.dmin));
            if tri.touches_outside[i] {
                grid.obc.push(new_id[i]);
            }
            if let Some((s, t)) = &leaf_diag {
                grid.slope.push(s[i]);
                grid.target_km.push(t[i]);
            }
        }
    }
    grid.tris = tri
        .tris
        .iter()
        .filter(|t| keep[t[0] as usize])
        .map(|t| [new_id[t[0] as usize], new_id[t[1] as usize], new_id[t[2] as usize]])
        .collect();

    let kept_centres: Vec<[f64; 3]> = (0..n).filter(|&i| keep[i]).map(|i| centres[i]).collect();
    let report = check(&kept_centres, &grid.level, &grid.tris);
    lap("components + validation", &mut t0);
    let w = &cfg.ww3;
    let (dt, len, cfl) = crate::cfl::explicit_steps(
        &kept_centres,
        &grid.tris,
        &grid.level,
        &grid.depth,
        &grid.lon,
        &grid.lat,
        w.freq1,
        w.nth,
        w.dir_offset,
        w.dtxy,
        dmin..=dmax,
        cfg.refine_bathy.as_ref().is_some_and(|p| p.cfl_boundary),
    );
    grid.dt_explicit = dt;
    grid.cfl_length = len;
    lap("explicit time step", &mut t0);

    let mut per = Vec::new();
    for d in dmin..=dmax {
        per.push((1u32 << d, grid.level.iter().filter(|&&l| l == d).count()));
    }
    let summary = Summary {
        name: cfg.name.clone(),
        ellipsoid: format!("{:?}", cfg.ellipsoid),
        nside_min: cfg.nside_min,
        nside_max: cfg.nside_max,
        n_coast_points: coast.as_ref().map_or(0, |c| c.n_points),
        n_bathy_splits: n_bathy_splits,
        n_leaves: n,
        n_balance_splits: tr.n_balance_splits,
        n_wet_leaves: n_wet,
        n_components,
        n_pinch_tris_removed,
        quality_before: QualityBefore {
            min_angle_deg: before_quality.min_angle_deg,
            max_angle_deg: before_quality.max_angle_deg,
            n_angle_below_20: before_quality.n_angle_below_20,
            n_angle_above_120: before_quality.n_angle_above_120,
        },
        n_flips,
        n_alternated,
        n_cfl_flips,
        n_cfl_capped_blocks,
        cfl_passes: 0,
        n_cfl_merged: 0,
        n_cfl_above: 0,
        n_trimmed,
        n_nodes: grid.uniq.len(),
        n_open_boundary: grid.obc.len(),
        nodes_per_nside: per,
        mesh: report,
        cfl,
        timings_s: timings,
    };
    Ok((grid, summary))
}

/// Write the grid to `cfg.output_dir`: `<name>.msh`, `<name>.obc`,
/// `ww3_grid.nml`, `namelists_<name>.nml`, the raw arrays in `raw/` and
/// `meta.json` (configuration, summary and description of the arrays).
pub fn write(cfg: &Config, grid: &Grid, summary: &Summary) -> Result<()> {
    let out = Path::new(&cfg.output_dir);
    std::fs::create_dir_all(out)?;
    let n = &cfg.name;
    ww3::write_msh(&out.join(format!("{n}.msh")), &grid.lon, &grid.lat, &grid.depth, &grid.tris)?;
    ww3::write_obc(&out.join(format!("{n}.obc")), &grid.obc)?;
    ww3::write_grid_nml(&out.join("ww3_grid.nml"), cfg)?;
    ww3::write_namelists(&out.join(format!("namelists_{n}.nml")))?;
    let raw = out.join("raw");
    std::fs::create_dir_all(&raw)?;
    ww3::write_raw(&raw.join("uniq.u64"), &grid.uniq)?;
    ww3::write_raw(&raw.join("level.u8"), &grid.level)?;
    ww3::write_raw(&raw.join("lon.f64"), &grid.lon)?;
    ww3::write_raw(&raw.join("lat.f64"), &grid.lat)?;
    ww3::write_raw(&raw.join("depth.f64"), &grid.depth)?;
    let flat: Vec<u32> = grid.tris.iter().flatten().copied().collect();
    ww3::write_raw(&raw.join("tri.u32"), &flat)?;
    ww3::write_raw(&raw.join("obc.u32"), &grid.obc)?;
    ww3::write_raw(&raw.join("dt_explicit.f64"), &grid.dt_explicit)?;
    ww3::write_raw(&raw.join("cfl_length.f64"), &grid.cfl_length)?;
    if !grid.slope.is_empty() {
        ww3::write_raw(&raw.join("slope.f64"), &grid.slope)?;
        ww3::write_raw(&raw.join("target_km.f64"), &grid.target_km)?;
    }
    let meta = serde_json::json!({
        "config": cfg,
        "summary": summary,
        "arrays": {
            "uniq.u64": "HEALPix NESTED uniq index of each node, cdshealpix convention (16*4^depth + ipix)",
            "level.u8": "HEALPix depth of each node (nside = 2^depth)",
            "lon.f64": "longitude (deg, geodetic)",
            "lat.f64": "latitude (deg, geodetic on the chosen ellipsoid)",
            "depth.f64": "mean water depth over wet samples (m, positive down)",
            "tri.u32": "triangles, 3 x 0-based node indices, counter-clockwise",
            "obc.u32": "0-based open-boundary node indices",
            "dt_explicit.f64": "largest explicit WW3 time step of the node for the lowest model frequency, s (inf on boundary nodes unless refine_bathy.cfl_boundary)",
            "cfl_length.f64": "geometric CFL length of the node, m: S_i / max over directions of sum of positive K/c (w3profsmd)",
            "slope.f64": "mean bathymetry slope |grad h| of the cell (with refine_bathy)",
            "target_km.f64": "cell size required by the depth and slope criteria, km (with refine_bathy)"
        }
    });
    std::fs::write(out.join("meta.json"), serde_json::to_string_pretty(&meta)?)?;
    Ok(())
}

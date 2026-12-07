//! A restart of one unstructured grid carried onto another (`hww3-pre
//! restart-remap`): the restart of the f32 chain on `glob_hpx1024` (nside 512
//! to 1024) at the start of the February runs, onto `glob_hpx` (nside 512 to
//! 4096).
//!
//! Each node of the new grid takes:
//! 1. the values of the node of the old grid at the same HEALPix pixel
//!    (`raw/uniq.u64` in both grids), unchanged;
//! 2. otherwise the barycentric interpolation in the triangle of the old
//!    grid that contains it, solved in the gnomonic projection about the
//!    node (great circles are straight lines there);
//! 3. otherwise, for a node outside the old mesh (a coast the new grid
//!    resolves more finely), the values of the nearest node of the old grid.
//!
//! The interpolation runs over the corners whose mask (`MAPSTA` < 0: ice
//! or dry) is that of the corner of largest weight, their weights summed
//! to one, so that no node mixes the spectra of masked and active nodes.
//! The masks (the sign of `MAPSTA`, and `MAPST2`) are those of the corner
//! of largest weight; levels, ice concentrations, u* and the floe
//! diameters of IS2 take the weights of the spectra.
//!
//! The spectra are turned from the frame of each old node into that of the
//! new node ([`crate::frames`]), by linear interpolation between the two
//! nearest directions, as the ring of [`crate::geom::Ring`] reads the
//! spectra of its neighbours. The turn keeps the sum over the directions
//! of each frequency, so that the energy of a new node is the weighted
//! mean of those of its corners.

use crate::frames::{rotation, Frames, GEO};
use crate::remap::{unit, KdTree};
use crate::ww3io::Restart;
use anyhow::{bail, ensure, Context, Result};
use rayon::prelude::*;
use std::collections::HashMap;
use std::path::Path;

/// How a node of the new grid takes its values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum How {
    /// From the node of the old grid at the same HEALPix pixel.
    Same,
    /// Barycentric in a triangle of the old grid.
    Triangle,
    /// From the nearest node of the old grid (outside the old mesh).
    Nearest,
}

/// An unstructured grid as the transfer sees it: geographic positions,
/// direction frames, triangles and HEALPix pixels.
pub struct UGrid {
    /// Unit vectors of the nodes.
    pub xyz: Vec<[f64; 3]>,
    /// Geographic longitude of each node (degrees).
    pub lon: Vec<f64>,
    /// Geographic latitude of each node (degrees).
    pub lat: Vec<f64>,
    /// Frame code of each node ([`crate::frames`]; [`GEO`] without frames).
    pub frame: Vec<u8>,
    /// Triangles.
    pub tri: Vec<[u32; 3]>,
    /// HEALPix `uniq` index of each node (`raw/uniq.u64`), when known.
    pub uniq: Option<Vec<u64>>,
}

impl UGrid {
    /// The grid of the arrays given (positions in degrees).
    pub fn from_parts(lon: Vec<f64>, lat: Vec<f64>, frame: Vec<u8>, tri: Vec<[u32; 3]>, uniq: Option<Vec<u64>>) -> Result<UGrid> {
        let n = lon.len();
        ensure!(lat.len() == n && frame.len() == n, "{n} longitudes, {} latitudes, {} frames", lat.len(), frame.len());
        ensure!(uniq.as_ref().map_or(true, |u| u.len() == n), "uniq of another length than the nodes");
        ensure!(tri.iter().all(|t| t.iter().all(|&v| (v as usize) < n)), "a triangle refers to no node");
        let xyz = lon.iter().zip(&lat).map(|(&lo, &la)| unit(lo, la)).collect();
        Ok(UGrid { xyz, lon, lat, frame, tri, uniq })
    }

    /// Read a grid directory: `raw/tri.u32`, the geographic positions and
    /// frames of [`Frames::read`] (else `raw/lon.f64`, `raw/lat.f64` in the
    /// geographic frame) and `raw/uniq.u64` when present.
    pub fn read(dir: &Path) -> Result<UGrid> {
        let raw = dir.join("raw");
        let bytes = |n: &str| std::fs::read(raw.join(n)).with_context(|| format!("read {}", raw.join(n).display()));
        let f64s = |n: &str| -> Result<Vec<f64>> { Ok(bytes(n)?.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect()) };
        let (lon, lat, frame) = match Frames::read(dir)? {
            Some(f) => (f.lon_geo, f.lat_geo, f.frame),
            None => {
                let lon = f64s("lon.f64")?;
                let n = lon.len();
                (lon, f64s("lat.f64")?, vec![GEO; n])
            }
        };
        let t: Vec<u32> = bytes("tri.u32")?.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let tri = t.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
        let uniq = if raw.join("uniq.u64").exists() {
            Some(bytes("uniq.u64")?.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect())
        } else {
            None
        };
        UGrid::from_parts(lon, lat, frame, tri, uniq)
    }

    /// Number of nodes.
    pub fn len(&self) -> usize {
        self.xyz.len()
    }

    /// Whether the grid has no node.
    pub fn is_empty(&self) -> bool {
        self.xyz.is_empty()
    }
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn normalize(a: [f64; 3]) -> [f64; 3] {
    let n = dot(a, a).sqrt();
    [a[0] / n, a[1] / n, a[2] / n]
}

/// The barycentric coordinates of the point `p` (unit vector) in the
/// spherical triangle of corners `v` (unit vectors), solved in the gnomonic
/// projection about `p`; `None` when `p` lies outside (beyond a tolerance
/// of 1e-9) or the triangle is degenerate or reaches the far hemisphere.
pub fn barycentric(p: [f64; 3], v: [[f64; 3]; 3]) -> Option<[f64; 3]> {
    let axis = if p[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
    let e1 = normalize(cross(axis, p));
    let e2 = cross(p, e1);
    let mut q = [[0.0f64; 2]; 3];
    for k in 0..3 {
        let d = dot(v[k], p);
        if d <= 1e-6 {
            return None;
        }
        q[k] = [dot(v[k], e1) / d, dot(v[k], e2) / d];
    }
    let c2 = |a: [f64; 2], b: [f64; 2]| a[0] * b[1] - a[1] * b[0];
    let det = c2(q[0], q[1]) + c2(q[1], q[2]) + c2(q[2], q[0]);
    let scale = (q.iter().map(|x| x[0] * x[0] + x[1] * x[1]).fold(0.0, f64::max)).max(1e-300);
    if det.abs() <= 1e-14 * scale {
        return None;
    }
    let l = [c2(q[1], q[2]) / det, c2(q[2], q[0]) / det, c2(q[0], q[1]) / det];
    if l.iter().any(|&x| x < -1e-9) {
        return None;
    }
    let l = l.map(|x| x.max(0.0));
    let s: f64 = l.iter().sum();
    Some(l.map(|x| x / s))
}

/// The angle `γ` (radians) at the geographic position `(lon, lat)` from the
/// east of frame `from` to the east of frame `to`: a direction at `θ` in
/// frame `to` lies at `θ + γ` in frame `from` ([`Frames::gamma`]).
pub fn gamma(lon: f64, lat: f64, from: u8, to: u8) -> f64 {
    if from == to {
        return 0.0;
    }
    let a = |g: u8| rotation(g).point(lon, lat).2;
    (a(from) - a(to)).to_radians()
}

/// Add `w` times the spectrum `s` (`nk` frequencies of `nth` directions,
/// directions contiguous) turned by `γ` into `out`: direction `k` of the
/// new frame takes the value at `θ_k + γ` in the frame of `s`, linear
/// between the two nearest directions, as [`crate::geom::Ring::read`].
pub fn turn_add(s: &[f32], nk: usize, nth: usize, gamma: f64, w: f64, out: &mut [f64]) {
    let dth = 2.0 * std::f64::consts::PI / nth as f64;
    let x = gamma / dth;
    let sh = x.floor();
    let mut fr = x - sh;
    if fr.abs() < 1e-12 {
        fr = 0.0;
    }
    let sh = (sh as i64).rem_euclid(nth as i64) as usize;
    for ik in 0..nk {
        let b = ik * nth;
        for k in 0..nth {
            let a = s[b + (k + sh) % nth] as f64;
            let v = if fr == 0.0 { a } else { (1.0 - fr) * a + fr * s[b + (k + sh + 1) % nth] as f64 };
            out[b + k] += w * v;
        }
    }
}

/// The source of each node of the new grid: up to three nodes of the old
/// grid and their weights (summing to one, the unused slots of weight 0).
pub struct NodeMap {
    /// Nodes of the old grid.
    pub src: Vec<[u32; 3]>,
    /// Their weights.
    pub w: Vec<[f64; 3]>,
    /// How each node takes its values.
    pub how: Vec<How>,
    /// Chord from each node to the nearest node of the old grid (0 for
    /// [`How::Same`]).
    pub chord: Vec<f64>,
}

impl NodeMap {
    /// The sources of the nodes of `new` in `old`. With `use_uniq`, the
    /// nodes at the same HEALPix pixel in both grids (both with `uniq`)
    /// are matched first; their positions must agree to a chord of 1e-9.
    pub fn build(old: &UGrid, new: &UGrid, use_uniq: bool) -> Result<NodeMap> {
        let n0 = old.len();
        ensure!(n0 > 0, "the old grid has no node");
        let tree = KdTree::new(old.xyz.clone(), None);
        // triangles around each old node
        let mut start = vec![0u32; n0 + 1];
        for t in &old.tri {
            for &v in t {
                start[v as usize + 1] += 1;
            }
        }
        for i in 0..n0 {
            start[i + 1] += start[i];
        }
        let mut fill = start[..n0].to_vec();
        let mut around = vec![0u32; start[n0] as usize];
        for (e, t) in old.tri.iter().enumerate() {
            for &v in t {
                around[fill[v as usize] as usize] = e as u32;
                fill[v as usize] += 1;
            }
        }
        let tris_of = |v: usize| &around[start[v] as usize..start[v + 1] as usize];
        let same: Option<HashMap<u64, u32>> = match (use_uniq, &old.uniq, &new.uniq) {
            (true, Some(u0), Some(_)) => Some(u0.iter().enumerate().map(|(i, &u)| (u, i as u32)).collect()),
            _ => None,
        };
        let locate = |p: [f64; 3], tris: &[u32]| -> Option<([u32; 3], [f64; 3])> {
            for &e in tris {
                let t = old.tri[e as usize];
                if let Some(l) = barycentric(p, t.map(|v| old.xyz[v as usize])) {
                    return Some((t, l));
                }
            }
            None
        };
        let rows: Vec<Result<([u32; 3], [f64; 3], How, f64)>> = (0..new.len())
            .into_par_iter()
            .map(|i| {
                let p = new.xyz[i];
                if let (Some(m), Some(u)) = (&same, &new.uniq) {
                    if let Some(&j) = m.get(&u[i]) {
                        let d = old.xyz[j as usize];
                        let c = ((p[0] - d[0]).powi(2) + (p[1] - d[1]).powi(2) + (p[2] - d[2]).powi(2)).sqrt();
                        if c > 1e-9 {
                            bail!("node {i} of the new grid and node {j} of the old grid share the pixel {} but lie {c:e} apart", u[i]);
                        }
                        return Ok(([j, 0, 0], [1.0, 0.0, 0.0], How::Same, 0.0));
                    }
                }
                let (j, chord) = tree.nearest(p).expect("non-empty tree");
                // the triangles around the nearest node, then around its neighbours
                if let Some((t, l)) = locate(p, tris_of(j)) {
                    return Ok((t, l, How::Triangle, chord));
                }
                let mut ring: Vec<u32> = tris_of(j).iter().flat_map(|&e| old.tri[e as usize]).filter(|&v| v as usize != j).collect();
                ring.sort_unstable();
                ring.dedup();
                for v in ring {
                    if let Some((t, l)) = locate(p, tris_of(v as usize)) {
                        return Ok((t, l, How::Triangle, chord));
                    }
                }
                Ok(([j as u32, 0, 0], [1.0, 0.0, 0.0], How::Nearest, chord))
            })
            .collect();
        let mut m = NodeMap { src: Vec::with_capacity(new.len()), w: Vec::with_capacity(new.len()), how: Vec::with_capacity(new.len()), chord: Vec::with_capacity(new.len()) };
        for r in rows {
            let (s, w, h, c) = r?;
            m.src.push(s);
            m.w.push(w);
            m.how.push(h);
            m.chord.push(c);
        }
        Ok(m)
    }

    /// Nodes taken each way: same pixel, triangle, nearest.
    pub fn counts(&self) -> [usize; 3] {
        let mut c = [0usize; 3];
        for h in &self.how {
            c[match h {
                How::Same => 0,
                How::Triangle => 1,
                How::Nearest => 2,
            }] += 1;
        }
        c
    }
}

/// Figures of a transfer.
#[derive(Debug, Default)]
pub struct Stats {
    /// Nodes whose spectrum is turned from at least one corner in another frame.
    pub turned: usize,
    /// Nodes where corners of the other mask were left out.
    pub mask_split: usize,
    /// Nodes with a negative `MAPSTA` (ice or dry).
    pub masked: usize,
    /// Largest relative difference between the sum of the spectrum of a node
    /// and the weighted sum of those of its corners (a check of the turn).
    pub energy_err: f64,
}

/// The restart `rs` of the old grid carried onto the new grid with the
/// sources `map`, and with it the floe diameters `icef` of IS2 (one per
/// old node) when given. `base` is the `MAPSTA` of the new grid (2 on its
/// open boundary, 1 elsewhere); `nth` the directions of the spectrum;
/// `gname` the grid name of the header.
pub fn transfer(old: &UGrid, new: &UGrid, map: &NodeMap, rs: &Restart, nth: usize, icef: Option<&[f64]>, base: &[i32], gname: &str) -> Result<(Restart, Option<Vec<f64>>, Stats)> {
    let (n0, n1, nspec) = (old.len(), new.len(), rs.nspec);
    ensure!(rs.nsea == n0, "restart of {} points for an old grid of {n0} nodes", rs.nsea);
    ensure!(nspec % nth == 0, "NSPEC {nspec} is not a multiple of {nth} directions");
    ensure!(base.len() == n1 && map.src.len() == n1, "{} MAPSTA, {} sources for {n1} nodes", base.len(), map.src.len());
    ensure!(rs.mapsta.len() == n0 && rs.mapst2.len() == n0 && rs.wlv.len() == n0 && rs.ice.len() == n0, "restart fields of other lengths than NSEA");
    if let Some(h) = icef {
        ensure!(h.len() == n0, "{} floe diameters for {n0} nodes", h.len());
    }
    let nk = nspec / nth;
    // the weights per node over the corners of the mask of the largest weight
    let wts: Vec<([u32; 3], [f64; 3], bool)> = (0..n1)
        .map(|i| {
            let (s, w) = (map.src[i], map.w[i]);
            let kmax = (0..3).max_by(|&a, &b| w[a].total_cmp(&w[b])).unwrap();
            let masked = rs.mapsta[s[kmax] as usize] < 0;
            let mut v = [0.0; 3];
            let mut split = false;
            for k in 0..3 {
                if w[k] > 0.0 {
                    if (rs.mapsta[s[k] as usize] < 0) == masked {
                        v[k] = w[k];
                    } else {
                        split = true;
                    }
                }
            }
            let t: f64 = v.iter().sum();
            let mut s2 = s;
            // the corner of the largest weight first
            s2.swap(0, kmax);
            v.swap(0, kmax);
            (s2, v.map(|x| x / t), split)
        })
        .collect();
    let mut st = Stats { mask_split: wts.iter().filter(|x| x.2).count(), ..Stats::default() };
    let mut va = vec![0f32; n1 * nspec];
    let res: Vec<(bool, f64)> = va
        .par_chunks_mut(nspec)
        .enumerate()
        .map(|(i, out)| {
            let (s, w, _) = &wts[i];
            if map.how[i] == How::Same {
                let j = s[0] as usize;
                out.copy_from_slice(&rs.va[j * nspec..(j + 1) * nspec]);
                return (false, 0.0);
            }
            let mut acc = vec![0f64; nspec];
            let (mut turned, mut esum) = (false, 0.0);
            for k in 0..3 {
                if w[k] == 0.0 {
                    continue;
                }
                let j = s[k] as usize;
                let g = gamma(old.lon[j], old.lat[j], old.frame[j], new.frame[i]);
                turned |= g != 0.0;
                let sp = &rs.va[j * nspec..(j + 1) * nspec];
                esum += w[k] * sp.iter().map(|&x| x as f64).sum::<f64>();
                turn_add(sp, nk, nth, g, w[k], &mut acc);
            }
            for (o, a) in out.iter_mut().zip(&acc) {
                *o = *a as f32;
            }
            let e: f64 = acc.iter().sum();
            let err = if esum.abs() > 0.0 { (e - esum).abs() / esum.abs() } else { e.abs() };
            (turned, err)
        })
        .collect();
    st.turned = res.iter().filter(|r| r.0).count();
    st.energy_err = res.iter().map(|r| r.1).fold(0.0, f64::max);
    let mean = |v: &[f32]| -> Vec<f32> {
        if v.is_empty() {
            return vec![];
        }
        wts.iter().map(|(s, w, _)| (0..3).map(|k| w[k] * v[s[k] as usize] as f64).sum::<f64>() as f32).collect()
    };
    let mapsta: Vec<i32> = wts.iter().zip(base).map(|((s, _, _), &b)| if rs.mapsta[s[0] as usize] < 0 { -b } else { b }).collect();
    let mapst2: Vec<i32> = wts.iter().map(|(s, _, _)| rs.mapst2[s[0] as usize]).collect();
    st.masked = mapsta.iter().filter(|&&m| m < 0).count();
    let icef_new = icef.map(|h| wts.iter().map(|(s, w, _)| (0..3).map(|k| w[k] * h[s[k] as usize]).sum::<f64>()).collect());
    let out = Restart {
        time: rs.time,
        nsea: n1,
        nspec,
        va,
        tlev: rs.tlev,
        tice: rs.tice,
        wlv: mean(&rs.wlv),
        ice: mean(&rs.ice),
        mapsta,
        mapst2,
        cold: false,
        version: rs.version.clone(),
        gname: gname.to_string(),
        flogrr: vec![],
        tother: rs.tother,
        ust: mean(&rs.ust),
        ustdir: vec![],
        asf: vec![],
        fpis: vec![],
        tail: vec![],
        map_full: None,
    };
    Ok((out, icef_new, st))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frames::{NORTH, SOUTH};
    use crate::ww3io::Time;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    #[test]
    fn turn_shifts_and_keeps_the_sum() {
        let (nk, nth) = (2, 36);
        let s: Vec<f32> = (0..nk * nth).map(|i| ((i * 7919) % 101) as f32).collect();
        let dth = 2.0 * std::f64::consts::PI / nth as f64;
        // whole bins: a shift
        let mut out = vec![0.0; nk * nth];
        turn_add(&s, nk, nth, 3.0 * dth, 1.0, &mut out);
        for ik in 0..nk {
            for k in 0..nth {
                assert_eq!(out[ik * nth + k], s[ik * nth + (k + 3) % nth] as f64);
            }
        }
        let mut out = vec![0.0; nk * nth];
        turn_add(&s, nk, nth, -2.0 * dth, 1.0, &mut out);
        assert_eq!(out[0], s[nth - 2] as f64);
        // half a bin: the mean of two; any angle keeps the sum per frequency
        let mut out = vec![0.0; nk * nth];
        turn_add(&s, nk, nth, 0.5 * dth, 1.0, &mut out);
        assert!((out[5] - 0.5 * (s[5] as f64 + s[6] as f64)).abs() < 1e-12);
        for g in [0.123, -2.7, 4.0, 1e-13] {
            let mut out = vec![0.0; nk * nth];
            turn_add(&s, nk, nth, g, 0.25, &mut out);
            for ik in 0..nk {
                let a: f64 = out[ik * nth..(ik + 1) * nth].iter().sum();
                let b: f64 = s[ik * nth..(ik + 1) * nth].iter().map(|&x| x as f64).sum();
                assert!((a - 0.25 * b).abs() < 1e-9 * b, "{g}: {a} against {}", 0.25 * b);
            }
        }
    }

    #[test]
    fn barycentric_is_exact_in_the_gnomonic_plane() {
        let mut r = Lcg(7);
        let c = [0.3, -0.8, 0.5];
        for _ in 0..200 {
            let (lo, la) = (360.0 * r.next() - 180.0, 170.0 * r.next() - 85.0);
            let p = unit(lo, la);
            let v = [0, 1, 2].map(|_| unit(lo + 0.4 * (r.next() - 0.5), la + 0.4 * (r.next() - 0.5)));
            let inside = barycentric(p, v);
            // a value linear in the gnomonic plane about p: c . v / (v . p)
            if let Some(l) = inside {
                let g: f64 = (0..3).map(|k| l[k] * dot(c, v[k]) / dot(v[k], p)).sum();
                assert!((g - dot(c, p)).abs() < 1e-10, "{g} against {}", dot(c, p));
                assert!((l.iter().sum::<f64>() - 1.0).abs() < 1e-12);
            }
            // the centroid of the triangle is always inside
            let m = normalize([0, 1, 2].iter().fold([0.0; 3], |a, &k| [a[0] + v[k][0], a[1] + v[k][1], a[2] + v[k][2]]));
            assert!(barycentric(m, v).is_some());
            // a corner: weight 1 there
            let l = barycentric(v[1], v).expect("corner");
            assert!((l[1] - 1.0).abs() < 1e-9);
        }
        // far outside
        assert!(barycentric(unit(10.0, 10.0), [unit(0.0, 0.0), unit(1.0, 0.0), unit(0.0, 1.0)]).is_none());
    }

    #[test]
    fn gamma_agrees_with_the_frames() {
        let lon = vec![10.0, -150.0, 30.0, 100.0];
        let lat = vec![46.0, 44.5, -45.5, -60.0];
        let (fr, _, _) = Frames::make(&lon, &lat, 45.0);
        for q in 0..lon.len() {
            for f in [GEO, NORTH, SOUTH] {
                assert!((gamma(lon[q], lat[q], fr.frame[q], f) - fr.gamma(q, f)).abs() < 1e-15);
            }
        }
    }

    /// A lattice of `nx` x `ny` points of spacing `d` degrees from (lon0,
    /// lat0), two triangles per cell.
    fn lattice(lon0: f64, lat0: f64, d: f64, nx: usize, ny: usize, split: f64) -> UGrid {
        let (mut lon, mut lat) = (vec![], vec![]);
        for j in 0..ny {
            for i in 0..nx {
                lon.push(lon0 + d * i as f64);
                lat.push(lat0 + d * j as f64);
            }
        }
        let mut tri = vec![];
        for j in 0..ny - 1 {
            for i in 0..nx - 1 {
                let a = (j * nx + i) as u32;
                tri.push([a, a + 1, a + nx as u32 + 1]);
                tri.push([a, a + nx as u32 + 1, a + nx as u32]);
            }
        }
        let (fr, _, _) = Frames::make(&lon, &lat, split);
        let uniq = Some((0..lon.len() as u64).map(|i| 1000 + i).collect());
        UGrid::from_parts(lon, lat, fr.frame, tri, uniq).unwrap()
    }

    #[test]
    fn node_map_same_triangle_nearest() {
        let old = lattice(0.0, 40.0, 0.5, 9, 9, 45.0);
        // the old grid onto itself: the same pixels, or (without uniq)
        // a weight 1 at the node itself
        let m = NodeMap::build(&old, &old, true).unwrap();
        assert_eq!(m.counts(), [81, 0, 0]);
        let m = NodeMap::build(&old, &old, false).unwrap();
        assert_eq!(m.counts(), [0, 81, 0]);
        for i in 0..81 {
            let k = (0..3).find(|&k| m.src[i][k] as usize == i).expect("the node among its corners");
            assert!((m.w[i][k] - 1.0).abs() < 1e-9);
        }
        // points between the nodes, and outside the lattice
        let lon = vec![0.2, 1.9, 3.3, -1.0, 2.0];
        let lat = vec![40.1, 42.7, 43.9, 41.0, 46.0];
        let frame = vec![GEO; 5];
        let new = UGrid::from_parts(lon, lat, frame, vec![], None).unwrap();
        let m = NodeMap::build(&old, &new, true).unwrap();
        assert_eq!(m.how, vec![How::Triangle, How::Triangle, How::Triangle, How::Nearest, How::Nearest]);
        // the barycentric weights reproduce the position (to the gnomonic error)
        for i in 0..3 {
            let mut p = [0.0; 3];
            for k in 0..3 {
                let v = old.xyz[m.src[i][k] as usize];
                for c in 0..3 {
                    p[c] += m.w[i][k] * v[c];
                }
            }
            let q = normalize(p);
            assert!(dot(q, new.xyz[i]) > 1.0 - 1e-9);
        }
    }

    fn restart(n: usize, nspec: usize, va: Vec<f32>, mapsta: Vec<i32>) -> Restart {
        let mut r = Restart::calm(n, nspec);
        r.va = va;
        r.mapsta = mapsta;
        r.cold = false;
        r.time = Time(20190129, 0);
        r.wlv = (0..n).map(|i| i as f32).collect();
        r.ice = vec![0.5; n];
        r.ust = vec![0.3; n];
        r
    }

    #[test]
    fn transfer_turns_into_the_new_frames() {
        // old nodes on both sides of 45 N; new nodes at the same places in
        // the frame of the other side, so that every spectrum is turned
        let old = lattice(20.0, 44.0, 0.5, 5, 5, 45.0);
        let (nk, nth) = (1, 72);
        let dth = 2.0 * std::f64::consts::PI / nth as f64;
        let theta0: f64 = 1.1; // geographic direction of the waves (radians from east)
        // spectrum of each old node: narrow around theta0 in its own frame
        let n0 = old.len();
        let mut va = vec![0f32; n0 * nk * nth];
        for j in 0..n0 {
            let a = rotation(old.frame[j]).point(old.lon[j], old.lat[j]).2.to_radians();
            for k in 0..nth {
                let d = (k as f64 * dth - (theta0 + a)).sin().atan2((k as f64 * dth - (theta0 + a)).cos());
                va[j * nth + k] = (-d * d / (2.0 * 0.15f64.powi(2))).exp() as f32;
            }
        }
        let rs = restart(n0, nk * nth, va, vec![1; n0]);
        // new grid: the old positions, frames forced to the other side
        let frame: Vec<u8> = old.frame.iter().map(|&f| if f == GEO { NORTH } else { GEO }).collect();
        let new = UGrid::from_parts(old.lon.clone(), old.lat.clone(), frame, vec![], None).unwrap();
        let m = NodeMap::build(&old, &new, false).unwrap();
        let (out, icef, st) = transfer(&old, &new, &m, &rs, nth, Some(&vec![2.0; n0]), &vec![1; n0], "test").unwrap();
        assert_eq!(st.turned, n0);
        assert!(st.energy_err < 1e-6, "{}", st.energy_err);
        assert_eq!(icef.unwrap(), vec![2.0; n0]);
        for i in 0..n0 {
            // mean direction of the new spectrum, back to geographic
            let (mut c, mut s) = (0.0, 0.0);
            for k in 0..nth {
                let v = out.va[i * nth + k] as f64;
                c += v * (k as f64 * dth).cos();
                s += v * (k as f64 * dth).sin();
            }
            let a = rotation(new.frame[i]).point(new.lon[i], new.lat[i]).2.to_radians();
            let g = s.atan2(c) - a;
            let e = (g - theta0).sin().atan2((g - theta0).cos());
            assert!(e.abs() < 0.2f64.to_radians(), "node {i}: geographic direction off by {} deg", e.to_degrees());
        }
        assert!((out.wlv[7] - 7.0).abs() < 1e-5);
    }

    #[test]
    fn transfer_keeps_masks_apart() {
        let old = lattice(0.0, 0.0, 1.0, 4, 4, 45.0);
        let (nth, n0) = (4, 16);
        let mut va = vec![1f32; n0 * nth];
        let mut mapsta = vec![1; n0];
        // node 5, at (1, 1), under ice, with a zero spectrum
        mapsta[5] = -1;
        va[5 * nth..6 * nth].iter_mut().for_each(|x| *x = 0.0);
        let mut rs = restart(n0, nth, va, mapsta);
        rs.mapst2[5] = 1;
        // a new node near node 5, one in a cell away from it
        let new = UGrid::from_parts(vec![1.1, 2.5], vec![0.95, 2.4], vec![GEO; 2], vec![], None).unwrap();
        let m = NodeMap::build(&old, &new, false).unwrap();
        let (out, _, st) = transfer(&old, &new, &m, &rs, nth, None, &[1, 1], "test").unwrap();
        assert_eq!(st.mask_split, 1);
        // near node 5: masked, from the masked corner alone
        assert_eq!((out.mapsta[0], out.mapst2[0]), (-1, 1));
        assert!(out.va[..nth].iter().all(|&x| x == 0.0));
        // away from it: active (spectrum 1)
        assert_eq!(out.mapsta[1], 1);
        assert!(out.va[nth..].iter().all(|&x| (x - 1.0).abs() < 1e-6));
    }
}

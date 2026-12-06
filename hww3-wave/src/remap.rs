//! The forcing of an unstructured grid taken from the forcing files of the
//! grids of a `ww3_multi` run, written at their sea points (the
//! `forcing_long` files of the IRI run: IRIGLOB-7M, ARC-15KM, ANTARC-15KM).
//! Each node takes the field of the grid that owns its place, interpolated
//! bilinearly in that grid (`hww3-pre remap`).
//!
//! Ownership, as in `scripts/cal_obs_iri.py`:
//! - a polar grid (every grid after the first) owns its active sea points
//!   (`MAPSTA` = 1, not its boundary points);
//! - the regular grid (the first) owns its active sea points that no active
//!   point of a polar grid covers, a point being covered when it lies within
//!   the spacing of that polar grid there;
//! - the spacing of a grid at a point is the mean chord to its four
//!   neighbours along the rows and columns.
//!
//! A node belongs to:
//! 1. the first polar grid whose nearest owned point lies within the spacing
//!    there;
//! 2. otherwise the regular grid, if its nearest owned point lies within the
//!    spacing there;
//! 3. otherwise (a coast where the IRI grids have land) the grid of the
//!    nearest owned point of all.
//!
//! The value at a node is the bilinear interpolation in the cell of the
//! owner that contains it, solved in the gnomonic projection about the
//! node. Only the corners that are sea points of that grid count, their
//! weights summed to one. When no corner is a sea point, or no cell
//! contains the node, the node takes the value of the nearest owned point.

use anyhow::{ensure, Context, Result};
use std::path::Path;

/// Unit vector of a point given in degrees.
pub fn unit(lon: f64, lat: f64) -> [f64; 3] {
    let (lo, la) = (lon.to_radians(), lat.to_radians());
    [la.cos() * lo.cos(), la.cos() * lo.sin(), la.sin()]
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn norm(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

/// A kd-tree of points in three dimensions (the unit vectors of a grid),
/// stored as a permutation of the points: the median of each slice along the
/// axis of its depth sits in its middle.
pub struct KdTree {
    pts: Vec<[f64; 3]>,
    idx: Vec<u32>,
}

impl KdTree {
    /// The tree of `pts`; `None` entries of `keep` are left out.
    pub fn new(pts: Vec<[f64; 3]>, keep: Option<&[bool]>) -> KdTree {
        let mut idx: Vec<u32> = (0..pts.len() as u32).filter(|&i| keep.map_or(true, |k| k[i as usize])).collect();
        fn build(pts: &[[f64; 3]], idx: &mut [u32], depth: usize) {
            if idx.len() <= 1 {
                return;
            }
            let ax = depth % 3;
            let mid = idx.len() / 2;
            idx.select_nth_unstable_by(mid, |&a, &b| pts[a as usize][ax].total_cmp(&pts[b as usize][ax]));
            let (lo, hi) = idx.split_at_mut(mid);
            build(pts, lo, depth + 1);
            build(pts, &mut hi[1..], depth + 1);
        }
        build(&pts, &mut idx, 0);
        KdTree { pts, idx }
    }

    /// Points in the tree.
    pub fn len(&self) -> usize {
        self.idx.len()
    }

    /// Whether the tree holds no point.
    pub fn is_empty(&self) -> bool {
        self.idx.is_empty()
    }

    /// The nearest point of `p` and its chord, or `None` for an empty tree.
    pub fn nearest(&self, p: [f64; 3]) -> Option<(usize, f64)> {
        if self.idx.is_empty() {
            return None;
        }
        let mut best = (u32::MAX, f64::INFINITY);
        self.search(p, 0, self.idx.len(), 0, &mut best);
        Some((best.0 as usize, best.1.sqrt()))
    }

    fn search(&self, p: [f64; 3], lo: usize, hi: usize, depth: usize, best: &mut (u32, f64)) {
        if lo >= hi {
            return;
        }
        let mid = lo + (hi - lo) / 2;
        let i = self.idx[mid];
        let q = self.pts[i as usize];
        let d = sub(p, q);
        let d2 = dot(d, d);
        if d2 < best.1 {
            *best = (i, d2);
        }
        let diff = d[depth % 3];
        let (first, second) = if diff < 0.0 { ((lo, mid), (mid + 1, hi)) } else { ((mid + 1, hi), (lo, mid)) };
        self.search(p, first.0, first.1, depth + 1, best);
        if diff * diff < best.1 {
            self.search(p, second.0, second.1, depth + 1, best);
        }
    }
}

/// One source grid: a structured grid of the `ww3_multi` run (a grid
/// directory of the UQ scheme: `raw/uq_grid.txt`, `raw/uq_lon.f64`,
/// `raw/uq_lat.f64`, `raw/uq_mapsta.u8`, `raw/sea_ij.u32`).
pub struct SrcGrid {
    /// Name of the grid.
    pub name: String,
    /// Points along a row.
    pub nx: usize,
    /// Rows.
    pub ny: usize,
    /// Closed in longitude.
    pub closed: bool,
    /// Unit vector of each point `iy nx + ix` of the whole grid.
    pub xyz: Vec<[f64; 3]>,
    /// Sea point at each point of the whole grid (`u32::MAX` off the sea).
    pub gsea: Vec<u32>,
    /// Point of the whole grid of each sea point (the order of the forcing files).
    pub sea: Vec<u32>,
    /// `MAPSTA` of each sea point.
    pub mapsta: Vec<u8>,
    /// Spacing of the grid at each sea point (chord on the unit sphere).
    pub spacing: Vec<f64>,
}

fn read_f64s(p: &Path) -> Result<Vec<f64>> {
    let b = std::fs::read(p).with_context(|| format!("read {}", p.display()))?;
    Ok(b.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect())
}

fn read_u32s(p: &Path) -> Result<Vec<u32>> {
    let b = std::fs::read(p).with_context(|| format!("read {}", p.display()))?;
    Ok(b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
}

impl SrcGrid {
    /// Read a grid directory of the UQ scheme.
    pub fn read(dir: &Path) -> Result<SrcGrid> {
        let raw = dir.join("raw");
        let head = std::fs::read_to_string(raw.join("uq_grid.txt")).with_context(|| format!("{}: not a grid directory of the UQ scheme", dir.display()))?;
        let w: Vec<&str> = head.split_whitespace().collect();
        ensure!(w.len() >= 4, "{}/raw/uq_grid.txt: {head:?}", dir.display());
        let (nx, ny): (usize, usize) = (w[0].parse()?, w[1].parse()?);
        let closed = w[2] == "1";
        let name = w.get(4).map(|s| s.to_string()).unwrap_or_else(|| dir.display().to_string());
        let lon = read_f64s(&raw.join("uq_lon.f64"))?;
        let lat = read_f64s(&raw.join("uq_lat.f64"))?;
        let mapsta = std::fs::read(raw.join("uq_mapsta.u8"))?;
        let sea = read_u32s(&raw.join("sea_ij.u32"))?;
        SrcGrid::from_parts(&name, nx, ny, closed, &lon, &lat, &mapsta, sea)
    }

    /// A grid from its arrays on the whole grid (`iy nx + ix`) and its sea points.
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(name: &str, nx: usize, ny: usize, closed: bool, lon: &[f64], lat: &[f64], mapsta_all: &[u8], sea: Vec<u32>) -> Result<SrcGrid> {
        let n = nx * ny;
        ensure!(lon.len() == n && lat.len() == n && mapsta_all.len() == n, "{name}: arrays of {} {} {} values for {nx} x {ny}", lon.len(), lat.len(), mapsta_all.len());
        let xyz: Vec<[f64; 3]> = lon.iter().zip(lat).map(|(&x, &y)| unit(x, y)).collect();
        let mut gsea = vec![u32::MAX; n];
        for (i, &k) in sea.iter().enumerate() {
            ensure!((k as usize) < n, "{name}: sea point {i} at {k} off the grid");
            gsea[k as usize] = i as u32;
        }
        let mapsta: Vec<u8> = sea.iter().map(|&k| mapsta_all[k as usize]).collect();
        let mut g = SrcGrid { name: name.to_string(), nx, ny, closed, xyz, gsea, sea, mapsta, spacing: vec![] };
        g.spacing = (0..g.sea.len())
            .map(|i| {
                let k = g.sea[i] as usize;
                let (ix, iy) = (k % nx, k / nx);
                let p = g.xyz[k];
                let mut s = 0.0;
                let mut m = 0;
                for (dx, dy) in [(-1i64, 0i64), (1, 0), (0, -1), (0, 1)] {
                    if let Some(q) = g.point(ix as i64 + dx, iy as i64 + dy) {
                        s += norm(sub(p, g.xyz[q]));
                        m += 1;
                    }
                }
                if m > 0 {
                    s / m as f64
                } else {
                    0.0
                }
            })
            .collect();
        Ok(g)
    }

    /// Point of the whole grid at `(ix, iy)`, wrapped in longitude on a
    /// closed grid, or `None` off the grid.
    pub fn point(&self, ix: i64, iy: i64) -> Option<usize> {
        if iy < 0 || iy >= self.ny as i64 {
            return None;
        }
        let ix = if self.closed {
            ix.rem_euclid(self.nx as i64)
        } else if ix < 0 || ix >= self.nx as i64 {
            return None;
        } else {
            ix
        };
        Some(iy as usize * self.nx + ix as usize)
    }

    /// Bilinear weights of `p` in the cell of the grid that contains it,
    /// from the point of the whole grid nearest to it: up to four sea
    /// points and their weights (summing to one), or `None` when no cell
    /// contains `p` or no corner of its cell is a sea point.
    pub fn bilinear(&self, p: [f64; 3], near: usize) -> Option<([u32; 4], [f64; 4])> {
        // the gnomonic projection about p
        let a = if p[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
        let e1 = {
            let c = cross(a, p);
            let l = norm(c);
            [c[0] / l, c[1] / l, c[2] / l]
        };
        let e2 = cross(p, e1);
        let proj = |q: [f64; 3]| -> Option<[f64; 2]> {
            let d = dot(q, p);
            if d <= 0.0 {
                return None;
            }
            Some([dot(q, e1) / d, dot(q, e2) / d])
        };
        let (i0, j0) = ((near % self.nx) as i64, (near / self.nx) as i64);
        for (ci, cj) in [(i0 - 1, j0 - 1), (i0, j0 - 1), (i0 - 1, j0), (i0, j0)] {
            let ks = match (self.point(ci, cj), self.point(ci + 1, cj), self.point(ci, cj + 1), self.point(ci + 1, cj + 1)) {
                (Some(a), Some(b), Some(c), Some(d)) => [a, b, c, d],
                _ => continue,
            };
            let mut c = [[0.0; 2]; 4];
            let mut ok = true;
            for (m, &k) in ks.iter().enumerate() {
                match proj(self.xyz[k]) {
                    Some(v) => c[m] = v,
                    None => ok = false,
                }
            }
            if !ok {
                continue;
            }
            // solve c00 + s a + t b + s t e = 0 for (s, t)
            let av = [c[1][0] - c[0][0], c[1][1] - c[0][1]];
            let bv = [c[2][0] - c[0][0], c[2][1] - c[0][1]];
            let ev = [c[3][0] - c[2][0] - c[1][0] + c[0][0], c[3][1] - c[2][1] - c[1][1] + c[0][1]];
            let (mut s, mut t) = (0.5, 0.5);
            let mut conv = false;
            for _ in 0..30 {
                let f = [c[0][0] + s * av[0] + t * bv[0] + s * t * ev[0], c[0][1] + s * av[1] + t * bv[1] + s * t * ev[1]];
                let j = [[av[0] + t * ev[0], bv[0] + s * ev[0]], [av[1] + t * ev[1], bv[1] + s * ev[1]]];
                let det = j[0][0] * j[1][1] - j[0][1] * j[1][0];
                if det.abs() < 1e-300 {
                    break;
                }
                let ds = (f[0] * j[1][1] - f[1] * j[0][1]) / det;
                let dt = (j[0][0] * f[1] - j[1][0] * f[0]) / det;
                s -= ds;
                t -= dt;
                if ds.abs() < 1e-13 && dt.abs() < 1e-13 {
                    conv = true;
                    break;
                }
            }
            let eps = 1e-9;
            if !conv || s < -eps || s > 1.0 + eps || t < -eps || t > 1.0 + eps {
                continue;
            }
            let (s, t) = (s.clamp(0.0, 1.0), t.clamp(0.0, 1.0));
            let w = [(1.0 - s) * (1.0 - t), s * (1.0 - t), (1.0 - s) * t, s * t];
            let mut idx = [0u32; 4];
            let mut wt = [0.0f64; 4];
            let mut sum = 0.0;
            for m in 0..4 {
                let is = self.gsea[ks[m]];
                if is != u32::MAX {
                    idx[m] = is;
                    wt[m] = w[m];
                    sum += w[m];
                }
            }
            if sum <= 1e-12 {
                return None;
            }
            for v in wt.iter_mut() {
                *v /= sum;
            }
            return Some((idx, wt));
        }
        None
    }
}

/// How a node took its value.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum How {
    /// Bilinear in the cell of its owner.
    Bilinear = 0,
    /// The nearest owned point of its owner (no sea corner, or no cell).
    Nearest = 1,
}

/// The remapping of the fields of the source grids onto the nodes.
pub struct Remap {
    /// Owner of each node (index of the source grid).
    pub owner: Vec<u8>,
    /// Whether the owner was the grid of the nearest owned point of all
    /// (rule 3: no grid within its spacing).
    pub far: Vec<bool>,
    /// How each node took its value.
    pub how: Vec<How>,
    /// Sea points of the owner and their weights.
    pub idx: Vec<[u32; 4]>,
    /// Weights of those sea points.
    pub w: Vec<[f32; 4]>,
    /// Chord from each node to the nearest owned point of its owner, in
    /// units of the spacing of the owner there.
    pub dist: Vec<f64>,
    /// Active sea points of the regular grid covered by a polar grid.
    pub covered: usize,
    /// Owned sea points of each grid.
    pub owned: Vec<Vec<bool>>,
}

impl Remap {
    /// The remapping onto the nodes `nodes` (unit vectors) from `grids`, the
    /// regular grid first.
    pub fn build(grids: &[SrcGrid], nodes: &[[f64; 3]]) -> Remap {
        use rayon::prelude::*;
        assert!(!grids.is_empty());
        // owned points of each grid
        let mut owned: Vec<Vec<bool>> = grids.iter().map(|g| g.mapsta.iter().map(|&m| m == 1).collect()).collect();
        let sea_xyz = |g: &SrcGrid| -> Vec<[f64; 3]> { g.sea.iter().map(|&k| g.xyz[k as usize]).collect() };
        let polar_trees: Vec<KdTree> = grids[1..].iter().zip(&owned[1..]).map(|(g, o)| KdTree::new(sea_xyz(g), Some(o))).collect();
        let reg = &grids[0];
        let reg_xyz = sea_xyz(reg);
        let cov: Vec<bool> = reg_xyz
            .par_iter()
            .map(|&p| {
                polar_trees.iter().zip(&grids[1..]).any(|(t, g)| match t.nearest(p) {
                    Some((j, d)) => d <= g.spacing[j],
                    None => false,
                })
            })
            .collect();
        let covered = cov.iter().zip(&owned[0]).filter(|(c, o)| **c && **o).count();
        for (o, c) in owned[0].iter_mut().zip(&cov) {
            *o &= !c;
        }
        let reg_tree = KdTree::new(reg_xyz, Some(&owned[0]));
        let mut trees = vec![reg_tree];
        trees.extend(polar_trees);
        // the whole grids, for the cells
        let whole: Vec<KdTree> = grids.iter().map(|g| KdTree::new(g.xyz.clone(), None)).collect();
        let res: Vec<(u8, bool, How, [u32; 4], [f32; 4], f64)> = nodes
            .par_iter()
            .map(|&p| {
                let near: Vec<Option<(usize, f64)>> = trees.iter().map(|t| t.nearest(p)).collect();
                let within = |gi: usize| near[gi].is_some_and(|(j, d)| d <= grids[gi].spacing[j]);
                let (owner, far) = if let Some(gi) = (1..grids.len()).find(|&gi| within(gi)) {
                    (gi, false)
                } else if within(0) {
                    (0, false)
                } else {
                    let gi = (0..grids.len()).filter(|&gi| near[gi].is_some()).min_by(|&a, &b| near[a].unwrap().1.total_cmp(&near[b].unwrap().1)).unwrap();
                    (gi, true)
                };
                let (j, d) = near[owner].unwrap();
                let g = &grids[owner];
                let dist = d / g.spacing[j].max(1e-300);
                let k = whole[owner].nearest(p).unwrap().0;
                match g.bilinear(p, k) {
                    Some((idx, w)) => (owner as u8, far, How::Bilinear, idx, w.map(|v| v as f32), dist),
                    None => (owner as u8, far, How::Nearest, [j as u32, 0, 0, 0], [1.0, 0.0, 0.0, 0.0], dist),
                }
            })
            .collect();
        let mut r = Remap { owner: vec![], far: vec![], how: vec![], idx: vec![], w: vec![], dist: vec![], covered, owned };
        for (o, f, h, i, w, d) in res {
            r.owner.push(o);
            r.far.push(f);
            r.how.push(h);
            r.idx.push(i);
            r.w.push(w);
            r.dist.push(d);
        }
        r
    }

    /// One component on the nodes from that component at the sea points of
    /// each source grid (`None`: zero where that grid owns).
    pub fn apply(&self, src: &[Option<&[f32]>]) -> Vec<f32> {
        use rayon::prelude::*;
        (0..self.owner.len())
            .into_par_iter()
            .map(|i| match src[self.owner[i] as usize] {
                Some(f) => {
                    let (idx, w) = (&self.idx[i], &self.w[i]);
                    let mut v = 0.0f64;
                    for m in 0..4 {
                        if w[m] != 0.0 {
                            v += w[m] as f64 * f[idx[m] as usize] as f64;
                        }
                    }
                    v as f32
                }
                None => 0.0,
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
        fn point(&mut self) -> [f64; 3] {
            let z = 2.0 * self.next() - 1.0;
            let ph = 2.0 * std::f64::consts::PI * self.next();
            let r = (1.0 - z * z).sqrt();
            [r * ph.cos(), r * ph.sin(), z]
        }
    }

    #[test]
    fn kdtree_matches_brute_force() {
        let mut r = Lcg(7);
        let pts: Vec<[f64; 3]> = (0..5000).map(|_| r.point()).collect();
        let keep: Vec<bool> = (0..pts.len()).map(|i| i % 3 != 0).collect();
        let t = KdTree::new(pts.clone(), Some(&keep));
        assert_eq!(t.len(), keep.iter().filter(|&&k| k).count());
        for _ in 0..500 {
            let p = r.point();
            let (j, d) = t.nearest(p).unwrap();
            let (bj, bd) = pts
                .iter()
                .enumerate()
                .filter(|(i, _)| keep[*i])
                .map(|(i, q)| (i, norm(sub(p, *q))))
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .unwrap();
            assert_eq!(j, bj);
            assert!((d - bd).abs() < 1e-15);
        }
    }

    /// A regular grid closed in longitude, `dx` degrees, latitudes `lat0`
    /// to `lat0 + (ny - 1) dx`, all sea (MAPSTA 1) but for `land`.
    fn rect(name: &str, dx: f64, lat0: f64, ny: usize, land: &dyn Fn(f64, f64) -> bool) -> SrcGrid {
        let nx = (360.0 / dx).round() as usize;
        let (mut lon, mut lat, mut m) = (vec![], vec![], vec![]);
        for iy in 0..ny {
            for ix in 0..nx {
                let (x, y) = (ix as f64 * dx, lat0 + iy as f64 * dx);
                lon.push(x);
                lat.push(y);
                m.push(if land(x, y) { 0 } else { 1 });
            }
        }
        let sea: Vec<u32> = (0..nx * ny).filter(|&k| m[k] != 0).map(|k| k as u32).collect();
        SrcGrid::from_parts(name, nx, ny, true, &lon, &lat, &m, sea).unwrap()
    }

    /// A grid in rotated coordinates (the north pole moved to the rotated
    /// point (0, 0)), not closed, rotated longitudes and latitudes within
    /// `half` degrees of (0, 0) at `d` degrees: a polar cap, as a curvilinear grid.
    fn polar(d: f64, half: f64) -> SrcGrid {
        let n = (2.0 * half / d).round() as usize + 1;
        let (mut lon, mut lat) = (vec![], vec![]);
        for iy in 0..n {
            for ix in 0..n {
                let (xr, yr) = (-half + ix as f64 * d, -half + iy as f64 * d);
                // rotated unit vector, back to geographic: (x, y, z)_geo = (-zr, yr, xr)
                let v = unit(xr, yr);
                let g = [-v[2], v[1], v[0]];
                lat.push(g[2].clamp(-1.0, 1.0).asin().to_degrees());
                lon.push(g[1].atan2(g[0]).to_degrees());
            }
        }
        let m = vec![1u8; n * n];
        let sea: Vec<u32> = (0..(n * n) as u32).collect();
        SrcGrid::from_parts("polar", n, n, false, &lon, &lat, &m, sea).unwrap()
    }

    fn field(g: &SrcGrid, f: &dyn Fn([f64; 3]) -> f64) -> Vec<f32> {
        g.sea.iter().map(|&k| f(g.xyz[k as usize]) as f32).collect()
    }

    #[test]
    fn bilinear_exact_at_points_and_close_between() {
        let g = rect("reg", 1.0, -60.0, 121, &|_, _| false);
        let r = Remap::build(std::slice::from_ref(&g), &g.sea.iter().map(|&k| g.xyz[k as usize]).collect::<Vec<_>>());
        let f = |p: [f64; 3]| 3.0 + p[0] + 2.0 * p[1] - p[2];
        let src = field(&g, &f);
        let out = r.apply(&[Some(&src)]);
        for (a, b) in out.iter().zip(&src) {
            assert!((a - b).abs() <= 1e-6 * b.abs().max(1.0), "{a} {b}");
        }
        assert!(r.how.iter().all(|&h| h == How::Bilinear));
        // random nodes within the grid: second-order error of 1-degree cells
        let mut l = Lcg(3);
        let nodes: Vec<[f64; 3]> = (0..2000).map(|_| l.point()).filter(|p| p[2].abs() < 0.85).collect();
        let r = Remap::build(std::slice::from_ref(&g), &nodes);
        let out = r.apply(&[Some(&src)]);
        let worst = nodes.iter().zip(&out).map(|(p, &v)| (v as f64 - f(*p)).abs()).fold(0.0, f64::max);
        assert!(worst < 2e-4, "worst {worst}");
        assert!(r.how.iter().all(|&h| h == How::Bilinear));
    }

    #[test]
    fn ownership_and_land() {
        // regular grid from 40 S to 40 N at 1 degree, land east of 100 E north of 20 N;
        // a polar cap of rotated coordinates within 50 degrees of the north pole at 1
        // degree (down to 40 N at the middle of its sides, 24 N at its corners), land
        // within 5 degrees of 10 E 70 N
        let land = |x: f64, y: f64| x > 100.0 && y > 20.0;
        let reg = rect("reg", 1.0, -40.0, 81, &land);
        let mut pol = polar(1.0, 50.0);
        let c = unit(10.0, 70.0);
        for (i, &k) in pol.sea.iter().enumerate() {
            if norm(sub(pol.xyz[k as usize], c)) < 5f64.to_radians() {
                pol.mapsta[i] = 0;
            }
        }
        // land points of the polar grid are not sea points: rebuild with them removed
        let keep: Vec<usize> = (0..pol.sea.len()).filter(|&i| pol.mapsta[i] == 1).collect();
        let lon: Vec<f64> = pol.xyz.iter().map(|v| v[1].atan2(v[0]).to_degrees()).collect();
        let lat: Vec<f64> = pol.xyz.iter().map(|v| v[2].clamp(-1.0, 1.0).asin().to_degrees()).collect();
        let mut mall = vec![0u8; pol.nx * pol.ny];
        for &i in &keep {
            mall[pol.sea[i] as usize] = 1;
        }
        let sea: Vec<u32> = keep.iter().map(|&i| pol.sea[i]).collect();
        let pol = SrcGrid::from_parts("polar", pol.nx, pol.ny, false, &lon, &lat, &mall, sea).unwrap();
        let grids = [reg, pol];
        let nodes = [unit(0.0, 0.0), unit(30.0, 80.0), unit(-170.0, 62.0), unit(10.0, 70.0), unit(150.0, 25.0)];
        let r = Remap::build(&grids, &nodes);
        assert!(r.covered > 0);
        // the equator: regular; 80 N and 62 N: polar
        assert_eq!(r.owner[..3], [0, 1, 1]);
        assert!(!r.far[0] && !r.far[1] && !r.far[2]);
        // inside the polar land: no grid within its spacing, the nearest owned point
        // (polar, 5 degrees away) and its value
        assert!(r.far[3]);
        assert_eq!(r.owner[3], 1);
        assert_eq!(r.how[3], How::Nearest);
        assert!(r.dist[3] > 4.0);
        // land of the regular grid at 150 E 25 N, 1.7 degrees outside the polar
        // cap (rotated latitude 51.7): no grid within its spacing
        assert!(r.far[4]);
        assert!(r.dist[4] > 1.5);
        // a zero field where a grid has none
        let src0 = vec![1.0f32; grids[0].sea.len()];
        let out = r.apply(&[Some(&src0), None]);
        assert_eq!(out[0], 1.0);
        assert_eq!(out[1], 0.0);
    }
}

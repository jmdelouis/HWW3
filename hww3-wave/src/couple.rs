//! The coupling of WW3's structured grids by `ww3_multi` (WW3 7.14, the IRI
//! configuration: the regular grid IRIGLOB-7M of rank 1 and the polar grids
//! ARC-15KM and ANTARC-15KM of ranks 2 and 3): the static tables of the two
//! exchanges, built on the host, and CPU transcriptions of the exchanges
//! that the GPU kernels of [`crate::prop_uq`] are checked against.
//!
//! **Down (boundary data, `WMGLOW`, `WMIOBS`, `WMIOBG`, `W3UBPT`).** Each
//! active boundary point of a polar grid (`|MAPSTA| = 2`, in WW3's order of
//! the sea points) takes the bilinear interpolation of the regular grid at
//! its position (`W3GRMP` on a regular grid closed in longitude, the
//! position in single precision). The point is refused (WW3's error 1020)
//! unless each corner is a sea point (`|MAPSTA| >= 1`) or has a weight below
//! 0.05; the corners kept are the sea points of weight above 0.05, with
//! their weights renormalised to sum 1 ([`BoundaryTable`]). At the end of
//! each interval of the regular grid, `BBPIN / CG = sum_k w_k VA_1 / CG_1`
//! at the corners ([`stage_boundary`]: WW3 stages `VA SIG / CG_1` and
//! converts back with `CG_J / SIG`), `BBPI0` taking the previous `BBPIN`.
//!
//! **Up (feedback, `SCRIP_WRAPPER`, `WMGHGH`, `WMIOHS`, `WMIOHG`).** SCRIP's
//! first-order conservative links from the cells of a polar grid to those of
//! the regular grid (the `rmp_src_to_dst_conserv_SSS_DDD.nc` files of
//! `ww3_multi`, [`ScripLinks`]) are kept where `1e-3 < dst_frac < 1.001`
//! and `0 <= w <= 1 + 1e-7`; per regular cell, the links count the land
//! (`NRL`: `MAPSTA = 0`, `MAPST2 = 0`), the other points of `MAPSTA = 0`
//! (excluded, with land in `NR0`), the sea points (`NR1`, `|MAPSTA| = 1`)
//! and the boundary points (`NR2`, `|MAPSTA| = 2`) of the polar grid, and
//! only the sea links are kept, their weights renormalised. A sea point of
//! the regular grid (`|MAPSTA| = 1`) that is not a bilinear corner of a
//! boundary point of a polar grid receives the spectra of a polar grid
//! where `NR1 > 0`, `NR2 = 0` and `NRL <= (NR0 + NR1 + NR2) / 2` (integer
//! division); where the land test fails for a grid and no grid is good, it
//! becomes inferred land (`MAPST2 + 4`, `MAPSTA < 0` for good)
//! ([`FeedbackTable`]). At each sync time, `VA_1 = CG_1 sum_l w_l VA_s /
//! CG_s` overwrites the receivers ([`feedback`]).
//!
//! Both exchanges are fixed linear maps of the spectra (the group
//! velocities do not change without water levels): their tangents are the
//! same maps applied to the tangent spectra.

use crate::structgrid::StructGrid;
use anyhow::{bail, ensure, Context, Result};
use std::path::Path;

/// Bilinear position of `(lon, lat)` on a regular grid as `W3GRMP` gives
/// it: the four corners `(i, j)`, `(i+1, j)`, `(i+1, j+1)`, `(i, j+1)` (`iy
/// nx + ix`, `i + 1` wrapping when the grid is closed) and their weights
/// `(1-rx)(1-ry)`, `rx (1-ry)`, `rx ry`, `(1-rx) ry`; `None` outside the
/// grid. The position is taken in single precision (`REAL(XGRD)`).
pub fn bilinear_rect(g: &StructGrid, lon: f64, lat: f64) -> Option<([usize; 4], [f64; 4])> {
    let (nx, ny) = (g.nx, g.ny);
    let (x0, y0) = (g.lon[0], g.lat[0]);
    let sx = (g.lon[nx - 1] - x0) / (nx - 1) as f64;
    let sy = (g.lat[(ny - 1) * nx] - y0) / (ny - 1) as f64;
    let (xa, ya) = (lon as f32 as f64, lat as f32 as f64);
    let mut x = (xa - x0) / sx;
    if g.closed {
        x = x.rem_euclid(360.0 / sx);
        if x >= nx as f64 {
            return None;
        }
    } else if !(0.0..=(nx - 1) as f64).contains(&x) {
        return None;
    }
    let y = (ya - y0) / sy;
    if !(0.0..=(ny - 1) as f64).contains(&y) {
        return None;
    }
    let mut i = x.floor() as usize;
    if !g.closed && i == nx - 1 {
        i = nx - 2;
    }
    let j = (y.floor() as usize).min(ny - 2);
    let (rx, ry) = (x - i as f64, y - j as f64);
    let i1 = (i + 1) % nx;
    Some(([j * nx + i, j * nx + i1, (j + 1) * nx + i1, (j + 1) * nx + i], [(1.0 - rx) * (1.0 - ry), rx * (1.0 - ry), rx * ry, (1.0 - rx) * ry]))
}

/// Sea point index (`ISEA`, 0-based) of each point `iy nx + ix` of a grid,
/// `u32::MAX` off the sea.
pub fn sea_index(g: &StructGrid) -> Vec<u32> {
    let mut v = vec![u32::MAX; g.nx * g.ny];
    let mut s = 0u32;
    for (i, m) in v.iter_mut().enumerate() {
        if g.is_sea(i) {
            *m = s;
            s += 1;
        }
    }
    v
}

/// The boundary data of a polar grid from the regular grid (`WMGLOW`).
#[derive(Clone, Debug)]
pub struct BoundaryTable {
    /// Sea point of the polar grid of each boundary point (`ISBPI`).
    pub isbpi: Vec<u32>,
    /// Sea point of the regular grid of each corner, 4 per boundary point
    /// (`u32::MAX` for a corner dropped).
    pub src: Vec<u32>,
    /// The weights of the corners (`RDBPI`), 4 per boundary point.
    pub rd: Vec<f64>,
}

impl BoundaryTable {
    /// The table of the boundary points of `dst` (`MAPSTA = 2`) on the
    /// regular grid `src`.
    pub fn new(src: &StructGrid, dst: &StructGrid) -> Result<BoundaryTable> {
        let sidx = sea_index(src);
        let didx = sea_index(dst);
        let (mut isbpi, mut srcs, mut rd) = (vec![], vec![], vec![]);
        for i in 0..dst.nx * dst.ny {
            if dst.mapsta[i] != 2 {
                continue;
            }
            let Some((c, w)) = bilinear_rect(src, dst.lon[i], dst.lat[i]) else {
                bail!("{}: boundary point ({}, {}) at ({}, {}) outside {}", dst.name, i % dst.nx + 1, i / dst.nx + 1, dst.lon[i], dst.lat[i], src.name);
            };
            let sea = |k: usize| sidx[c[k]] != u32::MAX;
            if !(0..4).all(|k| sea(k) || w[k] < 0.05) {
                bail!("{}: boundary point ({}, {}) has land corners in {} (WW3 error 1020)", dst.name, i % dst.nx + 1, i / dst.nx + 1, src.name);
            }
            let mut r = [0.0f64; 4];
            let mut s = [u32::MAX; 4];
            for k in 0..4 {
                if sea(k) && w[k] > 0.05 {
                    r[k] = w[k];
                    s[k] = sidx[c[k]];
                }
            }
            let sum: f64 = r.iter().sum();
            isbpi.push(didx[i]);
            srcs.extend_from_slice(&s);
            rd.extend(r.iter().map(|x| x / sum));
        }
        Ok(BoundaryTable { isbpi, src: srcs, rd })
    }

    /// Number of boundary points.
    pub fn nbnd(&self) -> usize {
        self.isbpi.len()
    }
}

/// `BBPI / CG` of every boundary point of a table (`[b nspec + isp]`, the
/// layout of the boundary spectra of the model) from the spectra `va` of the
/// regular grid (`[(ik np + i) nth + ith]`) and its group velocities `cg`
/// (`[ik np + i]`, `ik = 0 .. NK+1`): `sum_k RD_k VA(isp, src_k) / CG(ik+1,
/// src_k)`.
pub fn stage_boundary(t: &BoundaryTable, va: &[f64], cg: &[f64], np: usize, nk: usize, nth: usize) -> Vec<f64> {
    let nspec = nk * nth;
    let mut out = vec![0.0; t.nbnd() * nspec];
    for b in 0..t.nbnd() {
        for isp in 0..nspec {
            let (ik, th) = (isp / nth, isp % nth);
            let mut v = 0.0;
            for k in 0..4 {
                let s = t.src[4 * b + k];
                if s != u32::MAX {
                    let s = s as usize;
                    v += t.rd[4 * b + k] * va[(ik * np + s) * nth + th] / cg[(ik + 1) * np + s];
                }
            }
            out[b * nspec + isp] = v;
        }
    }
    out
}

/// SCRIP's links from the cells of a source grid to those of a destination
/// grid (0-based cell indices `iy nx + ix`), with the first weight of each
/// link and the destination fractions: the content of
/// `rmp_src_to_dst_conserv_SSS_DDD.nc` as `scripts/scrip_rmp_raw.py` writes
/// it (`dims.txt`, `src_address.i32`, `dst_address.i32` 1-based,
/// `remap_matrix.f64`, `dst_grid_frac.f64`).
#[derive(Clone, Debug, Default)]
pub struct ScripLinks {
    /// Source cell of each link.
    pub src: Vec<u32>,
    /// Destination cell of each link.
    pub dst: Vec<u32>,
    /// Weight of each link.
    pub w: Vec<f64>,
    /// Fraction of each destination cell covered (`dst_grid_frac`).
    pub dst_frac: Vec<f64>,
    /// `(nx, ny)` of the source grid.
    pub src_dims: (usize, usize),
    /// `(nx, ny)` of the destination grid.
    pub dst_dims: (usize, usize),
}

impl ScripLinks {
    /// Read the files of `scripts/scrip_rmp_raw.py` in `dir`.
    pub fn read(dir: &Path) -> Result<ScripLinks> {
        let rd = |n: &str| std::fs::read(dir.join(n)).with_context(|| format!("{}/{n}", dir.display()));
        let dims: Vec<usize> = std::fs::read_to_string(dir.join("dims.txt"))?.split_whitespace().map(|x| x.parse()).collect::<Result<_, _>>()?;
        ensure!(dims.len() == 4, "dims.txt: {dims:?}");
        let i32s = |b: Vec<u8>| -> Vec<u32> { b.chunks_exact(4).map(|c| (i32::from_le_bytes(c.try_into().unwrap()) - 1) as u32).collect() };
        let f64s = |b: Vec<u8>| -> Vec<f64> { b.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect() };
        let l = ScripLinks {
            src: i32s(rd("src_address.i32")?),
            dst: i32s(rd("dst_address.i32")?),
            w: f64s(rd("remap_matrix.f64")?),
            dst_frac: f64s(rd("dst_grid_frac.f64")?),
            src_dims: (dims[0], dims[1]),
            dst_dims: (dims[2], dims[3]),
        };
        ensure!(l.src.len() == l.dst.len() && l.w.len() == l.src.len(), "{}: {} {} {} links", dir.display(), l.src.len(), l.dst.len(), l.w.len());
        ensure!(l.dst_frac.len() == l.dst_dims.0 * l.dst_dims.1, "{}: {} destination fractions", dir.display(), l.dst_frac.len());
        Ok(l)
    }
}

/// The feedback of the polar grids into the regular grid (`WMGHGH`): the
/// receiving sea points of the regular grid, each with its source grid and
/// its links, and the points that become inferred land.
#[derive(Clone, Debug, Default)]
pub struct FeedbackTable {
    /// Per source grid: the receiving sea points of the regular grid.
    pub rec: Vec<Vec<u32>>,
    /// Per source grid: the links of each receiver, `start[r] ..
    /// start[r+1]` (CSR).
    pub start: Vec<Vec<u32>>,
    /// Per source grid: the sea point of the source grid of each link.
    pub src: Vec<Vec<u32>>,
    /// Per source grid: the weight of each link (summing to 1 per receiver).
    pub w: Vec<Vec<f64>>,
    /// Sea points of the regular grid that become inferred land.
    pub inferred_land: Vec<u32>,
    /// Sea points of the regular grid not overwritten because they are
    /// bilinear corners of boundary points (`MAPTST < 0`).
    pub corners: usize,
}

impl FeedbackTable {
    /// The feedback into `dst` (the regular grid) from the polar grids
    /// `srcs` (in rank order) with their SCRIP links, the boundary tables
    /// `bnd` of the polar grids giving the points never overwritten.
    pub fn new(dst: &StructGrid, srcs: &[(&StructGrid, &ScripLinks)], bnd: &[&BoundaryTable]) -> Result<FeedbackTable> {
        let nd = dst.nx * dst.ny;
        let didx = sea_index(dst);
        // MAPTST < 0: the bilinear corners of any boundary point
        let mut maptst = vec![false; dst.nx * dst.ny];
        let mut dsea_to_ij = vec![0usize; didx.iter().filter(|&&s| s != u32::MAX).count()];
        for (i, &s) in didx.iter().enumerate() {
            if s != u32::MAX {
                dsea_to_ij[s as usize] = i;
            }
        }
        for t in bnd {
            for &s in &t.src {
                if s != u32::MAX {
                    maptst[dsea_to_ij[s as usize]] = true;
                }
            }
        }
        // per source grid: the counts and the sea links of every
        // destination cell (SCRIP_WRAPPER)
        struct Cell {
            nr0: u32,
            nrl: u32,
            nr1: u32,
            nr2: u32,
            links: Vec<(u32, f64)>,
        }
        let mut per: Vec<Vec<Cell>> = vec![];
        for (sg, l) in srcs {
            ensure!(l.src_dims == (sg.nx, sg.ny) && l.dst_dims == (dst.nx, dst.ny), "SCRIP links of {:?} -> {:?} for grids of {} x {} and {} x {}", l.src_dims, l.dst_dims, sg.nx, sg.ny, dst.nx, dst.ny);
            let sidx = sea_index(sg);
            let mut cells: Vec<Cell> = (0..nd).map(|_| Cell { nr0: 0, nrl: 0, nr1: 0, nr2: 0, links: vec![] }).collect();
            for k in 0..l.src.len() {
                let d = l.dst[k] as usize;
                let f = l.dst_frac[d];
                if !(f > 1e-3 && f < 1.0 + 1e-3) || !(l.w[k] >= 0.0 && l.w[k] <= 1.0 + 1e-7) {
                    continue;
                }
                let s = l.src[k] as usize;
                let c = &mut cells[d];
                match sg.mapsta[s] {
                    0 => {
                        c.nr0 += 1;
                        c.nrl += 1;
                    }
                    3 => c.nr0 += 1,
                    1 => {
                        c.nr1 += 1;
                        c.links.push((sidx[s], l.w[k]));
                    }
                    _ => c.nr2 += 1,
                }
            }
            for c in cells.iter_mut() {
                let sum: f64 = c.links.iter().map(|x| x.1).sum();
                if sum > 0.0 {
                    c.links.iter_mut().for_each(|x| x.1 /= sum);
                }
            }
            per.push(cells);
        }
        let ns = srcs.len();
        let mut t = FeedbackTable {
            rec: vec![vec![]; ns],
            start: vec![vec![0]; ns],
            src: vec![vec![]; ns],
            w: vec![vec![]; ns],
            inferred_land: vec![],
            corners: maptst.iter().filter(|&&b| b).count(),
        };
        for d in 0..nd {
            if dst.mapsta[d] != 1 || maptst[d] {
                continue;
            }
            let mut inflnd = false;
            let mut ok = None;
            for (j, cells) in per.iter().enumerate() {
                let c = &cells[d];
                if c.nrl > (c.nr0 + c.nr1 + c.nr2) / 2 {
                    inflnd = true;
                } else if c.nr1 > 0 && c.nr2 == 0 {
                    // the highest rank wins (the polar grids do not overlap)
                    ok = Some(j);
                }
            }
            match ok {
                None => {
                    if inflnd {
                        t.inferred_land.push(didx[d]);
                    }
                }
                Some(j) => {
                    t.rec[j].push(didx[d]);
                    for &(s, w) in &per[j][d].links {
                        t.src[j].push(s);
                        t.w[j].push(w);
                    }
                    t.start[j].push(t.src[j].len() as u32);
                }
            }
        }
        Ok(t)
    }
}

/// The feedback of source grid `j` of `t` into the spectra `va1` of the
/// regular grid (`np1` points, group velocities `cg1`) from the spectra
/// `vas` of the source grid (`nps` points, `cgs`): `VA_1 = CG_1 sum_l w_l
/// VA_s / CG_s` at the receivers.
#[allow(clippy::too_many_arguments)]
pub fn feedback(t: &FeedbackTable, j: usize, va1: &mut [f64], cg1: &[f64], np1: usize, vas: &[f64], cgs: &[f64], nps: usize, nk: usize, nth: usize) {
    for (r, &d) in t.rec[j].iter().enumerate() {
        let d = d as usize;
        for ik in 0..nk {
            for th in 0..nth {
                let mut v = 0.0;
                for l in t.start[j][r] as usize..t.start[j][r + 1] as usize {
                    let s = t.src[j][l] as usize;
                    v += t.w[j][l] * vas[(ik * nps + s) * nth + th] / cgs[(ik + 1) * nps + s];
                }
                va1[(ik * np1 + d) * nth + th] = cg1[(ik + 1) * np1 + d] * v;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grid::Spectrum;
    use crate::structgrid::GridType;

    const SPEC: Spectrum = Spectrum { nk: 2, nth: 3, freq1: 0.05, xfr: 1.1, thoff: 0.0, dmin: 1.0 };

    fn grid(name: &str, nx: usize, ny: usize, x0: f64, y0: f64, s: f64, closed: bool, mapsta: impl Fn(usize, usize) -> u8) -> StructGrid {
        let (mut lon, mut lat, mut zb, mut ms) = (vec![], vec![], vec![], vec![]);
        for iy in 0..ny {
            for ix in 0..nx {
                lon.push(x0 + s * ix as f64);
                lat.push(y0 + s * iy as f64);
                let m = mapsta(ix, iy);
                zb.push(if m == 0 { 5.0 } else { -100.0 });
                ms.push(m);
            }
        }
        StructGrid { name: name.into(), gtype: GridType::Rect, nx, ny, closed, lon, lat, zb, mapsta: ms, spec: SPEC }
    }

    /// Bilinear weights on a closed grid, across the seam, and a boundary
    /// table dropping a land corner of small weight.
    #[test]
    fn bilinear_and_boundary() {
        let src = grid("G", 36, 10, -180.0, -20.0, 10.0, true, |ix, iy| if iy == 0 || iy == 9 { 3 } else if ix == 4 && iy == 2 { 0 } else { 1 });
        let (c, w) = bilinear_rect(&src, 177.5, 2.5).unwrap();
        assert_eq!(c, [2 * 36 + 35, 2 * 36, 3 * 36, 3 * 36 + 35]);
        assert!((w[0] - 0.25 * 0.75).abs() < 1e-6 && (w.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        // a polar grid with two boundary points near lon -130, lat 10,
        // whose corner (4, 2), land, has a small weight
        let dst = grid("P", 4, 3, -130.4, 9.6, 0.1, false, |ix, iy| if iy == 1 && ix > 0 && ix < 3 { 2 } else if iy == 1 { 1 } else { 3 });
        let t = BoundaryTable::new(&src, &dst).unwrap();
        assert_eq!(t.nbnd(), 2);
        assert_eq!(t.isbpi, vec![1, 2]);
        for b in 0..2 {
            let s: f64 = t.rd[4 * b..4 * b + 4].iter().sum();
            assert!((s - 1.0).abs() < 1e-12);
        }
        // the land corner (4, 2) is dropped
        assert!(t.src[0..4].contains(&u32::MAX));
        // a uniform field is staged as itself
        let np = 36 * 8 - 1;
        let (nk, nth) = (2, 3);
        let va = vec![2.0; nk * np * nth];
        let cg = vec![4.0; (nk + 2) * np];
        assert!(stage_boundary(&t, &va, &cg, np, nk, nth).iter().all(|&v| (v - 0.5).abs() < 1e-12));
    }

    /// The feedback rules: inferred land, boundary cells, corners never
    /// overwritten, renormalised sea links.
    #[test]
    fn feedback_rules() {
        let dst = grid("G", 6, 4, 0.0, 0.0, 1.0, true, |_, iy| if iy == 0 || iy == 3 { 3 } else { 1 });
        // a source grid of 4 cells: sea, land, boundary, excluded
        let src = grid("P", 2, 2, 0.0, 0.0, 1.0, false, |ix, iy| [1u8, 0, 2, 3][iy * 2 + ix]);
        let d = |ix: usize, iy: usize| (iy * 6 + ix) as u32;
        // destination (1,1): sea 0.6 + land 0.2 + excluded 0.2: receives;
        // (2,1): land 0.7 + sea 0.3: NRL 1 is not above (1 + 1) / 2: receives
        // (3,1): two land, one sea: inferred land; (4,1): sea + boundary: no;
        // (2,2): a bilinear corner: never
        let l = ScripLinks {
            src: vec![0, 1, 3, 1, 0, 1, 1, 0, 0, 2, 0],
            dst: vec![d(1, 1), d(1, 1), d(1, 1), d(2, 1), d(2, 1), d(3, 1), d(3, 1), d(3, 1), d(4, 1), d(4, 1), d(2, 2)],
            w: vec![0.6, 0.2, 0.2, 0.7, 0.3, 0.4, 0.4, 0.2, 0.5, 0.5, 1.0],
            dst_frac: vec![1.0; 24],
            src_dims: (2, 2),
            dst_dims: (6, 4),
        };
        let bnd = BoundaryTable { isbpi: vec![0], src: vec![sea_index(&dst)[d(2, 2) as usize], u32::MAX, u32::MAX, u32::MAX], rd: vec![1.0, 0.0, 0.0, 0.0] };
        let t = FeedbackTable::new(&dst, &[(&src, &l)], &[&bnd]).unwrap();
        let si = sea_index(&dst);
        assert_eq!(t.rec[0], vec![si[d(1, 1) as usize], si[d(2, 1) as usize]]);
        assert_eq!(t.w[0], vec![1.0, 1.0]);
        assert_eq!(t.inferred_land, vec![si[d(3, 1) as usize]]);
        assert_eq!(t.corners, 1);
        // the feedback writes CG_1 sum w VA_s / CG_s
        let (nk, nth, np1, nps) = (2, 3, 12, 1);
        let mut va1 = vec![9.0; nk * np1 * nth];
        let cg1 = vec![2.0; (nk + 2) * np1];
        let vas = vec![3.0; nk * nps * nth];
        let cgs = vec![6.0; (nk + 2) * nps];
        feedback(&t, 0, &mut va1, &cg1, np1, &vas, &cgs, nps, nk, nth);
        let r = si[d(1, 1) as usize] as usize;
        assert_eq!(va1[r * nth], 1.0);
        assert_eq!(va1[si[d(3, 1) as usize] as usize * nth], 9.0);
    }
}

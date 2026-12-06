//! Geometry, boundary flags, velocities and sub-cycling of the WW3 PDLIB
//! explicit N scheme (`w3profsmd_pdlib.F90`), for a spherical HWW3 grid.
//!
//! As in WW3, coordinates are in degrees: `PDLIB_IEN` holds the inward
//! normals of the edges opposite each vertex, `n1 = (y2 - y3, x3 - x2)`,
//! `PDLIB_SI` a third of the area of the triangles around a node, and the
//! advection velocity of component `(f, θ)` at a node is
//! `C = (FACX cg cos θ / CLATS, FACY cg sin θ)` in degrees per second, with
//! `FACX = FACY = 1 / (DERA RADIUS)`, multiplied by `IOBDP`.
//!
//! Boundary flags (`SET_UG_IOBP_PDLIB_INIT`, `SET_IOBPA_PDLIB`):
//! - `IOBP` = 0 on the coastal boundary, 1 inside, 2 on the open boundary;
//! - `IOBPA` = 1 on the open boundary (no update, `MAPSTA = 2`);
//! - `IOBDP` = 0 where the depth is below `DMIN + 1e-5` (dry);
//! - `IOBPD(θ, i)` = 1 inside and on the open boundary; on the coast, 1 when
//!   `-e_θ` points into one of the triangles around the node (waves coming
//!   from the sea), with WW3's `eDet` test.
//!
//! Sub-cycling (`PDLIB_W3XYPFSN2`, `LCALC`): for each component,
//! `ITER = ceil(DT / min_i SI_i / KKSUM_i)` over every wet node, coast and
//! open boundary included, as WW3 does with `FSBCCFL = T` (`UGBCCFL` of the
//! `UNST` namelist of `ww3_grid`, true by default and in the HWW3 runs), with
//! `KKSUM_i = Σ_T max(0, K_iT)`; [`Geometry::set_bccfl`] switches to the
//! interior nodes only (`FSBCCFL = F`).

use crate::grid::Grid;
use rayon::prelude::*;
use std::f64::consts::PI;

/// Global time step of the HWW3 runs (s).
pub const DT: f64 = 600.0;
const GRAV: f64 = 9.806;
const RADIUS: f64 = 4.0e7 / (2.0 * PI);
const DERA: f64 = PI / 180.0;
/// WW3 `THR = TINY(1.)`.
const THR: f64 = f32::MIN_POSITIVE as f64;

/// What WW3 builds from an unstructured grid for the PDLIB explicit scheme
/// (`PDLIB_INIT`, `SET_UG_IOBP_PDLIB_INIT`), plus the nodal advection
/// velocities and the sub-cycling of every spectral component.
pub struct Geometry {
    /// Number of nodes.
    pub np: usize,
    /// Number of triangles.
    pub ne: usize,
    /// Number of frequencies.
    pub nk: usize,
    /// Number of directions (at most 63).
    pub nth: usize,
    /// Vertices per triangle, counter-clockwise in (lon, lat), `3 ne`.
    pub ine: Vec<u32>,
    /// `PDLIB_IEN`, `6 ne`: (n1x, n1y, n2x, n2y, n3x, n3y).
    pub ien: Vec<f64>,
    /// `PDLIB_SI` (degree²).
    pub si: Vec<f64>,
    /// `IOBP`: 0 on the coast, 1 inside, 2 on the open boundary.
    pub iobp: Vec<u8>,
    /// `IOBPA`: 1 on the open boundary, where the scheme does not update.
    pub iobpa: Vec<u8>,
    /// `IOBDP`: 0 where the depth is below `DMIN + 1e-5` (dry), else 1.
    pub iobdp: Vec<u8>,
    /// `IOBPD` as a bit mask per node (bit k for direction k), times `IOBDP`.
    pub mask: Vec<u64>,
    /// `IOBPD` alone (all bits set inside and on the open boundary).
    pub iobpd: Vec<u64>,
    /// `PDLIB_TRIA`: triangle areas (degree²), `ne`.
    pub tria: Vec<f64>,
    /// Triangles around each node: `slot[start[i]..start[i+1]]` = `3 t + p`,
    /// `p` the position of the node in triangle `t`.
    pub start: Vec<u32>,
    /// See [`Geometry::start`].
    pub slot: Vec<u32>,
    /// `cos θ` of the directions (`ECOS`, values below 1e-5 set to zero).
    pub ecos: Vec<f64>,
    /// `sin θ` of the directions (`ESIN`, values below 1e-5 set to zero).
    pub esin: Vec<f64>,
    /// Frequencies (Hz), `FREQ1 XFR^k`.
    pub freqs: Vec<f64>,
    /// `FACX cg / CLATS` and `FACY cg` per frequency and node (`nk np`), times `IOBDP`.
    pub cx: Vec<f64>,
    /// See [`Geometry::cx`].
    pub cy: Vec<f64>,
    /// `ITER(ik, ith)`, `nk nth`.
    pub iter: Vec<u32>,
    /// Largest `DT / dt_i` per component (WW3 `CFLXY`), `nk nth`.
    pub cflxy: Vec<f64>,
    /// `FSBCCFL`: whether `cflxy` and `iter` count every wet node (true) or
    /// the interior nodes only.
    pub bccfl: bool,
    /// Triangles around each node without the ring triangles (the main fan of
    /// the kernels): `slot_main[start_main[i]..start_main[i+1]]`, codes as
    /// [`Geometry::slot`]. The same as `start`, `slot` without frames.
    pub start_main: Vec<u32>,
    /// See [`Geometry::start_main`].
    pub slot_main: Vec<u32>,
    /// The triangles whose nodes lie in different direction frames
    /// ([`crate::frames`]), `None` without them.
    pub ring: Option<Ring>,
}

/// The triangles of a grid with direction frames ([`crate::frames`]) whose
/// three nodes do not share a frame, described in the frame of each of their
/// vertices: vertex `p` of ring triangle `r` (code `3 r + p`) computes its
/// update in its own frame, from the spectra of the other vertices turned
/// into it.
///
/// For each code `3 r + p` and each vertex `q` of the triangle (index
/// `9 r + 3 p + q`): `ratio` = `cos φ_q` in the frame of `p` over `cos φ_q` in
/// the frame of `q`; `shift`, `w` the direction interpolation (the value of
/// direction `k` of the frame of `p` is `(1 - w) u_q[(k + shift) % nth] + w
/// u_q[(k + shift + 1) % nth]`), from the angle `γ` of
/// [`crate::frames::Frames::gamma`]; `cosg`, `sing` turn a vector of the frame
/// of `q` into that of `p`: `(x cos γ + y sin γ, -x sin γ + y cos γ)`.
#[derive(Clone, Debug)]
pub struct Ring {
    /// Triangle of each ring triangle.
    pub tris: Vec<u32>,
    /// Ring index of each triangle (`u32::MAX` outside the ring), `ne`.
    pub of_tri: Vec<u32>,
    /// `PDLIB_IEN` of each triangle in the frame of each of its vertices,
    /// `18` per ring triangle (six per vertex).
    pub ien: Vec<f64>,
    /// Area (degree²) in the frame of each vertex, `3` per ring triangle.
    pub area: Vec<f64>,
    /// See [`Ring`], `9` per ring triangle.
    pub ratio: Vec<f64>,
    /// See [`Ring`], `9` per ring triangle.
    pub shift: Vec<u32>,
    /// See [`Ring`], `9` per ring triangle.
    pub w: Vec<f64>,
    /// See [`Ring`], `9` per ring triangle.
    pub cosg: Vec<f64>,
    /// See [`Ring`], `9` per ring triangle.
    pub sing: Vec<f64>,
    /// `1 / cos φ_q` in the frame of `p`, `9` per ring triangle.
    pub clatis: Vec<f64>,
    /// Nodes of the ring triangles.
    pub nodes: Vec<u32>,
    /// Index of each node in `nodes` (`u32::MAX` for the others), `np`.
    pub idx: Vec<u32>,
    /// Ring triangles around each ring node: `slot[start[j]..start[j+1]]`
    /// holds the codes `3 r + p`.
    pub start: Vec<u32>,
    /// See [`Ring::start`].
    pub slot: Vec<u32>,
}

impl Ring {
    /// Value of direction `k` of the frame of vertex `p` from the values
    /// `u_q` (`nth` per node) of vertex `q` of ring triangle `r`, in that frame.
    pub fn read(&self, r: usize, p: usize, q: usize, uq: &[f64], k: usize) -> f64 {
        let nth = uq.len();
        let j = 9 * r + 3 * p + q;
        let (s, w) = (self.shift[j] as usize, self.w[j]);
        let a = uq[(k + s) % nth];
        if w == 0.0 {
            a
        } else {
            (1.0 - w) * a + w * uq[(k + s + 1) % nth]
        }
    }
}

/// A longitude difference (degrees) brought into [-180, 180].
pub fn wrap_lon(d: f64) -> f64 {
    if d > 180.0 {
        d - 360.0
    } else if d < -180.0 {
        d + 360.0
    } else {
        d
    }
}

/// Linear group speed (m/s) of frequency `f` (Hz) at depth `h` (m).
pub fn group_speed(f: f64, h: f64) -> f64 {
    let w = 2.0 * PI * f;
    let mut k = (w * w / GRAV).max(w / (GRAV * h).sqrt());
    for _ in 0..60 {
        let t = (k * h).tanh();
        let step = (GRAV * k * t - w * w) / (GRAV * t + GRAV * k * h * (1.0 - t * t));
        k -= step;
        if step.abs() < 1e-14 * k {
            break;
        }
    }
    let kh = k * h;
    let n = 0.5 * (1.0 + if kh < 20.0 { 2.0 * kh / (2.0 * kh).sinh() } else { 0.0 });
    n * w / k
}

/// `PDLIB_IEN` (six values) and area of a triangle of vertex coordinates
/// `(x, y)` (degrees), longitude differences across the date line when shorter.
fn tri_geometry(x: [f64; 3], y: [f64; 3]) -> ([f64; 6], f64) {
    let d = |p: usize, q: usize| wrap_lon(x[p] - x[q]);
    let ien = [y[1] - y[2], d(2, 1), y[2] - y[0], d(0, 2), y[0] - y[1], d(1, 0)];
    let area = 0.5 * (d(1, 0) * (y[2] - y[0]) - d(2, 0) * (y[1] - y[0]));
    (ien, area)
}

impl Geometry {
    /// Build the geometry, the boundary flags, the velocities at rest (no
    /// current, bathymetric depth) and `ITER` of a grid.
    pub fn new(g: &Grid) -> Geometry {
        Self::with_frames(g, None)
    }

    /// [`Geometry::new`] for a grid with direction frames
    /// ([`crate::frames`]): `g` holds the coordinates of each node in its own
    /// frame. A triangle whose nodes share a frame is described in it; a
    /// ring triangle (nodes in different frames) is described in the frame of
    /// its first vertex in `ine`, `ien` and `tria`, and in the frame of each
    /// vertex in [`Geometry::ring`], which also gives `SI` and `IOBPD` of its
    /// vertices in their own frames. With ring triangles every direction of a
    /// frequency takes the same `ITER` (the largest), since a ring node reads
    /// other directions of its neighbours at the same sub-step.
    pub fn with_frames(g: &Grid, fr: Option<&crate::frames::Frames>) -> Geometry {
        let np = g.lon.len();
        let nk = g.spec.nk;
        let nth = g.spec.nth;
        assert!(nth <= 63, "at most 63 directions (bit 63 of the mask word pair holds IOBPA)");
        if let Some(f) = fr {
            assert_eq!(f.frame.len(), np, "one frame per node");
        }
        let (x, y) = (&g.lon, &g.lat);
        // longitude differences taken across the date line when shorter
        // (global grids closed in longitude, crate::structgrid); a regional
        // mesh never has an edge longer than 180°
        let dx = |p: usize, q: usize| wrap_lon(x[p] - x[q]);
        let fr_of = |v: usize| fr.map_or(0u8, |f| f.frame[v]);
        let mixed = |t: &[u32; 3]| {
            fr.is_some() && !(fr_of(t[0] as usize) == fr_of(t[1] as usize) && fr_of(t[1] as usize) == fr_of(t[2] as usize))
        };
        // coordinates of node v in frame f (its own when f is its frame)
        let xy = |v: usize, f: u8| -> (f64, f64) {
            if fr_of(v) == f {
                (x[v], y[v])
            } else {
                fr.expect("frames").coords(v, f)
            }
        };
        let tri_xy = |t: &[u32; 3], f: u8| -> ([f64; 3], [f64; 3]) {
            let p: Vec<(f64, f64)> = t.iter().map(|&v| xy(v as usize, f)).collect();
            ([p[0].0, p[1].0, p[2].0], [p[0].1, p[1].1, p[2].1])
        };
        // counter-clockwise triangles (WW3 swaps the triangles of negative area)
        let tri: Vec<[u32; 3]> = g
            .tri
            .iter()
            .map(|t| {
                let (a, b, c) = (t[0] as usize, t[1] as usize, t[2] as usize);
                let a2 = if mixed(t) {
                    let (xx, yy) = tri_xy(t, fr_of(a));
                    2.0 * tri_geometry(xx, yy).1
                } else {
                    dx(b, a) * (y[c] - y[a]) - dx(c, a) * (y[b] - y[a])
                };
                if a2 < 0.0 { [t[0], t[2], t[1]] } else { *t }
            })
            .collect();
        let ne = tri.len();
        let mut ine = Vec::with_capacity(3 * ne);
        let mut ien = Vec::with_capacity(6 * ne);
        let mut si = vec![0.0; np];
        let mut tria = Vec::with_capacity(ne);
        let mut ring_tris: Vec<u32> = Vec::new();
        for (e, t) in tri.iter().enumerate() {
            let (a, b, c) = (t[0] as usize, t[1] as usize, t[2] as usize);
            ine.extend_from_slice(t);
            if mixed(t) {
                // described in the frame of its first vertex; SI from the
                // frame of each vertex below
                let (xx, yy) = tri_xy(t, fr_of(a));
                let (n6, area) = tri_geometry(xx, yy);
                ien.extend_from_slice(&n6);
                tria.push(area);
                ring_tris.push(e as u32);
                continue;
            }
            ien.extend_from_slice(&[
                y[b] - y[c],
                dx(c, b),
                y[c] - y[a],
                dx(a, c),
                y[a] - y[b],
                dx(b, a),
            ]);
            let area = 0.5 * (dx(b, a) * (y[c] - y[a]) - dx(c, a) * (y[b] - y[a]));
            for &v in t {
                si[v as usize] += area / 3.0;
            }
            tria.push(area);
        }
        // the ring triangles in the frame of each vertex
        let ring: Option<Ring> = if ring_tris.is_empty() {
            None
        } else {
            let frs = fr.expect("frames");
            let dth = 2.0 * PI / nth as f64;
            let nr = ring_tris.len();
            let mut rg = Ring {
                tris: ring_tris.clone(),
                of_tri: vec![u32::MAX; ne],
                ien: Vec::with_capacity(18 * nr),
                area: Vec::with_capacity(3 * nr),
                ratio: Vec::with_capacity(9 * nr),
                shift: Vec::with_capacity(9 * nr),
                w: Vec::with_capacity(9 * nr),
                cosg: Vec::with_capacity(9 * nr),
                sing: Vec::with_capacity(9 * nr),
                clatis: Vec::with_capacity(9 * nr),
                nodes: vec![],
                idx: vec![u32::MAX; np],
                start: vec![],
                slot: vec![],
            };
            for (r, &e) in ring_tris.iter().enumerate() {
                rg.of_tri[e as usize] = r as u32;
                let t = &tri[e as usize];
                for p in 0..3 {
                    let vp = t[p] as usize;
                    let f = fr_of(vp);
                    let (xx, yy) = tri_xy(t, f);
                    let (n6, area) = tri_geometry(xx, yy);
                    rg.ien.extend_from_slice(&n6);
                    rg.area.push(area);
                    si[vp] += area / 3.0;
                    for q in 0..3 {
                        let vq = t[q] as usize;
                        let cq = (DERA * yy[q]).cos();
                        rg.ratio.push(cq / (DERA * y[vq]).cos());
                        rg.clatis.push(1.0 / cq);
                        let gam = frs.gamma(vq, f);
                        let s = (gam / dth).floor();
                        let w = gam / dth - s;
                        rg.shift.push((s as i64).rem_euclid(nth as i64) as u32);
                        rg.w.push(if w.abs() < 1e-12 { 0.0 } else { w });
                        rg.cosg.push(gam.cos());
                        rg.sing.push(gam.sin());
                    }
                }
            }
            // ring nodes and their ring triangles
            let mut cnt: Vec<u32> = vec![];
            for &e in &ring_tris {
                for &v in &tri[e as usize] {
                    if rg.idx[v as usize] == u32::MAX {
                        rg.idx[v as usize] = rg.nodes.len() as u32;
                        rg.nodes.push(v);
                        cnt.push(0);
                    }
                    cnt[rg.idx[v as usize] as usize] += 1;
                }
            }
            rg.start = vec![0u32; rg.nodes.len() + 1];
            for j in 0..rg.nodes.len() {
                rg.start[j + 1] = rg.start[j] + cnt[j];
            }
            let mut fill: Vec<u32> = rg.start[..rg.nodes.len()].to_vec();
            rg.slot = vec![0u32; 3 * nr];
            for (r, &e) in ring_tris.iter().enumerate() {
                for (p, &v) in tri[e as usize].iter().enumerate() {
                    let j = rg.idx[v as usize] as usize;
                    rg.slot[fill[j] as usize] = (3 * r + p) as u32;
                    fill[j] += 1;
                }
            }
            Some(rg)
        };
        // boundary flags
        let bnd = crate::grid::boundary_nodes(&tri, np);
        let mut iobp: Vec<u8> = bnd.iter().map(|&b| if b { 0 } else { 1 }).collect();
        for &o in &g.obc {
            iobp[o as usize] = 2;
        }
        let iobpa: Vec<u8> = iobp.iter().map(|&b| (b == 2) as u8).collect();
        let iobdp: Vec<u8> = g.depth.iter().map(|&d| (d >= g.spec.dmin + 1e-5) as u8).collect();
        // directions (W3GRID: ECOS/ESIN below 1e-5 set to zero)
        let dth = 2.0 * PI / nth as f64;
        let clean = |v: f64| if v.abs() < 1e-5 { 0.0 } else { v };
        let ecos: Vec<f64> = (0..nth).map(|k| clean(((k as f64 + g.spec.thoff) * dth).cos())).collect();
        let esin: Vec<f64> = (0..nth).map(|k| clean(((k as f64 + g.spec.thoff) * dth).sin())).collect();
        // IOBPD
        let full: u64 = (1u64 << nth) - 1;
        let mut iobpd = vec![0u64; np];
        for t in &tri {
            for q in 0..3 {
                let v = t[q] as usize;
                if iobp[v] != 0 {
                    iobpd[v] = full;
                    continue;
                }
                let (nx, pv) = (t[(q + 1) % 3] as usize, t[(q + 2) % 3] as usize);
                let ((ax, ay), (bx, by)) = if mixed(t) {
                    // edges seen from the frame of the node
                    let f = fr_of(v);
                    let (pn, pp) = (xy(nx, f), xy(pv, f));
                    ((wrap_lon(pn.0 - x[v]), pn.1 - y[v]), (wrap_lon(pp.0 - x[v]), pp.1 - y[v]))
                } else {
                    ((dx(nx, v), y[nx] - y[v]), (dx(pv, v), y[pv] - y[v]))
                };
                for k in 0..nth {
                    let (evx, evy) = (ecos[k], esin[k]);
                    let d1 = THR - ax * evy + ay * evx;
                    let d2 = THR + bx * evy - by * evx;
                    if d1 > 0.0 && d2 > 0.0 {
                        iobpd[v] |= 1u64 << k;
                    }
                }
            }
        }
        let mask: Vec<u64> = (0..np)
            .map(|i| if iobdp[i] == 0 { 0 } else if iobpa[i] == 1 { full } else { iobpd[i] })
            .collect();
        // node -> triangles
        let mut start = vec![0u32; np + 1];
        for t in &tri {
            for &v in t {
                start[v as usize + 1] += 1;
            }
        }
        for i in 0..np {
            start[i + 1] += start[i];
        }
        let mut fill: Vec<u32> = start[..np].to_vec();
        let mut slot = vec![0u32; 3 * ne];
        for (e, t) in tri.iter().enumerate() {
            for (p, &v) in t.iter().enumerate() {
                slot[fill[v as usize] as usize] = (3 * e + p) as u32;
                fill[v as usize] += 1;
            }
        }
        // the main fan: without the ring triangles
        let (start_main, slot_main) = match &ring {
            None => (start.clone(), slot.clone()),
            Some(rg) => {
                let mut sm = vec![0u32; np + 1];
                let mut lm = Vec::with_capacity(slot.len());
                for i in 0..np {
                    for s in start[i]..start[i + 1] {
                        let code = slot[s as usize];
                        if rg.of_tri[code as usize / 3] == u32::MAX {
                            lm.push(code);
                        }
                    }
                    sm[i + 1] = lm.len() as u32;
                }
                (sm, lm)
            }
        };
        // velocities
        let freqs: Vec<f64> = (0..nk).map(|k| g.spec.freq1 * g.spec.xfr.powi(k as i32)).collect();
        let fac = 1.0 / (DERA * RADIUS);
        let mut cx = vec![0.0; nk * np];
        let mut cy = vec![0.0; nk * np];
        cx.par_chunks_mut(np).zip(cy.par_chunks_mut(np)).enumerate().for_each(|(ik, (cxk, cyk))| {
            for i in 0..np {
                if iobdp[i] == 1 {
                    let cg = group_speed(freqs[ik], g.depth[i].max(g.spec.dmin));
                    cxk[i] = fac * cg / (y[i] * DERA).cos();
                    cyk[i] = fac * cg;
                }
            }
        });
        let mut geo = Geometry {
            np,
            ne,
            nk,
            nth,
            ine,
            ien,
            si,
            iobp,
            iobpa,
            iobdp,
            mask,
            iobpd,
            tria,
            start,
            slot,
            ecos,
            esin,
            freqs,
            cx,
            cy,
            iter: vec![],
            cflxy: vec![],
            bccfl: true,
            start_main,
            slot_main,
            ring,
        };
        geo.set_bccfl(true);
        geo
    }

    /// Sub-cycling from every wet node (`bccfl`, WW3's `FSBCCFL = T`, the
    /// default) or from the interior nodes only; recomputes `cflxy` and `iter`
    /// (the largest of each frequency for all its directions with ring
    /// triangles).
    pub fn set_bccfl(&mut self, bccfl: bool) {
        self.bccfl = bccfl;
        self.cflxy = self.cfl();
        self.iter = self.cflxy.iter().map(|&c| (c.ceil() as u32).max(1)).collect();
        if self.ring.is_some() {
            let nth = self.nth;
            for ik in 0..self.nk {
                let m = self.max_iter(ik);
                self.iter[ik * nth..(ik + 1) * nth].iter_mut().for_each(|it| *it = m);
            }
        }
    }

    /// `(sx n_x, sy n_y)` of vertex `p` of triangle `t` for frequency `ik`,
    /// in the frame of that vertex: `K = a cos θ + b sin θ`.
    pub fn fan_ab(&self, t: usize, p: usize, ik: usize) -> (f64, f64) {
        let np = self.np;
        let v = &self.ine[3 * t..3 * t + 3];
        if let Some(rg) = &self.ring {
            let r = rg.of_tri[t];
            if r != u32::MAX {
                let r = r as usize;
                let mut sx = 0.0;
                let mut sy = 0.0;
                for q in 0..3 {
                    let n = v[q] as usize;
                    sx += self.cx[ik * np + n] / rg.ratio[9 * r + 3 * p + q];
                    sy += self.cy[ik * np + n];
                }
                let n6 = &rg.ien[18 * r + 6 * p..18 * r + 6 * p + 6];
                return (sx / 6.0 * n6[2 * p], sy / 6.0 * n6[2 * p + 1]);
            }
        }
        let sx: f64 = v.iter().map(|&n| self.cx[ik * np + n as usize]).sum::<f64>() / 6.0;
        let sy: f64 = v.iter().map(|&n| self.cy[ik * np + n as usize]).sum::<f64>() / 6.0;
        (sx * self.ien[6 * t + 2 * p], sy * self.ien[6 * t + 2 * p + 1])
    }

    /// `DT max_i KKSUM_i / SI_i` per component over the wet nodes counted by
    /// `bccfl`.
    fn cfl(&self) -> Vec<f64> {
        let (np, nth) = (self.np, self.nth);
        let mut out = Vec::with_capacity(self.nk * nth);
        for ik in 0..self.nk {
            let cx = &self.cx[ik * np..(ik + 1) * np];
            let cy = &self.cy[ik * np..(ik + 1) * np];
            let best = (0..np)
                .into_par_iter()
                .filter(|&i| (self.bccfl || self.iobp[i] == 1) && self.iobdp[i] == 1)
                .fold(
                    || vec![0.0f64; nth],
                    |mut acc, i| {
                        let mut kk = vec![0.0f64; nth];
                        for s in self.start[i]..self.start[i + 1] {
                            let code = self.slot[s as usize] as usize;
                            let (t, p) = (code / 3, code % 3);
                            let (a, b) = if self.ring.as_ref().is_some_and(|rg| rg.of_tri[t] != u32::MAX) {
                                self.fan_ab(t, p, ik)
                            } else {
                                let v = &self.ine[3 * t..3 * t + 3];
                                let sx: f64 = v.iter().map(|&n| cx[n as usize]).sum::<f64>() / 6.0;
                                let sy: f64 = v.iter().map(|&n| cy[n as usize]).sum::<f64>() / 6.0;
                                let (nx, ny) = (self.ien[6 * t + 2 * p], self.ien[6 * t + 2 * p + 1]);
                                (sx * nx, sy * ny)
                            };
                            for k in 0..nth {
                                kk[k] += (a * self.ecos[k] + b * self.esin[k]).max(0.0);
                            }
                        }
                        for k in 0..nth {
                            acc[k] = acc[k].max(DT * kk[k].max(1e-9) / self.si[i]);
                        }
                        acc
                    },
                )
                .reduce(|| vec![0.0f64; nth], |a, b| a.iter().zip(&b).map(|(x, y)| x.max(*y)).collect());
            out.extend(best);
        }
        out
    }

    /// Largest `ITER` over the directions of frequency `ik`: the number of
    /// frequency sweeps the GPU needs for it.
    pub fn max_iter(&self, ik: usize) -> u32 {
        *self.iter[ik * self.nth..(ik + 1) * self.nth].iter().max().unwrap()
    }

    /// Mask of direction `k` at node `i` (`IOBPD IOBDP`).
    pub fn m(&self, i: usize, k: usize) -> f64 {
        ((self.mask[i] >> k) & 1) as f64
    }

    /// `1 / SI`, `DT / ITER`, and the mask words of the kernels: bit k of
    /// `mlo` / `mhi` is `IOBPD(k, i) IOBDP_i` for k < 32 / k >= 32, bit 31
    /// of `mhi` is `IOBPA_i`.
    pub fn host_arrays(&self) -> (Vec<f64>, Vec<f64>, Vec<u32>, Vec<u32>) {
        let si_inv: Vec<f64> = self.si.iter().map(|&s| 1.0 / s).collect();
        let dtk: Vec<f64> = self.iter.iter().map(|&it| DT / it as f64).collect();
        let mlo: Vec<u32> = self.mask.iter().map(|&m| m as u32).collect();
        let mhi: Vec<u32> = (0..self.np)
            .map(|i| ((self.mask[i] >> 32) as u32 & 0x7fff_ffff) | ((self.iobpa[i] as u32) << 31))
            .collect();
        (si_inv, dtk, mlo, mhi)
    }

    /// The "geometry" of a grid propagated without triangles (the UQ scheme
    /// of the structured grids, [`crate::prop_uq`]): the points of `g` and
    /// no triangles, every point inside (`IOBP = 1`, all directions in
    /// `IOBPD`) except those of `g.obc` (`IOBP = 2`, `IOBPA = 1`), `IOBDP`
    /// from the depth, and no velocities nor sub-cycling (`ITER = 1`). The
    /// triangles of `g`, if any, are ignored.
    pub fn without_triangles(g: &Grid) -> Geometry {
        let np = g.lon.len();
        let (nk, nth) = (g.spec.nk, g.spec.nth);
        assert!(nth <= 63, "at most 63 directions (bit 63 of the mask word pair holds IOBPA)");
        let full: u64 = (1u64 << nth) - 1;
        let mut iobp = vec![1u8; np];
        for &o in &g.obc {
            iobp[o as usize] = 2;
        }
        let iobpa: Vec<u8> = iobp.iter().map(|&b| (b == 2) as u8).collect();
        let iobdp: Vec<u8> = g.depth.iter().map(|&d| (d >= g.spec.dmin + 1e-5) as u8).collect();
        let dth = 2.0 * PI / nth as f64;
        let clean = |v: f64| if v.abs() < 1e-5 { 0.0 } else { v };
        Geometry {
            np,
            ne: 0,
            nk,
            nth,
            ine: vec![],
            ien: vec![],
            si: vec![0.0; np],
            iobp,
            iobpa,
            mask: iobdp.iter().map(|&w| if w == 0 { 0 } else { full }).collect(),
            iobdp,
            iobpd: vec![full; np],
            tria: vec![],
            start: vec![0; np + 1],
            slot: vec![],
            ecos: (0..nth).map(|k| clean(((k as f64 + g.spec.thoff) * dth).cos())).collect(),
            esin: (0..nth).map(|k| clean(((k as f64 + g.spec.thoff) * dth).sin())).collect(),
            freqs: (0..nk).map(|k| g.spec.freq1 * g.spec.xfr.powi(k as i32)).collect(),
            cx: vec![],
            cy: vec![],
            iter: vec![1; nk * nth],
            cflxy: vec![0.0; nk * nth],
            bccfl: true,
            start_main: vec![0; np + 1],
            slot_main: vec![],
            ring: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testgrid::{lattice, STEP};

    #[test]
    fn group_speed_limits() {
        // deep water: cg = g / (2 ω)
        let (f, h) = (0.2, 5000.0);
        let deep = GRAV / (2.0 * 2.0 * PI * f);
        assert!((group_speed(f, h) / deep - 1.0).abs() < 1e-12);
        // shallow water: cg -> sqrt(g h)
        let (f, h) = (0.005, 2.0);
        assert!((group_speed(f, h) / (GRAV * h).sqrt() - 1.0).abs() < 1e-3);
    }

    #[test]
    fn triangles_areas_and_normals() {
        let g = lattice(12, 10, 20.0, 15.0, true);
        let geo = Geometry::new(&g);
        assert_eq!((geo.np, geo.ne), (120, 2 * 11 * 9));
        // every triangle counter-clockwise, even those listed clockwise
        assert!(geo.tria.iter().all(|&a| a > 0.0));
        let total = 11.0 * 9.0 * STEP * STEP;
        let sum_tria: f64 = geo.tria.iter().sum();
        let sum_si: f64 = geo.si.iter().sum();
        assert!((sum_tria / total - 1.0).abs() < 1e-12);
        assert!((sum_si / total - 1.0).abs() < 1e-12);
        for e in 0..geo.ne {
            let n = &geo.ien[6 * e..6 * e + 6];
            // the three edge normals of a triangle sum to zero
            assert!((n[0] + n[2] + n[4]).abs() < 1e-14 && (n[1] + n[3] + n[5]).abs() < 1e-14);
            // the normal of the edge opposite vertex q points towards q
            let v = &geo.ine[3 * e..3 * e + 3];
            for q in 0..3 {
                let (a, b) = (v[q] as usize, v[(q + 1) % 3] as usize);
                let d = (g.lon[a] - g.lon[b]) * n[2 * q] + (g.lat[a] - g.lat[b]) * n[2 * q + 1];
                assert!(d > 0.0, "triangle {e}, vertex {q}");
            }
        }
        // the node -> triangle table lists each (triangle, vertex) once
        let mut seen = vec![false; 3 * geo.ne];
        for i in 0..geo.np {
            for s in geo.start[i]..geo.start[i + 1] {
                let code = geo.slot[s as usize] as usize;
                assert_eq!(geo.ine[code] as usize, i);
                assert!(!seen[code]);
                seen[code] = true;
            }
        }
        assert!(seen.iter().all(|&s| s));
    }

    #[test]
    fn boundary_flags() {
        let (nx, ny) = (12, 10);
        let geo = Geometry::new(&lattice(nx, ny, 20.0, 15.0, true));
        let full = (1u64 << geo.nth) - 1;
        for j in 0..ny {
            for i in 0..nx {
                let n = j * nx + i;
                let expect = if i == 0 {
                    2
                } else if j == 0 || j == ny - 1 || i == nx - 1 {
                    0
                } else {
                    1
                };
                assert_eq!(geo.iobp[n], expect, "node ({i}, {j})");
                assert_eq!(geo.iobpa[n], (expect == 2) as u8);
                assert_eq!(geo.iobdp[n], 1);
                if expect != 0 {
                    assert_eq!(geo.mask[n], full);
                }
            }
        }
    }

    #[test]
    fn coast_node_takes_waves_from_the_sea_only() {
        // a node of the southern coast (sea to the north) takes the
        // directions whose opposite points into the sea: sin θ <= 0
        let nx = 12;
        let geo = Geometry::new(&lattice(nx, 10, 20.0, 15.0, true));
        let n = 5;
        assert_eq!(geo.iobp[n], 0);
        for k in 0..geo.nth {
            let set = (geo.iobpd[n] >> k) & 1 == 1;
            assert_eq!(set, geo.esin[k] <= 0.0, "direction {k}");
            assert_eq!(geo.m(n, k), set as u8 as f64);
        }
        // a node of the eastern coast (sea to the west) takes cos θ >= 0
        let n = 4 * nx + nx - 1;
        assert_eq!(geo.iobp[n], 0);
        for k in 0..geo.nth {
            assert_eq!((geo.iobpd[n] >> k) & 1 == 1, geo.ecos[k] >= 0.0, "direction {k}");
        }
    }

    #[test]
    fn dry_node_is_masked() {
        let mut g = lattice(12, 10, 20.0, 15.0, true);
        let n = 4 * 12 + 6;
        g.depth[n] = 0.5 * g.spec.dmin;
        let geo = Geometry::new(&g);
        assert_eq!(geo.iobdp[n], 0);
        assert_eq!(geo.mask[n], 0);
        assert!((0..geo.nk).all(|ik| geo.cx[ik * geo.np + n] == 0.0 && geo.cy[ik * geo.np + n] == 0.0));
    }

    #[test]
    fn sub_cycling_keeps_the_cfl_of_every_wet_node_below_one() {
        let geo = Geometry::new(&lattice(12, 10, 20.0, 15.0, true));
        let (np, nth) = (geo.np, geo.nth);
        for ik in 0..geo.nk {
            assert_eq!(geo.max_iter(ik), *geo.iter[ik * nth..(ik + 1) * nth].iter().max().unwrap());
            for k in 0..nth {
                let it = geo.iter[ik * nth + k];
                assert_eq!(it, (geo.cflxy[ik * nth + k].ceil() as u32).max(1));
                let mut worst = 0.0f64;
                for i in (0..np).filter(|&i| geo.iobdp[i] == 1) {
                    let mut kk = 0.0;
                    for s in geo.start[i]..geo.start[i + 1] {
                        let code = geo.slot[s as usize] as usize;
                        let (t, p) = (code / 3, code % 3);
                        let v = &geo.ine[3 * t..3 * t + 3];
                        let sx: f64 = v.iter().map(|&n| geo.cx[ik * np + n as usize]).sum::<f64>() / 6.0;
                        let sy: f64 = v.iter().map(|&n| geo.cy[ik * np + n as usize]).sum::<f64>() / 6.0;
                        let kt = sx * geo.ecos[k] * geo.ien[6 * t + 2 * p] + sy * geo.esin[k] * geo.ien[6 * t + 2 * p + 1];
                        kk += kt.max(0.0);
                    }
                    worst = worst.max(DT / it as f64 * kk / geo.si[i]);
                }
                assert!(worst <= 1.0 + 1e-12, "frequency {ik}, direction {k}: CFL {worst}");
                assert!(worst > 0.0);
            }
        }
    }

    /// The lattice with direction frames split at `split` degrees: the grid
    /// in frame coordinates and its frames.
    fn framed(g: &Grid, split: f64) -> (Grid, crate::frames::Frames) {
        let (fr, x, y) = crate::frames::Frames::make(&g.lon, &g.lat, split);
        let mut gf = g.clone();
        gf.lon = x;
        gf.lat = y;
        (gf, fr)
    }

    #[test]
    fn frames_without_ring_keep_the_geometry() {
        // every node of the lattice (45.00 to 45.45 N) geographic with a
        // split at 60 degrees: identical to the grid without frames
        let g = lattice(12, 10, 20.0, 15.0, true);
        let (gf, fr) = framed(&g, 60.0);
        let (a, b) = (Geometry::new(&g), Geometry::with_frames(&gf, Some(&fr)));
        assert!(b.ring.is_none());
        assert_eq!((a.ine, a.ien, a.si, a.iter, a.mask), (b.ine, b.ien, b.si, b.iter, b.mask));
        assert_eq!((b.start_main, b.slot_main), (b.start, b.slot));
    }

    #[test]
    fn ring_triangles_in_the_frame_of_each_vertex() {
        // split at 45.2 N: rows 0-3 geographic, rows 4-9 in the north frame
        let (nx, ny) = (12, 10);
        let g = lattice(nx, ny, 20.0, 15.0, true);
        let (gf, fr) = framed(&g, 45.2 - 1e-9);
        assert_eq!(fr.counts(), [4 * nx, (ny - 4) * nx, 0]);
        let geo = Geometry::with_frames(&gf, Some(&fr));
        let plain = Geometry::new(&g);
        let rg = geo.ring.as_ref().expect("ring triangles");
        assert_eq!(rg.tris.len(), 2 * (nx - 1));
        assert_eq!(rg.nodes.len(), 2 * nx);
        let cosd = |v: f64| (v * DERA).cos();
        for r in 0..rg.tris.len() {
            let t = rg.tris[r] as usize;
            let v = &geo.ine[3 * t..3 * t + 3];
            for p in 0..3 {
                let n6 = &rg.ien[18 * r + 6 * p..18 * r + 6 * p + 6];
                assert!((n6[0] + n6[2] + n6[4]).abs() < 1e-13 && (n6[1] + n6[3] + n6[5]).abs() < 1e-13);
                assert!(rg.area[3 * r + p] > 0.0);
                // nearly the same spherical area in every frame (degree² times
                // cos φ): straight edges in two frames differ at first order in
                // the size h of the triangle, by about h tan φ (1e-3 here)
                let fp = fr.frame[v[p] as usize];
                let lat_c: f64 = v.iter().map(|&n| fr.coords(n as usize, fp).1).sum::<f64>() / 3.0;
                let lat_g: f64 = v.iter().map(|&n| g.lat[n as usize]).sum::<f64>() / 3.0;
                let phys = rg.area[3 * r + p] * cosd(lat_c);
                let tp = plain.tria[t] * cosd(lat_g);
                assert!((phys / tp - 1.0).abs() < 2e-3, "ring {r} vertex {p}: {phys} {tp}");
                for q in 0..3 {
                    let j = 9 * r + 3 * p + q;
                    if fr.frame[v[q] as usize] == fp {
                        assert_eq!((rg.ratio[j], rg.shift[j], rg.w[j]), (1.0, 0, 0.0));
                    } else {
                        assert!(rg.w[j] >= 0.0 && rg.w[j] < 1.0 && rg.shift[j] < geo.nth as u32);
                    }
                }
            }
        }
        // SI times cos φ (the area of the node over (DERA R)²) as without frames
        let s1: f64 = (0..geo.np).map(|i| geo.si[i] * cosd(gf.lat[i])).sum();
        let s0: f64 = (0..geo.np).map(|i| plain.si[i] * cosd(g.lat[i])).sum();
        assert!((s1 / s0 - 1.0).abs() < 1e-4, "{s1} {s0}");
        // the main fan leaves the ring triangles out, the ring fan has them
        let nmain: usize = geo.slot_main.len();
        assert_eq!(nmain + 3 * rg.tris.len(), geo.slot.len());
        // one ITER per frequency, and every node stays below CFL 1
        for ik in 0..geo.nk {
            let it = geo.iter[ik * geo.nth];
            assert!(geo.iter[ik * geo.nth..(ik + 1) * geo.nth].iter().all(|&x| x == it));
            for i in (0..geo.np).filter(|&i| geo.iobdp[i] == 1) {
                for k in 0..geo.nth {
                    let mut kk = 0.0;
                    for s in geo.start[i]..geo.start[i + 1] {
                        let code = geo.slot[s as usize] as usize;
                        let (a, b) = geo.fan_ab(code / 3, code % 3, ik);
                        kk += (a * geo.ecos[k] + b * geo.esin[k]).max(0.0);
                    }
                    assert!(DT / it as f64 * kk / geo.si[i] <= 1.0 + 1e-12);
                }
            }
        }
    }

    #[test]
    fn ring_step_conserves_and_agrees_without_frames() {
        // a smooth packet crossing the split: one geographic step with
        // frames conserves the action and stays close to the step without
        let (nx, ny) = (24, 20);
        let g = lattice(nx, ny, 3000.0, 0.0, false);
        let (gf, fr) = framed(&g, 45.5 - 1e-9);
        let geo = Geometry::with_frames(&gf, Some(&fr));
        let plain = Geometry::new(&g);
        assert!(geo.ring.is_some());
        let nth = geo.nth;
        let (ik, dt) = (1, DT);
        // geographic VA: a Gaussian bump with the band-limited spreading
        // 1 + cos(θ - 45°) (its sum over the directions does not depend on a
        // turn), AC = VA CLATS / CG in each frame (directions turned
        // by the angle of the frame)
        let cg = group_speed(geo.freqs[ik], 3000.0);
        let bump = |i: usize| {
            let (dx, dy) = ((g.lon[i] + 9.4) / 0.2, (g.lat[i] - 45.5) / 0.2);
            (-(dx * dx + dy * dy)).exp()
        };
        let spread = |th: f64| 1.0 + (th - PI / 4.0).cos();
        let dth = 2.0 * PI / nth as f64;
        let mut a0 = vec![0.0; geo.np * nth];
        let mut b0 = vec![0.0; geo.np * nth];
        for i in 0..geo.np {
            let alpha = fr.angle[i] * DERA;
            for k in 0..nth {
                let th = k as f64 * dth;
                b0[i * nth + k] = bump(i) * spread(th) * cosd_(g.lat[i]) / cg;
                // direction th of the node's frame is th - alpha geographic
                a0[i * nth + k] = bump(i) * spread(th - alpha) * cosd_(gf.lat[i]) / cg;
            }
        }
        let total = |gm: &Geometry, a: &[f64]| -> f64 { (0..gm.np).map(|i| gm.si[i] * a[i * nth..(i + 1) * nth].iter().sum::<f64>()).sum() };
        let (t0, p0) = (total(&geo, &a0), total(&plain, &b0));
        assert!((t0 / p0 - 1.0).abs() < 1e-3, "{t0} {p0}");
        let (mut a, mut b) = (a0.clone(), b0.clone());
        geo_step(&geo, ik, &mut a, dt);
        geo_step(&plain, ik, &mut b, dt);
        let (t1, p1) = (total(&geo, &a), total(&plain, &b));
        println!("action with frames {t0:.6e} -> {t1:.6e}, without {p0:.6e} -> {p1:.6e}");
        // what leaves through the coast is the same with and without frames
        assert!((t1 / t0 - p1 / p0).abs() < 1e-3, "frames: {t0} -> {t1}, without {p0} -> {p1}");
        assert!(a.iter().all(|&v| v >= 0.0));
        // H_s-like energy per node, VA = AC CG / CLATS summed over directions
        let mut worst = 0.0f64;
        let mut peak = 0.0f64;
        for i in 0..geo.np {
            let ea: f64 = a[i * nth..(i + 1) * nth].iter().sum::<f64>() * cg / cosd_(gf.lat[i]);
            let eb: f64 = b[i * nth..(i + 1) * nth].iter().sum::<f64>() * cg / cosd_(g.lat[i]);
            worst = worst.max((ea - eb).abs());
            peak = peak.max(eb);
        }
        println!("largest energy difference {:.3e} of a peak {:.3e}", worst, peak);
        assert!(worst < 0.1 * peak);
    }

    fn cosd_(v: f64) -> f64 {
        (v * DERA).cos()
    }

    fn geo_step(geo: &Geometry, ik: usize, ac: &mut [f64], dt: f64) {
        crate::cpu::geo_step_frames(geo, ik, ac, dt, geo.max_iter(ik));
    }

    #[test]
    fn host_arrays_pack_the_masks() {
        let geo = Geometry::new(&lattice(12, 10, 20.0, 15.0, true));
        let (si_inv, dtk, mlo, mhi) = geo.host_arrays();
        for i in 0..geo.np {
            assert_eq!(si_inv[i], 1.0 / geo.si[i]);
            assert_eq!(mlo[i] as u64, geo.mask[i] & 0xffff_ffff);
            assert_eq!(mhi[i] >> 31, geo.iobpa[i] as u32);
        }
        for (d, &it) in dtk.iter().zip(&geo.iter) {
            assert_eq!(*d, DT / it as f64);
        }
    }
}

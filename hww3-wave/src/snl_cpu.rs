//! Fast CPU loops of the nonlinear interactions: the GQM
//! ([`crate::gqm::GqmTables::snl`]) and the DIA ([`crate::sources::snl1`]).
//!
//! Both give the bits of the loops written in WW3's order
//! ([`crate::gqm::GqmTables::snl_ww3`], [`crate::sources::snl1_ww3`]): the
//! operations on one value and the order of the sums into one bin are the
//! same, only independent bins are computed together.
//!
//! - The spectrum is stored by direction, each direction holding all its
//!   frequencies in contiguous memory with margins, so that the partners of
//!   an interaction are the same vector of frequencies shifted by a constant
//!   (the frequency offset) in another direction (the rotation). The index
//!   tables of WW3 then vanish from the inner loop, and a block of
//!   frequencies is one SIMD vector.
//! - The margins hold what WW3 reads outside the spectrum (zeros below, the
//!   parametric tail above); what is added to them is dropped, as `F_PROJ`
//!   does.
//! - In the GQM the interactions of one configuration and one block are
//!   first computed for all the directions, then added to the bins. A bin
//!   gets twelve terms per configuration; WW3's order of these (frequency,
//!   then direction, then side) depends only on the direction of the bin, by
//!   segments of directions found once when the tables are built.
//!
//! The vectors are those of AVX-512 or AVX2 when the processor has them
//! (chosen at run time), else blocks of four values left to the compiler.

use crate::gqm::{GqmTables, K_1M2M, K_1M2P, K_1M3M, K_1M3P, K_1P2M, K_1P2P, K_1P3M, K_1P3P, K_IF2, K_IF3, LBUF, TB_FAC, TB_TMP, TB_TPM, TB_V24, TB_V34, TPI32};
use crate::sources::Dia;
use std::cell::RefCell;

/// A floating-point type of the loops.
trait Real: Copy {
    const ZERO: Self;
    fn of(x: f64) -> Self;
    fn to(self) -> f64;
}

impl Real for f64 {
    const ZERO: f64 = 0.0;
    #[inline(always)]
    fn of(x: f64) -> f64 {
        x
    }
    #[inline(always)]
    fn to(self) -> f64 {
        self
    }
}

impl Real for f32 {
    const ZERO: f32 = 0.0;
    #[inline(always)]
    fn of(x: f64) -> f32 {
        x as f32
    }
    #[inline(always)]
    fn to(self) -> f64 {
        self as f64
    }
}

/// A SIMD vector of `L` values. No fused multiply-add, so that the results
/// do not depend on the processor.
///
/// # Safety
/// The methods may only run on a processor with the instructions of the
/// type, and `load`/`store` need `L` values at `p` (any alignment).
trait Simd: Copy {
    type E: Real;
    const L: usize;
    unsafe fn load(p: *const Self::E) -> Self;
    unsafe fn store(self, p: *mut Self::E);
    unsafe fn splat(x: Self::E) -> Self;
    unsafe fn add(self, o: Self) -> Self;
    unsafe fn sub(self, o: Self) -> Self;
    unsafe fn mul(self, o: Self) -> Self;
    unsafe fn neg(self) -> Self;
}

/// Four values, for any processor.
#[derive(Clone, Copy)]
struct Any4<T>([T; 4]);

macro_rules! any4 {
    ($t:ty) => {
        impl Simd for Any4<$t> {
            type E = $t;
            const L: usize = 4;
            #[inline(always)]
            unsafe fn load(p: *const $t) -> Self {
                Any4(p.cast::<[$t; 4]>().read_unaligned())
            }
            #[inline(always)]
            unsafe fn store(self, p: *mut $t) {
                p.cast::<[$t; 4]>().write_unaligned(self.0)
            }
            #[inline(always)]
            unsafe fn splat(x: $t) -> Self {
                Any4([x; 4])
            }
            #[inline(always)]
            unsafe fn add(self, o: Self) -> Self {
                let (a, b) = (self.0, o.0);
                Any4([a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]])
            }
            #[inline(always)]
            unsafe fn sub(self, o: Self) -> Self {
                let (a, b) = (self.0, o.0);
                Any4([a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]])
            }
            #[inline(always)]
            unsafe fn mul(self, o: Self) -> Self {
                let (a, b) = (self.0, o.0);
                Any4([a[0] * b[0], a[1] * b[1], a[2] * b[2], a[3] * b[3]])
            }
            #[inline(always)]
            unsafe fn neg(self) -> Self {
                let a = self.0;
                Any4([-a[0], -a[1], -a[2], -a[3]])
            }
        }
    };
}
any4!(f64);
any4!(f32);

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::Simd;
    use std::arch::x86_64::*;

    macro_rules! x86_simd {
        ($name:ident, $v:ty, $t:ty, $l:expr, $load:ident, $store:ident, $splat:ident, $add:ident, $sub:ident, $mul:ident, |$x:ident| $neg:expr) => {
            #[derive(Clone, Copy)]
            pub(super) struct $name($v);
            impl Simd for $name {
                type E = $t;
                const L: usize = $l;
                #[inline(always)]
                unsafe fn load(p: *const $t) -> Self {
                    $name($load(p))
                }
                #[inline(always)]
                unsafe fn store(self, p: *mut $t) {
                    $store(p, self.0)
                }
                #[inline(always)]
                unsafe fn splat(x: $t) -> Self {
                    $name($splat(x))
                }
                #[inline(always)]
                unsafe fn add(self, o: Self) -> Self {
                    $name($add(self.0, o.0))
                }
                #[inline(always)]
                unsafe fn sub(self, o: Self) -> Self {
                    $name($sub(self.0, o.0))
                }
                #[inline(always)]
                unsafe fn mul(self, o: Self) -> Self {
                    $name($mul(self.0, o.0))
                }
                #[inline(always)]
                unsafe fn neg(self) -> Self {
                    // flips the sign bit
                    let $x = self.0;
                    $name($neg)
                }
            }
        };
    }
    x86_simd!(D8, __m512d, f64, 8, _mm512_loadu_pd, _mm512_storeu_pd, _mm512_set1_pd, _mm512_add_pd, _mm512_sub_pd, _mm512_mul_pd, |v| _mm512_castsi512_pd(
        _mm512_xor_si512(_mm512_castpd_si512(v), _mm512_set1_epi64(i64::MIN))
    ));
    x86_simd!(S16, __m512, f32, 16, _mm512_loadu_ps, _mm512_storeu_ps, _mm512_set1_ps, _mm512_add_ps, _mm512_sub_ps, _mm512_mul_ps, |v| _mm512_castsi512_ps(
        _mm512_xor_si512(_mm512_castps_si512(v), _mm512_set1_epi32(i32::MIN))
    ));
    x86_simd!(D4, __m256d, f64, 4, _mm256_loadu_pd, _mm256_storeu_pd, _mm256_set1_pd, _mm256_add_pd, _mm256_sub_pd, _mm256_mul_pd, |v| _mm256_xor_pd(
        v,
        _mm256_set1_pd(-0.0)
    ));
    x86_simd!(S8, __m256, f32, 8, _mm256_loadu_ps, _mm256_storeu_ps, _mm256_set1_ps, _mm256_add_ps, _mm256_sub_ps, _mm256_mul_ps, |v| _mm256_xor_ps(
        v,
        _mm256_set1_ps(-0.0)
    ));
}

/// The largest number of values of a vector.
const LMAX: usize = 16;

/// 64 bytes at the alignment of the vectors.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Line([u64; 8]);

thread_local! {
    /// The work array, kept by each thread from one call to the next.
    static WORK: RefCell<Vec<Line>> = const { RefCell::new(Vec::new()) };
}

/// `f` with a work array of `n` values of any content, aligned to 64 bytes.
fn with_work<T: Real, R>(n: usize, f: impl FnOnce(&mut [T]) -> R) -> R {
    WORK.with(|w| {
        let mut w = w.borrow_mut();
        let lines = (n * std::mem::size_of::<T>()).div_ceil(64);
        if w.len() < lines {
            w.resize(lines, Line([0; 8]));
        }
        // SAFETY: the buffer holds at least n values of T (f32 or f64, for
        // which any bits are valid), aligned to 64 bytes, and is borrowed
        // for the duration of f
        f(unsafe { std::slice::from_raw_parts_mut(w.as_mut_ptr().cast::<T>(), n) })
    })
}

/// Defines `$name`, which runs `$f` with the widest vectors of the processor.
macro_rules! dispatch {
    ($name:ident, $f:ident, $t:ty, $v512:ident, $v256:ident, ($($a:ident: $ty:ty),*)) => {
        fn $name($($a: $ty),*) {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx512f")]
                unsafe fn v512($($a: $ty),*) {
                    $f::<x86::$v512>($($a),*)
                }
                #[target_feature(enable = "avx2")]
                unsafe fn v256($($a: $ty),*) {
                    $f::<x86::$v256>($($a),*)
                }
                if std::arch::is_x86_feature_detected!("avx512f") {
                    // SAFETY: the processor has AVX-512F
                    return unsafe { v512($($a),*) };
                }
                if std::arch::is_x86_feature_detected!("avx2") {
                    // SAFETY: the processor has AVX2
                    return unsafe { v256($($a),*) };
                }
            }
            // SAFETY: Any4 needs no particular instructions
            unsafe { $f::<Any4<$t>>($($a),*) }
        }
    };
}

// ------------------------------------------------------------------- GQM

/// A range of directions `b0 .. b1` of the bins whose terms come from the
/// same list in WW3's order: the term `k` of the bin of direction `b` is the
/// interaction `src[at + k] + 2 b` of the block.
#[derive(Clone, Debug)]
struct Seg {
    b0: u32,
    b1: u32,
    /// First entry and number of entries in `src_s` and `src_d`.
    at: u32,
    n: u32,
    /// Frequency offset of the bins from the first partner.
    off: i32,
}

/// One kept configuration: the offsets and rotations of its partners.
#[derive(Clone, Debug)]
struct Conf {
    /// Frequency offsets of the partners 1, 2 and 3.
    off: [i32; 3],
    /// Rotations (`0 .. NTH`) of 1, 2+, 2-, 3+, 3- for each side.
    rot: [[u32; 5]; 2],
    /// Range in `seg`.
    seg: std::ops::Range<usize>,
}

/// What the fast loop needs besides the tables of [`GqmTables`], from the
/// geometry of the kept configurations.
#[derive(Clone, Debug, Default)]
pub(crate) struct GqmPlan {
    nth: usize,
    /// Largest frequency offset (the margin).
    m: usize,
    conf: Vec<Conf>,
    seg: Vec<Seg>,
    /// Positions in the interactions of a block, for `S` and `D`.
    src_s: Vec<i32>,
    src_d: Vec<i32>,
}

/// The six terms an interaction adds per side, in WW3's order: partner of
/// the offset (0 to 3), index in [`Conf::rot`] (`None`: the first partner),
/// kind of the value for `S` and for `D`.
const TERMS: [(usize, Option<usize>, i32, i32); 6] =
    [(0, None, 0, 0), (1, Some(0), 0, 1), (2, Some(1), 1, 2), (2, Some(2), 2, 3), (3, Some(4), 1, 4), (3, Some(3), 2, 5)];

impl GqmPlan {
    /// The plan of the configurations `t` keeps.
    pub(crate) fn new(t: &GqmTables) -> GqmPlan {
        let (nq, nt1, n) = (t.par.nq_om2, t.par.nt1, t.nth as i32);
        let mut p = GqmPlan { nth: t.nth, ..GqmPlan::default() };
        for &[jf1, jt1, iq] in &t.idconf {
            let j2 = (jt1 - 1) + nt1 * (jf1 - 1);
            let i3 = (iq - 1) + nq * j2;
            let off = [t.k_if1[jf1 - 1], t.k3[K_IF2][i3], t.k3[K_IF3][i3]].map(|k| k - LBUF);
            let r = |k: i32| (k - LBUF).rem_euclid(n) as u32;
            let r3 = |k: usize| r(t.k3[k][i3]);
            let rot = [
                [r(t.k_1p[j2]), r3(K_1P2P), r3(K_1P2M), r3(K_1P3P), r3(K_1P3M)],
                [r(t.k_1m[j2]), r3(K_1M2P), r3(K_1M2M), r3(K_1M3P), r3(K_1M3M)],
            ];
            p.m = off.iter().fold(p.m, |m, o| m.max(o.unsigned_abs() as usize));
            let first = p.seg.len();
            let offs = [0, off[0], off[1], off[2]];
            // a bin gets its terms by increasing frequency of the first
            // partner, that is by decreasing offset
            let mut rows = offs.to_vec();
            rows.sort_unstable_by(|a, b| b.cmp(a));
            rows.dedup();
            for row in rows {
                // (rotation, side, rank in the loop, kind for S, for D)
                let mut terms = vec![];
                for (side, r) in rot.iter().enumerate() {
                    for (rank, &(partner, ir, ks, kd)) in TERMS.iter().enumerate() {
                        if offs[partner] == row {
                            terms.push((ir.map_or(0, |i| r[i] as i32), side as i32, rank, ks, kd));
                        }
                    }
                }
                let mut cuts: Vec<i32> = terms.iter().map(|t| t.0).chain([0, n]).collect();
                cuts.sort_unstable();
                cuts.dedup();
                for c in cuts.windows(2) {
                    // the direction of the first partner for the bin b is
                    // b - rotation, plus NTH where that is negative
                    let start = |r: i32| if r <= c[0] { -r } else { n - r };
                    let mut t = terms.clone();
                    t.sort_unstable_by_key(|t| (start(t.0), t.1, t.2));
                    p.seg.push(Seg { b0: c[0] as u32, b1: c[1] as u32, at: p.src_s.len() as u32, n: t.len() as u32, off: row });
                    for (r, side, _, ks, kd) in t {
                        p.src_s.push(2 * n * ks + side + 2 * start(r));
                        p.src_d.push(2 * n * kd + side + 2 * start(r));
                    }
                }
            }
            p.conf.push(Conf { off, rot, seg: first..p.seg.len() });
        }
        p
    }

    /// The length of a row of frequencies (one direction): the margin, `NK`,
    /// the margin and the end of the last block.
    fn row(&self, nk: usize) -> usize {
        (nk + 2 * self.m + LMAX).next_multiple_of(LMAX)
    }

    /// The length of the work array.
    fn work(&self, nk: usize) -> usize {
        // the interactions, the spectrum twice, S and D, the scaling
        18 * self.nth * LMAX + 4 * self.nth * self.row(nk) + self.row(nk)
    }
}

/// The inputs of the GQM loop: `F` in WW3's order (direction first), the
/// tail coefficients of the rows `1 - M .. NK + M`, the scaling of each
/// frequency (zero where the saturation is below its threshold), and per
/// configuration `TB_V14`, `TB_V24`, `TB_V34`, `TB_TPM`, `TB_TMP`, `TB_FAC`.
struct GqmIn<'a> {
    nk: usize,
    f: &'a [f64],
    coef: &'a [f64],
    scal: &'a [f64],
    conf: &'a [[f64; 6]],
}

/// Adds to the bins of `s` at `out` (one row of `stride` values per
/// direction) their `N` terms, in order.
#[inline(always)]
unsafe fn add_terms<V: Simd, const N: usize>(out: *mut V::E, stride: usize, s: &Seg, tmp: *const V, src: *const i32) {
    let mut at = [0isize; N];
    for (k, x) in at.iter_mut().enumerate() {
        *x = *src.add(k) as isize;
    }
    for b in s.b0 as usize..s.b1 as usize {
        let p = out.add(b * stride);
        let t = tmp.add(2 * b);
        let mut a = V::load(p);
        for &k in &at {
            a = a.add(*t.offset(k));
        }
        a.store(p);
    }
}

/// [`add_terms`] for the number of terms of `s`.
#[inline(always)]
unsafe fn add_seg<V: Simd>(out: *mut V::E, stride: usize, s: &Seg, tmp: *const V, src: *const i32) {
    match s.n {
        2 => add_terms::<V, 2>(out, stride, s, tmp, src),
        4 => add_terms::<V, 4>(out, stride, s, tmp, src),
        n => {
            for b in s.b0 as usize..s.b1 as usize {
                let p = out.add(b * stride);
                let mut a = V::load(p);
                for k in 0..n as usize {
                    a = a.add(*tmp.add(2 * b).offset(*src.add(k) as isize));
                }
                a.store(p);
            }
        }
    }
}

/// The GQM loop: `TSTOT` and `TSDER`, summed in WW3's order.
#[inline(always)]
unsafe fn gqm_loop<V: Simd>(p: &GqmPlan, i: &GqmIn, w: &mut [V::E], tstot: &mut [f64], tsder: &mut [f64]) {
    let (nk, nth, m, r) = (i.nk, p.nth, p.m, p.row(i.nk));
    assert!(nk > 0 && i.f.len() == nk * nth && tstot.len() == nk * nth && tsder.len() == nk * nth);
    assert!(i.coef.len() == nk + 2 * m && i.scal.len() == nk && i.conf.len() == p.conf.len());
    assert!(w.len() == p.work(nk) && V::L <= LMAX);
    // the frequencies above the saturation threshold
    let mut active = 0..0;
    for (j, &x) in i.scal.iter().enumerate() {
        if x != 0.0 {
            active = if active.is_empty() { j } else { active.start }..j + 1;
        }
    }
    let ntmp = 2 * nth;
    // the interactions come first, for their alignment
    let (tmp, w) = w.split_at_mut(9 * ntmp * LMAX);
    let (f, w) = w.split_at_mut(ntmp * r);
    let (sd, scal) = w.split_at_mut(ntmp * r);
    sd.fill(V::E::ZERO);
    scal.fill(V::E::ZERO);
    for (x, &y) in scal.iter_mut().zip(i.scal) {
        *x = V::E::of(y);
    }
    // the directions twice, so that a rotation never wraps
    let (fa, fb) = f.split_at_mut(nth * r);
    for ith in 0..nth {
        let a = &mut fa[ith * r..][..r];
        for (k, &c) in i.coef.iter().enumerate() {
            let ik = k.saturating_sub(m).min(nk - 1);
            a[k] = V::E::of(i.f[ith + ik * nth] * c);
        }
        a[nk + 2 * m..].fill(V::E::ZERO);
    }
    fb.copy_from_slice(fa);
    // SAFETY of the pointers below: the directions are below 2 NTH in f and
    // NTH in s and d; the rows start at j + M + offset with j < NK and
    // |offset| <= M, so end at or before NK + 2 M + L <= r; the kinds are
    // below 3 (S) and 6 (D) and the positions of a segment stay in the 2 NTH
    // vectors of their kind (unit test positions_in_bounds); tmp is aligned
    // to 64 bytes, at least the alignment of V, and holds 9 kinds.
    let tmp_s = tmp.as_mut_ptr().cast::<V>();
    let tmp_d = tmp_s.add(3 * ntmp);
    let f = f.as_ptr();
    let s = sd.as_mut_ptr();
    let d = s.add(nth * r);
    let scal = scal.as_ptr();
    for (c, tb) in p.conf.iter().zip(i.conf) {
        let v1_4 = V::splat(V::E::of(tb[0]));
        let v2_4 = V::splat(V::E::of(tb[1]));
        let v3_4 = V::splat(V::E::of(tb[2]));
        let t2p3m = V::splat(V::E::of(tb[3]));
        let t2m3p = V::splat(V::E::of(tb[4]));
        let factor = V::splat(V::E::of(tb[5]));
        let mut j = active.start;
        while j < active.end {
            let scal_t = V::load(scal.add(j)).mul(factor);
            let t_2p3m = t2p3m.mul(scal_t);
            let t_2m3p = t2m3p.mul(scal_t);
            let n_2p3m = t_2p3m.neg();
            let n_2m3p = t_2m3p.neg();
            let f0 = f.add(j + m);
            let f1 = f0.offset(c.off[0] as isize);
            let f2 = f0.offset(c.off[1] as isize);
            let f3 = f0.offset(c.off[2] as isize);
            for side in 0..2 {
                let rot = &c.rot[side];
                let g1 = f1.add(rot[0] as usize * r);
                let g2p = f2.add(rot[1] as usize * r);
                let g2m = f2.add(rot[2] as usize * r);
                let g3p = f3.add(rot[3] as usize * r);
                let g3m = f3.add(rot[4] as usize * r);
                // the coupling coefficients are swapped for -Delta1 (in S only)
                let (c_2p3m, c_2m3p) = if side == 0 { (t_2p3m, t_2m3p) } else { (t_2m3p, t_2p3m) };
                for jt in 0..nth {
                    let o = jt * r;
                    let sp0 = V::load(f0.add(o));
                    let sp1 = V::load(g1.add(o));
                    let sp2p = V::load(g2p.add(o));
                    let sp3m = V::load(g3m.add(o));
                    let sp2m = V::load(g2m.add(o));
                    let sp3p = V::load(g3p.add(o));
                    let aux01 = sp0.mul(v1_4).add(sp1);
                    let aux02 = sp0.mul(sp1);
                    let aux03 = sp2p.mul(sp3m);
                    let aux04 = sp2p.mul(v3_4).add(sp3m.mul(v2_4));
                    let aux05 = sp2m.mul(sp3p);
                    let aux06 = sp2m.mul(v3_4).add(sp3p.mul(v2_4));
                    let aux07 = aux02.mul(v3_4);
                    let aux08 = aux02.mul(v2_4);
                    let q_2p3m = c_2p3m.mul(aux03.mul(aux01).sub(aux02.mul(aux04)));
                    let q_2m3p = c_2m3p.mul(aux05.mul(aux01).sub(aux02.mul(aux06)));
                    let q2pd0 = t_2p3m.mul(aux03.mul(v1_4).sub(sp1.mul(aux04)));
                    let q2pd1 = t_2p3m.mul(aux03.sub(sp0.mul(aux04)));
                    let q2md0 = t_2m3p.mul(aux05.mul(v1_4).sub(sp1.mul(aux06)));
                    // WW3 has AUX03 here, not AUX05
                    let q2md1 = t_2m3p.mul(aux03.sub(sp0.mul(aux06)));
                    let ts = tmp_s.add(2 * jt + side);
                    *ts = q_2p3m.add(q_2m3p);
                    *ts.add(ntmp) = q_2p3m.neg();
                    *ts.add(2 * ntmp) = q_2m3p.neg();
                    let td = tmp_d.add(2 * jt + side);
                    *td = q2pd0.add(q2md0);
                    *td.add(ntmp) = q2pd1.add(q2md1);
                    *td.add(2 * ntmp) = n_2p3m.mul(aux01.mul(sp3m).sub(aux07));
                    *td.add(3 * ntmp) = n_2m3p.mul(aux01.mul(sp3p).sub(aux07));
                    *td.add(4 * ntmp) = n_2p3m.mul(aux01.mul(sp2p).sub(aux08));
                    *td.add(5 * ntmp) = n_2m3p.mul(aux01.mul(sp2m).sub(aux08));
                }
            }
            for g in &p.seg[c.seg.start..c.seg.end] {
                let o = (j + m) as isize + g.off as isize;
                add_seg::<V>(s.offset(o), r, g, tmp_s, p.src_s.as_ptr().add(g.at as usize));
                add_seg::<V>(d.offset(o), r, g, tmp_d, p.src_d.as_ptr().add(g.at as usize));
            }
            j += V::L;
        }
    }
    for ith in 0..nth {
        for ik in 0..nk {
            tstot[ith + ik * nth] = (*s.add(ith * r + m + ik)).to();
            tsder[ith + ik * nth] = (*d.add(ith * r + m + ik)).to();
        }
    }
}

dispatch!(gqm_f64, gqm_loop, f64, D8, D4, (p: &GqmPlan, i: &GqmIn, w: &mut [f64], tstot: &mut [f64], tsder: &mut [f64]));
dispatch!(gqm_f32, gqm_loop, f32, S16, S8, (p: &GqmPlan, i: &GqmIn, w: &mut [f32], tstot: &mut [f64], tsder: &mut [f64]));

impl GqmTables {
    /// `W3SNLGQM`: source `S` and diagonal `D` of the nonlinear interactions
    /// for the action spectrum `a(ith + nth ik)`, the group velocities
    /// `cg(ik)` and the radian frequencies `sig(ik)` (`SIG(1..NK)`),
    /// single-precision values in `f64`. `dth` is WW3's `DTH`. The loop is
    /// that of the module `snl_cpu`, with the bits of
    /// [`GqmTables::snl_ww3`].
    pub fn snl(&self, a: &[f64], cg: &[f64], sig: &[f64], dth: f64) -> (Vec<f64>, Vec<f64>) {
        self.snl_fast(a, cg, sig, dth, |p, i, s, d| with_work(p.work(i.nk), |w| gqm_f64(p, i, w, s, d)))
    }

    /// [`GqmTables::snl`] with the sums over the interactions in single
    /// precision: twice the values per vector, for a round-off of about
    /// 1e-6 of the largest value. No source step calls it.
    pub fn snl_f32(&self, a: &[f64], cg: &[f64], sig: &[f64], dth: f64) -> (Vec<f64>, Vec<f64>) {
        self.snl_fast(a, cg, sig, dth, |p, i, s, d| with_work(p.work(i.nk), |w| gqm_f32(p, i, w, s, d)))
    }

    /// The parts of `W3SNLGQM` around the loop.
    fn snl_fast(&self, a: &[f64], cg: &[f64], sig: &[f64], dth: f64, sums: impl FnOnce(&GqmPlan, &GqmIn, &mut [f64], &mut [f64])) -> (Vec<f64>, Vec<f64>) {
        let (nt, nf, lb) = (self.nth, self.nk, LBUF as usize);
        let tpi = TPI32 as f64;
        let mut f = vec![0f64; nt * nf];
        for ik in 0..nf {
            for ith in 0..nt {
                let i = ith + ik * nt;
                f[i] = ((a[i] as f32 * sig[ik] as f32) as f64) * tpi / cg[ik];
            }
        }
        let mut accmax = 0f32;
        let mut scal = vec![0f64; nf];
        for ik in 0..nf {
            let mut s = 0f64;
            for x in &f[ik * nt..(ik + 1) * nt] {
                s += x;
            }
            let sume = (s * dth) as f32;
            let satval = (sume as f64 * self.freq[ik].powi(5)) as f32;
            let accval = (sume as f64 * self.freq[ik].powi(4)) as f32;
            if accval > accmax {
                accmax = accval;
            }
            if satval > self.par.thrsat {
                scal[ik] = self.tb_sca[lb + ik];
            }
        }
        let (nq, nt1) = (self.par.nq_om2, self.par.nt1);
        let conf: Vec<[f64; 6]> = self
            .idconf
            .iter()
            .map(|&[jf1, jt1, iq]| {
                let i3 = (iq - 1) + nq * (jt1 - 1) + nq * nt1 * (jf1 - 1);
                let t = |k: usize| self.tb3[k][i3];
                [self.tb_v14[jf1 - 1], t(TB_V24), t(TB_V34), t(TB_TPM), t(TB_TMP), t(TB_FAC)]
            })
            .collect();
        let m = self.plan.m;
        let i = GqmIn { nk: nf, f: &f, coef: &self.f_coef[lb - m..lb + nf + m], scal: &scal, conf: &conf };
        let (mut s, mut d) = (vec![0f64; nt * nf], vec![0f64; nt * nf]);
        sums(&self.plan, &i, &mut s, &mut d);
        let amp = &self.par.amp;
        let ampfac = amp[3] * (accmax / amp[1]).max(1.0).powf(amp[0]).min(amp[2]);
        for ik in 0..nf {
            for i in ik * nt..(ik + 1) * nt {
                s[i] = s[i] * ampfac as f64 * cg[ik] / (tpi * sig[ik]);
                d[i] *= ampfac as f64;
            }
        }
        (s, d)
    }
}

// ------------------------------------------------------------------- DIA

/// The index tables of the DIA as frequency offsets and rotations.
#[derive(Clone, Debug)]
pub(crate) struct DiaPlan {
    /// Frequencies where the interactions are computed (`NFRCHG`).
    nx: usize,
    /// Margins of the extended spectrum and of the interactions below the
    /// first frequency.
    mu: usize,
    mc: usize,
    /// Lengths of a row of frequencies of both.
    ru: usize,
    rc: usize,
    /// (frequency offset, rotation) of `IP11..IM24` and `IC11..IC82`.
    ip: [(i32, u32); 16],
    ic: [(i32, u32); 16],
    /// `AF11` of each frequency.
    af: Vec<f64>,
}

impl DiaPlan {
    /// `None` if a table is not a shift (the loop of WW3 is then used).
    pub(crate) fn new(p: &Dia) -> Option<DiaPlan> {
        let nth = p.nth;
        if nth == 0 || p.nfr == 0 || p.nspecx % nth != 0 || p.nspecx < p.nfr * nth || p.ip.len() != 16 || p.ic.len() != 16 {
            return None;
        }
        let nx = p.nspecx / nth;
        // the shift of a table over `rows` frequencies into `rmax`
        let shift = |t: &Vec<i32>, rows: usize, rmax: usize| -> Option<(i32, u32)> {
            let t = t.get(..rows * nth)?;
            let n = nth as i32;
            // from the last frequency, which reads no bin below the first
            let k = t[(rows - 1) * nth] - 1;
            let (off, rot) = (k.div_euclid(n) - (rows as i32 - 1), k.rem_euclid(n));
            for (isp, &v) in t.iter().enumerate() {
                let (ifr, ith) = ((isp / nth) as i32, (isp % nth) as i32);
                let to = ifr + off;
                let ok = if to < 0 { v <= 0 && v > -n } else { v == to * n + (ith + rot) % n + 1 && to < rmax as i32 };
                if !ok {
                    return None;
                }
            }
            Some((off, rot as u32))
        };
        let (mut ip, mut ic) = ([(0, 0); 16], [(0, 0); 16]);
        for (x, t) in ip.iter_mut().zip(&p.ip) {
            *x = shift(t, nx, p.nfrhgh)?;
        }
        for (x, t) in ic.iter_mut().zip(&p.ic) {
            *x = shift(t, p.nfr, nx)?;
        }
        let af: Vec<f64> = (0..nx).map(|i| p.af11[i * nth]).collect();
        if (0..p.nspecx).any(|i| p.af11[i] != af[i / nth]) {
            return None;
        }
        let low = |t: &[(i32, u32); 16]| t.iter().fold(0, |m, x| m.max(-x.0)) as usize;
        let high = |t: &[(i32, u32); 16]| t.iter().fold(0, |m, x| m.max(x.0)) as usize;
        let (mu, mc) = (low(&ip), low(&ic));
        let ru = (mu + (nx + high(&ip)).max(p.nfrhgh) + LMAX).next_multiple_of(LMAX);
        let rc = (mc + (p.nfr + high(&ic)).max(nx) + LMAX).next_multiple_of(LMAX);
        Some(DiaPlan { nx, mu, mc, ru, rc, ip, ic, af })
    }

    /// The length of the work array.
    fn work(&self, nth: usize) -> usize {
        nth * (self.ru + 8 * self.rc) + self.nx + 3 * LMAX + (self.nx * nth).next_multiple_of(LMAX)
    }
}

/// The DIA: `S / CON` and `D`, summed in WW3's order (`a` the action
/// spectrum, `con` its scaling per frequency, `cons` that of the
/// interactions with the depth).
#[inline(always)]
unsafe fn dia_loop<V: Simd<E = f64>>(q: &DiaPlan, p: &Dia, a: &[f64], con: &[f64], cons: f64, w: &mut [f64], s: &mut [f64], d: &mut [f64]) {
    let (nth, nfr, nh, nx, ru, rc) = (p.nth, p.nfr, p.nfrhgh, q.nx, q.ru, q.rc);
    assert!(a.len() >= nfr * nth && s.len() == nfr * nth && d.len() == nfr * nth && con.len() == nfr);
    assert!(q.af.len() == nx && w.len() == q.work(nth) && q.mu + nh <= ru && V::L <= LMAX);
    let (u, w) = w.split_at_mut(nth * ru);
    let (c, w) = w.split_at_mut(nth * 8 * rc);
    let (last, w) = w.split_at_mut(2 * LMAX);
    let (e, af) = w.split_at_mut((nx * nth).next_multiple_of(LMAX));
    // the energy in WW3's order, where the divisions of a row share the divisor
    for ((e, a), c) in e.chunks_exact_mut(nth).zip(a.chunks_exact(nth)).zip(con) {
        for (e, a) in e.iter_mut().zip(a) {
            *e = a / c;
        }
    }
    af.fill(0.0);
    for (x, y) in af.iter_mut().zip(&q.af) {
        *x = cons * *y;
    }
    for ith in 0..nth {
        let row = &mut u[ith * ru..][..ru];
        row[..q.mu].fill(0.0);
        row[q.mu + nh..].fill(0.0);
        let row = &mut row[q.mu..][..nh];
        for ifr in 0..nfr {
            row[ifr] = e[ith + ifr * nth];
        }
        for ifr in nfr..nh {
            row[ifr] = row[ifr - 1] * p.fachfe;
        }
        for k in 0..8 {
            c[(ith * 8 + k) * rc..][..q.mc].fill(0.0);
        }
    }
    // SAFETY of the pointers below: the directions are taken modulo NTH, the
    // rows start at the margin plus a frequency plus an offset not below
    // minus the margin, and end inside ru and rc by their definitions; the
    // eight arrays of one direction follow each other in c: SA1, SA2, DA1P,
    // DA2P, DA1M, DA2M, DA1C, DA2C.
    let (u, c, af) = (u.as_ptr(), c.as_mut_ptr(), af.as_ptr());
    let mut wg = [V::splat(0.0); 8];
    let mut sw = [V::splat(0.0); 8];
    for k in 0..8 {
        wg[k] = V::splat(p.awg[k]);
        sw[k] = V::splat(p.swg[k]);
    }
    let dal1 = V::splat(p.dal[0]);
    let dal2 = V::splat(p.dal[1]);
    let dal3 = V::splat(p.dal[2]);
    let mut at = [u; 16];
    for ith in 0..nth {
        for (x, &(off, rot)) in at.iter_mut().zip(&q.ip) {
            let to = ith + rot as usize;
            let to = if to >= nth { to - nth } else { to };
            *x = u.add(to * ru + q.mu).offset(off as isize);
        }
        let u0 = u.add(ith * ru + q.mu);
        let out = c.add(ith * 8 * rc + q.mc);
        let mut j = 0;
        while j < nx {
            // the sum of four neighbours with their weights
            macro_rules! mean4 {
                ($w:expr, $t:expr) => {
                    wg[$w]
                        .mul(V::load(at[$t].add(j)))
                        .add(wg[$w + 1].mul(V::load(at[$t + 1].add(j))))
                        .add(wg[$w + 2].mul(V::load(at[$t + 2].add(j))))
                        .add(wg[$w + 3].mul(V::load(at[$t + 3].add(j))))
                };
            }
            let e00 = V::load(u0.add(j));
            let ep1 = mean4!(0, 0);
            let em1 = mean4!(4, 4);
            let ep2 = mean4!(0, 8);
            let em2 = mean4!(4, 12);
            let ca = V::load(af.add(j));
            let factor = ca.mul(e00);
            let sa1a = e00.mul(ep1.mul(dal1).add(em1.mul(dal2)));
            let sa1b = sa1a.sub(ep1.mul(em1).mul(dal3));
            let sa2a = e00.mul(ep2.mul(dal1).add(em2.mul(dal2)));
            let sa2b = sa2a.sub(ep2.mul(em2).mul(dal3));
            let e1 = dal1.mul(e00);
            let e2 = dal2.mul(e00);
            let o = out.add(j);
            factor.mul(sa1b).store(o);
            factor.mul(sa2b).store(o.add(rc));
            factor.mul(e1.sub(dal3.mul(em1))).store(o.add(2 * rc));
            factor.mul(e1.sub(dal3.mul(em2))).store(o.add(3 * rc));
            factor.mul(e2.sub(dal3.mul(ep1))).store(o.add(4 * rc));
            factor.mul(e2.sub(dal3.mul(ep2))).store(o.add(5 * rc));
            ca.mul(sa1a.add(sa1b)).store(o.add(6 * rc));
            ca.mul(sa2a.add(sa2b)).store(o.add(7 * rc));
            j += V::L;
        }
    }
    let m2 = V::splat(-2.0);
    let c = c as *const f64;
    for ith in 0..nth {
        for (x, &(off, rot)) in at.iter_mut().zip(&q.ic) {
            let to = ith + rot as usize;
            let to = if to >= nth { to - nth } else { to };
            *x = c.add(to * 8 * rc + q.mc).offset(off as isize);
        }
        let c0 = c.add(ith * 8 * rc + q.mc);
        let mut j = 0;
        while j < nfr {
            let o = c0.add(j);
            let mut ss = m2.mul(V::load(o).add(V::load(o.add(rc))));
            let mut dd = m2.mul(V::load(o.add(6 * rc)).add(V::load(o.add(7 * rc))));
            for k in 0..8 {
                let (a1, a2) = (at[2 * k].add(j), at[2 * k + 1].add(j));
                let g = if k < 4 { 2 * rc } else { 4 * rc };
                ss = ss.add(wg[k].mul(V::load(a1).add(V::load(a2.add(rc)))));
                dd = dd.add(sw[k].mul(V::load(a1.add(g)).add(V::load(a2.add(g + rc)))));
            }
            ss.store(last.as_mut_ptr());
            dd.store(last.as_mut_ptr().add(LMAX));
            for l in 0..V::L.min(nfr - j) {
                s[ith + (j + l) * nth] = last[l];
                d[ith + (j + l) * nth] = last[LMAX + l];
            }
            j += V::L;
        }
    }
}

dispatch!(dia_f64, dia_loop, f64, D8, D4, (q: &DiaPlan, p: &Dia, a: &[f64], con: &[f64], cons: f64, w: &mut [f64], s: &mut [f64], d: &mut [f64]));

/// [`crate::sources::snl1`] with the plan `q` of the tables `p`.
pub(crate) fn snl1(q: &DiaPlan, p: &Dia, a: &[f64], cg: &[f64], kdmean: f64) -> (Vec<f64>, Vec<f64>) {
    let nspec = p.nfr * p.nth;
    let tpiinv = 1.0 / std::f64::consts::TAU;
    let x = (p.kdcon * kdmean).max(p.kdmn);
    let x2 = (p.snls[2] * x).max(-1e15);
    let cons = p.snlc1 * (1.0 + p.snls[0] / x * (1.0 - p.snls[1] * x) * x2.exp());
    let con: Vec<f64> = (0..p.nfr).map(|ifr| tpiinv / p.sig[ifr] * cg[ifr]).collect();
    let (mut s, mut d) = (vec![0f64; nspec], vec![0f64; nspec]);
    with_work(q.work(p.nth), |w| dia_f64(q, p, a, &con, cons, w, &mut s, &mut d));
    for (row, c) in s.chunks_exact_mut(p.nth).zip(&con) {
        for x in row {
            *x *= c;
        }
    }
    (s, d)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gqm::GqmParams;

    /// A reproducible spectrum with empty bins, `seed` changing it.
    fn spectrum(n: usize, seed: u64) -> Vec<f64> {
        let mut x = seed;
        (0..n)
            .map(|i| {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = (x >> 40) as f64 / (1u64 << 24) as f64;
                if u < 0.1 {
                    0.0
                } else {
                    (u * (-(i as f64) / (0.3 * n as f64)).exp()) as f32 as f64
                }
            })
            .collect()
    }

    fn same(a: &[f64], b: &[f64]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
    }

    fn some(a: &[f64]) -> bool {
        a.iter().any(|&x| x != 0.0) && a.iter().all(|x| x.is_finite())
    }

    /// The fast loop against the loop of WW3, to the bit, over several sets
    /// of parameters and spectral grids.
    #[test]
    fn gqm_gives_the_bits_of_ww3_order() {
        let sets = [
            (32, 36, GqmParams { nf1: 11, nt1: 6, nq_om2: 6, thrsat: 5e-5, thrcou: 0.05, amp: [1.0, 0.0022, 2.0, 1.0], nltail: -5.0 }),
            (36, 36, GqmParams::default()),
            (29, 24, GqmParams { nf1: 20, nt1: 6, nq_om2: 6, thrcou: 0.0, ..GqmParams::default() }),
            (35, 18, GqmParams { nf1: 26, nltail: -4.5, ..GqmParams::default() }),
        ];
        for (nk, nth, par) in sets {
            let (fr1, xfr) = (0.0339f32, 1.1f32);
            let t = GqmTables::new(&par, nk, nth, fr1, xfr).unwrap();
            let sig: Vec<f64> = (0..nk).map(|ik| (TPI32 * fr1 * xfr.powi(ik as i32)) as f64).collect();
            let cg: Vec<f64> = sig.iter().map(|s| 9.806 / (2.0 * s)).collect();
            let dth = (TPI32 / nth as f32) as f64;
            for seed in 1..4 {
                let mut a = spectrum(nk * nth, seed);
                // a hole in frequency, below the saturation threshold
                a[12 * nth..14 * nth].fill(0.0);
                let (s0, d0) = t.snl_ww3(&a, &cg, &sig, dth);
                let (s1, d1) = t.snl(&a, &cg, &sig, dth);
                assert!(some(&s0) && some(&d0));
                assert!(same(&s0, &s1) && same(&d0, &d1), "NK {nk} NTH {nth} {par:?}");
                let (s2, d2) = t.snl_f32(&a, &cg, &sig, dth);
                for (x, y) in [(&s0, &s2), (&d0, &d2)] {
                    let max = x.iter().fold(0f64, |m, x| m.max(x.abs()));
                    assert!(x.iter().zip(y).all(|(x, y)| (x - y).abs() < 1e-5 * max));
                }
            }
        }
    }

    /// The portable vectors give the bits of those chosen at run time.
    #[test]
    fn vectors_agree() {
        let (nk, nth) = (32, 36);
        let t = GqmTables::new(&GqmParams::default(), nk, nth, 0.0339, 1.1).unwrap();
        let (p, f) = (&t.plan, spectrum(nk * nth, 7));
        let lb = LBUF as usize;
        let scal: Vec<f64> = (0..nk).map(|k| if k % 7 == 3 { 0.0 } else { 1.0 + k as f64 }).collect();
        let conf = vec![[1.1, 0.7, 1.3, 0.2, 0.3, 0.5]; t.nconf()];
        let i = GqmIn { nk, f: &f, coef: &t.f_coef[lb - p.m..lb + nk + p.m], scal: &scal, conf: &conf };
        let z = || (vec![0.0; nk * nth], vec![0.0; nk * nth]);
        let ((mut s0, mut d0), (mut s1, mut d1)) = (z(), z());
        // SAFETY: Any4 needs no particular instructions
        with_work(p.work(nk), |w| unsafe { gqm_loop::<Any4<f64>>(p, &i, w, &mut s0, &mut d0) });
        with_work(p.work(nk), |w| gqm_f64(p, &i, w, &mut s1, &mut d1));
        assert!(some(&s0) && same(&s0, &s1) && same(&d0, &d1));
    }

    /// The offsets, rotations and positions the loop trusts, and the twelve
    /// terms of each bin.
    #[test]
    fn positions_in_bounds() {
        for nth in [18, 24, 36] {
            let t = GqmTables::new(&GqmParams::default(), 32, nth, 0.0339, 1.1).unwrap();
            let p = &t.plan;
            assert_eq!(p.conf.len(), t.nconf());
            for c in &p.conf {
                assert!(c.rot.iter().flatten().all(|&r| (r as usize) < nth) && c.off.iter().all(|o| o.unsigned_abs() as usize <= p.m));
                let mut terms = 0;
                for g in &p.seg[c.seg.clone()] {
                    assert!(g.b0 < g.b1 && g.b1 as usize <= nth && g.off.unsigned_abs() as usize <= p.m);
                    terms += g.n * (g.b1 - g.b0);
                    for k in g.at as usize..(g.at + g.n) as usize {
                        for b in [g.b0 as i32, g.b1 as i32 - 1] {
                            for (x, kinds) in [(p.src_s[k] + 2 * b, 3), (p.src_d[k] + 2 * b, 6)] {
                                assert!(x >= 0 && x < kinds * 2 * nth as i32);
                            }
                        }
                    }
                }
                assert_eq!(terms as usize, 12 * nth);
            }
        }
    }

    /// The DIA against the loop of WW3, to the bit.
    #[test]
    fn dia_gives_the_bits_of_ww3_order() {
        use crate::ww3grid::{source_params, GridSetup, Namelists};
        for (nk, nth) in [(32, 36), (25, 24), (37, 36)] {
            let setup = GridSetup { nk, nth, fr1: 0.0339, xfr: 1.1, thoff: 0.0, dmin: 1.0, dtmax: 600.0, dtmin: 10.0, nsea: 1 };
            let p = Dia::new(&source_params(&setup, &Namelists::parse("END OF NAMELISTS\n")).unwrap()).unwrap();
            let q = DiaPlan::new(&p).expect("the tables of INSNL1 are shifts");
            let cg: Vec<f64> = p.sig.iter().map(|s| 9.806 / (2.0 * s)).collect();
            for seed in 1..4 {
                let a = spectrum(nk * nth, seed);
                let (s0, d0) = crate::sources::snl1_ww3(&p, &a, &cg, 3.0);
                let (s1, d1) = snl1(&q, &p, &a, &cg, 3.0);
                assert!(some(&s0) && some(&d0));
                assert!(same(&s0, &s1) && same(&d0, &d1), "NK {nk} NTH {nth}");
            }
        }
    }
}

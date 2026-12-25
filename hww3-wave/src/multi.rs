//! The coupling of `ww3_multi` on the GPU: the exchange kernels between the
//! models of the regular grid and of the polar grids ([`crate::couple`]
//! builds their tables on the host and holds their CPU transcriptions).
//!
//! - [`cpl_boundary()`]: the boundary data of a polar grid, `BBPI / CG =
//!   sum_k RD_k VA_1 / CG_1` at the bilinear corners on the regular grid
//!   (one unit per boundary point and component); handed to the polar model
//!   by [`crate::model::Model::uq_push_boundary`].
//! - [`cpl_feedback()`]: the feedback into the regular grid, `VA_1 = CG_1
//!   sum_l w_l VA_s / CG_s` at its receivers (one unit per receiver and
//!   component).
//!
//! Both are linear in the spectra with fixed weights and group velocities:
//! the tangent applies the same kernels to the tangent spectra.

// The `#[cube]` macro generates, for every kernel, a launch struct and
// functions that carry no documentation; the kernels themselves are
// documented below.
#![allow(missing_docs)]

use crate::couple::{BoundaryTable, FeedbackTable};
use crate::device::Real;
use cubecl::client::Client;
use cubecl::prelude::*;
use cubecl::server::Handle;
use std::marker::PhantomData;

/// `out[b nspec + isp] = sum_k rd[4 b + k] va[(ik np + s_k) nth + th] /
/// cg[(ik + 1) np + s_k]` over the corners `s_k = src[4 b + k]` kept.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn cpl_boundary<F: Float>(va: &[F], cg: &[F], src: &[u32], rd: &[F], out: &mut [F], np: usize, nbnd: usize, #[comptime] nk: usize, #[comptime] nth: usize) {
    let nspec = nk * nth;
    let g = ABSOLUTE_POS;
    if g < nbnd * nspec {
        let b = g / nspec;
        let isp = g - b * nspec;
        let ik = isp / nth;
        let th = isp - ik * nth;
        let mut v = F::new(0.0f32);
        for k in 0..4usize {
            let s = src[4 * b + k];
            if s != 4294967295u32 {
                let i = s as usize;
                v += rd[4 * b + k] * va[(ik * np + i) * nth + th] / cg[(ik + 1) * np + i];
            }
        }
        out[g] = v;
    }
}

/// `va1[(ik np1 + d) nth + th] = cg1[(ik + 1) np1 + d] sum_l w[l] vas[(ik
/// nps + s_l) nth + th] / cgs[(ik + 1) nps + s_l]` for the receivers `d =
/// rec[r]` and their links `l = start[r] .. start[r + 1]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn cpl_feedback<F: Float>(
    va1: &mut [F],
    cg1: &[F],
    vas: &[F],
    cgs: &[F],
    rec: &[u32],
    start: &[u32],
    src: &[u32],
    w: &[F],
    np1: usize,
    nps: usize,
    nrec: usize,
    #[comptime] nk: usize,
    #[comptime] nth: usize,
) {
    let nspec = nk * nth;
    let g = ABSOLUTE_POS;
    if g < nrec * nspec {
        let r = g / nspec;
        let isp = g - r * nspec;
        let ik = isp / nth;
        let th = isp - ik * nth;
        let mut v = F::new(0.0f32);
        let l0 = start[r] as usize;
        let l1 = start[r + 1] as usize;
        for l in l0..l1 {
            let s = src[l] as usize;
            v += w[l] * vas[(ik * nps + s) * nth + th] / cgs[(ik + 1) * nps + s];
        }
        let d = rec[r] as usize;
        va1[(ik * np1 + d) * nth + th] = cg1[(ik + 1) * np1 + d] * v;
    }
}

fn bf(h: &Handle, n: usize) -> BufferArg {
    unsafe { BufferArg::from_raw_parts(h.clone(), crate::prop::len32(n)) }
}

fn dims(n: usize) -> (CubeCount, CubeDim) {
    (CubeCount::Static((n as u32).div_ceil(256).max(1), 1, 1), CubeDim::new_1d(256))
}

/// The boundary table of a polar grid on the device.
pub struct BoundaryDev<F: Real> {
    /// Number of boundary points.
    pub nbnd: usize,
    d_src: Handle,
    d_rd: Handle,
    _f: PhantomData<F>,
}

impl<F: Real> BoundaryDev<F> {
    /// Upload `t`.
    pub fn new(client: &Client, t: &BoundaryTable) -> BoundaryDev<F> {
        let rd: Vec<F> = t.rd.iter().map(|&x| <F as crate::backend::Scalar>::of_f64(x)).collect();
        BoundaryDev { nbnd: t.nbnd(), d_src: client.create_from_slice(u32::as_bytes(&t.src)), d_rd: client.create_from_slice(F::as_bytes(&rd)), _f: PhantomData }
    }

    /// The boundary data (`BBPI / CG`, `[b nspec + isp]`) from the spectra
    /// `va` and group velocities `cg` of the regular grid (`np` points), in
    /// a new buffer.
    pub fn stage(&self, client: &Client, va: &Handle, cg: &Handle, np: usize, nk: usize, nth: usize) -> Handle {
        let n = self.nbnd * nk * nth;
        let out = client.empty(n.max(1) * std::mem::size_of::<F>());
        let (c, d) = dims(n);
        unsafe {
            cpl_boundary::launch_unchecked::<F>(client, c, d, bf(va, nk * np * nth), bf(cg, (nk + 2) * np), bf(&self.d_src, 4 * self.nbnd), bf(&self.d_rd, 4 * self.nbnd), bf(&out, n), np, self.nbnd, nk, nth);
        }
        out
    }
}

/// The feedback of one polar grid into the regular grid on the device.
pub struct FeedbackDev<F: Real> {
    /// Number of receivers.
    pub nrec: usize,
    d_rec: Handle,
    d_start: Handle,
    d_src: Handle,
    d_w: Handle,
    nlink: usize,
    _f: PhantomData<F>,
}

impl<F: Real> FeedbackDev<F> {
    /// Upload the table of source grid `j` of `t`.
    pub fn new(client: &Client, t: &FeedbackTable, j: usize) -> FeedbackDev<F> {
        let w: Vec<F> = t.w[j].iter().map(|&x| <F as crate::backend::Scalar>::of_f64(x)).collect();
        let one = |v: &[u32]| if v.is_empty() { client.create_from_slice(u32::as_bytes(&[0u32])) } else { client.create_from_slice(u32::as_bytes(v)) };
        FeedbackDev {
            nrec: t.rec[j].len(),
            d_rec: one(&t.rec[j]),
            d_start: one(&t.start[j]),
            d_src: one(&t.src[j]),
            d_w: if w.is_empty() { client.create_from_slice(F::as_bytes(&[<F as crate::backend::Scalar>::of_f64(0.0)])) } else { client.create_from_slice(F::as_bytes(&w)) },
            nlink: t.src[j].len().max(1),
            _f: PhantomData,
        }
    }

    /// Overwrite the receivers of `va1` (regular grid, `np1` points, group
    /// velocities `cg1`) from `vas` (polar grid, `nps` points, `cgs`).
    #[allow(clippy::too_many_arguments)]
    pub fn apply(&self, client: &Client, va1: &Handle, cg1: &Handle, np1: usize, vas: &Handle, cgs: &Handle, nps: usize, nk: usize, nth: usize) {
        if self.nrec == 0 {
            return;
        }
        let n = self.nrec * nk * nth;
        let (c, d) = dims(n);
        unsafe {
            cpl_feedback::launch_unchecked::<F>(
                client,
                c,
                d,
                bf(va1, nk * np1 * nth),
                bf(cg1, (nk + 2) * np1),
                bf(vas, nk * nps * nth),
                bf(cgs, (nk + 2) * nps),
                bf(&self.d_rec, self.nrec),
                bf(&self.d_start, self.nrec + 1),
                bf(&self.d_src, self.nlink),
                bf(&self.d_w, self.nlink),
                np1,
                nps,
                self.nrec,
                nk,
                nth,
            );
        }
    }
}

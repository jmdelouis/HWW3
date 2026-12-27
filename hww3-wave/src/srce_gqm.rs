//! Two other GPU loops of the GQM ([`crate::gqm`]) for the source kernel
//! [`mod@crate::srce`] ([`crate::srce::SourceKernel::gqm_alg`]), with the
//! sums of `W3SNLGQM` in another order than its first loop (round-off).
//!
//! The first loop computes every interaction twice, for the source and for
//! the diagonal, and synchronises the cube four times per configuration and
//! side.
//!
//! - `snl_gqm_push`: the source and the diagonal in one pass, so each
//!   interaction once and two synchronisations, for eight contributions per bin
//!   in shared memory instead of five.
//! - `snl_gqm_pull`: every bin computes the six interactions it takes part in
//!   per configuration and side, from the spectrum alone. Nothing is
//!   exchanged, so the loop has no synchronisation, for about three times the
//!   arithmetic. The spectrum is stored with its margins in frequency (zeros
//!   below, the tail above) and its directions twice, so that every partner
//!   is at a constant distance.
//!
//! `snl_gqm_pull_tl` is the tangent of the second for the kernel
//! [`mod@crate::srce_tl`], the values and their derivatives in one pass.

// as in srce: the `#[cube]` macro generates items without documentation
#![allow(missing_docs)]

use crate::srce::{tpi, K_CG};
use cubecl::prelude::*;

/// The length of the shared array `gs` of the loop `alg` (0: the loop of
/// [`mod@crate::srce`]) with the margin `m` of the tables.
pub(crate) fn gs_len(alg: u32, nk: usize, nth: usize, m: usize) -> usize {
    match alg {
        0 => 5 * nk * nth,
        1 => 8 * nk * nth,
        _ => 2 * nth * (nk + 2 * m),
    }
}

/// The length of the shared array `gs` of the tangent kernel
/// [`mod@crate::srce_tl`] with the loop `alg` (0: its first loop, else
/// `snl_gqm_pull_tl`) and the margin `m` of the tables.
pub(crate) fn gs_len_tl(alg: u32, nk: usize, nth: usize, m: usize) -> usize {
    match alg {
        0 => 5 * nk * nth,
        _ => 4 * nth * (nk + 2 * m),
    }
}

/// `GQAMP`'s factor from `ACCMAX`.
#[cube]
fn ampfac<F: Float>(gq: &[F], accmax: F) -> F {
    gq[4] * min(max(accmax / gq[2], F::new(1.0f32)).powf(gq[1]), gq[3])
}

/// `scale S` and `scale D` added to `vs` and `vd` from the sums `tt`, `td`.
/// Ends with a cube synchronisation.
#[cube]
#[allow(clippy::too_many_arguments)]
fn finish<F: Float>(
    sig: &[F],
    kb: &Shared<[F]>,
    tt: &mut Shared<[F]>,
    td: &mut Shared<[F]>,
    vs: &mut Shared<[F]>,
    vd: &mut Shared<[F]>,
    scale: F,
    amp: F,
    #[comptime] nk: usize,
    #[comptime] nth: usize,
    #[comptime] nu: usize,
) {
    let t = UNIT_POS as usize;
    let nspec = nk * nth;
    for r in 0..(nspec + nu - 1) / nu {
        let is = r * nu + t;
        if is < nspec {
            let ik = is / nth;
            vs[is] += scale * (tt[is] * amp * kb[K_CG * nk + ik] / (tpi::<F>() * sig[ik + 1]));
            vd[is] += scale * (td[is] * amp);
        }
    }
    sync_cube();
}

/// The GQM with the source and the diagonal in one pass; the arguments are
/// those of `snl_gqm` of [`mod@crate::srce`], with eight contributions per bin
/// in `gs`. Ends with a cube synchronisation.
#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn snl_gqm_push<F: Float>(
    gq: &[F],
    gqi: &[u32],
    sig: &[F],
    a: &Shared<[F]>,
    kb: &Shared<[F]>,
    f: &mut Shared<[F]>,
    sat: &mut Shared<[F]>,
    tt: &mut Shared<[F]>,
    td: &mut Shared<[F]>,
    gs: &mut Shared<[F]>,
    vs: &mut Shared<[F]>,
    vd: &mut Shared<[F]>,
    scale: F,
    #[comptime] nk: usize,
    #[comptime] nth: usize,
    #[comptime] nu: usize,
) {
    let t = UNIT_POS as usize;
    let zero = F::new(0.0f32);
    let nspec = nk * nth;
    let nconf = gqi[0] as usize;
    let m = gqi[1] as usize;
    let fb = 8usize;
    let sb = fb + nk;
    let cb = sb + nk;
    let kbase = cb + nk + 2 * m;
    for r in 0..(nspec + nu - 1) / nu {
        let is = r * nu + t;
        if is < nspec {
            let ik = is / nth;
            f[is] = a[is] * sig[ik + 1] * tpi::<F>() / kb[K_CG * nk + ik];
            tt[is] = zero;
            td[is] = zero;
        }
    }
    sync_cube();
    if t < nk {
        let mut s = zero;
        for jt in 0..nth {
            s += f[t * nth + jt];
        }
        let sume = s * gq[5];
        let fr = gq[fb + t];
        let f4 = fr * fr * fr * fr;
        sat[t] = sume * (f4 * fr);
        sat[nk + t] = sume * f4;
    }
    sync_cube();
    let mut accmax = zero;
    for jf in 0..nk {
        accmax = max(accmax, sat[nk + jf]);
    }
    let amp = ampfac::<F>(gq, accmax);
    let thrsat = gq[0];
    for c in 0..nconf {
        let gb = kbase + 5 * c;
        let ib = 2 + 13 * c;
        let v1_4 = gq[gb];
        let v2_4 = gq[gb + 1];
        let v3_4 = gq[gb + 2];
        let tpm = gq[gb + 3];
        let tmp = gq[gb + 4];
        let o1 = gqi[ib] as usize;
        let o2 = gqi[ib + 1] as usize;
        let o3 = gqi[ib + 2] as usize;
        for side in 0..2u32 {
            let sd = side as usize;
            let rot1 = gqi[ib + 3 + sd] as usize;
            let r2p = gqi[ib + 5 + 4 * sd] as usize;
            let r2m = gqi[ib + 6 + 4 * sd] as usize;
            let r3p = gqi[ib + 7 + 4 * sd] as usize;
            let r3m = gqi[ib + 8 + 4 * sd] as usize;
            for r in 0..(nspec + nu - 1) / nu {
                let is = r * nu + t;
                if is < nspec {
                    let jf0 = is / nth;
                    let jt0 = is - jf0 * nth;
                    let mut st = zero;
                    if sat[jf0] > thrsat {
                        st = gq[sb + jf0];
                    }
                    let t_2p3m = tpm * st;
                    let t_2m3p = tmp * st;
                    let w1 = jf0 + o1;
                    let w2 = jf0 + o2;
                    let w3 = jf0 + o3;
                    let row1 = min(max(w1, m), m + nk - 1) - m;
                    let row2 = min(max(w2, m), m + nk - 1) - m;
                    let row3 = min(max(w3, m), m + nk - 1) - m;
                    let cf1 = gq[cb + w1];
                    let cf2 = gq[cb + w2];
                    let cf3 = gq[cb + w3];
                    let sp0 = f[is];
                    let sp1 = f[row1 * nth + (jt0 + rot1) % nth] * cf1;
                    let sp2p = f[row2 * nth + (jt0 + r2p) % nth] * cf2;
                    let sp2m = f[row2 * nth + (jt0 + r2m) % nth] * cf2;
                    let sp3p = f[row3 * nth + (jt0 + r3p) % nth] * cf3;
                    let sp3m = f[row3 * nth + (jt0 + r3m) % nth] * cf3;
                    let aux01 = sp0 * v1_4 + sp1;
                    let aux02 = sp0 * sp1;
                    let aux03 = sp2p * sp3m;
                    let aux04 = sp2p * v3_4 + sp3m * v2_4;
                    let aux05 = sp2m * sp3p;
                    let aux06 = sp2m * v3_4 + sp3p * v2_4;
                    let aux07 = aux02 * v3_4;
                    let aux08 = aux02 * v2_4;
                    // -Delta1: the coupling coefficients swapped (source only)
                    let q_2p3m = select(side == 0u32, t_2p3m, t_2m3p) * (aux03 * aux01 - aux02 * aux04);
                    let q_2m3p = select(side == 0u32, t_2m3p, t_2p3m) * (aux05 * aux01 - aux02 * aux06);
                    let aux00 = q_2p3m + q_2m3p;
                    tt[is] += aux00;
                    td[is] += t_2p3m * (aux03 * v1_4 - sp1 * aux04) + t_2m3p * (aux05 * v1_4 - sp1 * aux06);
                    // a target outside 1 .. NK reads no contribution, and
                    // F_COEF is one inside
                    gs[is] = aux00;
                    gs[nspec + is] = q_2p3m;
                    gs[2 * nspec + is] = q_2m3p;
                    // WW3 has AUX03 in the second term of AUX10, not AUX05
                    gs[3 * nspec + is] = t_2p3m * (aux03 - sp0 * aux04) + t_2m3p * (aux03 - sp0 * aux06);
                    gs[4 * nspec + is] = t_2p3m * (aux01 * sp3m - aux07);
                    gs[5 * nspec + is] = t_2m3p * (aux01 * sp3p - aux07);
                    gs[6 * nspec + is] = t_2p3m * (aux01 * sp2p - aux08);
                    gs[7 * nspec + is] = t_2m3p * (aux01 * sp2m - aux08);
                }
            }
            sync_cube();
            for r in 0..(nspec + nu - 1) / nu {
                let is = r * nu + t;
                if is < nspec {
                    let jf0 = is / nth;
                    let jt0 = is - jf0 * nth;
                    let mut s = zero;
                    let mut d = zero;
                    if jf0 + m >= o1 && jf0 + m - o1 < nk {
                        let j = (jf0 + m - o1) * nth + (jt0 + nth - rot1) % nth;
                        s += gs[j];
                        d += gs[3 * nspec + j];
                    }
                    if jf0 + m >= o2 && jf0 + m - o2 < nk {
                        let row = (jf0 + m - o2) * nth;
                        let jp = row + (jt0 + nth - r2p) % nth;
                        let jm = row + (jt0 + nth - r2m) % nth;
                        s -= gs[nspec + jp] + gs[2 * nspec + jm];
                        d -= gs[4 * nspec + jp] + gs[5 * nspec + jm];
                    }
                    if jf0 + m >= o3 && jf0 + m - o3 < nk {
                        let row = (jf0 + m - o3) * nth;
                        let jm = row + (jt0 + nth - r3m) % nth;
                        let jp = row + (jt0 + nth - r3p) % nth;
                        s -= gs[nspec + jm] + gs[2 * nspec + jp];
                        d -= gs[6 * nspec + jm] + gs[7 * nspec + jp];
                    }
                    tt[is] += s;
                    td[is] += d;
                }
            }
            sync_cube();
        }
    }
    finish::<F>(sig, kb, tt, td, vs, vd, scale, amp, nk, nth, nu);
}

/// The GQM by gathering: every bin computes the interactions it belongs to
/// as each of the six partners. `fx` holds `F` over the rows `1 - M .. NK +
/// M` and twice the directions, `sat` the saturations (`2 NK`), then the
/// scaling of the rows `1 - M .. NK + M` (`TB_SCA`, zero outside `1 .. NK`
/// and below the saturation threshold). Ends with a cube synchronisation.
#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn snl_gqm_pull<F: Float>(
    gq: &[F],
    gqi: &[u32],
    sig: &[F],
    a: &Shared<[F]>,
    kb: &Shared<[F]>,
    sat: &mut Shared<[F]>,
    tt: &mut Shared<[F]>,
    td: &mut Shared<[F]>,
    fx: &mut Shared<[F]>,
    vs: &mut Shared<[F]>,
    vd: &mut Shared<[F]>,
    scale: F,
    #[comptime] nk: usize,
    #[comptime] nth: usize,
    #[comptime] nu: usize,
    #[comptime] m: usize,
) {
    let t = UNIT_POS as usize;
    let zero = F::new(0.0f32);
    let nspec = nk * nth;
    let n2 = 2 * nth;
    let nr = nk + 2 * m;
    let nconf = gqi[0] as usize;
    let fb = 8usize;
    let sb = fb + nk;
    let cb = sb + nk;
    let kbase = cb + nr;
    for r in 0..(nr * nth + nu - 1) / nu {
        let i = r * nu + t;
        if i < nr * nth {
            let row = i / nth;
            let jt = i - row * nth;
            let ik = min(max(row, m), m + nk - 1) - m;
            let v = a[ik * nth + jt] * sig[ik + 1] * tpi::<F>() / kb[K_CG * nk + ik] * gq[cb + row];
            fx[row * n2 + jt] = v;
            fx[row * n2 + nth + jt] = v;
            if i < nspec {
                tt[i] = zero;
                td[i] = zero;
            }
        }
    }
    sync_cube();
    if t < nk {
        let mut s = zero;
        for jt in 0..nth {
            s += fx[(t + m) * n2 + jt];
        }
        let sume = s * gq[5];
        let fr = gq[fb + t];
        let f4 = fr * fr * fr * fr;
        let sv = sume * (f4 * fr);
        sat[t] = sv;
        sat[nk + t] = sume * f4;
        sat[2 * nk + m + t] = select(sv > gq[0], gq[sb + t], zero);
    }
    if t < m {
        sat[2 * nk + t] = zero;
        sat[3 * nk + m + t] = zero;
    }
    sync_cube();
    let mut accmax = zero;
    for jf in 0..nk {
        accmax = max(accmax, sat[nk + jf]);
    }
    let amp = ampfac::<F>(gq, accmax);
    let sx = 2 * nk;
    for c in 0..nconf {
        let gb = kbase + 5 * c;
        let ib = 2 + 13 * c;
        let v1_4 = gq[gb];
        let v2_4 = gq[gb + 1];
        let v3_4 = gq[gb + 2];
        let tpm = gq[gb + 3];
        let tmp = gq[gb + 4];
        let o1 = gqi[ib] as usize;
        let o2 = gqi[ib + 1] as usize;
        let o3 = gqi[ib + 2] as usize;
        // the rows of the partners from the row of the source without margin
        let k0 = m * n2;
        let k1 = o1 * n2;
        let k2 = o2 * n2;
        let k3 = o3 * n2;
        for side in 0..2u32 {
            let sd = side as usize;
            let rot1 = gqi[ib + 3 + sd] as usize;
            let r2p = gqi[ib + 5 + 4 * sd] as usize;
            let r2m = gqi[ib + 6 + 4 * sd] as usize;
            let r3p = gqi[ib + 7 + 4 * sd] as usize;
            let r3m = gqi[ib + 8 + 4 * sd] as usize;
            // the coupling coefficients, swapped in the source for -Delta1
            let ca = select(side == 0u32, tpm, tmp);
            let cb_ = select(side == 0u32, tmp, tpm);
            // positions of the partners from the bin as 1, 2+, 2-, 3-, 3+
            let a0 = k0 + (nth - rot1) % nth;
            let a2p = k2 + (r2p + nth - rot1) % nth;
            let a2m = k2 + (r2m + nth - rot1) % nth;
            let a3p = k3 + (r3p + nth - rot1) % nth;
            let a3m = k3 + (r3m + nth - rot1) % nth;
            let b0 = k0 + (nth - r2p) % nth;
            let b1 = k1 + (rot1 + nth - r2p) % nth;
            let b3 = k3 + (r3m + nth - r2p) % nth;
            let c0 = k0 + (nth - r2m) % nth;
            let c1 = k1 + (rot1 + nth - r2m) % nth;
            let c3 = k3 + (r3p + nth - r2m) % nth;
            let d0 = k0 + (nth - r3m) % nth;
            let d1 = k1 + (rot1 + nth - r3m) % nth;
            let d2 = k2 + (r2p + nth - r3m) % nth;
            let e0 = k0 + (nth - r3p) % nth;
            let e1 = k1 + (rot1 + nth - r3p) % nth;
            let e2 = k2 + (r2m + nth - r3p) % nth;
            for r in 0..(nspec + nu - 1) / nu {
                let is = r * nu + t;
                if is < nspec {
                    let jf = is / nth;
                    // the bin in a row of twice the directions, no margin
                    let p = is + jf * nth;
                    let x = fx[p + k0];
                    let mut s = zero;
                    let mut d = zero;
                    // the bin as the first partner
                    let s0 = sat[sx + jf + m];
                    if s0 != zero {
                        let sp1 = fx[p + k1 + rot1];
                        let sp2p = fx[p + k2 + r2p];
                        let sp2m = fx[p + k2 + r2m];
                        let sp3p = fx[p + k3 + r3p];
                        let sp3m = fx[p + k3 + r3m];
                        let aux01 = x * v1_4 + sp1;
                        let aux02 = x * sp1;
                        let aux03 = sp2p * sp3m;
                        let aux04 = sp2p * v3_4 + sp3m * v2_4;
                        let aux05 = sp2m * sp3p;
                        let aux06 = sp2m * v3_4 + sp3p * v2_4;
                        s += s0 * (ca * (aux03 * aux01 - aux02 * aux04) + cb_ * (aux05 * aux01 - aux02 * aux06));
                        d += s0 * (tpm * (aux03 * v1_4 - sp1 * aux04) + tmp * (aux05 * v1_4 - sp1 * aux06));
                    }
                    // as the partner 1 of the row o1 below
                    let s1 = sat[sx + jf + 2 * m - o1];
                    if s1 != zero {
                        let q = p + k0 - k1;
                        let sp0 = fx[q + a0];
                        let sp2p = fx[q + a2p];
                        let sp2m = fx[q + a2m];
                        let sp3p = fx[q + a3p];
                        let sp3m = fx[q + a3m];
                        let aux01 = sp0 * v1_4 + x;
                        let aux02 = sp0 * x;
                        let aux03 = sp2p * sp3m;
                        let aux04 = sp2p * v3_4 + sp3m * v2_4;
                        let aux05 = sp2m * sp3p;
                        let aux06 = sp2m * v3_4 + sp3p * v2_4;
                        s += s1 * (ca * (aux03 * aux01 - aux02 * aux04) + cb_ * (aux05 * aux01 - aux02 * aux06));
                        // WW3 has AUX03 in the second term, not AUX05
                        d += s1 * (tpm * (aux03 - sp0 * aux04) + tmp * (aux03 - sp0 * aux06));
                    }
                    // as the partners 2+ and 2-
                    let s2 = sat[sx + jf + 2 * m - o2];
                    if s2 != zero {
                        let q = p + k0 - k2;
                        let p0 = fx[q + b0];
                        let p1 = fx[q + b1];
                        let p3 = fx[q + b3];
                        let m0 = fx[q + c0];
                        let m1 = fx[q + c1];
                        let m3 = fx[q + c3];
                        let pp = p0 * p1;
                        let mm = m0 * m1;
                        let dp = (p0 * v1_4 + p1) * p3 - pp * v3_4;
                        let dm = (m0 * v1_4 + m1) * m3 - mm * v3_4;
                        s -= s2 * (ca * (x * dp - pp * p3 * v2_4) + cb_ * (x * dm - mm * m3 * v2_4));
                        d -= s2 * (tpm * dp + tmp * dm);
                    }
                    // as the partners 3- and 3+
                    let s3 = sat[sx + jf + 2 * m - o3];
                    if s3 != zero {
                        let q = p + k0 - k3;
                        let m0 = fx[q + d0];
                        let m1 = fx[q + d1];
                        let m2 = fx[q + d2];
                        let p0 = fx[q + e0];
                        let p1 = fx[q + e1];
                        let p2 = fx[q + e2];
                        let mm = m0 * m1;
                        let pp = p0 * p1;
                        let dm = (m0 * v1_4 + m1) * m2 - mm * v2_4;
                        let dp = (p0 * v1_4 + p1) * p2 - pp * v2_4;
                        s -= s3 * (ca * (x * dm - mm * m2 * v3_4) + cb_ * (x * dp - pp * p2 * v3_4));
                        d -= s3 * (tpm * dm + tmp * dp);
                    }
                    tt[is] += s;
                    td[is] += d;
                }
            }
        }
    }
    sync_cube();
    finish::<F>(sig, kb, tt, td, vs, vd, scale, amp, nk, nth, nu);
}

/// `snl_gqm_pull` with its tangent, for [`mod@crate::srce_tl`]: every bin
/// computes the interactions it belongs to and their derivatives in the six
/// spectral values, in one pass and without synchronisation. The arguments
/// are those of `snl_gqm_tl` there; `fx` holds `F` as in `snl_gqm_pull`, then
/// its tangent in the same layout, `sat` the saturations, the `f^4` sums,
/// their tangents (`3 NK`), then the scaling of the rows. The frequency mask,
/// the row of `ACCMAX` and the branch of `GQAMP` are taken from the values.
/// Ends with a cube synchronisation.
#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn snl_gqm_pull_tl<F: Float>(
    gq: &[F],
    gqi: &[u32],
    sig: &[F],
    a: &Shared<[F]>,
    ad: &Shared<[F]>,
    kb: &Shared<[F]>,
    sat: &mut Shared<[F]>,
    fx: &mut Shared<[F]>,
    vs: &mut Array<F>,
    vsd: &mut Array<F>,
    vd: &mut Array<F>,
    vdd: &mut Array<F>,
    scale: F,
    dscale: F,
    #[comptime] nk: usize,
    #[comptime] nth: usize,
    #[comptime] nu: usize,
    #[comptime] m: usize,
) {
    let t = UNIT_POS as usize;
    let zero = F::new(0.0f32);
    let one = F::new(1.0f32);
    let nspec = nk * nth;
    let n2 = 2 * nth;
    let nr = nk + 2 * m;
    // from F to its tangent
    let od = nr * n2;
    let nconf = gqi[0] as usize;
    let fb = 8usize;
    let sb = fb + nk;
    let cb = sb + nk;
    let kbase = cb + nr;
    for r in 0..(nr * nth + nu - 1) / nu {
        let i = r * nu + t;
        if i < nr * nth {
            let row = i / nth;
            let jt = i - row * nth;
            let ik = min(max(row, m), m + nk - 1) - m;
            let v = a[ik * nth + jt] * sig[ik + 1] * tpi::<F>() / kb[K_CG * nk + ik] * gq[cb + row];
            let dv = ad[ik * nth + jt] * sig[ik + 1] * tpi::<F>() / kb[K_CG * nk + ik] * gq[cb + row];
            fx[row * n2 + jt] = v;
            fx[row * n2 + nth + jt] = v;
            fx[od + row * n2 + jt] = dv;
            fx[od + row * n2 + nth + jt] = dv;
        }
    }
    sync_cube();
    let sx = 3 * nk;
    if t < nk {
        let mut s = zero;
        let mut ds = zero;
        for jt in 0..nth {
            s += fx[(t + m) * n2 + jt];
            ds += fx[od + (t + m) * n2 + jt];
        }
        let sume = s * gq[5];
        let fr = gq[fb + t];
        let f4 = fr * fr * fr * fr;
        let sv = sume * (f4 * fr);
        sat[t] = sv;
        sat[nk + t] = sume * f4;
        sat[2 * nk + t] = ds * gq[5] * f4;
        sat[sx + m + t] = select(sv > gq[0], gq[sb + t], zero);
    }
    if t < m {
        sat[sx + t] = zero;
        sat[sx + nk + m + t] = zero;
    }
    sync_cube();
    let mut accmax = zero;
    let mut dacc = zero;
    for jf in 0..nk {
        let v = sat[nk + jf];
        if v > accmax {
            accmax = v;
            dacc = sat[2 * nk + jf];
        }
    }
    let amp = ampfac::<F>(gq, accmax);
    let r0 = accmax / gq[2];
    let mut damp = zero;
    if r0 > one && r0.powf(gq[1]) < gq[3] {
        damp = gq[4] * gq[1] * r0.powf(gq[1] - one) / gq[2] * dacc;
    }
    let mut tt = Array::<F>::new((nk * nth + nu - 1) / nu);
    let mut td = Array::<F>::new((nk * nth + nu - 1) / nu);
    let mut ttd = Array::<F>::new((nk * nth + nu - 1) / nu);
    let mut tdd = Array::<F>::new((nk * nth + nu - 1) / nu);
    for r in 0..(nspec + nu - 1) / nu {
        tt[r] = zero;
        td[r] = zero;
        ttd[r] = zero;
        tdd[r] = zero;
    }
    for c in 0..nconf {
        let gb = kbase + 5 * c;
        let ib = 2 + 13 * c;
        let v1_4 = gq[gb];
        let v2_4 = gq[gb + 1];
        let v3_4 = gq[gb + 2];
        let tpm = gq[gb + 3];
        let tmp = gq[gb + 4];
        let o1 = gqi[ib] as usize;
        let o2 = gqi[ib + 1] as usize;
        let o3 = gqi[ib + 2] as usize;
        let k0 = m * n2;
        let k1 = o1 * n2;
        let k2 = o2 * n2;
        let k3 = o3 * n2;
        for side in 0..2u32 {
            let sd = side as usize;
            let rot1 = gqi[ib + 3 + sd] as usize;
            let r2p = gqi[ib + 5 + 4 * sd] as usize;
            let r2m = gqi[ib + 6 + 4 * sd] as usize;
            let r3p = gqi[ib + 7 + 4 * sd] as usize;
            let r3m = gqi[ib + 8 + 4 * sd] as usize;
            // the coupling coefficients, swapped in the source for -Delta1
            let ca = select(side == 0u32, tpm, tmp);
            let cb_ = select(side == 0u32, tmp, tpm);
            // positions of the partners from the bin as 1, 2+, 2-, 3-, 3+
            let a0 = k0 + (nth - rot1) % nth;
            let a2p = k2 + (r2p + nth - rot1) % nth;
            let a2m = k2 + (r2m + nth - rot1) % nth;
            let a3p = k3 + (r3p + nth - rot1) % nth;
            let a3m = k3 + (r3m + nth - rot1) % nth;
            let b0 = k0 + (nth - r2p) % nth;
            let b1 = k1 + (rot1 + nth - r2p) % nth;
            let b3 = k3 + (r3m + nth - r2p) % nth;
            let c0 = k0 + (nth - r2m) % nth;
            let c1 = k1 + (rot1 + nth - r2m) % nth;
            let c3 = k3 + (r3p + nth - r2m) % nth;
            let d0 = k0 + (nth - r3m) % nth;
            let d1 = k1 + (rot1 + nth - r3m) % nth;
            let d2 = k2 + (r2p + nth - r3m) % nth;
            let e0 = k0 + (nth - r3p) % nth;
            let e1 = k1 + (rot1 + nth - r3p) % nth;
            let e2 = k2 + (r2m + nth - r3p) % nth;
            for r in 0..(nspec + nu - 1) / nu {
                let is = r * nu + t;
                if is < nspec {
                    let jf = is / nth;
                    // the bin in a row of twice the directions, no margin
                    let p = is + jf * nth;
                    let x = fx[p + k0];
                    let dx = fx[od + p + k0];
                    let mut s = zero;
                    let mut d = zero;
                    let mut ds = zero;
                    let mut dd = zero;
                    // the bin as the first partner
                    let s0 = sat[sx + jf + m];
                    if s0 != zero {
                        let sp0 = x;
                        let dp0 = dx;
                        let sp1 = fx[p + k1 + rot1];
                        let dp1 = fx[od + p + k1 + rot1];
                        let sp2p = fx[p + k2 + r2p];
                        let dp2p = fx[od + p + k2 + r2p];
                        let sp2m = fx[p + k2 + r2m];
                        let dp2m = fx[od + p + k2 + r2m];
                        let sp3p = fx[p + k3 + r3p];
                        let dp3p = fx[od + p + k3 + r3p];
                        let sp3m = fx[p + k3 + r3m];
                        let dp3m = fx[od + p + k3 + r3m];
                        let aux01 = sp0 * v1_4 + sp1;
                        let aux02 = sp0 * sp1;
                        let aux03 = sp2p * sp3m;
                        let aux04 = sp2p * v3_4 + sp3m * v2_4;
                        let aux05 = sp2m * sp3p;
                        let aux06 = sp2m * v3_4 + sp3p * v2_4;
                        let daux01 = dp0 * v1_4 + dp1;
                        let daux02 = dp0 * sp1 + sp0 * dp1;
                        let daux03 = dp2p * sp3m + sp2p * dp3m;
                        let daux04 = dp2p * v3_4 + dp3m * v2_4;
                        let daux05 = dp2m * sp3p + sp2m * dp3p;
                        let daux06 = dp2m * v3_4 + dp3p * v2_4;
                        s += s0 * (ca * (aux03 * aux01 - aux02 * aux04) + cb_ * (aux05 * aux01 - aux02 * aux06));
                        d += s0 * (tpm * (aux03 * v1_4 - sp1 * aux04) + tmp * (aux05 * v1_4 - sp1 * aux06));
                        ds += s0 * (ca * (daux03 * aux01 + aux03 * daux01 - daux02 * aux04 - aux02 * daux04)
                            + cb_ * (daux05 * aux01 + aux05 * daux01 - daux02 * aux06 - aux02 * daux06));
                        dd += s0 * (tpm * (daux03 * v1_4 - dp1 * aux04 - sp1 * daux04) + tmp * (daux05 * v1_4 - dp1 * aux06 - sp1 * daux06));
                    }
                    // as the partner 1 of the row o1 below
                    let s1 = sat[sx + jf + 2 * m - o1];
                    if s1 != zero {
                        let q = p + k0 - k1;
                        let sp0 = fx[q + a0];
                        let dp0 = fx[od + q + a0];
                        let sp1 = x;
                        let dp1 = dx;
                        let sp2p = fx[q + a2p];
                        let dp2p = fx[od + q + a2p];
                        let sp2m = fx[q + a2m];
                        let dp2m = fx[od + q + a2m];
                        let sp3p = fx[q + a3p];
                        let dp3p = fx[od + q + a3p];
                        let sp3m = fx[q + a3m];
                        let dp3m = fx[od + q + a3m];
                        let aux01 = sp0 * v1_4 + sp1;
                        let aux02 = sp0 * sp1;
                        let aux03 = sp2p * sp3m;
                        let aux04 = sp2p * v3_4 + sp3m * v2_4;
                        let aux05 = sp2m * sp3p;
                        let aux06 = sp2m * v3_4 + sp3p * v2_4;
                        let daux01 = dp0 * v1_4 + dp1;
                        let daux02 = dp0 * sp1 + sp0 * dp1;
                        let daux03 = dp2p * sp3m + sp2p * dp3m;
                        let daux04 = dp2p * v3_4 + dp3m * v2_4;
                        let daux05 = dp2m * sp3p + sp2m * dp3p;
                        let daux06 = dp2m * v3_4 + dp3p * v2_4;
                        s += s1 * (ca * (aux03 * aux01 - aux02 * aux04) + cb_ * (aux05 * aux01 - aux02 * aux06));
                        // WW3 has AUX03 in the second term, not AUX05
                        d += s1 * (tpm * (aux03 - sp0 * aux04) + tmp * (aux03 - sp0 * aux06));
                        ds += s1 * (ca * (daux03 * aux01 + aux03 * daux01 - daux02 * aux04 - aux02 * daux04)
                            + cb_ * (daux05 * aux01 + aux05 * daux01 - daux02 * aux06 - aux02 * daux06));
                        dd += s1 * (tpm * (daux03 - dp0 * aux04 - sp0 * daux04) + tmp * (daux03 - dp0 * aux06 - sp0 * daux06));
                    }
                    // as the partners 2+ and 2-
                    let s2 = sat[sx + jf + 2 * m - o2];
                    if s2 != zero {
                        let q = p + k0 - k2;
                        let p0 = fx[q + b0];
                        let dp0 = fx[od + q + b0];
                        let p1 = fx[q + b1];
                        let dp1 = fx[od + q + b1];
                        let p3 = fx[q + b3];
                        let dp3 = fx[od + q + b3];
                        let pp = p0 * p1;
                        let dpp = dp0 * p1 + p0 * dp1;
                        let gp = (p0 * v1_4 + p1) * p3 - pp * v3_4;
                        let dgp = (dp0 * v1_4 + dp1) * p3 + (p0 * v1_4 + p1) * dp3 - dpp * v3_4;
                        let m0 = fx[q + c0];
                        let dm0 = fx[od + q + c0];
                        let m1 = fx[q + c1];
                        let dm1 = fx[od + q + c1];
                        let m3 = fx[q + c3];
                        let dm3 = fx[od + q + c3];
                        let mm = m0 * m1;
                        let dmm = dm0 * m1 + m0 * dm1;
                        let gm = (m0 * v1_4 + m1) * m3 - mm * v3_4;
                        let dgm = (dm0 * v1_4 + dm1) * m3 + (m0 * v1_4 + m1) * dm3 - dmm * v3_4;
                        s -= s2 * (ca * (x * gp - pp * p3 * v2_4) + cb_ * (x * gm - mm * m3 * v2_4));
                        d -= s2 * (tpm * gp + tmp * gm);
                        ds -= s2 * (ca * (dx * gp + x * dgp - (dpp * p3 + pp * dp3) * v2_4) + cb_ * (dx * gm + x * dgm - (dmm * m3 + mm * dm3) * v2_4));
                        dd -= s2 * (tpm * dgp + tmp * dgm);
                    }
                    // as the partners 3- and 3+
                    let s3 = sat[sx + jf + 2 * m - o3];
                    if s3 != zero {
                        let q = p + k0 - k3;
                        let m0 = fx[q + d0];
                        let dm0 = fx[od + q + d0];
                        let m1 = fx[q + d1];
                        let dm1 = fx[od + q + d1];
                        let m2 = fx[q + d2];
                        let dm2 = fx[od + q + d2];
                        let mm = m0 * m1;
                        let dmm = dm0 * m1 + m0 * dm1;
                        let gm = (m0 * v1_4 + m1) * m2 - mm * v2_4;
                        let dgm = (dm0 * v1_4 + dm1) * m2 + (m0 * v1_4 + m1) * dm2 - dmm * v2_4;
                        let p0 = fx[q + e0];
                        let dp0 = fx[od + q + e0];
                        let p1 = fx[q + e1];
                        let dp1 = fx[od + q + e1];
                        let p2 = fx[q + e2];
                        let dp2 = fx[od + q + e2];
                        let pp = p0 * p1;
                        let dpp = dp0 * p1 + p0 * dp1;
                        let gp = (p0 * v1_4 + p1) * p2 - pp * v2_4;
                        let dgp = (dp0 * v1_4 + dp1) * p2 + (p0 * v1_4 + p1) * dp2 - dpp * v2_4;
                        s -= s3 * (ca * (x * gm - mm * m2 * v3_4) + cb_ * (x * gp - pp * p2 * v3_4));
                        d -= s3 * (tpm * gm + tmp * gp);
                        ds -= s3 * (ca * (dx * gm + x * dgm - (dmm * m2 + mm * dm2) * v3_4) + cb_ * (dx * gp + x * dgp - (dpp * p2 + pp * dp2) * v3_4));
                        dd -= s3 * (tpm * dgm + tmp * dgp);
                    }
                    tt[r] += s;
                    td[r] += d;
                    ttd[r] += ds;
                    tdd[r] += dd;
                }
            }
        }
    }
    sync_cube();
    for r in 0..(nspec + nu - 1) / nu {
        let is = r * nu + t;
        if is < nspec {
            let ik = is / nth;
            let u = kb[K_CG * nk + ik] / (tpi::<F>() * sig[ik + 1]);
            let sv = tt[r] * amp * u;
            let dv = td[r] * amp;
            vs[r] += scale * sv;
            vsd[r] += scale * ((ttd[r] * amp + tt[r] * damp) * u) + dscale * sv;
            vd[r] += scale * dv;
            vdd[r] += scale * (tdd[r] * amp + td[r] * damp) + dscale * dv;
        }
    }
    sync_cube();
}

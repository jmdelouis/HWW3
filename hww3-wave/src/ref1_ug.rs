//! CubeCL kernels of the shoreline reflection `REF1` on unstructured grids
//! ([`crate::ref1::sref_ug`]: the unstructured branch of `W3SREF` with
//! `REFUNSTSOURCE < 0.5`, then what `W3SRCE` does with it), called once per
//! global step after the source terms, at the coastal nodes, and their
//! tangent.
//!
//! The coastal nodes (`IOBP = 0`, wet) come with `REFLD(1)` (`rd1`, 1-based
//! direction of the coast), `REFLD(2)` (`rd2`, shoreline type) and their
//! `IOBPD` (`mlo`, `mhi`: bits of the directions towards the coast) from
//! [`crate::ref1::ug_shoreline`]. [`ref1_ug_mean()`] gives the mean energy and
//! frequency of each node (`EMEANA`, `FMEANA`, from all its frequencies,
//! before any change) and their tangents; [`ref1_ug_band()`] then rewrites one
//! frequency of one node per unit: the directions towards the coast keep
//! their values, the others take the reflection of the energy going towards
//! the coast (`DTG VREF`). A node is skipped when it is not a sea point
//! (`MAPSTA = 1`: ice or dry).
//!
//! `p` holds the scalars: `REFLC(1)` (`REFCOAST`), the slope of the Miche
//! factor (`REFLC(3)`), `REFPARS(6)` (`REFFREQ`), `REFPARS(8)`
//! (`REFCOSP_STRAIGHT`), `REFPARS(9)` (`REFRMAX`), `REFPARS(10)`
//! (`REFFREQPOW`) and `FAC3 = 2 / Σ |cos θ|^NRS`.

// The `#[cube]` macro generates, for every kernel, a launch struct and
// functions that carry no documentation; the kernels themselves are
// documented below.
#![allow(missing_docs)]

use cubecl::prelude::*;

/// Index of [`ref1_ug_band()`]'s scalars in `p`.
pub const P_REFCOAST: usize = 0;
/// See [`P_REFCOAST`].
pub const P_SLOPE: usize = 1;
/// See [`P_REFCOAST`].
pub const P_REFFREQ: usize = 2;
/// See [`P_REFCOAST`].
pub const P_NRS: usize = 3;
/// See [`P_REFCOAST`].
pub const P_RMAX: usize = 4;
/// See [`P_REFCOAST`].
pub const P_POW: usize = 5;
/// See [`P_REFCOAST`].
pub const P_FAC3: usize = 6;
/// Number of scalars.
pub const NP: usize = 7;

/// `EMEANA` and `FMEANA` of each coastal node (`em[2 j]`, `em[2 j + 1]`), and
/// with `tangent`, their tangents from `vad` (`em[2 nc + 2 j ..]`).
#[cube(launch_unchecked, address_type = "dynamic")]
#[allow(clippy::too_many_arguments)]
pub fn ref1_ug_mean<F: Float>(
    va: &[F],
    vad: &[F],
    cg: &[F],
    sig: &[F],
    dden: &[F],
    cnode: &[u32],
    em: &mut [F],
    np: usize,
    nc: usize,
    tangent: u32,
    #[comptime] nk: usize,
    #[comptime] nth: usize,
) {
    let j = ABSOLUTE_POS;
    if j < nc {
        let i = cnode[j] as usize;
        let zero = F::new(0.0f32);
        let tpiinv = F::new(1.0f32) / F::new(6.2831855f32);
        let mut e = zero;
        let mut f = zero;
        let mut de = zero;
        let mut df = zero;
        for k in 0..nk {
            let mut ab = zero;
            let mut dab = zero;
            for th in 0..nth {
                ab += va[(k * np + i) * nth + th];
                dab += select(tangent == 1u32, vad[(k * np + i) * nth + th], zero);
            }
            let w = dden[k] / cg[(k + 1) * np + i];
            e += ab * w;
            f += ab * w / sig[k + 1];
            de += dab * w;
            df += dab * w / sig[k + 1];
        }
        // FMEANA = TPIINV E / max(F, 1e-7), then max(., SIG(1))
        let fl = F::new(1.0e-7f32);
        let fden = max(f, fl);
        let dfden = select(f > fl, df, zero);
        let fm = tpiinv * e / fden;
        let dfm = tpiinv * (de * fden - e * dfden) / (fden * fden);
        let s1 = sig[1];
        let up = fm > s1;
        em[2 * j] = e;
        em[2 * j + 1] = select(up, fm, s1);
        if tangent == 1u32 {
            em[2 * nc + 2 * j] = de;
            em[2 * nc + 2 * j + 1] = select(up, dfm, zero);
        }
    }
}

/// `RAMP1` of frequency `k` and its tangent, from `EMEANA`, `FMEANA` and
/// their tangents (`W3SREF`: Miche factor with the slope `REFLC(3)` when
/// `REFFREQ > 0`, then the frequency ramp and `MIN(REFRMAX, REFCOAST RAMP)`).
#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn ramp1<F: Float>(e: F, fm: F, de: F, dfm: F, sigk: F, p: &[F]) -> (F, F) {
    let zero = F::new(0.0f32);
    let one = F::new(1.0f32);
    let refcoast = p[P_REFCOAST];
    let mut r = refcoast;
    let mut dr = zero;
    if p[P_REFFREQ] > zero {
        // Miche factor: 1e-4 g² slope^5 / (max(E, 1e-4) max(F, 0.001)^4)
        let g = F::new(9.806f32);
        let slope = max(p[P_SLOPE], F::new(0.001f32));
        let ec = max(e, F::new(1.0e-4f32));
        let dec = select(e > F::new(1.0e-4f32), de, zero);
        let fc = max(fm, F::new(0.001f32));
        let dfc = select(fm > F::new(0.001f32), dfm, zero);
        let s5 = slope * slope * slope * slope * slope;
        let f4 = fc * fc * fc * fc;
        let mf = F::new(0.0001f32) * g * g * s5 / (ec * f4);
        // d ln mf = -dec / ec - 4 dfc / fc
        let dmf = -mf * (dec / ec + F::new(4.0f32) * dfc / fc);
        let ln10 = F::new(2.302585f32);
        let r0 = F::new(0.07f32) * (mf.ln() / ln10 + F::new(4.5f32)) + F::new(1.5f32) * mf;
        let dr0 = F::new(0.07f32) * dmf / (mf * ln10) + F::new(1.5f32) * dmf;
        let fl0 = F::new(0.005f32);
        let ramp0 = max(r0, fl0);
        let dramp0 = select(r0 > fl0, dr0, zero);
        // RAMP = max(0.75 2 pi FMEANA / SIG(k), 1)^POW RAMP0
        let x = F::new(0.75f32) * F::new(6.2831855f32) * fm / sigk;
        let dx = F::new(0.75f32) * F::new(6.2831855f32) * dfm / sigk;
        let xb = max(x, one);
        let dxb = select(x > one, dx, zero);
        let pw = p[P_POW];
        let xp = xb.powf(pw);
        let dxp = pw * xp / xb * dxb;
        let ramp = xp * ramp0;
        let dramp = dxp * ramp0 + xp * dramp0;
        let rc = refcoast * ramp;
        let rmax = p[P_RMAX];
        r = min(rmax, rc);
        dr = select(rc < rmax, refcoast * dramp, zero);
    }
    (r, dr)
}

/// One frequency of one coastal node (unit `j nk + k`): the directions
/// towards the coast keep their values, the others take the reflection of
/// the energy going towards the coast; with `tangent`, the same for `vad`
/// (the tangent of the value kernel, which runs in the same unit).
#[cube(launch_unchecked, address_type = "dynamic")]
#[allow(clippy::too_many_arguments)]
pub fn ref1_ug_band<F: Float>(
    va: &mut [F],
    vad: &mut [F],
    ecos: &[F],
    sig: &[F],
    cnode: &[u32],
    crd: &[u32],
    cmlo: &[u32],
    cmhi: &[u32],
    nflag: &[u32],
    em: &[F],
    p: &[F],
    np: usize,
    nc: usize,
    tangent: u32,
    #[comptime] nk: usize,
    #[comptime] nth: usize,
) {
    let g = ABSOLUTE_POS;
    if g < nc * nk {
        let j = g / nk;
        let k = g - j * nk;
        let i = cnode[j] as usize;
        if (nflag[i] & 4u32) == 4u32 {
            let zero = F::new(0.0f32);
            let one = F::new(1.0f32);
            let e = em[2 * j];
            let fm = em[2 * j + 1];
            let de = select(tangent == 1u32, em[2 * nc + 2 * j], zero);
            let dfm = select(tangent == 1u32, em[2 * nc + 2 * j + 1], zero);
            let (r1, dr1) = ramp1::<F>(e, fm, de, dfm, sig[k + 1], p);
            let rd1 = crd[2 * j] as usize;
            let rd2 = crd[2 * j + 1];
            let lo = cmlo[j];
            let hi = cmhi[j];
            let nrs = p[P_NRS];
            let fac1 = one / (F::new(0.5f32) * F::cast_from(nth as u32));
            let fac2 = F::new(1.57f32) / (F::new(0.5f32) * F::cast_from(nth as u32));
            let fac3 = p[P_FAC3];
            let base = (k * np + i) * nth;
            // Fortran indices: ITH = th + 1, REFLD(1) = rd1
            for th2 in 0..nth {
                let w2 = select(th2 < 32, lo, hi);
                let b2 = (w2 >> ((th2 % 32) as u32)) & 1u32;
                if b2 == 0u32 {
                    // a direction leaving the coast: the reflection only
                    let mut v = zero;
                    let mut dv = zero;
                    // R3 = ECOS(1 + |ITH2 - REFLD(1)| mod NTH) < 0
                    let d13 = select(th2 + 1 >= rd1, th2 + 1 - rd1, rd1 - th2 - 1) % nth;
                    if ecos[d13] < zero {
                        for th in 0..nth {
                            let w1 = select(th < 32, lo, hi);
                            let b1 = (w1 >> ((th % 32) as u32)) & 1u32;
                            let a = va[base + th];
                            let r2 = r1 * a;
                            if b1 == 1u32 && r2 > zero {
                                // ITH3 = 1 + MOD(NTH/2 + NTH + 2 REFLD(1) - ITH - 1, NTH)
                                let ith3 = 1 + (nth / 2 + nth + 2 * rd1 - th - 2) % nth;
                                let d23 = select(th2 + 1 >= ith3, th2 + 1 - ith3, ith3 - th2 - 1) % nth;
                                let r4 = ecos[d23];
                                if r4 > zero {
                                    let fac = select(rd2 == 0u32, fac1, select(rd2 == 1u32, r4 * fac2, r4.powf(nrs) * fac3));
                                    let fac = select(rd2 > 2u32, zero, fac);
                                    v += r2 * fac;
                                    let da = select(tangent == 1u32, vad[base + th], zero);
                                    dv += (dr1 * a + r1 * da) * fac;
                                }
                            }
                        }
                    }
                    va[base + th2] = v;
                    if tangent == 1u32 {
                        vad[base + th2] = dv;
                    }
                }
            }
        }
    }
}

//! Nonlinear four-wave interactions by the Gaussian Quadrature Method (GQM,
//! Lavrenov 2001, Gagnaire-Renou, Benoit and Forget 2010), as WW3 7.x
//! computes them under the switch `NL1` with `&SNL1 IQTYPE <= 0`:
//! `INSNLGQM` (the quadrature tables, [`GqmTables::new`]) and `W3SNLGQM`
//! (the source term and its diagonal, [`GqmTables::snl`]) of
//! `w3snl1md.F90`, with `COUPLE` (the coupling coefficient of Webb's
//! kernel), `GAULEG` and `F1F1F1`.
//!
//! The term is that of deep water: the depth and wavenumbers that WW3
//! passes to `W3SNLGQM` are not used. It works on the variance density
//! `F = A SIG 2 pi / CG` in double precision; the scalar quantities WW3
//! stores as `REAL` (the saturation and its threshold, the amplification
//! factor) are rounded to single precision as there.
//!
//! The scheme loops over the configurations `(JF1, JT1, IQ_OM2)` kept by
//! the threshold `GQMTHRCOU` on their coupling coefficient, then over the
//! frequencies and directions of the spectrum, and adds each interaction to
//! twelve bins: the loop of [`GqmTables::snl_ww3`] follows WW3's order, so
//! that the sums agree to round-off, and [`GqmTables::snl`] gives the same
//! bits with a loop made for the processor's vectors (module `snl_cpu`).

use anyhow::{bail, Result};

/// `PI` of the GQM routines: `ACOS(-1.)` of a single-precision `-1.`.
const PI_GQM: f64 = std::f32::consts::PI as f64;
/// `GRAV` of WW3's `CONSTANTS` (single precision).
const GRAV: f64 = 9.806f32 as f64;
/// `TPI` of WW3's `CONSTANTS` (single precision).
pub(crate) const TPI32: f32 = 2.0 * 3.141_592_7f32;
/// `LBUF`: half the margin of the frequency and direction pointers.
pub(crate) const LBUF: i32 = 500;
/// `DIMBUF`, the length of the pointer tables.
const DIMBUF: usize = 2 * LBUF as usize + 200;

/// The `&SNL1` parameters of the GQM (`GQNF1`, `GQNT1`, `GQNQ_OM2`,
/// `GQTHRSAT`, `GQTHRCOU`, `GQAMP(1:4)`, `NLTAIL`), single precision as in
/// WW3.
#[derive(Clone, Debug, PartialEq)]
pub struct GqmParams {
    /// Number of values of `f1 / f` (`GQMNF1`: 11, 14, 20, 26 or 40).
    pub nf1: usize,
    /// Number of directions `theta1 - theta` (`GQMNT1`, even).
    pub nt1: usize,
    /// Number of points of the quadrature along the locus (`GQMNQ_OM2`).
    pub nq_om2: usize,
    /// Threshold on the saturation `E(f) f^5` below which a frequency is
    /// skipped (`GQMTHRSAT`).
    pub thrsat: f32,
    /// Filter on the coupling coefficient (`GQMTHRCOU`).
    pub thrcou: f32,
    /// Amplification factors `GQAMP1..4`.
    pub amp: [f32; 4],
    /// Power of the parametric tail (`TAILNL`, negative).
    pub nltail: f32,
}

impl Default for GqmParams {
    /// The defaults of `ww3_grid` with ST4 (`TAILNL = -FACHF = -5`).
    fn default() -> GqmParams {
        GqmParams { nf1: 14, nt1: 8, nq_om2: 8, thrsat: 0.0, thrcou: 0.015, amp: [1.0, 0.002, 1.0, 1.0], nltail: -5.0 }
    }
}

/// The tables of `INSNLGQM` for one spectral grid. Pointer tables keep the
/// 1-based Fortran values; arrays `X(IQ_OM2, JT1, JF1)` are stored at
/// `(iq - 1) + nq (jt1 - 1) + nq nt1 (jf1 - 1)`.
#[derive(Clone, Debug)]
pub struct GqmTables {
    /// The parameters the tables were built with.
    pub par: GqmParams,
    /// Number of frequencies and directions of the spectrum.
    pub nk: usize,
    /// See [`GqmTables::nk`].
    pub nth: usize,
    /// `FREQ(IK) = FR1 XFR^(IK-1)` (double, from the single-precision
    /// `FR1` and `XFR`).
    pub freq: Vec<f64>,
    /// `RAISF`, the double-precision copy of the single-precision `XFR`.
    pub raisf: f64,
    /// The kept configurations `(JF1, JT1, IQ_OM2)` (`IDCONF`, 1-based).
    pub idconf: Vec<[usize; 3]>,
    /// `NCONFM = NF1 NT1 NQ_OM2`.
    pub nconfm: usize,
    /// `K_IF1(JF1)`.
    pub k_if1: Vec<i32>,
    /// `TB_V14(JF1)`.
    pub tb_v14: Vec<f64>,
    /// `K_1P(JT1, JF1)`, `K_1M(JT1, JF1)` at `(jt1 - 1) + nt1 (jf1 - 1)`.
    pub k_1p: Vec<i32>,
    /// See [`GqmTables::k_1p`].
    pub k_1m: Vec<i32>,
    /// `K_IF2`, `K_IF3`, `K_1P2P`, `K_1P3M`, `K_1P2M`, `K_1P3P`, `K_1M2P`,
    /// `K_1M3M`, `K_1M2M`, `K_1M3P`.
    pub k3: [Vec<i32>; 10],
    /// `TB_V24`, `TB_V34`, `TB_TPM`, `TB_TMP`, `TB_FAC`.
    pub tb3: [Vec<f64>; 5],
    /// `F_POIN`, `T_POIN` (`DIMBUF`, at index `i - 1`).
    pub f_poin: Vec<i32>,
    /// See [`GqmTables::f_poin`].
    pub t_poin: Vec<i32>,
    /// `F_COEF`, `F_PROJ`, `TB_SCA` (`DIMBUF`, at index `i - 1`).
    pub f_coef: Vec<f64>,
    /// See [`GqmTables::f_coef`].
    pub f_proj: Vec<f64>,
    /// See [`GqmTables::f_coef`].
    pub tb_sca: Vec<f64>,
    /// Order of the sums of the CPU loop of [`GqmTables::snl`].
    pub(crate) plan: crate::snl_cpu::GqmPlan,
}

/// Indices in [`GqmTables::k3`].
pub(crate) const K_IF2: usize = 0;
pub(crate) const K_IF3: usize = 1;
pub(crate) const K_1P2P: usize = 2;
pub(crate) const K_1P3M: usize = 3;
pub(crate) const K_1P2M: usize = 4;
pub(crate) const K_1P3P: usize = 5;
pub(crate) const K_1M2P: usize = 6;
pub(crate) const K_1M3M: usize = 7;
pub(crate) const K_1M2M: usize = 8;
pub(crate) const K_1M3P: usize = 9;
/// Indices in [`GqmTables::tb3`].
pub(crate) const TB_V24: usize = 0;
pub(crate) const TB_V34: usize = 1;
pub(crate) const TB_TPM: usize = 2;
pub(crate) const TB_TMP: usize = 3;
pub(crate) const TB_FAC: usize = 4;

/// Fortran `NINT`: nearest integer, halves away from zero.
fn nint(x: f64) -> i32 {
    x.round() as i32
}

/// `COUPLE`: the coupling coefficient of the quadruplet of wavenumbers
/// `(k1, k2, k3, k4)` (Webb's kernel in deep water). A term of zero
/// denominator is left out, as in WW3 (which prints a message).
pub fn couple(k: [[f64; 2]; 4]) -> f64 {
    let [[xk1, yk1], [xk2, yk2], [xk3, yk3], [xk4, yk4]] = k;
    let coef = PI_GQM * GRAV * GRAV / 4.0;
    let zero = 1e-10;
    let rk1 = (xk1 * xk1 + yk1 * yk1).sqrt();
    let rk2 = (xk2 * xk2 + yk2 * yk2).sqrt();
    let rk3 = (xk3 * xk3 + yk3 * yk3).sqrt();
    let rk4 = (xk4 * xk4 + yk4 * yk4).sqrt();
    let wk1 = rk1.sqrt();
    let wk2 = rk2.sqrt();
    let wk3 = rk3.sqrt();
    let wk4 = rk4.sqrt();
    let s12 = xk1 * xk2 + yk1 * yk2;
    let s13 = xk1 * xk3 + yk1 * yk3;
    let s14 = xk1 * xk4 + yk1 * yk4;
    let s23 = xk2 * xk3 + yk2 * yk3;
    let s24 = xk2 * xk4 + yk2 * yk4;
    let s34 = xk3 * xk4 + yk3 * yk4;
    let w1p2 = ((xk1 + xk2) * (xk1 + xk2) + (yk1 + yk2) * (yk1 + yk2)).sqrt();
    let w1m3 = ((xk1 - xk3) * (xk1 - xk3) + (yk1 - yk3) * (yk1 - yk3)).sqrt();
    let w1m4 = ((xk1 - xk4) * (xk1 - xk4) + (yk1 - yk4) * (yk1 - yk4)).sqrt();
    let q12 = (wk1 + wk2) * (wk1 + wk2);
    let q13 = (wk1 - wk3) * (wk1 - wk3);
    let q14 = (wk1 - wk4) * (wk1 - wk4);
    let mut ddd = 2.0 * q12 * (rk1 * rk2 - s12) * (rk3 * rk4 - s34) / (w1p2 - q12)
        + 0.5 * (s12 * s34 + s13 * s24 + s14 * s23)
        + 0.25 * (s13 + s24) * q13 * q13
        - 0.25 * (s12 + s34) * q12 * q12
        + 0.25 * (s14 + s23) * q14 * q14
        + 2.5 * rk1 * rk2 * rk3 * rk4
        + q12 * q13 * q14 * (rk1 + rk2 + rk3 + rk4);
    let deno13 = w1m3 - q13;
    let nume13 = 2.0 * q13 * (rk1 * rk3 + s13) * (rk2 * rk4 + s24);
    if deno13.abs() >= zero {
        ddd += nume13 / deno13;
    }
    let deno14 = w1m4 - q14;
    let nume14 = 2.0 * q14 * (rk1 * rk4 + s14) * (rk2 * rk3 + s23);
    if deno14.abs() >= zero {
        ddd += nume14 / deno14;
    }
    coef * ddd * ddd / (wk1 * wk2 * wk3 * wk4)
}

/// `GAULEG`: weights and abscissae of the Gauss-Legendre quadrature of
/// `n` points on `[-1, 1]`.
pub fn gauleg(n: usize) -> (Vec<f64>, Vec<f64>) {
    let (mut w, mut x) = (vec![0.0; n], vec![0.0; n]);
    let eps = 3e-14;
    let m = (n + 1) / 2;
    for i in 1..=m {
        let mut z = (PI_GQM * (i as f64 - 0.25) / (n as f64 + 0.5)).cos();
        let mut pp;
        let mut p2;
        loop {
            let mut p1 = 1.0;
            p2 = 0.0;
            for j in 1..=n {
                let p3 = p2;
                p2 = p1;
                p1 = ((2.0 * j as f64 - 1.0) * z * p2 - (j as f64 - 1.0) * p3) / j as f64;
            }
            pp = n as f64 * (z * p1 - p2) / (z * z - 1.0);
            let z1 = z;
            z -= p1 / pp;
            if (z - z1).abs() <= eps {
                break;
            }
        }
        x[i - 1] = -z;
        x[n - i] = z;
        w[i - 1] = 2.0 / ((1.0 - z * z) * pp * pp);
        w[n - i] = w[i - 1];
    }
    (w, x)
}

/// `F1F1F1`: the bounds of the classes of `f1 / f` (`NF1 + 1` values) for
/// the case `iq_om1`, and `NF1` (case 4 changes it from 40 to 40 too, as
/// `2 M + 20`).
fn f1f1f1(nf1: usize, iq_om1: i32) -> Vec<f64> {
    let tab = |v: &[f64]| v.to_vec();
    match iq_om1 {
        1 => tab(&[0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00, 1.11, 1.25, 1.42, 1.67, 2.00, 2.50, 3.30]),
        2 => tab(&[
            0.32, 0.35, 0.39, 0.44, 0.50, 0.56, 0.63, 0.70, 0.78, 0.86, 0.92, 0.97, 1.00, 1.03, 1.08, 1.13, 1.20, 1.28, 1.37, 1.48, 1.50, 1.65, 1.85, 2.10,
            2.40, 2.70, 3.20,
        ]),
        3 => tab(&[0.30, 0.48, 0.64, 0.78, 0.90, 1.00, 1.12, 1.28, 1.50, 1.80, 2.40, 3.40]),
        4 => {
            // NF1 = 40 becomes 20 for the ratio, then 2 M + 20 = 40 classes
            let nf = 20usize;
            let m = 10usize;
            let raison = 9f64.powf(1.0 / nf as f64);
            let nf1 = 2 * m + nf;
            let mut f = vec![0.0; nf1 + 1];
            f[m] = 1.0 / 3.0;
            for i in (m + 2)..=(nf1 + 1) {
                f[i - 1] = f[i - 2] * raison;
            }
            for i in (1..=m).rev() {
                f[i - 1] = f[i] / raison;
            }
            f
        }
        7 => tab(&[
            1.0 / 3.0,
            0.40,
            0.46,
            0.52,
            0.60,
            0.70,
            0.79,
            0.86,
            0.92,
            0.97,
            1.00,
            1.04,
            1.10,
            1.18,
            1.28,
            1.42,
            1.60,
            1.84,
            2.14,
            2.52,
            3.00,
        ]),
        _ => {
            // cases 5 and 6 are not reachable from INSNLGQM
            let _ = nf1;
            unreachable!("F1F1F1 case {iq_om1}")
        }
    }
}

impl GqmTables {
    /// `INSNLGQM` for `nk` frequencies from `fr1` with ratio `xfr` and `nth`
    /// directions (`fr1`, `xfr` as the single-precision values of WW3).
    pub fn new(par: &GqmParams, nk: usize, nth: usize, fr1: f32, xfr: f32) -> Result<GqmTables> {
        let (nf1, nt1, nq) = (par.nf1, par.nt1, par.nq_om2);
        let iq_om1 = match nf1 {
            14 => 1,
            26 => 2,
            11 => 3,
            40 => 4,
            20 => 7,
            _ => bail!("GQMNF1 = {nf1}: WW3 takes 11, 14, 20, 26 or 40"),
        };
        if nt1 < 2 || nt1 % 2 != 0 || nq == 0 {
            bail!("GQMNT1 = {nt1} (even, at least 2) and GQMNQ_OM2 = {nq} (at least 1)");
        }
        let lbuf = LBUF;
        let twopi = 2.0 * PI_GQM;
        let seuil1 = 1e10f32 as f64;
        let seuil2 = par.thrcou as f64;
        let nq_te1 = nt1 / 2;
        let nconfm = nf1 * nt1 * nq;
        let raisf = xfr as f64;
        let (nt, nf) = (nth, nk);
        let dtetar = twopi / nt as f64;
        let freq: Vec<f64> = (0..nk).map(|ik| fr1 as f64 * raisf.powi(ik as i32)).collect();
        let tailf = -(par.nltail as f64);
        // frequency and direction pointers (1-based index i at i - 1)
        let mut f_poin = vec![0i32; DIMBUF];
        let mut t_poin = vec![0i32; DIMBUF];
        let mut f_coef = vec![0f64; DIMBUF];
        let mut f_proj = vec![0f64; DIMBUF];
        let mut tb_sca = vec![0f64; DIMBUF];
        let lb = lbuf as usize;
        for jf in 1..=lb {
            f_poin[jf - 1] = 1;
        }
        for jf in 1..=nf {
            let i = lb + jf;
            f_poin[i - 1] = jf as i32;
            f_coef[i - 1] = 1.0;
            f_proj[i - 1] = 1.0;
        }
        let aux = 1.0 / raisf.powf(tailf);
        for jf in 1..=lb {
            let i = lb + nf + jf;
            f_poin[i - 1] = nf as i32;
            f_coef[i - 1] = aux.powi(jf as i32);
            f_proj[i - 1] = 0.0;
        }
        for jt in (1..=lb).rev() {
            t_poin[jt - 1] = (nt - (lb - jt) % nt) as i32;
        }
        for jt in 1..=nt {
            t_poin[lb + jt - 1] = jt as i32;
        }
        for jt in 1..=lb {
            t_poin[lb + nt + jt - 1] = ((jt - 1) % nt + 1) as i32;
        }
        let dp2sg = twopi * twopi / GRAV;
        let sca = |f: f64| (dp2sg * f * f).powi(6) / (twopi.powi(3) * f);
        for jf in 1..=lb {
            let a = freq[0] / raisf.powi((lb - jf + 1) as i32);
            tb_sca[jf - 1] = sca(a);
        }
        for jf in 1..=nf {
            tb_sca[lb + jf - 1] = sca(freq[jf - 1]);
        }
        for jf in 1..=lb {
            let a = freq[nf - 1] * raisf.powi(jf as i32);
            tb_sca[lb + nf + jf - 1] = sca(a);
        }
        // quadratures
        let x_che_te1: Vec<f64> = (1..=nq_te1).map(|i| (PI_GQM * (i as f64 - 0.5) / nq_te1 as f64).cos()).collect();
        let w_che_te1 = PI_GQM / nq_te1 as f64;
        let x_che_om2: Vec<f64> = (1..=nq).map(|i| (PI_GQM * (i as f64 - 0.5) / nq as f64).cos()).collect();
        let w_che_om2 = PI_GQM / nq as f64;
        let (w_leg_om2, mut x_leg_om2) = gauleg(nq);
        for x in x_leg_om2.iter_mut() {
            *x = 0.25 * (1.0 + *x).powi(2);
        }
        let f1sf = f1f1f1(nf1, iq_om1);
        let n3 = nconfm;
        let mut k3: [Vec<i32>; 10] = std::array::from_fn(|_| vec![0; n3]);
        let mut tb3: [Vec<f64>; 5] = std::array::from_fn(|_| vec![0.0; n3]);
        let mut k_if1 = vec![0i32; nf1];
        let mut tb_v14 = vec![0f64; nf1];
        let mut k_1p = vec![0i32; nt1 * nf1];
        let mut k_1m = vec![0i32; nt1 * nf1];
        let lbd = lbuf as f64;
        for jf1 in 1..=nf1 {
            let v1 = (f1sf[jf1] + f1sf[jf1 - 1]) / 2.0;
            k_if1[jf1 - 1] = nint(lbd + v1.ln() / raisf.ln());
            let v1_4 = v1.powi(4);
            tb_v14[jf1 - 1] = v1_4;
            let dv1 = f1sf[jf1] - f1sf[jf1 - 1];
            let aaa = ((1.0 + v1).powi(4) - 4.0 * (1.0 + v1_4)) / (8.0 * v1 * v1);
            for jt1 in 1..=nt1 {
                let (c_d01p, ccc) = if jt1 <= nq_te1 {
                    let c = (-1.0 + aaa) / 2.0 + (1.0 + aaa) / 2.0 * x_che_te1[jt1 - 1];
                    (c, dv1 * ((aaa - c) / (1.0 - c)).sqrt() * w_che_te1)
                } else {
                    let c = (1.0 + aaa) / 2.0 + (1.0 - aaa) / 2.0 * x_che_te1[jt1 - nq_te1 - 1];
                    (c, dv1 * ((c - aaa) / (1.0 + c)).sqrt() * w_che_te1)
                };
                let s_d01p = (1.0 - c_d01p * c_d01p).sqrt();
                let d01p = c_d01p.acos();
                let j2 = (jt1 - 1) + nt1 * (jf1 - 1);
                k_1p[j2] = lbuf + nint(d01p / dtetar);
                k_1m[j2] = lbuf - nint(d01p / dtetar);
                let epsi_a = 2.0 * (1.0 + v1_4 + 2.0 * v1 * v1 * c_d01p).sqrt() / (1.0 + v1).powi(2);
                let c_d0ap = (1.0 - v1_4 + 0.25 * epsi_a.powi(2) * (1.0 + v1).powi(4)) / (epsi_a * (1.0 + v1).powi(2));
                let s_d0ap = (1.0 - c_d0ap * c_d0ap).sqrt();
                let d0ap = c_d0ap.acos();
                let w2_m = 0.5 * (1.0 - epsi_a / 2.0);
                // (W2, quadrature weight) of each IQ_OM2, and the third factor of DENO
                let legendre = epsi_a < 1.0;
                let (w_mil, w_rad, c_leg_om2) = if legendre {
                    let w2_1 = 0.5;
                    let w_rad = w2_1 - w2_m;
                    (0.0, w_rad, w_rad.sqrt())
                } else {
                    let w2_1 = 0.5 * (1.0 - (epsi_a - 1.0).sqrt());
                    ((w2_m + w2_1) / 2.0, (w2_1 - w2_m) / 2.0, 0.0)
                };
                for iq in 1..=nq {
                    let w2 = if legendre { w2_m + w_rad * x_leg_om2[iq - 1] } else { w_mil + w_rad * x_che_om2[iq - 1] };
                    let i3 = (iq - 1) + nq * (jt1 - 1) + nq * nt1 * (jf1 - 1);
                    let v2 = w2 * (1.0 + v1);
                    tb3[TB_V24][i3] = v2.powi(4);
                    k3[K_IF2][i3] = nint(lbd + v2.ln() / raisf.ln());
                    let v3 = 1.0 + v1 - v2;
                    tb3[TB_V34][i3] = v3.powi(4);
                    k3[K_IF3][i3] = nint(lbd + v3.ln() / raisf.ln());
                    let c_ga2p = ((epsi_a.powi(2) / 4.0 + w2.powi(4) - (1.0 - w2).powi(4)) / (epsi_a * w2 * w2)).clamp(-1.0, 1.0);
                    let s_ga2p = (1.0 - c_ga2p * c_ga2p).sqrt();
                    let ga2p = c_ga2p.acos();
                    let c_ga3p = ((epsi_a.powi(2) / 4.0 - w2.powi(4) + (1.0 - w2).powi(4)) / epsi_a / (1.0 - w2).powi(2)).clamp(-1.0, 1.0);
                    let s_ga3p = (1.0 - c_ga3p * c_ga3p).sqrt();
                    let ga3p = c_ga3p.acos();
                    k3[K_1P2P][i3] = nint((d0ap + ga2p) / dtetar + lbd);
                    k3[K_1P3M][i3] = nint((d0ap - ga3p) / dtetar + lbd);
                    k3[K_1P2M][i3] = nint((d0ap - ga2p) / dtetar + lbd);
                    k3[K_1P3P][i3] = nint((d0ap + ga3p) / dtetar + lbd);
                    k3[K_1M2P][i3] = nint((-d0ap + ga2p) / dtetar + lbd);
                    k3[K_1M3M][i3] = nint((-d0ap - ga3p) / dtetar + lbd);
                    k3[K_1M2M][i3] = nint((-d0ap - ga2p) / dtetar + lbd);
                    k3[K_1M3P][i3] = nint((-d0ap + ga3p) / dtetar + lbd);
                    let rk0 = 1.0;
                    let rk1 = v1 * v1;
                    let rk2 = v2 * v2;
                    let rk3 = (1.0 + v1 - v2).powi(2);
                    let k0 = [rk0, 0.0];
                    let k1 = [rk1 * c_d01p, rk1 * s_d01p];
                    let k2p = [rk2 * (c_d0ap * c_ga2p - s_d0ap * s_ga2p), rk2 * (s_d0ap * c_ga2p + c_d0ap * s_ga2p)];
                    let k2m = [rk2 * (c_d0ap * c_ga2p + s_d0ap * s_ga2p), rk2 * (s_d0ap * c_ga2p - c_d0ap * s_ga2p)];
                    let k3p = [rk3 * (c_d0ap * c_ga3p - s_d0ap * s_ga3p), rk3 * (s_d0ap * c_ga3p + c_d0ap * s_ga3p)];
                    let k3m = [rk3 * (c_d0ap * c_ga3p + s_d0ap * s_ga3p), rk3 * (s_d0ap * c_ga3p - c_d0ap * s_ga3p)];
                    tb3[TB_TPM][i3] = couple([k0, k1, k2p, k3m]);
                    tb3[TB_TMP][i3] = couple([k0, k1, k2m, k3p]);
                    let (deno, wq) = if legendre {
                        (
                            2.0 * ((0.5 * (1.0 + epsi_a / 2.0) - w2) * ((w2 - 0.5).powi(2) + 0.25 * (1.0 + epsi_a)) * ((w2 - 0.5).powi(2) + 0.25 * (1.0 - epsi_a))).sqrt(),
                            w_leg_om2[iq - 1] * c_leg_om2,
                        )
                    } else {
                        (
                            2.0 * ((0.5 * (1.0 + epsi_a / 2.0) - w2) * ((w2 - 0.5).powi(2) + 0.25 * (1.0 + epsi_a)) * (0.5 * (1.0 + (epsi_a - 1.0).sqrt()) - w2)).sqrt(),
                            w_che_om2,
                        )
                    };
                    tb3[TB_FAC][i3] = 1.0 / (deno * v1 * w2 * (1.0 - w2)) / (1.0 + v1).powi(5) * wq * ccc;
                }
            }
        }
        if tb3.iter().any(|t| t.iter().any(|x| !x.is_finite())) {
            bail!("GQMNF1 = {nf1}: the tables of INSNLGQM are not finite (WW3 builds them with NaN, its result then depends on the compiler)");
        }
        // the configurations kept by the coupling filter
        let mut maxcla = vec![0f64; nf1];
        for jf1 in 1..=nf1 {
            let mut aux = 0f64;
            for i3 in nq * nt1 * (jf1 - 1)..nq * nt1 * jf1 {
                aux = aux.max(tb3[TB_FAC][i3] * tb3[TB_TPM][i3]).max(tb3[TB_FAC][i3] * tb3[TB_TMP][i3]);
            }
            maxcla[jf1 - 1] = aux;
        }
        let mut aux = 0f64;
        for &m in &maxcla {
            if m > aux {
                aux = m;
            }
        }
        let test1 = seuil1 * aux;
        let mut idconf = Vec::new();
        for jf1 in 1..=nf1 {
            let test2 = seuil2 * maxcla[jf1 - 1];
            for jt1 in 1..=nt1 {
                for iq in 1..=nq {
                    let i3 = (iq - 1) + nq * (jt1 - 1) + nq * nt1 * (jf1 - 1);
                    let a = tb3[TB_FAC][i3] * tb3[TB_TPM][i3];
                    let c = tb3[TB_FAC][i3] * tb3[TB_TMP][i3];
                    if (a > test1 || a > test2) || (c > test1 || c > test2) {
                        idconf.push([jf1, jt1, iq]);
                    }
                }
            }
        }
        let mut t = GqmTables {
            par: par.clone(),
            nk,
            nth,
            freq,
            raisf,
            idconf,
            nconfm,
            k_if1,
            tb_v14,
            k_1p,
            k_1m,
            k3,
            tb3,
            f_poin,
            t_poin,
            f_coef,
            f_proj,
            tb_sca,
            plan: Default::default(),
        };
        t.plan = crate::snl_cpu::GqmPlan::new(&t);
        Ok(t)
    }

    /// The tables of the GPU kernel (`srce` with the GQM), as
    /// `(gq, gqi)`. `gq`: `GQMTHRSAT`, `GQAMP(1..4)`, `DTH` (from `dth`),
    /// two zeros (the thresholds of `GQMDIA = 1`, set by
    /// [`crate::sources::SrceTables::new`]), `FREQ(1..NK)`, `TB_SCA(LBUF + JF)` for `JF = 1..NK`, the
    /// coefficient `F_COEF` of the rows `1 - M .. NK + M`, then five values
    /// per kept configuration: `TB_V14`, `TB_V24`, `TB_V34`, `TB_TPM
    /// TB_FAC`, `TB_TMP TB_FAC`. `gqi`: `NCONF`, `M`, then thirteen values per
    /// configuration: the row offsets `K_IF1 - LBUF + M`, `K_IF2 - LBUF + M`,
    /// `K_IF3 - LBUF + M`, and the rotations of the directions
    /// `(K - LBUF) mod NTH` of `K_1P`, `K_1M`, `K_1P2P`, `K_1P2M`, `K_1P3P`,
    /// `K_1P3M`, `K_1M2P`, `K_1M2M`, `K_1M3P`, `K_1M3M`. `M` is the largest
    /// row offset in absolute value; rows outside `1 .. NK` take the
    /// spectrum of row 1 (coefficient 0) or `NK` (the tail) and receive
    /// nothing (`F_PROJ = 0`).
    pub fn device_tables(&self, dth: f64) -> (Vec<f64>, Vec<u32>) {
        let (nk, nth) = (self.nk, self.nth);
        let (nq, nt1) = (self.par.nq_om2, self.par.nt1);
        let lb = LBUF;
        let i3 = |c: &[usize; 3]| (c[2] - 1) + nq * (c[1] - 1) + nq * nt1 * (c[0] - 1);
        let mut m = 0i32;
        for c in &self.idconf {
            let j = i3(c);
            for o in [self.k_if1[c[0] - 1], self.k3[K_IF2][j], self.k3[K_IF3][j]] {
                m = m.max((o - lb).abs());
            }
        }
        let mut gq = vec![self.par.thrsat as f64];
        gq.extend(self.par.amp.iter().map(|&x| x as f64));
        gq.extend([dth, 0.0, 0.0]);
        gq.extend(&self.freq);
        gq.extend((1..=nk).map(|jf| self.tb_sca[lb as usize + jf - 1]));
        for r in (1 - m)..=(nk as i32 + m) {
            // F_COEF(JF + IXF) with JF + IXF - LBUF = r
            gq.push(self.f_coef[(r + lb - 1) as usize]);
        }
        let mut gqi = vec![self.idconf.len() as u32, m as u32];
        for c in &self.idconf {
            let j = i3(c);
            let j2 = (c[1] - 1) + nt1 * (c[0] - 1);
            gq.extend([self.tb_v14[c[0] - 1], self.tb3[TB_V24][j], self.tb3[TB_V34][j], self.tb3[TB_TPM][j] * self.tb3[TB_FAC][j], self.tb3[TB_TMP][j] * self.tb3[TB_FAC][j]]);
            gqi.extend([self.k_if1[c[0] - 1], self.k3[K_IF2][j], self.k3[K_IF3][j]].map(|o| (o - lb + m) as u32));
            let rot = |k: i32| (k - lb).rem_euclid(nth as i32) as u32;
            gqi.extend([self.k_1p[j2], self.k_1m[j2]].map(rot));
            gqi.extend([K_1P2P, K_1P2M, K_1P3P, K_1P3M, K_1M2P, K_1M2M, K_1M3P, K_1M3M].map(|k| rot(self.k3[k][j])));
        }
        (gq, gqi)
    }

    /// `NCONF`, the number of configurations kept.
    pub fn nconf(&self) -> usize {
        self.idconf.len()
    }

    /// [`GqmTables::snl`] by the loop of WW3, bin after bin: the reference
    /// of the fast loop, about five times slower.
    pub fn snl_ww3(&self, a: &[f64], cg: &[f64], sig: &[f64], dth: f64) -> (Vec<f64>, Vec<f64>) {
        let (nt, nf) = (self.nth, self.nk);
        let (nq, nt1) = (self.par.nq_om2, self.par.nt1);
        let lb = LBUF as usize;
        let tpi = TPI32 as f64;
        let mut f = vec![0f64; nt * nf];
        for ik in 0..nf {
            for ith in 0..nt {
                let i = ith + ik * nt;
                f[i] = ((a[i] as f32 * sig[ik] as f32) as f64) * tpi / cg[ik];
            }
        }
        // JFMIN = 1, JFMAX = NK for any XFR > 1
        let jfmin = 1i64.max(1 - (1f64.ln() / self.raisf.ln()) as i64) as usize;
        let jfmax = (nf as i64 + (1.3f64.ln() / self.raisf.ln()) as i64).min(nf as i64) as usize;
        let mut satval = vec![0f32; nf];
        let mut accmax = 0f32;
        for jf in jfmin..=jfmax {
            let mut s = 0f64;
            for jt in 0..nt {
                s += f[jt + (jf - 1) * nt];
            }
            let sume = (s * dth) as f32;
            satval[jf - 1] = (sume as f64 * self.freq[jf - 1].powi(5)) as f32;
            let accval = (sume as f64 * self.freq[jf - 1].powi(4)) as f32;
            if accval > accmax {
                accmax = accval;
            }
        }
        let mut tstot = vec![0f64; nt * nf];
        let mut tsder = vec![0f64; nt * nf];
        let fp = |i: usize| self.f_poin[i - 1] as usize;
        let tp = |i: usize| self.t_poin[i - 1] as usize;
        let at = |jt: usize, jf: usize| (jt - 1) + (jf - 1) * nt;
        for &[jf1, jt1, iq] in &self.idconf {
            let v1_4 = self.tb_v14[jf1 - 1];
            let ixf1 = self.k_if1[jf1 - 1] as usize;
            let j2 = (jt1 - 1) + nt1 * (jf1 - 1);
            let kt1p = self.k_1p[j2] as usize;
            let kt1m = self.k_1m[j2] as usize;
            let i3 = (iq - 1) + nq * (jt1 - 1) + nq * nt1 * (jf1 - 1);
            let v2_4 = self.tb3[TB_V24][i3];
            let v3_4 = self.tb3[TB_V34][i3];
            let ixf2 = self.k3[K_IF2][i3] as usize;
            let ixf3 = self.k3[K_IF3][i3] as usize;
            let k = |c: usize| self.k3[c][i3] as usize;
            let (kt1p2p, kt1p2m, kt1p3p, kt1p3m) = (k(K_1P2P), k(K_1P2M), k(K_1P3P), k(K_1P3M));
            let (kt1m2p, kt1m2m, kt1m3p, kt1m3m) = (k(K_1M2P), k(K_1M2M), k(K_1M3P), k(K_1M3M));
            let t2p3m = self.tb3[TB_TPM][i3];
            let t2m3p = self.tb3[TB_TMP][i3];
            let factor = self.tb3[TB_FAC][i3];
            for jf in jfmin..=jfmax {
                if !(satval[jf - 1] > self.par.thrsat) {
                    continue;
                }
                let scal_t = self.tb_sca[lb + jf - 1] * factor;
                let t_2p3m = t2p3m * scal_t;
                let t_2m3p = t2m3p * scal_t;
                let pt = |i: usize| (fp(i), self.f_coef[i - 1], self.f_proj[i - 1]);
                let (jfm0, cf0, cp0) = pt(jf + lb);
                let (jfm1, cf1, cp1) = pt(jf + ixf1);
                let (jfm2, cf2, cp2) = pt(jf + ixf2);
                let (jfm3, cf3, cp3) = pt(jf + ixf3);
                for jt in 1..=nt {
                    let sp0 = f[at(jt, jfm0)] * cf0;
                    for side in 0..2 {
                        // +Delta1 then -Delta1, the coupling coefficients swapped
                        let (j1, j2p, j2m, j3p, j3m) = if side == 0 {
                            (tp(jt + kt1p), tp(jt + kt1p2p), tp(jt + kt1p2m), tp(jt + kt1p3p), tp(jt + kt1p3m))
                        } else {
                            (tp(jt + kt1m), tp(jt + kt1m2p), tp(jt + kt1m2m), tp(jt + kt1m3p), tp(jt + kt1m3m))
                        };
                        let sp1 = f[at(j1, jfm1)] * cf1;
                        let sp2p = f[at(j2p, jfm2)] * cf2;
                        let sp3m = f[at(j3m, jfm3)] * cf3;
                        let sp2m = f[at(j2m, jfm2)] * cf2;
                        let sp3p = f[at(j3p, jfm3)] * cf3;
                        let aux01 = sp0 * v1_4 + sp1;
                        let aux02 = sp0 * sp1;
                        let aux03 = sp2p * sp3m;
                        let aux04 = sp2p * v3_4 + sp3m * v2_4;
                        let aux05 = sp2m * sp3p;
                        let aux06 = sp2m * v3_4 + sp3p * v2_4;
                        let aux07 = aux02 * v3_4;
                        let aux08 = aux02 * v2_4;
                        let s_2p3m = aux03 * aux01 - aux02 * aux04;
                        let s_2m3p = aux05 * aux01 - aux02 * aux06;
                        let (q_2p3m, q_2m3p) = if side == 0 { (t_2p3m * s_2p3m, t_2m3p * s_2m3p) } else { (t_2m3p * s_2p3m, t_2p3m * s_2m3p) };
                        let aux00 = q_2p3m + q_2m3p;
                        let q2pd0 = t_2p3m * (aux03 * v1_4 - sp1 * aux04) * cf0;
                        let q2pd1 = t_2p3m * (aux03 - sp0 * aux04) * cf1;
                        let q2pd2p = t_2p3m * (aux01 * sp3m - aux07) * cf2;
                        let q2pd3m = t_2p3m * (aux01 * sp2p - aux08) * cf3;
                        let q2md0 = t_2m3p * (aux05 * v1_4 - sp1 * aux06) * cf0;
                        // WW3 has AUX03 here, not AUX05
                        let q2md1 = t_2m3p * (aux03 - sp0 * aux06) * cf1;
                        let q2md2m = t_2m3p * (aux01 * sp3p - aux07) * cf2;
                        let q2md3p = t_2m3p * (aux01 * sp2m - aux08) * cf3;
                        let aux09 = q2pd0 + q2md0;
                        let aux10 = q2pd1 + q2md1;
                        tstot[at(jt, jfm0)] += aux00 * cp0;
                        tstot[at(j1, jfm1)] += aux00 * cp1;
                        tstot[at(j2p, jfm2)] -= q_2p3m * cp2;
                        tstot[at(j2m, jfm2)] -= q_2m3p * cp2;
                        tstot[at(j3m, jfm3)] -= q_2p3m * cp3;
                        tstot[at(j3p, jfm3)] -= q_2m3p * cp3;
                        tsder[at(jt, jfm0)] += aux09 * cp0;
                        tsder[at(j1, jfm1)] += aux10 * cp1;
                        tsder[at(j2p, jfm2)] -= q2pd2p * cp2;
                        tsder[at(j2m, jfm2)] -= q2md2m * cp2;
                        tsder[at(j3m, jfm3)] -= q2pd3m * cp3;
                        tsder[at(j3p, jfm3)] -= q2md3p * cp3;
                    }
                }
            }
        }
        let amp = &self.par.amp;
        let ampfac = amp[3] * (accmax / amp[1]).max(1.0).powf(amp[0]).min(amp[2]);
        let mut s = vec![0f64; nt * nf];
        let mut d = vec![0f64; nt * nf];
        for ik in 0..nf {
            for ith in 0..nt {
                let i = ith + ik * nt;
                s[i] = tstot[i] * ampfac as f64 * cg[ik] / (tpi * sig[ik]);
                d[i] = tsder[i] * ampfac as f64;
            }
        }
        (s, d)
    }

    /// The variance density `F = A SIG 2 pi / CG` in double precision (as the
    /// GPU kernels in `f64`), the frequency mask `SATVAL > GQTHRSAT` and the
    /// row of `ACCMAX` (the first largest).
    fn state64(&self, a: &[f64], cg: &[f64], sig: &[f64], dth: f64) -> (Vec<f64>, Vec<bool>, f64, usize) {
        let (nt, nf) = (self.nth, self.nk);
        let tpi = TPI32 as f64;
        let mut f = vec![0f64; nt * nf];
        for ik in 0..nf {
            for ith in 0..nt {
                f[ith + ik * nt] = a[ith + ik * nt] * sig[ik] * tpi / cg[ik];
            }
        }
        let mut mask = vec![false; nf];
        let (mut accmax, mut jmax) = (0f64, 0usize);
        for jf in 0..nf {
            let sume = (0..nt).map(|jt| f[jt + jf * nt]).sum::<f64>() * dth;
            let f4 = self.freq[jf].powi(4);
            mask[jf] = sume * f4 * self.freq[jf] > self.par.thrsat as f64;
            if sume * f4 > accmax {
                accmax = sume * f4;
                jmax = jf;
            }
        }
        (f, mask, accmax, jmax)
    }

    /// `GQAMP`'s factor `AMP4 MIN(MAX(ACCMAX / AMP2, 1)^AMP1, AMP3)` and its
    /// derivative in `ACCMAX` (that of the active branch: zero on a clamp).
    pub fn ampfac(&self, accmax: f64) -> (f64, f64) {
        let a = self.par.amp.map(|x| x as f64);
        let r = accmax / a[1];
        if r > 1.0 && r.powf(a[0]) < a[2] {
            (a[3] * r.powf(a[0]), a[3] * a[0] * r.powf(a[0] - 1.0) / a[1])
        } else {
            (a[3] * r.max(1.0).powf(a[0]).min(a[2]), 0.0)
        }
    }

    /// Calls `g` for every interaction of `W3SNLGQM` (configuration, kept
    /// frequency, direction, side) with its six bins and the coefficients of
    /// [`Term`].
    fn for_terms(&self, mask: &[bool], mut g: impl FnMut(&Term)) {
        let nt = self.nth;
        let (nq, nt1) = (self.par.nq_om2, self.par.nt1);
        let lb = LBUF as usize;
        let fp = |i: usize| self.f_poin[i - 1] as usize;
        let tp = |i: usize| self.t_poin[i - 1] as usize;
        let at = |jt: usize, jf: usize| (jt - 1) + (jf - 1) * nt;
        for &[jf1, jt1, iq] in &self.idconf {
            let j2 = (jt1 - 1) + nt1 * (jf1 - 1);
            let i3 = (iq - 1) + nq * (jt1 - 1) + nq * nt1 * (jf1 - 1);
            let ixf1 = self.k_if1[jf1 - 1] as usize;
            let (ixf2, ixf3) = (self.k3[K_IF2][i3] as usize, self.k3[K_IF3][i3] as usize);
            let k = |c: usize| self.k3[c][i3] as usize;
            for jf in 1..=self.nk {
                if !mask[jf - 1] {
                    continue;
                }
                let scal_t = self.tb_sca[lb + jf - 1] * self.tb3[TB_FAC][i3];
                let t1 = self.tb3[TB_TPM][i3] * scal_t;
                let t2 = self.tb3[TB_TMP][i3] * scal_t;
                let pt = |i: usize| (fp(i), self.f_coef[i - 1], self.f_proj[i - 1]);
                let (jfm0, cf0, cp0) = pt(jf + lb);
                let (jfm1, cf1, cp1) = pt(jf + ixf1);
                let (jfm2, cf2, cp2) = pt(jf + ixf2);
                let (jfm3, cf3, cp3) = pt(jf + ixf3);
                for jt in 1..=nt {
                    for side in 0..2 {
                        let (j1, j2p, j2m, j3p, j3m) = if side == 0 {
                            (tp(jt + self.k_1p[j2] as usize), tp(jt + k(K_1P2P)), tp(jt + k(K_1P2M)), tp(jt + k(K_1P3P)), tp(jt + k(K_1P3M)))
                        } else {
                            (tp(jt + self.k_1m[j2] as usize), tp(jt + k(K_1M2P)), tp(jt + k(K_1M2M)), tp(jt + k(K_1M3P)), tp(jt + k(K_1M3M)))
                        };
                        g(&Term {
                            loc: [at(jt, jfm0), at(j1, jfm1), at(j2p, jfm2), at(j3m, jfm3), at(j2m, jfm2), at(j3p, jfm3)],
                            cf: [cf0, cf1, cf2, cf3, cf2, cf3],
                            cp: [cp0, cp1, cp2, cp3, cp2, cp3],
                            v: [self.tb_v14[jf1 - 1], self.tb3[TB_V24][i3], self.tb3[TB_V34][i3]],
                            t12: [t1, t2],
                            side,
                        });
                    }
                }
            }
        }
    }

    /// `W3SNLGQM` in double precision throughout (as the GPU kernels in
    /// `f64`; [`GqmTables::snl`] rounds the scalars to single precision as
    /// WW3): the source `S` and the diagonal `D`.
    pub fn snl64(&self, a: &[f64], cg: &[f64], sig: &[f64], dth: f64) -> (Vec<f64>, Vec<f64>) {
        let (s, d, _, _) = self.snl_tl(a, &vec![0.0; a.len()], cg, sig, dth);
        (s, d)
    }

    /// The tangent of [`GqmTables::snl64`]: `(S, D, dS, dD)` for the
    /// tangent `da` of the action spectrum. Exact where the model is smooth:
    /// the frequency mask (`GQTHRSAT`), the row of `ACCMAX` and the branch of
    /// `GQAMP` are taken from the values (see [`Term`]).
    pub fn snl_tl(&self, a: &[f64], da: &[f64], cg: &[f64], sig: &[f64], dth: f64) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
        let (nt, nf) = (self.nth, self.nk);
        let tpi = TPI32 as f64;
        let (f, mask, accmax, jmax) = self.state64(a, cg, sig, dth);
        let df: Vec<f64> = (0..nt * nf).map(|i| da[i] * sig[i / nt] * tpi / cg[i / nt]).collect();
        let n = nt * nf;
        let (mut ts, mut td, mut tsd, mut tdd) = (vec![0f64; n], vec![0f64; n], vec![0f64; n], vec![0f64; n]);
        self.for_terms(&mask, |e| {
            let p: [f64; 6] = std::array::from_fn(|i| f[e.loc[i]] * e.cf[i]);
            let dp: [f64; 6] = std::array::from_fn(|i| df[e.loc[i]] * e.cf[i]);
            let (ys, yd, js, jd) = e.eval(&p);
            for o in 0..6 {
                ts[e.loc[o]] += ys[o];
                td[e.loc[o]] += yd[o];
                tsd[e.loc[o]] += (0..6).map(|i| js[o][i] * dp[i]).sum::<f64>();
                tdd[e.loc[o]] += (0..6).map(|i| jd[o][i] * dp[i]).sum::<f64>();
            }
        });
        let (amp, damp) = self.ampfac(accmax);
        let dacc = (0..nt).map(|jt| df[jt + jmax * nt]).sum::<f64>() * dth * self.freq[jmax].powi(4);
        let dampv = damp * dacc;
        let (mut s, mut d, mut ds, mut dd) = (vec![0f64; n], vec![0f64; n], vec![0f64; n], vec![0f64; n]);
        for i in 0..n {
            let c = cg[i / nt] / (tpi * sig[i / nt]);
            s[i] = ts[i] * amp * c;
            d[i] = td[i] * amp;
            ds[i] = (tsd[i] * amp + ts[i] * dampv) * c;
            dd[i] = tdd[i] * amp + td[i] * dampv;
        }
        (s, d, ds, dd)
    }

    /// The adjoint of [`GqmTables::snl_tl`]: the cotangent of the action
    /// spectrum for the cotangents `sb`, `db` of `S` and `D`.
    pub fn snl_adj(&self, a: &[f64], sb: &[f64], db: &[f64], cg: &[f64], sig: &[f64], dth: f64) -> Vec<f64> {
        let (nt, nf) = (self.nth, self.nk);
        let n = nt * nf;
        let tpi = TPI32 as f64;
        let (f, mask, accmax, jmax) = self.state64(a, cg, sig, dth);
        let (amp, damp) = self.ampfac(accmax);
        // the cotangents of the sums TSTOT, TSDER and of the factor
        let mut tsb = vec![0f64; n];
        let mut tdb = vec![0f64; n];
        for i in 0..n {
            let c = cg[i / nt] / (tpi * sig[i / nt]);
            tsb[i] = sb[i] * amp * c;
            tdb[i] = db[i] * amp;
        }
        let mut fb = vec![0f64; n];
        let mut ampb = 0f64;
        self.for_terms(&mask, |e| {
            let p: [f64; 6] = std::array::from_fn(|i| f[e.loc[i]] * e.cf[i]);
            let (ys, yd, js, jd) = e.eval(&p);
            for o in 0..6 {
                let (bs, bd) = (sb[e.loc[o]] * cg[e.loc[o] / nt] / (tpi * sig[e.loc[o] / nt]), db[e.loc[o]]);
                ampb += bs * ys[o] + bd * yd[o];
                for i in 0..6 {
                    fb[e.loc[i]] += (tsb[e.loc[o]] * js[o][i] + tdb[e.loc[o]] * jd[o][i]) * e.cf[i];
                }
            }
        });
        let accb = ampb * damp * dth * self.freq[jmax].powi(4);
        for jt in 0..nt {
            fb[jt + jmax * nt] += accb;
        }
        (0..n).map(|i| fb[i] * sig[i / nt] * tpi / cg[i / nt]).collect()
    }
}

/// One interaction of `W3SNLGQM`: the bins `loc` of `sp0`, `sp1`, `sp2p`,
/// `sp3m`, `sp2m`, `sp3p` (each `F(loc) cf`), which are also the bins it adds
/// to with the projections `cp`, the coefficients `V1_4`, `V2_4`, `V3_4`, the
/// couplings `T_2P3M`, `T_2M3P` and the side (`+Delta1` 0, `-Delta1` 1: the
/// couplings of the source swapped, not those of the diagonal, as in WW3).
pub struct Term {
    /// See [`Term`].
    pub loc: [usize; 6],
    /// See [`Term`].
    pub cf: [f64; 6],
    /// See [`Term`].
    pub cp: [f64; 6],
    /// See [`Term`].
    pub v: [f64; 3],
    /// See [`Term`].
    pub t12: [f64; 2],
    /// See [`Term`].
    pub side: usize,
}

impl Term {
    /// The contributions of the interaction to the source sum (`TSTOT`) and
    /// to the diagonal sum (`TSDER`) of its six bins, and their derivatives
    /// in `p = (sp0, sp1, sp2p, sp3m, sp2m, sp3p)`: `(ys, yd, ys', yd')`,
    /// `ys'[o][i] = d ys[o] / d p[i]`. The diagonal is that of WW3, with
    /// `AUX03` in place of `AUX05` in the second term of `AUX10`.
    #[allow(clippy::type_complexity)]
    pub fn eval(&self, p: &[f64; 6]) -> ([f64; 6], [f64; 6], [[f64; 6]; 6], [[f64; 6]; 6]) {
        let [p0, p1, a, b, c, d] = *p;
        let [v1, v2, v3] = self.v;
        let [t1, t2] = self.t12;
        let (ta, tb) = if self.side == 0 { (t1, t2) } else { (t2, t1) };
        let x = p0 * v1 + p1;
        let pp = p0 * p1;
        let (wa, wc) = (a * v3 + b * v2, c * v3 + d * v2);
        let s1 = a * b * x - pp * wa;
        let s2 = c * d * x - pp * wc;
        // d s1, d s2 in (p0, p1, a, b, c, d)
        let ds1 = [a * b * v1 - p1 * wa, a * b - p0 * wa, b * x - pp * v3, a * x - pp * v2, 0.0, 0.0];
        let ds2 = [c * d * v1 - p1 * wc, c * d - p0 * wc, 0.0, 0.0, d * x - pp * v3, c * x - pp * v2];
        let (qa, qb) = (ta * s1, tb * s2);
        let cp = self.cp;
        let cf = self.cf;
        let ys = [(qa + qb) * cp[0], (qa + qb) * cp[1], -qa * cp[2], -qa * cp[3], -qb * cp[4], -qb * cp[5]];
        let mut js = [[0f64; 6]; 6];
        for i in 0..6 {
            let (ga, gb) = (ta * ds1[i], tb * ds2[i]);
            js[0][i] = (ga + gb) * cp[0];
            js[1][i] = (ga + gb) * cp[1];
            js[2][i] = -ga * cp[2];
            js[3][i] = -ga * cp[3];
            js[4][i] = -gb * cp[4];
            js[5][i] = -gb * cp[5];
        }
        // the diagonal: D0 = T1 ds1/dp0 + T2 ds2/dp0, D1 (WW3's), D2p, D3m, D2m, D3p
        let d0 = t1 * ds1[0] + t2 * ds2[0];
        let d1 = t1 * (a * b - p0 * wa) + t2 * (a * b - p0 * wc);
        let d2p = t1 * (x * b - pp * v3);
        let d3m = t1 * (x * a - pp * v2);
        let d2m = t2 * (x * d - pp * v3);
        let d3p = t2 * (x * c - pp * v2);
        let yd = [d0 * cf[0] * cp[0], d1 * cf[1] * cp[1], -d2p * cf[2] * cp[2], -d3m * cf[3] * cp[3], -d2m * cf[4] * cp[4], -d3p * cf[5] * cp[5]];
        let gd0 = [0.0, -t1 * wa - t2 * wc, t1 * (b * v1 - p1 * v3), t1 * (a * v1 - p1 * v2), t2 * (d * v1 - p1 * v3), t2 * (c * v1 - p1 * v2)];
        let gd1 = [-t1 * wa - t2 * wc, 0.0, t1 * (b - p0 * v3) + t2 * b, t1 * (a - p0 * v2) + t2 * a, -t2 * p0 * v3, -t2 * p0 * v2];
        let gd2p = [t1 * (v1 * b - p1 * v3), t1 * (b - p0 * v3), 0.0, t1 * x, 0.0, 0.0];
        let gd3m = [t1 * (v1 * a - p1 * v2), t1 * (a - p0 * v2), t1 * x, 0.0, 0.0, 0.0];
        let gd2m = [t2 * (v1 * d - p1 * v3), t2 * (d - p0 * v3), 0.0, 0.0, 0.0, t2 * x];
        let gd3p = [t2 * (v1 * c - p1 * v2), t2 * (c - p0 * v2), 0.0, 0.0, t2 * x, 0.0];
        let mut jd = [[0f64; 6]; 6];
        for i in 0..6 {
            jd[0][i] = gd0[i] * cf[0] * cp[0];
            jd[1][i] = gd1[i] * cf[1] * cp[1];
            jd[2][i] = -gd2p[i] * cf[2] * cp[2];
            jd[3][i] = -gd3m[i] * cf[3] * cp[3];
            jd[4][i] = -gd2m[i] * cf[4] * cp[4];
            jd[5][i] = -gd3p[i] * cf[5] * cp[5];
        }
        (ys, yd, js, jd)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gauleg_integrates_polynomials() {
        let (w, x) = gauleg(6);
        let int = |p: i32| w.iter().zip(&x).map(|(w, x)| w * x.powi(p)).sum::<f64>();
        assert!((int(0) - 2.0).abs() < 1e-12, "{}", int(0));
        assert!((int(10) - 2.0 / 11.0).abs() < 1e-12, "{}", int(10));
        assert!(int(7).abs() < 1e-12, "{}", int(7));
    }

    /// The tables of the colleague's namelist (`GQMNF1 = 11`, `GQMNT1 =
    /// GQMNQ_OM2 = 6`) on the IRI spectral grid, and a finite, nonzero term
    /// for a peaked spectrum; the action and energy budgets are printed.
    #[test]
    fn gqm_tables_and_term() {
        let (nk, nth) = (36, 36);
        let (fr1, xfr) = (0.0339f32, 1.1f32);
        let par = GqmParams { nf1: 11, nt1: 6, nq_om2: 6, thrsat: 5e-5, thrcou: 0.05, amp: [1.0, 0.0022, 2.0, 1.0], nltail: -5.0 };
        let t = GqmTables::new(&par, nk, nth, fr1, xfr).unwrap();
        assert!(t.nconf() > 0 && t.nconf() <= 396);
        let sig: Vec<f64> = (0..nk).map(|ik| (TPI32 * fr1 * xfr.powi(ik as i32)) as f64).collect();
        let cg: Vec<f64> = sig.iter().map(|s| GRAV / (2.0 * s)).collect();
        let dth = (TPI32 / nth as f32) as f64;
        // a peaked spectrum in the middle of the range, cos^4 in direction
        let mut a = vec![0f64; nk * nth];
        for ik in 0..nk {
            let fr = sig[ik] / std::f64::consts::TAU;
            let e = (-((fr - 0.15) / 0.02).powi(2)).exp();
            for ith in 0..nth {
                let th = dth * ith as f64;
                a[ith + ik * nth] = (e * th.cos().max(0.0).powi(4) * cg[ik] / sig[ik]) as f32 as f64;
            }
        }
        let (s, d) = t.snl(&a, &cg, &sig, dth);
        assert!(s.iter().all(|x| x.is_finite()) && d.iter().all(|x| x.is_finite()));
        let tot: f64 = s.iter().map(|x| x.abs()).sum();
        assert!(tot > 0.0);
        // action S(k, th) with the Jacobian of WW3's spectrum: N(sig, th) = A / cg
        let ds: Vec<f64> = (0..nk).map(|ik| sig[ik] * (xfr as f64 - 1.0)).collect();
        let (mut n, mut en, mut sa) = (0.0, 0.0, 0.0);
        for ik in 0..nk {
            for ith in 0..nth {
                let v = s[ith + ik * nth] * ds[ik] / cg[ik];
                n += v;
                en += v * sig[ik];
                sa += v.abs();
            }
        }
        eprintln!("GQM: NCONF {} of {}, action budget {n:e}, energy budget {en:e}, scale {sa:e}", t.nconf(), t.nconfm);
    }

    /// The tangent and the adjoint of the GQM: the dot-product test to
    /// round-off, and the tangent against central differences of `snl64`
    /// (a peaked spectrum, `GQAMP3 = 2` so that the amplification factor
    /// varies with the spectrum).
    #[test]
    fn gqm_tangent_and_adjoint() {
        let (nk, nth) = (36, 36);
        let (fr1, xfr) = (0.0339f32, 1.1f32);
        let par = GqmParams { nf1: 11, nt1: 6, nq_om2: 6, thrsat: 5e-5, thrcou: 0.05, amp: [1.0, 0.0022, 2.0, 1.0], nltail: -5.0 };
        let t = GqmTables::new(&par, nk, nth, fr1, xfr).unwrap();
        let sig: Vec<f64> = (0..nk).map(|ik| (TPI32 * fr1 * xfr.powi(ik as i32)) as f64).collect();
        let cg: Vec<f64> = sig.iter().map(|s| GRAV / (2.0 * s)).collect();
        let dth = (TPI32 / nth as f32) as f64;
        let mut a = vec![0f64; nk * nth];
        for ik in 0..nk {
            let fr = sig[ik] / std::f64::consts::TAU;
            let e = 3.0 * (-((fr - 0.1) / 0.03).powi(2)).exp() + 1e-3 * (fr / 0.1).powi(-5);
            for ith in 0..nth {
                let th = dth * ith as f64;
                a[ith + ik * nth] = e * (0.05 + th.cos().max(0.0).powi(4)) * cg[ik] / sig[ik];
            }
        }
        let mut x = 7u64;
        let mut rnd = || {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (x >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
        };
        let n = nk * nth;
        let dx: Vec<f64> = a.iter().map(|v| v * rnd()).collect();
        let (s, d, ds, dd) = t.snl_tl(&a, &dx, &cg, &sig, dth);
        let (accmax, amp) = {
            let (_, _, acc, _) = t.state64(&a, &cg, &sig, dth);
            (acc, t.ampfac(acc))
        };
        assert!(amp.1 != 0.0, "GQAMP inactive (ACCMAX {accmax})");
        let sb: Vec<f64> = (0..n).map(|_| rnd()).collect();
        let db: Vec<f64> = (0..n).map(|_| rnd()).collect();
        let ab = t.snl_adj(&a, &sb, &db, &cg, &sig, dth);
        let lhs: f64 = (0..n).map(|i| ds[i] * sb[i] + dd[i] * db[i]).sum();
        let rhs: f64 = (0..n).map(|i| dx[i] * ab[i]).sum();
        assert!((lhs - rhs).abs() <= 1e-12 * lhs.abs().max(rhs.abs()), "{lhs} {rhs}");
        let hh = 1e-6;
        let p: Vec<f64> = a.iter().zip(&dx).map(|(v, d)| v + hh * d).collect();
        let m: Vec<f64> = a.iter().zip(&dx).map(|(v, d)| v - hh * d).collect();
        let ((sp, dp), (sm, dm)) = (t.snl64(&p, &cg, &sig, dth), t.snl64(&m, &cg, &sig, dth));
        let rel = |tl: &[f64], fp: &[f64], fm: &[f64]| {
            let fd: Vec<f64> = fp.iter().zip(fm).map(|(x, y)| (x - y) / (2.0 * hh)).collect();
            let mx = fd.iter().fold(0f64, |q, v| q.max(v.abs()));
            tl.iter().zip(&fd).fold(0f64, |q, (x, y)| q.max((x - y).abs())) / mx
        };
        let (es, ed) = (rel(&ds, &sp, &sm), rel(&dd, &dp, &dm));
        eprintln!("GQM tangent: dot product {:.2e}, against differences S {es:.2e} D {ed:.2e}", (lhs - rhs).abs() / lhs.abs());
        assert!(es < 1e-6 && ed < 1e-6);
        assert!(s.iter().all(|v| v.is_finite()) && d.iter().all(|v| v.is_finite()));
    }
}

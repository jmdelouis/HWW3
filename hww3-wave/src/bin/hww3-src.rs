//! Milestone M2a: the CPU transcriptions of the WW3 source terms
//! ([`hww3_wave::sources`]) against the WW3 source-term harness
//! (`harness/src_harness.F90`), node by node.
//!
//! ```text
//! hww3-src check HARNESS        (reads HARNESS and HARNESS.params)
//! hww3-src check-gqm GQM_HARNESS.bin
//! hww3-src check-ice HARNESS2 --params ST4.params --nml NAMELISTS.nml --grid-nml WW3_GRID.nml [--data DIR]
//! hww3-src check-gpu HARNESS [--f64] [--units N] [--replicate R] [--par-red] [--dia-unit-dn] [--params P] [--nodes N] [--gqm-alg 0|1|2]
//! hww3-src check-ice-gpu HARNESS2 --params ST4.params --nml NAMELISTS.nml --grid-nml WW3_GRID.nml --data DIR [--f64] [--units N]
//! hww3-src check-ice-tl HARNESS2 --params ST4.params --nml NAMELISTS.nml --grid-nml WW3_GRID.nml --data DIR [--h H] [--units N]
//! hww3-src adj-ice HARNESS2 --params ST4.params --nml NAMELISTS.nml --grid-nml WW3_GRID.nml --data DIR [--units N]
//! hww3-src check-tl HARNESS [--units N] [--h H] [--tl-nlcut C [--tl-nlnode]] [--dia-unit-dn]
//! hww3-src adj-src HARNESS [--replicate R] [--betau KNOTS:COEFS] [--betadu KNOTS:COEFS] [--betau-grid B0:DB:N] [--masks M1,M2,...]
//! hww3-src adj-dia HARNESS [--units N] [--replicate R] [--burn-replicate RB] [--reps K] [--only cubecl|burn] [--dia-unit-dn]
//! hww3-src tables BASE.params [OTHER.params ...]
//! hww3-src params BASE.params OUT.params [--betamax B] [--scale-par NAME:F+NAME:F] [--gqm NAMELISTS] [--gqmdia-bound 0|1] [--tauwbug T]
//! ```
//!
//! `check-gpu` (CubeCL build) runs the GPU kernel of the whole `W3SRCE`
//! integration (`hww3_wave::srce`) on the harness nodes and compares the
//! spectra after the step with WW3 and with the CPU transcription; with
//! `--replicate R` each node is repeated `R` times for the timing,
//! `--params P` takes the parameters from `P` in place of `HARNESS.params`
//! (`params --gqm`, `--tauwbug`) and `--nodes N` keeps the first `N` nodes.
//! `--dia-unit-dn` (`check-gpu`, `check-tl`, `adj-dia`) keeps the diagonal
//! of the DIA with each unit of the value kernel
//! (`hww3_wave::srce::SourceKernel::unit_dn`, the option of `hww3-prop`).
//! `adj-dia` (milestone M4 prototype) runs the DIA alone on the harness
//! spectra repeated `R` times in double precision: its value, its tangent
//! and its hand-written adjoint (`hww3_wave::adjoint`) with the dot-product
//! test and the times, then the same DIA as Burn tensor operations on the
//! first `RB` copies, its gradient through Burn's tape against the adjoint
//! and the tangent (`hww3_wave::burn_m4`); `--only` runs one of the two.
//! `check-ice-gpu` (CubeCL build) runs the GPU kernel of the ice step and
//! the reflection after the dynamic loop (`hww3_wave::srce_ice`) on the
//! nodes of the second harness against `ice_after_loop` and `W3SREF` on the
//! CPU. `adj-ice` (milestone M4) checks the CUDA C adjoint of that step
//! (`hww3_wave::cuda_ice`) against its tangent by dot products.
//! `check-tl` (CubeCL build, milestone M3) checks the tangent kernel
//! `hww3_wave::srce_tl` against finite differences of that kernel in double
//! precision, `tables` the stress tables computed here against those of
//! WW3, and `params` writes the parameter file of other values of
//! `BETAMAX`, `SDSC2`, `NLPROP` and `BJGAM` (stress tables computed here),
//! so that no `ww3_grid` and harness run is needed for them. Its
//! `--gqmdia-bound 0` asks for the weights of the GQMDIA branch of WW3 with
//! `GQMDIA = 1`, 1 for the weight of the GQM bounded to [0, 1] (the default).
//!
//! Each call of the transcription gets the inputs WW3 got in the harness,
//! so that each routine is checked on its own: `W3SPR4` (twice), `W3SIN4`
//! (twice), `W3SLN1`, `W3SNL1`, `W3SDS4`, `W3SDB1`, `W3SBT4`, then the whole
//! `W3SRCE` integration over the global step. For every output the
//! largest difference over the nodes is given, relative to the largest
//! magnitude of that output at the node.

use anyhow::{bail, Result};
use hww3_wave::harness::{Harness, Params, Spr4, Srce};
use hww3_wave::sources::{sbt4, sdb1, sds4, sin4, sln1, snl1, spr4, srce, SrceIn, SrcePar};
use std::path::PathBuf;

#[derive(Default)]
struct Stat {
    worst: f64,
    node: usize,
    sum: f64,
    n: usize,
}

impl Stat {
    fn add(&mut self, err: f64, isea: usize) {
        if err > self.worst || self.n == 0 {
            self.worst = err;
            self.node = isea;
        }
        self.sum += err;
        self.n += 1;
    }
}

struct Report {
    rows: Vec<(String, Stat)>,
}

impl Report {
    fn stat(&mut self, name: &str) -> &mut Stat {
        if let Some(i) = self.rows.iter().position(|(n, _)| n == name) {
            return &mut self.rows[i].1;
        }
        self.rows.push((name.to_string(), Stat::default()));
        &mut self.rows.last_mut().unwrap().1
    }

    /// Scalar: difference relative to |WW3| (absolute below 1e-12).
    fn scalar(&mut self, name: &str, ours: f64, ww3: f32, isea: usize) {
        let w = ww3 as f64;
        let err = (ours - w).abs() / w.abs().max(1e-12);
        self.stat(name).add(err, isea);
    }

    /// Vector: largest difference relative to the largest |WW3| value of the node.
    fn vector(&mut self, name: &str, ours: &[f64], ww3: &[f32], isea: usize) {
        let scale = ww3.iter().fold(0f64, |m, &x| m.max((x as f64).abs())).max(1e-30);
        let err = ours.iter().zip(ww3).fold(0f64, |m, (&o, &w)| m.max((o - w as f64).abs())) / scale;
        self.stat(name).add(err, isea);
    }

    fn print(&self) {
        println!("{:<24} {:>12} {:>12} {:>10}", "output", "max error", "mean error", "worst ISEA");
        for (n, s) in &self.rows {
            println!("{:<24} {:>12.3e} {:>12.3e} {:>10}", n, s.worst, s.sum / s.n.max(1) as f64, s.node);
        }
    }
}

fn spr4_rows(r: &mut Report, tag: &str, o: [f64; 14], h: &Spr4, isea: usize) {
    for (k, name) in Spr4::NAMES.iter().enumerate() {
        if *name == "TAUWX" || *name == "TAUWY" || *name == "USTDIR" {
            continue;
        }
        r.scalar(&format!("{tag} {name}"), o[k], h.v[k], isea);
    }
}

fn check(path: PathBuf) -> Result<()> {
    let h = Harness::read(&path)?;
    let mut pp = path.clone().into_os_string();
    pp.push(".params");
    let p = Params::read(&PathBuf::from(pp))?;
    let q = SrcePar::new(&p)?;
    let (st, dia) = (&q.st, &q.dia);
    let drat = p.r1("DAIR")? as f64 / p.r1("DWAT")? as f64;
    println!(
        "harness {}: {} nodes, NK {}, NTH {}, restart {:?}, wind {:?}",
        path.display(),
        h.nodes.len(),
        h.nk,
        h.nth,
        h.restart_time,
        h.wind_time
    );
    let (nk, nth) = (h.nk, h.nth);
    let mut r = Report { rows: vec![] };
    let mut llws_bad = 0usize;
    let mut lbreak_bad = 0usize;
    let mut shave_bad = 0usize;
    let mut nsteps = (usize::MAX, 0usize, 0usize);
    for n in &h.nodes {
        let inp = &n.inputs;
        let a: Vec<f64> = inp.spec.iter().map(|&x| x as f64).collect();
        let cg: Vec<f64> = inp.cg.iter().map(|&x| x as f64).collect();
        let wn: Vec<f64> = inp.wn.iter().map(|&x| x as f64).collect();
        let wn2: Vec<f64> = (0..nk * nth).map(|is| wn[is / nth]).collect();
        let (u, udir, ust0) = (inp.v[3] as f64, inp.v[4] as f64, inp.v[5] as f64);
        // W3SPR4, first call (TAUW = 0, LLWS as WW3 had them)
        let o = spr4(st, &a, &cg, &wn, u, udir, ust0, 0.0, 0.0, &n.spr4a.llws);
        spr4_rows(&mut r, "spr4a", o.as_array(0.0, 0.0), &n.spr4a, n.isea);
        // W3SIN4 with the u* and z0 of that call
        let ustar = n.spr4a.v[5] as f64;
        let z0 = n.spr4a.v[10] as f64;
        let s = sin4(st, &a, &cg, &wn2, u, ustar, drat, udir, z0);
        r.vector("sin4a S", &s.s, &n.sin4a.s, n.isea);
        r.vector("sin4a D", &s.d, &n.sin4a.d, n.isea);
        r.vector("sin4a TAUW", &[s.tauwx, s.tauwy], &n.sin4a.tau[..2], n.isea);
        r.vector("sin4a TAUWN", &[s.tauwnx, s.tauwny], &n.sin4a.tau[2..], n.isea);
        llws_bad += s.llws.iter().zip(&n.spr4b.llws).filter(|(a, b)| a != b).count();
        // W3SPR4, second call, with the stress of W3SIN4
        let tx = n.sin4a.tau[0] as f64;
        let ty = n.sin4a.tau[1] as f64;
        let o2 = spr4(st, &a, &cg, &wn, u, udir, ustar, tx, ty, &n.spr4b.llws);
        spr4_rows(&mut r, "spr4b", o2.as_array(tx, ty), &n.spr4b, n.isea);
        // W3SIN4 of the integration loop
        let ustar2 = n.spr4b.v[5] as f64;
        let z02 = n.spr4b.v[10] as f64;
        let s2 = sin4(st, &a, &cg, &wn2, u, ustar2, drat, udir, z02);
        r.vector("sin4 S", &s2.s, &n.sin4.s, n.isea);
        r.vector("sin4 D", &s2.d, &n.sin4.d, n.isea);
        r.vector("sin4 TAUW", &[s2.tauwx, s2.tauwy], &n.sin4.tau[..2], n.isea);
        // W3SLN1 with the FHIGH of W3SRCE
        let depth = inp.v[1] as f64;
        let ln = sln1(st, &wn, n.fhigh as f64, ustar2, udir);
        r.vector("sln1 S", &ln, &n.sln1, n.isea);
        // W3SNL1 with KDMEAN = WNMEAN DEPTH of the second W3SPR4
        let (nls, nld) = snl1(dia, &a, &cg, n.spr4b.v[3] as f64 * depth);
        r.vector("snl1 S", &nls, &n.snl1.s, n.isea);
        r.vector("snl1 D", &nld, &n.snl1.d, n.isea);
        // W3SDS4
        let ds = sds4(st, &a, &wn, &cg, depth, ustar2, udir, drat, n.spr4b.v[13] as f64)?;
        r.vector("sds4 S", &ds.s, &n.sds4.s, n.isea);
        r.vector("sds4 D", &ds.d, &n.sds4.d, n.isea);
        // W3SDB1 with the mean parameters of the second W3SPR4
        let (emean, fmean, wnmean) = (n.spr4b.v[0] as f64, n.spr4b.v[1] as f64, n.spr4b.v[3] as f64);
        let (dbs, dbd, lbreak) = sdb1(st, &a, depth, emean, fmean, wnmean);
        r.vector("sdb1 S", &dbs, &n.sdb1.s, n.isea);
        r.vector("sdb1 D", &dbd, &n.sdb1.d, n.isea);
        lbreak_bad += (lbreak != n.lbreak) as usize;
        // W3SBT4
        let bt = sbt4(st, &a, &cg, &wn, depth, inp.v[10] as f64, inp.v[11] as f64);
        r.vector("sbt4 S", &bt.s, &n.sbt4.s, n.isea);
        r.vector("sbt4 D", &bt.d, &n.sbt4.d, n.isea);
        r.vector("sbt4 TAUBBL", &bt.taubbl, &n.sbt4_extra[..2], n.isea);
        r.scalar("sbt4 KSUBN", bt.bedform[0], n.sbt4_extra[2], n.isea);
        // the full W3SRCE over DTG from the same state
        let si = SrceIn {
            start: false,
            dtg: h.dtg as f64,
            depth: inp.v[0] as f64,
            u10: u,
            u10dir: udir,
            ice: inp.v[7] as f64,
            d50: inp.v[10] as f64,
            psic: inp.v[11] as f64,
            coef: inp.v[8] as f64,
        };
        let mut sp = a.clone();
        let so = srce(&q, &si, &mut sp, &wn, &cg, ust0);
        r.vector("srce SPEC", &sp, &n.srce.spec, n.isea);
        for (k, (name, v)) in Srce::NAMES.iter().zip(so.as_array(0.0)).enumerate() {
            if matches!(*name, "FPI" | "SHAVE" | "WHITECAP1" | "WHITECAP2" | "WHITECAP4" | "TAUICE1" | "TAUICE2" | "PHICE") {
                continue;
            }
            r.scalar(&format!("srce {name}"), v, n.srce.v[k], n.isea);
        }
        shave_bad += (so.shave != (n.srce.v[29] > 0.5)) as usize;
        nsteps = (nsteps.0.min(so.nsteps), nsteps.1.max(so.nsteps), nsteps.2 + so.nsteps);
    }
    r.print();
    println!("LLWS of W3SIN4 different from WW3 in {llws_bad} of {} bins", h.nodes.len() * nk * nth);
    println!("LBREAK of W3SDB1 different from WW3 at {lbreak_bad} of {} nodes", h.nodes.len());
    println!("SHAVE of W3SRCE different from WW3 at {shave_bad} nodes");
    println!(
        "dynamic steps of W3SRCE: {} to {}, mean {:.2}",
        nsteps.0,
        nsteps.1,
        nsteps.2 as f64 / h.nodes.len().max(1) as f64
    );
    Ok(())
}

/// The GPU kernel `hww3_wave::srce::srce` on the harness nodes (each node
/// `replicate` times, for the timing), against the full `W3SRCE` of WW3 and
/// the CPU transcription.
#[cfg(feature = "cubecl")]
fn check_gpu<F: hww3_wave::device::Real>(path: PathBuf, nu: usize, replicate: usize, parred: bool, unit_dn: bool, params: Option<PathBuf>, nodes: Option<usize>, gqm_alg: u32) -> Result<()> {
    use burn::tensor::Device;
    use cubecl::prelude::CubeElement;
    use hww3_wave::sources::SrceTables;
    use hww3_wave::srce::{SourceKernel, SrceArgs};
    let mut h = Harness::read(&path)?;
    if let Some(m) = nodes {
        h.nodes.truncate(m);
    }
    let mut pp = path.clone().into_os_string();
    pp.push(".params");
    let p = Params::read(&params.unwrap_or_else(|| PathBuf::from(pp)))?;
    let q = SrcePar::new(&p)?;
    let (nk, nth) = (h.nk, h.nth);
    if (p.i1("NK")? as usize, p.i1("NTH")? as usize) != (nk, nth) {
        bail!("the parameters are on a spectral grid of NK = {}, NTH = {}, the harness on NK = {nk}, NTH = {nth}", p.i1("NK")?, p.i1("NTH")?);
    }
    let nspec = nk * nth;
    let n0 = h.nodes.len();
    let t = SrceTables::new(&q)?;
    let device = Device::cuda(0);
    let client = hww3_wave::burn_ext::client(&device)?;
    let mut k = SourceKernel::<F>::new(&client, &t, nu);
    k.parred = parred;
    k.unit_dn = unit_dn;
    k.gqm_alg = gqm_alg;
    let n = n0 * replicate;
    let mut va = vec![0f64; nspec * n];
    let mut wn = vec![0f64; (nk + 2) * n];
    let mut cg = vec![0f64; (nk + 2) * n];
    let (mut dw, mut u10, mut u10d, mut ice) = (vec![0f64; n], vec![0f64; n], vec![0f64; n], vec![0f64; n]);
    let (mut d50, mut psic) = (vec![0f64; n], vec![0f64; n]);
    for j in 0..n {
        let inp = &h.nodes[j % n0].inputs;
        for ik in 0..nk {
            for th in 0..nth {
                va[(ik * n + j) * nth + th] = inp.spec[ik * nth + th] as f64;
            }
            wn[(ik + 1) * n + j] = inp.wn[ik] as f64;
            cg[(ik + 1) * n + j] = inp.cg[ik] as f64;
        }
        dw[j] = inp.v[0] as f64;
        u10[j] = inp.v[3] as f64;
        u10d[j] = inp.v[4] as f64;
        ice[j] = inp.v[7] as f64;
        d50[j] = inp.v[10] as f64;
        psic[j] = inp.v[11] as f64;
    }
    let up = |v: &[f64]| {
        let w: Vec<F> = v.iter().map(|&x| F::of_f64(x)).collect();
        client.create_from_slice(F::as_bytes(&w))
    };
    let (d_va, d_wn, d_cg, d_dw, d_u10, d_u10d, d_ice) = (up(&va), up(&wn), up(&cg), up(&dw), up(&u10), up(&u10d), up(&ice));
    let (d_d50, d_psic, d_lnb) = (up(&d50), up(&psic), up(&vec![0.0; n]));
    let d_nflag = client.create_from_slice(u32::as_bytes(&vec![4u32; n]));
    let (d_ust, d_dtdyn) = (up(&vec![0.0; n]), up(&vec![0.0; n]));
    let args = SrceArgs {
        va: &d_va,
        wn: &d_wn,
        cg: &d_cg,
        dw: &d_dw,
        u10: &d_u10,
        u10d: &d_u10d,
        ice: &d_ice,
        d50: &d_d50,
        psic: &d_psic,
        lnb: &d_lnb,
        nflag: &d_nflag,
        ust: &d_ust,
        dtdyn: &d_dtdyn,
    };
    let sync = || futures_lite::future::block_on(client.sync()).expect("device sync");
    let down = |hd: &cubecl::server::Handle| -> Vec<f64> {
        let b = client.read_one(hd.clone()).expect("device read");
        F::from_bytes(&b).iter().map(|&x| x.as_f64()).collect()
    };
    // the first launch compiles the kernel
    let t0 = std::time::Instant::now();
    k.launch(&client, &args, h.dtg, false, n, nk, nth);
    sync();
    let first = t0.elapsed().as_secs_f64();
    let gva = down(&d_va);
    let gust = down(&d_ust);
    let gdt = down(&d_dtdyn);
    // timing on a fresh copy of the spectra
    let d_va2 = up(&va);
    let args2 = SrceArgs { va: &d_va2, ..args };
    let t1 = std::time::Instant::now();
    k.launch(&client, &args2, h.dtg, false, n, nk, nth);
    sync();
    let second = t1.elapsed().as_secs_f64();
    let hs = |a: &dyn Fn(usize) -> f64, cgk: &[f32]| -> f64 {
        let mut e = 0.0;
        for ik in 0..nk {
            let s: f64 = (0..nth).map(|th| a(ik * nth + th)).sum();
            e += s * q.st.dden[ik] / cgk[ik] as f64;
        }
        4.0 * e.max(0.0).sqrt()
    };
    let (mut w_spec, mut w_spec_mean, mut c_spec, mut w_dhs, mut c_dhs, mut w_dt, mut w_ust) = (0f64, 0f64, 0f64, 0f64, 0f64, 0f64, 0f64);
    let mut worst = 0usize;
    let mut bad_dt = 0usize;
    // GQMDIA = 1: nodes by the weights of their first sub-step (DIA, blend, GQM) and blends with RAT < 0
    let mut regime = [0usize; 4];
    for (j, node) in h.nodes.iter().enumerate() {
        let g = |isp: usize| gva[((isp / nth) * n + j) * nth + isp % nth];
        let w = |isp: usize| node.srce.spec[isp] as f64;
        let inp = &node.inputs;
        let a: Vec<f64> = inp.spec.iter().map(|&x| x as f64).collect();
        let wnk: Vec<f64> = inp.wn.iter().map(|&x| x as f64).collect();
        let cgk: Vec<f64> = inp.cg.iter().map(|&x| x as f64).collect();
        let si = SrceIn {
            start: false,
            dtg: h.dtg as f64,
            depth: inp.v[0] as f64,
            u10: inp.v[3] as f64,
            u10dir: inp.v[4] as f64,
            ice: inp.v[7] as f64,
            d50: inp.v[10] as f64,
            psic: inp.v[11] as f64,
            coef: inp.v[8] as f64,
        };
        if let Some((hthr, wthr)) = q.gqmdia {
            let h0 = hs(&|i| a[i], &inp.cg);
            let (wd, wg) = hww3_wave::sources::snl_gqmdia_weights(h0 * h0 / 16.0, si.u10, hthr, wthr, q.gqmdia_bound);
            regime[if wg == 0.0 { 0 } else if wd == 0.0 { 2 } else { 1 }] += 1;
            regime[3] += (hww3_wave::sources::snl_gqmdia(h0 * h0 / 16.0, si.u10, hthr, wthr).1 < 0.0) as usize;
        }
        let mut cpu = a.clone();
        srce(&q, &si, &mut cpu, &wnk, &cgk, inp.v[5] as f64);
        let vmax = (0..nspec).map(w).fold(0f64, f64::max).max(1e-30);
        let cmax = cpu.iter().cloned().fold(0f64, f64::max).max(1e-30);
        let dw_ = (0..nspec).map(|i| (g(i) - w(i)).abs()).fold(0f64, f64::max) / vmax;
        let dc_ = (0..nspec).map(|i| (g(i) - cpu[i]).abs()).fold(0f64, f64::max) / cmax;
        if dw_ > w_spec {
            w_spec = dw_;
            worst = node.isea;
        }
        w_spec_mean += dw_ / n0 as f64;
        c_spec = c_spec.max(dc_);
        let hg = hs(&g, &inp.cg);
        w_dhs = w_dhs.max((hg - hs(&w, &inp.cg)).abs());
        c_dhs = c_dhs.max((hg - hs(&|i| cpu[i], &inp.cg)).abs());
        let rdt = (gdt[j] - node.srce.v[0] as f64).abs() / (node.srce.v[0] as f64).abs().max(1e-12);
        w_dt = w_dt.max(rdt);
        bad_dt += (rdt > 1e-3) as usize;
        w_ust = w_ust.max((gust[j] - node.srce.v[2] as f64).abs() / (node.srce.v[2] as f64).abs().max(1e-12));
    }
    println!(
        "GPU {} ({} units per cube), {} nodes ({} harness nodes x {}): first launch {:.3} s (with compilation), second {:.4} s",
        F::NAME,
        nu,
        n,
        n0,
        replicate,
        first,
        second
    );
    println!("  spectrum after the step, max |gpu - ww3| / max ww3 per node: max {w_spec:.3e} (ISEA {worst}), mean {w_spec_mean:.3e}; |dHs| max {w_dhs:.3e} m");
    println!("  spectrum after the step, max |gpu - cpu f64| / max cpu per node: max {c_spec:.3e}; |dHs| max {c_dhs:.3e} m");
    let steps = gdt.iter().map(|&x| h.dtg as f64 / x.max(1e-12)).sum::<f64>() / n as f64;
    println!("  {steps:.2} dynamic sub-steps per node on average");
    println!("  mean dynamic step against WW3: max relative difference {w_dt:.3e}, {bad_dt} nodes above 1e-3; u* max relative difference {w_ust:.3e}");
    if let Some((hthr, wthr)) = q.gqmdia {
        println!(
            "  GQMDIA = 1 (H_s {hthr} m, U10 {wthr} m/s), nodes by their first weights (H_s of the input spectrum): DIA {}, blend {} ({} with RAT < 0), GQM {}",
            regime[0], regime[1], regime[3], regime[2]
        );
        if q.gqmdia_bound {
            println!("  the weight of the GQM is bounded to [0, 1]: the nodes with RAT < 0 are among those of the DIA");
        }
    }
    Ok(())
}

/// `adj-src`: the CUDA C source terms of milestone M4 against the CubeCL
/// kernels on the harness nodes repeated `replicate` times (double
/// precision): the value kernel against [`hww3_wave::srce`], then the
/// dot-product tests of the adjoint kernel against the tangent kernel of
/// [`hww3_wave::srce_tl`] for each freeze mask of `masks` and each class of
/// directions (the spectrum, the wind speed and direction, `BETAMAX`,
/// `SDSC2`, `NLPROP`, `BJGAM` and, with `betau`, the coefficients of
/// `BETAMAX(U)`): `<adjoint(y), x>` against `<y, tangent(x)>` over all the
/// nodes and node by node.
#[cfg(all(feature = "cubecl", feature = "cuda-c"))]
fn adj_src(path: PathBuf, replicate: usize, betau: Option<(String, String)>, betadu: Option<(String, String)>, masks: &[u32], params: Option<PathBuf>) -> Result<()> {
    use burn::tensor::Device;
    use cubecl::prelude::CubeElement;
    use hww3_wave::adjoint::Lcg;
    use hww3_wave::cuda_adj::{SrceCuda, SrceHost, NPB};
    use hww3_wave::sources::{
        betadu_tables, betau_tables, hat_phi, tabu_tauhf2, BetaDu, BetaU, SrceTables, NPAR, P_BBETA, P_BT_N, P_BU_COEF, P_BU_NK, P_RO, P_SDBC2, P_SDSC2, P_SNLC1, P_TLFREEZE,
    };
    use hww3_wave::srce::{SourceKernel, SrceArgs};
    use hww3_wave::srce_tl::TangentArgs;
    let h = Harness::read(&path)?;
    let mut pp = path.clone().into_os_string();
    pp.push(".params");
    let p = Params::read(&params.unwrap_or_else(|| PathBuf::from(pp)))?;
    let q = SrcePar::new(&p)?;
    let (nk, nth) = (h.nk, h.nth);
    if (p.i1("NK")? as usize, p.i1("NTH")? as usize) != (nk, nth) {
        bail!("the parameters are on a spectral grid of NK = {}, NTH = {}, the harness on NK = {nk}, NTH = {nth}", p.i1("NK")?, p.i1("NTH")?);
    }
    let nspec = nk * nth;
    let n0 = h.nodes.len();
    // the tail-stress table in double precision at BETAMAX and its derivative
    // in BETAMAX, or the tables of BETAMAX(U)
    let stt = q.st.tables.as_ref().ok_or_else(|| anyhow::anyhow!("no stress tables (SINTABLE = 0)"))?;
    let (h1, d1, h2, d2) = tabu_tauhf2(&q.st, stt, q.st.sig[nk], q.st.bbeta);
    let shelter = q.st.ttauwshelter > 0.0;
    let mut t = SrceTables::new(&q)?;
    let mut dunit = if shelter { d2 } else { d1 };
    t.tauhf = if shelter { h2 } else { h1 };
    let bu = betau.as_ref().map(|(kn, g)| BetaU::parse(kn, g)).transpose()?;
    if let Some(b) = bu.as_ref() {
        betau_tables(&q, &mut t, b)?;
        dunit = vec![0.0; t.tauhf.len()];
    }
    let bd = betadu.as_ref().map(|(kn, g)| BetaDu::parse(kn, g)).transpose()?;
    if let Some(b) = bd.as_ref() {
        betadu_tables(&q, &mut t, b, bu.as_ref())?;
        dunit = vec![0.0; t.tauhf.len()];
    }
    let nbk = t.par[P_BU_NK] as usize;
    let nbd = bd.as_ref().map_or(0, |b| b.knots.len());
    let n = n0 * replicate;
    let mut va = vec![0f64; nspec * n];
    let mut wn = vec![0f64; (nk + 2) * n];
    let mut cg = vec![0f64; (nk + 2) * n];
    let (mut dw, mut u10, mut u10d, mut ice) = (vec![0f64; n], vec![0f64; n], vec![0f64; n], vec![0f64; n]);
    let (mut d50, mut psic) = (vec![0f64; n], vec![0f64; n]);
    for j in 0..n {
        let inp = &h.nodes[j % n0].inputs;
        for ik in 0..nk {
            for th in 0..nth {
                va[(ik * n + j) * nth + th] = inp.spec[ik * nth + th] as f64;
            }
            wn[(ik + 1) * n + j] = inp.wn[ik] as f64;
            cg[(ik + 1) * n + j] = inp.cg[ik] as f64;
        }
        dw[j] = inp.v[0] as f64;
        u10[j] = inp.v[3] as f64;
        u10d[j] = inp.v[4] as f64;
        ice[j] = inp.v[7] as f64;
        d50[j] = inp.v[10] as f64;
        psic[j] = inp.v[11] as f64;
    }
    // BETAMAX(dU/dt): a trend of the wind speed per node, from -2 to 2 m/s
    // per hour (beyond the end knots too)
    let mut rng = Lcg(777);
    let udot: Vec<f64> = (0..n).map(|_| 4.0 * rng.next() - 2.0).collect();
    let lnb: Vec<f64> = match bd.as_ref() {
        Some(b) => udot.iter().map(|&r| b.ln(r)).collect(),
        None => vec![0.0; n],
    };
    let nflag = vec![4u32; n];
    // CubeCL, f64
    let device = Device::cuda(0);
    let client = hww3_wave::burn_ext::client(&device)?;
    let k = SourceKernel::<f64>::new(&client, &t, 128);
    let up = |v: &[f64]| client.create_from_slice(f64::as_bytes(v));
    let (d_wn, d_cg, d_dw, d_u10, d_u10d, d_ice) = (up(&wn), up(&cg), up(&dw), up(&u10), up(&u10d), up(&ice));
    let (d_d50, d_psic, d_lnb) = (up(&d50), up(&psic), up(&lnb));
    let d_nflag = client.create_from_slice(u32::as_bytes(&nflag));
    let (d_ust, d_dtdyn) = (up(&vec![0.0; n]), up(&vec![0.0; n]));
    let d_va = up(&va);
    let args = SrceArgs {
        va: &d_va,
        wn: &d_wn,
        cg: &d_cg,
        dw: &d_dw,
        u10: &d_u10,
        u10d: &d_u10d,
        ice: &d_ice,
        d50: &d_d50,
        psic: &d_psic,
        lnb: &d_lnb,
        nflag: &d_nflag,
        ust: &d_ust,
        dtdyn: &d_dtdyn,
    };
    let sync = || futures_lite::future::block_on(client.sync()).expect("device sync");
    k.launch(&client, &args, h.dtg, false, n, nk, nth);
    sync();
    let d_va2 = up(&va);
    let args2 = SrceArgs { va: &d_va2, ..args };
    let t0 = std::time::Instant::now();
    k.launch(&client, &args2, h.dtg, false, n, nk, nth);
    sync();
    let tcube = t0.elapsed().as_secs_f64();
    let down = |hd: &cubecl::server::Handle| -> Vec<f64> { f64::from_bytes(&client.read_one(hd.clone()).expect("device read")).to_vec() };
    let (cva, cust, cdt) = (down(&d_va2), down(&d_ust), down(&d_dtdyn));
    // CUDA C
    let mut sc = SrceCuda::new(&t, nk, nth)?;
    sc.set_dtauhf(&dunit)?;
    let host = SrceHost { va: &va, wn: &wn, cg: &cg, dw: &dw, u10: &u10, u10d: &u10d, ice: &ice, d50: &d50, psic: &psic, lnb: &lnb, nflag: &nflag };
    let _ = sc.forward(&host, h.dtg as f64, n)?;
    let (gva, gust, gdt, tcu) = sc.forward(&host, h.dtg as f64, n)?;
    let mut worst = 0f64;
    let mut same = 0usize;
    for j in 0..n {
        let g = |isp: usize| gva[((isp / nth) * n + j) * nth + isp % nth];
        let c = |isp: usize| cva[((isp / nth) * n + j) * nth + isp % nth];
        let m = (0..nspec).map(c).fold(0f64, |a, b| a.max(b.abs())).max(1e-300);
        let d = (0..nspec).map(|i| (g(i) - c(i)).abs()).fold(0f64, f64::max) / m;
        worst = worst.max(d);
        same += (d == 0.0) as usize;
    }
    let du = gust.iter().zip(&cust).fold(0f64, |m, (a, b)| m.max((a - b).abs() / b.abs().max(1e-300)));
    let ddt = gdt.iter().zip(&cdt).fold(0f64, |m, (a, b)| m.max((a - b).abs() / b.abs().max(1e-300)));
    println!(
        "CUDA C source terms ({} registers, {} B of local memory per thread, {} B of shared memory per node, {} nodes resident per multiprocessor) against CubeCL, f64, {n} nodes ({}): spectra max {worst:.3e} relative to the node's largest ({same} nodes identical to the bit), u* {du:.3e}, mean dynamic step {ddt:.3e}; {tcu:.4} s against {tcube:.4} s",
        sc.regs_fwd,
        sc.local_fwd,
        sc.smem_fwd,
        sc.occ_fwd,
        if t.par[P_RO] != 0.0 { "SDSBCHOICE 3" } else { "SDSBCHOICE 1" }
    );
    // the directions and the cotangent of the output
    let mut rng = Lcg(12345);
    let mut sym = || 2.0 * rng.next() - 1.0;
    let dva: Vec<f64> = va.iter().map(|x| x * sym()).collect();
    let du_dir: Vec<f64> = u10.iter().map(|u| u * sym()).collect();
    let dd_dir: Vec<f64> = (0..n).map(|_| sym()).collect();
    let bu_dir: Vec<f64> = (0..nbk).map(|_| sym()).collect();
    let bd_dir: Vec<f64> = (0..nbd).map(|_| sym()).collect();
    let mut ybar = vec![0f64; nspec * n];
    for j in 0..n {
        let m = (0..nspec).map(|is| gva[((is / nth) * n + j) * nth + is % nth].abs()).fold(0f64, f64::max).max(1e-30);
        for is in 0..nspec {
            ybar[((is / nth) * n + j) * nth + is % nth] = sym() / m;
        }
    }
    let mut classes = vec!["spectrum", "wind", "direction", "BETAMAX", "SDSC2", "NLPROP", "BJGAM"];
    if nbk > 0 {
        classes.push("BETAU");
    }
    if nbd > 0 {
        classes.push("BETADU");
    }
    let zeros = vec![0f64; n];
    println!(
        "adjoint against tangent, {n} nodes ({nbk} coefficients of BETAMAX(U), {nbd} of BETAMAX(dU/dt)), per freeze mask (1 SLN1, 2 SIN4, 4 SNL1, 8 SDS4, 16 SBT4, 32 u* z0, 64 denominators, 128 SDB1):"
    );
    println!(
        "{:>5} {:<9} {:>13} {:>13} {:>10} {:>10} {:>10} {:>10} {:>6} {:>7}",
        "mask", "direction", "<adj(y),x>", "<y,tl(x)>", "rel", "node med", "node p99", "node max", ">1e-8", "worst"
    );
    let at = |v: &[f64], j: usize, is: usize| v[((is / nth) * n + j) * nth + is % nth];
    for &mask in masks {
        let mut tb = t.clone();
        tb.par[P_TLFREEZE] = mask as f64;
        sc.set_par(&tb.par)?;
        let bar = sc.adjoint(&host, h.dtg as f64, n, &ybar)?;
        let kt = SourceKernel::<f64>::new(&client, &tb, 128);
        for name in &classes {
            let mut dpar = vec![0f64; NPAR];
            let mut dtab = vec![0f64; tb.tauhf.len()];
            let (mut dv, mut du, mut dd, mut dl) = (vec![0f64; nspec * n], zeros.clone(), zeros.clone(), zeros.clone());
            match *name {
                "spectrum" => dv.copy_from_slice(&dva),
                "wind" => du.copy_from_slice(&du_dir),
                "direction" => dd.copy_from_slice(&dd_dir),
                "BETAMAX" => {
                    dpar[P_BBETA] = tb.par[P_BBETA];
                    if tb.par[P_BT_N] <= 1.0 {
                        dtab = dunit.iter().map(|x| x * tb.par[P_BBETA]).collect();
                    }
                }
                "SDSC2" => dpar[P_SDSC2] = tb.par[P_SDSC2],
                "NLPROP" => dpar[P_SNLC1] = tb.par[P_SNLC1],
                "BJGAM" => dpar[P_SDBC2] = tb.par[P_SDBC2],
                "BETADU" => {
                    // the tangent of ln BETAMAX of each node
                    let b = bd.as_ref().expect("BETAMAX(dU/dt)");
                    for j in 0..n {
                        dl[j] = bd_dir.iter().enumerate().map(|(kk, r)| r * hat_phi(&b.knots, udot[j], kk)).sum();
                    }
                }
                _ => {
                    for (kk, r) in bu_dir.iter().enumerate() {
                        dpar[P_BU_COEF + kk] = *r;
                    }
                }
            }
            let (d_va3, d_vad, d_du, d_dud, d_dpar, d_dtab) = (up(&va), up(&dv), up(&du), up(&dd), up(&dpar), up(&dtab));
            let d_dl = up(&dl);
            let (d_ust3, d_dt3) = (up(&zeros), up(&zeros));
            let args3 = SrceArgs { va: &d_va3, ust: &d_ust3, dtdyn: &d_dt3, ..args };
            let targs = TangentArgs { vad: &d_vad, du10: &d_du, du10d: &d_dud, dlnb: &d_dl, dpar: &d_dpar, dtauhf: &d_dtab };
            kt.launch_tl(&client, &args3, &targs, h.dtg, n, nk, nth);
            sync();
            let tl = down(&d_vad);
            let lhs: Vec<f64> = (0..n)
                .map(|j| {
                    let pb = &bar.par[j * NPB..(j + 1) * NPB];
                    match *name {
                        "spectrum" => (0..nspec).map(|is| at(&bar.va, j, is) * at(&dv, j, is)).sum::<f64>(),
                        "wind" => bar.u10[j] * du[j],
                        "direction" => bar.u10d[j] * dd[j],
                        "BETAMAX" => pb[0] * dpar[P_BBETA],
                        "SDSC2" => pb[1] * dpar[P_SDSC2],
                        "NLPROP" => pb[2] * dpar[P_SNLC1],
                        "BJGAM" => pb[3] * dpar[P_SDBC2],
                        "BETADU" => pb[0] * tb.par[P_BBETA] * dl[j],
                        _ => (0..nbk).map(|kk| pb[4 + kk] * dpar[P_BU_COEF + kk]).sum::<f64>(),
                    }
                })
                .collect();
            let rhs: Vec<f64> = (0..n).map(|j| (0..nspec).map(|is| at(&ybar, j, is) * at(&tl, j, is)).sum::<f64>()).collect();
            let scale = lhs.iter().chain(rhs.iter()).fold(0f64, |m, v| m.max(v.abs()));
            let (mut sl, mut sr) = (0f64, 0f64);
            let mut errs = vec![];
            let mut big = 0usize;
            let mut wst = (0f64, 0usize);
            for j in 0..n {
                sl += lhs[j];
                sr += rhs[j];
                let m = lhs[j].abs().max(rhs[j].abs());
                if m > 1e-12 * scale && m > 0.0 {
                    let e = (lhs[j] - rhs[j]).abs() / m;
                    errs.push(e);
                    big += (e > 1e-8) as usize;
                    if e > wst.0 {
                        wst = (e, j % n0);
                    }
                }
            }
            errs.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let pc = |f: f64| if errs.is_empty() { f64::NAN } else { errs[((errs.len() - 1) as f64 * f).round() as usize] };
            println!(
                "{mask:>5} {name:<9} {sl:>13.6e} {sr:>13.6e} {:>10.2e} {:>10.2e} {:>10.2e} {:>10.2e} {big:>6} {:>7}",
                (sl - sr).abs() / sr.abs().max(1e-300),
                pc(0.5),
                pc(0.99),
                pc(1.0),
                wst.1
            );
        }
        let ns = bar.nsub.iter().map(|&x| x as f64).sum::<f64>() / n as f64;
        println!(
            "      adjoint kernel {} registers, {} B of local memory per thread, {} B of shared memory per node, {} nodes resident per multiprocessor; value pass with the tape {:.4} s, adjoint {:.4} s ({:.2} times the value kernel); {ns:.2} sub-steps per node, tape {:.1} MB",
            sc.regs_adj,
            sc.local_adj,
            sc.smem_adj,
            sc.occ_adj,
            bar.secs_fwd,
            bar.secs_adj,
            bar.secs_adj / tcu,
            bar.tape_bytes as f64 / 1e6
        );
    }
    Ok(())
}

/// `adj-dia`: the DIA prototypes of milestone M4 (see the header).
#[cfg(feature = "cubecl")]
fn adj_dia(path: PathBuf, nu: usize, replicate: usize, rb: usize, reps: usize, only: &str, unit_dn: bool) -> Result<()> {
    use burn::tensor::Device;
    use hww3_wave::sources::SrceTables;
    use hww3_wave::srce::SourceKernel;
    let h = Harness::read(&path)?;
    let mut pp = path.clone().into_os_string();
    pp.push(".params");
    let p = Params::read(&PathBuf::from(pp))?;
    let q = SrcePar::new(&p)?;
    let (nk, nth) = (h.nk, h.nth);
    let nspec = nk * nth;
    let n0 = h.nodes.len();
    let t = SrceTables::new(&q)?;
    let n = n0 * replicate;
    let mut va = vec![0f64; nspec * n];
    let mut cg = vec![0f64; nk * n];
    let mut kdm = vec![0f64; n];
    for j in 0..n {
        let inp = &h.nodes[j % n0].inputs;
        let (mut e, mut ek) = (0f64, 0f64);
        for ik in 0..nk {
            let mut eb = 0f64;
            for th in 0..nth {
                let v = inp.spec[ik * nth + th] as f64;
                va[j * nspec + ik * nth + th] = v;
                eb += v;
            }
            cg[j * nk + ik] = inp.cg[ik] as f64;
            e += eb;
            ek += eb * inp.wn[ik] as f64;
        }
        // k_mean depth from the energy-weighted wavenumber (for the test)
        kdm[j] = if e > 0.0 { ek / e * inp.v[0] as f64 } else { 1.0 };
    }
    let device = Device::cuda(0);
    let client = hww3_wave::burn_ext::client(&device)?;
    let mut k = SourceKernel::<f64>::new(&client, &t, nu);
    k.unit_dn = unit_dn;
    let mut out = serde_json::json!({});
    let (rep, refs) = hww3_wave::adjoint::dia_check(&client, &k, &t, &va, &cg, &kdm, n, nk, nth, reps)?;
    out["cubecl"] = rep;
    if only != "cubecl" && rb > 0 {
        let nb = n0 * rb.min(replicate);
        out["burn"] = hww3_wave::burn_m4::dia_burn(&t, &va, &cg, &kdm, nb, nk, nth, &refs, reps)?;
    }
    println!("{}", serde_json::to_string(&out)?);
    Ok(())
}

/// The tangent kernel `hww3_wave::srce_tl` on the harness nodes against
/// central differences of the GPU source kernel, both in double precision,
/// for six directions: a random relative change of the spectrum, a relative
/// change of the wind speed and of `BETAMAX` (with the tail-stress table of
/// `TABU_TAUHF2` recomputed here), `SDSC2`, `NLPROP` and `BJGAM`. The
/// differences are taken with relative steps `h` and `h / 10`; a node where
/// they differ by more than `1e-6` of the largest derivative is counted as
/// not smooth (a discrete choice of the integration or a cell edge of an
/// interpolation table is crossed within the step) and the tangent is
/// checked against the step `h / 10` elsewhere. Derivatives below `1e-9` of
/// the largest spectral density of the node are below what the differences
/// resolve and count as zero.
#[cfg(feature = "cubecl")]
fn check_tl(path: PathBuf, nu: usize, h1: f64, nlcut: f64, nlnode: bool, unit_dn: bool, params: Option<PathBuf>) -> Result<()> {
    use burn::tensor::Device;
    use cubecl::prelude::CubeElement;
    use hww3_wave::sources::{par_index, tabu_tauhf2, SrceTables, NPAR, P_BBETA};
    use hww3_wave::srce::{SourceKernel, SrceArgs};
    use hww3_wave::srce_tl::TangentArgs;
    let h = Harness::read(&path)?;
    let mut pp = path.clone().into_os_string();
    pp.push(".params");
    let p = Params::read(&params.unwrap_or_else(|| PathBuf::from(pp)))?;
    let q = SrcePar::new(&p)?;
    let (nk, nth) = (h.nk, h.nth);
    if (p.i1("NK")? as usize, p.i1("NTH")? as usize) != (nk, nth) {
        bail!("the parameters are on a spectral grid of NK = {}, NTH = {}, the harness on NK = {nk}, NTH = {nth}", p.i1("NK")?, p.i1("NTH")?);
    }
    let nspec = nk * nth;
    let n = h.nodes.len();
    let st = q.st.tables.as_ref().ok_or_else(|| anyhow::anyhow!("no stress tables (SINTABLE = 0)"))?;
    let shelter = q.st.ttauwshelter > 0.0;
    let bb = q.st.bbeta;
    let table = |b: f64| {
        let (t1, d1, t2, d2) = tabu_tauhf2(&q.st, st, q.st.sig[nk], b);
        if shelter {
            (t2, d2)
        } else {
            (t1, d1)
        }
    };
    let t0 = std::time::Instant::now();
    let (tauhf0, dtauhf0) = table(bb);
    let mut base = SrceTables::new(&q)?;
    base.tauhf = tauhf0;
    // the stiff interactions of the tangent (tangent kernel only)
    base.par[hww3_wave::sources::P_TLNLCUT] = nlcut;
    base.par[hww3_wave::sources::P_TLNLNODE] = if nlnode { 1.0 } else { 0.0 };
    println!(
        "harness {}: {} nodes, NK {nk}, NTH {nth}; tail-stress table in f64 for BETAMAX {bb} in {:.1} s",
        path.display(),
        n,
        t0.elapsed().as_secs_f64()
    );
    let device = Device::cuda(0);
    let client = hww3_wave::burn_ext::client(&device)?;
    let mut va = vec![0f64; nspec * n];
    let mut wn = vec![0f64; (nk + 2) * n];
    let mut cg = vec![0f64; (nk + 2) * n];
    let (mut dw, mut u10, mut u10d, mut ice) = (vec![0f64; n], vec![0f64; n], vec![0f64; n], vec![0f64; n]);
    let (mut d50, mut psic) = (vec![0f64; n], vec![0f64; n]);
    for (j, node) in h.nodes.iter().enumerate() {
        let inp = &node.inputs;
        for ik in 0..nk {
            for th in 0..nth {
                va[(ik * n + j) * nth + th] = inp.spec[ik * nth + th] as f64;
            }
            wn[(ik + 1) * n + j] = inp.wn[ik] as f64;
            cg[(ik + 1) * n + j] = inp.cg[ik] as f64;
        }
        dw[j] = inp.v[0] as f64;
        u10[j] = inp.v[3] as f64;
        u10d[j] = inp.v[4] as f64;
        ice[j] = inp.v[7] as f64;
        d50[j] = inp.v[10] as f64;
        psic[j] = inp.v[11] as f64;
    }
    let up = |v: &[f64]| client.create_from_slice(f64::as_bytes(v));
    let sync = || futures_lite::future::block_on(client.sync()).expect("device sync");
    let down = |hd: &cubecl::server::Handle| -> Vec<f64> { f64::from_bytes(&client.read_one(hd.clone()).expect("device read")).to_vec() };
    let (d_wn, d_cg, d_dw, d_u10d, d_ice, d_d50, d_psic) = (up(&wn), up(&cg), up(&dw), up(&u10d), up(&ice), up(&d50), up(&psic));
    let d_lnb = up(&vec![0.0; n]);
    let d_nflag = client.create_from_slice(u32::as_bytes(&vec![4u32; n]));
    let zeros = vec![0f64; n];
    // one step of the value kernel with tables `tb`, spectra `v`, wind speeds `u`
    let run = |tb: &SrceTables, v: &[f64], u: &[f64]| -> (Vec<f64>, f64) {
        let mut k = SourceKernel::<f64>::new(&client, tb, nu);
        k.unit_dn = unit_dn;
        let (d_va, d_u10, d_ust, d_dt) = (up(v), up(u), up(&zeros), up(&zeros));
        let args = SrceArgs {
            va: &d_va,
            wn: &d_wn,
            cg: &d_cg,
            dw: &d_dw,
            u10: &d_u10,
            u10d: &d_u10d,
            ice: &d_ice,
            d50: &d_d50,
            psic: &d_psic,
            lnb: &d_lnb,
            nflag: &d_nflag,
            ust: &d_ust,
            dtdyn: &d_dt,
        };
        sync();
        let t = std::time::Instant::now();
        k.launch(&client, &args, h.dtg, false, n, nk, nth);
        sync();
        let s = t.elapsed().as_secs_f64();
        (down(&d_va), s)
    };
    // the first launch compiles the kernel
    let (v_first, _) = run(&base, &va, &u10);
    let (v_base, t_val) = run(&base, &va, &u10);
    if v_first != v_base {
        println!("  two launches of the value kernel differ");
    }
    let rnd: Vec<f64> = (0..nspec * n).map(|i| ((i * 7919 + 13) % 2001) as f64 / 1000.0 - 1.0).collect();
    let dva: Vec<f64> = va.iter().zip(&rnd).map(|(a, r)| a * r).collect();
    let at = |v: &[f64], j: usize, isp: usize| v[((isp / nth) * n + j) * nth + isp % nth];
    let energy = |v: &[f64], j: usize| -> f64 {
        let cgk = &h.nodes[j].inputs.cg;
        (0..nk).map(|ik| (0..nth).map(|th| at(v, j, ik * nth + th)).sum::<f64>() * q.st.dden[ik] / cgk[ik] as f64).sum()
    };
    let pct = |v: &mut Vec<f64>, p: f64| -> f64 {
        if v.is_empty() {
            return f64::NAN;
        }
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[((v.len() - 1) as f64 * p).round() as usize]
    };
    println!("value kernel {:.4} s per launch; relative steps h = {h1:e} and {:e}", t_val, h1 / 10.0);
    println!(
        "{:<9} {:>9} {:>9} {:>7} {:>10} {:>10} {:>10} {:>6} {:>10} {:>10} {:>10}",
        "direction", "value", "sensitive", "smooth", "tl median", "tl p99", "tl max", ">1e-4", "dE median", "dE max", "rough med"
    );
    for name in ["spectrum", "wind", "BETAMAX", "SDSC2", "NLPROP", "BJGAM"] {
        let pert = |s: f64| -> Vec<f64> {
            let mut tb = base.clone();
            let mut v = va.clone();
            let mut u = u10.clone();
            match name {
                "spectrum" => v.iter_mut().zip(&dva).for_each(|(x, d)| *x += s * d),
                "wind" => u.iter_mut().for_each(|x| *x *= 1.0 + s),
                "BETAMAX" => {
                    tb.par[P_BBETA] = bb * (1.0 + s);
                    tb.tauhf = table(bb * (1.0 + s)).0;
                }
                _ => {
                    let i = par_index(name).unwrap();
                    tb.par[i] *= 1.0 + s;
                }
            }
            run(&tb, &v, &u).0
        };
        let fd = |hh: f64| -> Vec<f64> {
            let (p, m) = (pert(hh), pert(-hh));
            p.iter().zip(&m).map(|(a, b)| (a - b) / (2.0 * hh)).collect()
        };
        let (fd1, fd2) = (fd(h1), fd(h1 / 10.0));
        let mut dpar = vec![0f64; NPAR];
        let mut dtab = vec![0f64; base.tauhf.len()];
        let mut du = vec![0f64; n];
        let mut dv = vec![0f64; nspec * n];
        match name {
            "spectrum" => dv.copy_from_slice(&dva),
            "wind" => du.copy_from_slice(&u10),
            "BETAMAX" => {
                dpar[P_BBETA] = bb;
                dtab = dtauhf0.iter().map(|x| x * bb).collect();
            }
            _ => {
                let i = par_index(name)?;
                dpar[i] = base.par[i];
            }
        }
        let k = SourceKernel::<f64>::new(&client, &base, nu);
        let (d_va, d_vad, d_u10, d_ust, d_dt) = (up(&va), up(&dv), up(&u10), up(&zeros), up(&zeros));
        let (d_du, d_dud, d_dpar, d_dtab) = (up(&du), up(&zeros), up(&dpar), up(&dtab));
        let args = SrceArgs {
            va: &d_va,
            wn: &d_wn,
            cg: &d_cg,
            dw: &d_dw,
            u10: &d_u10,
            u10d: &d_u10d,
            ice: &d_ice,
            d50: &d_d50,
            psic: &d_psic,
            lnb: &d_lnb,
            nflag: &d_nflag,
            ust: &d_ust,
            dtdyn: &d_dt,
        };
        let targs = TangentArgs { vad: &d_vad, du10: &d_du, du10d: &d_dud, dlnb: &d_lnb, dpar: &d_dpar, dtauhf: &d_dtab };
        sync();
        let t = std::time::Instant::now();
        k.launch_tl(&client, &args, &targs, h.dtg, n, nk, nth);
        sync();
        let t_tl = t.elapsed().as_secs_f64();
        let (val, tl) = (down(&d_va), down(&d_vad));
        let (mut vdiff, mut nsens) = (0f64, 0usize);
        let (mut e_s, mut e_r, mut e_de) = (vec![], vec![], vec![]);
        let mut worst = (0f64, 0usize);
        for j in 0..n {
            let vmax = (0..nspec).map(|i| at(&v_base, j, i).abs()).fold(0f64, f64::max).max(1e-300);
            vdiff = vdiff.max((0..nspec).map(|i| (at(&val, j, i) - at(&v_base, j, i)).abs()).fold(0f64, f64::max) / vmax);
            let fmax = (0..nspec).map(|i| at(&fd2, j, i).abs()).fold(0f64, f64::max);
            let tmax = (0..nspec).map(|i| at(&tl, j, i).abs()).fold(0f64, f64::max);
            if fmax < 1e-9 * vmax && tmax < 1e-9 * vmax {
                continue;
            }
            nsens += 1;
            let fm = fmax.max(1e-9 * vmax);
            let e = (0..nspec).map(|i| (at(&tl, j, i) - at(&fd2, j, i)).abs()).fold(0f64, f64::max) / fm;
            let rough = (0..nspec).map(|i| (at(&fd1, j, i) - at(&fd2, j, i)).abs()).fold(0f64, f64::max) / fm;
            if rough <= 1e-6 {
                e_s.push(e);
                if e > worst.0 {
                    worst = (e, h.nodes[j].isea);
                }
                // relative to the energy norm of the derivative (no cancellation)
                let (a, b) = (energy(&tl, j), energy(&fd2, j));
                let fa: Vec<f64> = fd2.iter().map(|x| x.abs()).collect();
                e_de.push((a - b).abs() / energy(&fa, j).max(1e-300));
            } else {
                e_r.push(e);
            }
        }
        let above = e_s.iter().filter(|&&e| e > 1e-4).count();
        println!(
            "{:<9} {:>9.1e} {:>9} {:>7} {:>10.2e} {:>10.2e} {:>10.2e} {:>6} {:>10.2e} {:>10.2e} {:>10.2e}",
            name,
            vdiff,
            nsens,
            e_s.len(),
            pct(&mut e_s.clone(), 0.5),
            pct(&mut e_s.clone(), 0.99),
            worst.0,
            above,
            pct(&mut e_de.clone(), 0.5),
            pct(&mut e_de, 1.0),
            pct(&mut e_r, 0.5)
        );
        println!("          worst smooth node ISEA {}; tangent kernel {:.4} s ({:.2} times the value kernel)", worst.1, t_tl, t_tl / t_val);
    }
    Ok(())
}

/// The stress tables of `INSIN4` computed here in double precision
/// (`TABU_STRESS`, `TABU_TAUHF`, `TABU_TAUHF2`) against those that WW3 wrote
/// in each parameter file, at the `BETAMAX` of that file, with the time to
/// build them; with four or more files, the derivative of `TAUHFT` and
/// `TAUHFT2` with respect to `BETAMAX` against the central differences of
/// the WW3 tables of the 2nd and 3rd files, then of the 4th and 5th.
fn tables(files: &[PathBuf]) -> Result<()> {
    use hww3_wave::sources::{tabu_stress, tabu_tauhf2};
    let rel = |x: &[f64], y: &[f64]| -> f64 {
        let m = y.iter().fold(0f64, |m, v| m.max(v.abs())).max(1e-300);
        x.iter().zip(y).fold(0f64, |e, (a, b)| e.max((a - b).abs())) / m
    };
    let mut qs = vec![];
    for f in files {
        let q = SrcePar::new(&Params::read(f)?)?;
        let t = q.st.tables.as_ref().ok_or_else(|| anyhow::anyhow!("{}: no stress tables (SINTABLE = 0)", f.display()))?;
        let t0 = std::time::Instant::now();
        let taut = tabu_stress(&q.st, t);
        let t1 = t0.elapsed().as_secs_f64();
        let (h1, dh1, h2, dh2) = tabu_tauhf2(&q.st, t, q.st.sig[q.st.nk], q.st.bbeta);
        let t2 = t0.elapsed().as_secs_f64() - t1;
        println!(
            "{} (BETAMAX {}): TAUT {:.3e}, TAUHFT {:.3e}, TAUHFT2 {:.3e} (max |diff| / max against WW3); TABU_STRESS {:.3} s, TABU_TAUHF and TABU_TAUHF2 with their derivative {:.2} s",
            f.display(),
            q.st.bbeta,
            rel(&taut, &t.taut),
            rel(&h1, &t.tauhft),
            rel(&h2, &t.tauhft2),
            t1,
            t2
        );
        if std::env::var("TAUT_WORST").is_ok() {
            // the same iterations in double precision: the cells with the largest
            // differences from WW3, relative to the largest value
            let taut = tabu_stress_f64(&q.st, t);
            let n1 = t.itaumax + 1;
            let m = t.taut.iter().fold(0f64, |m, v| m.max(v.abs()));
            let mut d: Vec<(f64, usize)> = taut.iter().zip(&t.taut).enumerate().map(|(k, (a, b))| ((a - b).abs() / m, k)).collect();
            d.sort_by(|x, y| y.0.partial_cmp(&x.0).unwrap());
            for &(e, k) in d.iter().take(8) {
                println!("    TAUT({}, {}): ours {:.7e}, WW3 {:.7e}, {:.2e}", k % n1, k / n1, taut[k], t.taut[k], e);
            }
            let big = d.iter().filter(|x| x.0 > 1e-5).count();
            println!("    {big} of {} cells above 1e-5", d.len());

        }
        qs.push((q, dh1, dh2));
    }
    for k in [1usize, 3] {
        if qs.len() < k + 2 {
            break;
        }
        let (qp, qm) = (&qs[k].0, &qs[k + 1].0);
        let (tp, tm) = (qp.st.tables.as_ref().unwrap(), qm.st.tables.as_ref().unwrap());
        let db = qp.st.bbeta - qm.st.bbeta;
        let fd1: Vec<f64> = tp.tauhft.iter().zip(&tm.tauhft).map(|(a, b)| (a - b) / db).collect();
        let fd2: Vec<f64> = tp.tauhft2.iter().zip(&tm.tauhft2).map(|(a, b)| (a - b) / db).collect();
        println!(
            "  d/dBETAMAX at {} against the central difference of the WW3 tables (BETAMAX {} and {}): TAUHFT {:.3e}, TAUHFT2 {:.3e}",
            qs[0].0.st.bbeta,
            qp.st.bbeta,
            qm.st.bbeta,
            rel(&qs[0].1, &fd1),
            rel(&qs[0].2, &fd2)
        );
    }
    Ok(())
}

/// `TABU_STRESS` in double precision (diagnostic of [`tables`]: WW3 iterates
/// in single precision, see `hww3_wave::sources::tabu_stress`).
fn tabu_stress_f64(p: &hww3_wave::sources::St4, t: &hww3_wave::sources::StressTables) -> Vec<f64> {
    let (ni, nj) = (t.itaumax, t.jumax);
    let (xm, eps1) = (0.5, 0.00001);
    let wcd = 0.0012875f64.sqrt();
    let mut out = vec![0f64; (ni + 1) * (nj + 1)];
    for j in 1..=nj {
        let utop = j as f64 * t.delu;
        for i in 0..=ni {
            let ztauw = (i as f64 * t.deltauw).powi(2);
            let mut tauold = (utop * wcd).powi(2).max(ztauw + eps1);
            for _ in 0..10 {
                let x = ztauw / tauold;
                let mut ust = tauold.sqrt();
                let mut zz00 = p.aalpha * tauold / p.grav;
                if p.zz0max != 0.0 {
                    zz00 = zz00.min(p.zz0max);
                }
                let zz0 = zz00 / (1.0 - x).powf(xm);
                let l = (p.zzwnd / zz0).ln();
                let f = ust - p.kappa * utop / l;
                let delf = 1.0 - p.kappa * utop / (l * l) * 2.0 / ust * (1.0 - (xm + 1.0) * x) / (1.0 - x);
                ust -= f / delf;
                tauold = (ust * ust).max(ztauw + eps1);
            }
            out[i + j * (ni + 1)] = tauold.sqrt();
        }
    }
    out
}

/// A parameter file for other values of the calibrated parameters: `BASE`
/// with `BETAMAX` set to `betamax` and its stress tables (`TAUT`, `TAUHFT`,
/// `TAUHFT2`) computed here, and `SDSC2`, `NLPROP`, `BJGAM` multiplied by the
/// factors of `scale`; everything else is copied. No other entry of the
/// file depends on these parameters (`INSIN4`, `INSDS4`, `INSNL1`). With
/// `gqm`, the GQM of the `&SNL1` of that namelist file in place of the DIA
/// (`IQTPE` and the `GQ*` records); with `bound`, whether `GQMDIA = 1`
/// bounds the weight of the GQM (`GQMDIA_BOUND`); with `tauwbug`, that `TAUWBUG`
/// (`SINTAILPAR(4)`).
fn params(base: PathBuf, out: PathBuf, betamax: Option<f64>, scale: &[(String, f64)], gqm: Option<PathBuf>, bound: Option<bool>, tauwbug: Option<f64>) -> Result<()> {
    use hww3_wave::sources::rebuild_stress_tables;
    let mut p = Params::read(&base)?;
    if let Some(n) = gqm {
        // the GQM of the &SNL1 of n (GQMDIA, else IQTYPE, taken as -2 when absent)
        let mut nml = hww3_wave::ww3grid::Namelists::read(&n)?;
        if nml.s("SNL1", "GQMDIA").is_none() && nml.s("SNL1", "IQTYPE").is_none() {
            nml.groups.entry("SNL1".into()).or_default().insert("IQTYPE".into(), "-2".into());
        }
        let Some((iq, gqmdia)) = hww3_wave::ww3grid::snl_choice(&nml)? else {
            bail!("{}: &SNL1 selects the DIA", n.display());
        };
        let gp = hww3_wave::ww3grid::gqm_params(&nml)?;
        println!("GQM (IQTPE {iq}, GQMDIA {gqmdia:?}): {gp:?}");
        hww3_wave::ww3grid::put_gqm(&mut p, iq, &gp);
        if let Some(d) = gqmdia {
            hww3_wave::ww3grid::put_gqmdia(&mut p, d);
        }
    }
    if let Some(b) = bound {
        let Some((hs, wnd)) = hww3_wave::sources::gqmdia_thresholds(&p)? else {
            bail!("--gqmdia-bound needs GQMDIA = 1");
        };
        println!("GQMDIA_BOUND: {} -> {b}", hww3_wave::sources::gqmdia_bound(&p)?);
        hww3_wave::ww3grid::put_gqmdia(&mut p, (1, hs, wnd, b));
    }
    if let Some(tb) = tauwbug {
        let mut v: Vec<f64> = p.r("SINTAILPAR")?.iter().map(|&x| x as f64).collect();
        println!("TAUWBUG (SINTAILPAR(4)): {} -> {tb}", v[3]);
        v[3] = tb;
        p.set_real("SINTAILPAR", &v)?;
    }
    let mut q = SrcePar::new(&p)?;
    if let Some(b) = betamax {
        let t0 = std::time::Instant::now();
        q.st.bbeta = b;
        rebuild_stress_tables(&mut q.st)?;
        let t = q.st.tables.as_ref().unwrap();
        p.set_real("BBETA", &[b])?;
        p.set_real("TAUT", &t.taut)?;
        p.set_real("TAUHFT", &t.tauhft)?;
        if p.has("TAUHFT2") {
            p.set_real("TAUHFT2", &t.tauhft2)?;
        }
        println!("BETAMAX {b}: stress tables in {:.2} s", t0.elapsed().as_secs_f64());
    }
    for (name, f) in scale {
        let (rec, idx) = match name.as_str() {
            "SDSC2" => ("SSDSC", 1usize),
            "NLPROP" => ("SNLC1", 0),
            "BJGAM" => ("SDBC2", 0),
            _ => bail!("{name}: the factors are for SDSC2, NLPROP and BJGAM (BETAMAX takes --betamax)"),
        };
        let mut v: Vec<f64> = p.r(rec)?.iter().map(|&x| x as f64).collect();
        println!("{name} ({rec}[{idx}]): {} -> {}", v[idx], v[idx] * f);
        v[idx] *= f;
        p.set_real(rec, &v)?;
    }
    p.write(&out)?;
    // the file reads back with the new values
    let q2 = SrcePar::new(&Params::read(&out)?)?;
    println!("{}: BETAMAX {}, SDSC2 {}, NLPROP {}, BJGAM {}", out.display(), q2.st.bbeta, q2.st.ssdsc[1], q2.dia.snlc1, q2.st.sdbc2);
    Ok(())
}

/// The parameter file of the source terms built in Rust from the grid and
/// the namelists (`hww3_wave::ww3grid`), compared record by record with a
/// parameter file of the harness when `check` is given.
/// Reader of the little-endian stream files of the Fortran harnesses.
struct Stream {
    b: Vec<u8>,
    o: usize,
}

impl Stream {
    fn take(&mut self, n: usize) -> Result<&[u8]> {
        if self.o + n > self.b.len() {
            anyhow::bail!("file ends at byte {} of {} wanted", self.b.len(), self.o + n);
        }
        self.o += n;
        Ok(&self.b[self.o - n..self.o])
    }
    fn i(&mut self, n: usize) -> Result<Vec<i32>> {
        Ok(self.take(4 * n)?.chunks(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect())
    }
    fn r(&mut self, n: usize) -> Result<Vec<f32>> {
        Ok(self.take(4 * n)?.chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
    }
    fn d(&mut self, n: usize) -> Result<Vec<f64>> {
        Ok(self.take(8 * n)?.chunks(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect())
    }
}

/// `check-gqm`: the GQM of [`hww3_wave::gqm`] against the output of
/// `harness/gqm_harness.F90` (the tables of `INSNLGQM`, then `W3SNLGQM` on
/// its spectra): integer tables equal, real tables and the source and
/// diagonal to round-off relative to their largest value.
fn check_gqm(path: PathBuf) -> Result<()> {
    use hww3_wave::gqm::{GqmParams, GqmTables};
    let mut f = Stream { b: std::fs::read(&path)?, o: 0 };
    if f.take(8)? != b"HWW3GQM1" {
        anyhow::bail!("{}: not a GQM harness file", path.display());
    }
    let h = f.i(9)?;
    let (nk, nth, nsp, nf1, nt1, nq, nconf, nconfm, dimbuf) =
        (h[0] as usize, h[1] as usize, h[2] as usize, h[3] as usize, h[4] as usize, h[5] as usize, h[6] as usize, h[7] as usize, h[8] as usize);
    let r = f.r(10)?;
    let par = GqmParams { nf1, nt1, nq_om2: nq, thrsat: r[2], thrcou: r[3], amp: [r[4], r[5], r[6], r[7]], nltail: r[8] };
    let dth = r[9] as f64;
    let t = GqmTables::new(&par, nk, nth, r[0], r[1])?;
    println!("GQM NK {nk} NTH {nth} FR1 {} XFR {} {par:?}", r[0], r[1]);
    println!("NCONF WW3 {nconf} of {nconfm}, hww3-wave {} of {}", t.nconf(), t.nconfm);
    let mut bad = 0;
    let mut ints = |name: &str, a: &[i32], b: &[i32]| {
        let n = a.iter().zip(b).filter(|(x, y)| x != y).count() + a.len().abs_diff(b.len());
        if n > 0 {
            bad += 1;
        }
        println!("  {name:<8} {:>6} values, {n} differ", a.len());
    };
    let id = f.i(3 * nconf)?;
    let mine: Vec<[usize; 3]> = t.idconf.clone();
    let idw: Vec<i32> = (0..nconf).flat_map(|c| [id[c], id[c + nconf], id[c + 2 * nconf]]).collect();
    let idm: Vec<i32> = mine.iter().flat_map(|c| c.map(|x| x as i32)).collect();
    ints("IDCONF", &idw, &idm);
    ints("K_IF1", &f.i(nf1)?, &t.k_if1);
    ints("K_1P", &f.i(nt1 * nf1)?, &t.k_1p);
    ints("K_1M", &f.i(nt1 * nf1)?, &t.k_1m);
    for (i, name) in ["K_IF2", "K_IF3", "K_1P2P", "K_1P3M", "K_1P2M", "K_1P3P", "K_1M2P", "K_1M3M", "K_1M2M", "K_1M3P"].iter().enumerate() {
        ints(name, &f.i(nconfm)?, &t.k3[i]);
    }
    let rel = |a: &[f64], b: &[f64]| {
        let m = a.iter().fold(0f64, |m, x| m.max(x.abs()));
        a.iter().zip(b).fold(0f64, |e, (x, y)| e.max((x - y).abs())) / m.max(1e-300)
    };
    let mut worst = 0f64;
    let mut reals = |name: &str, a: &[f64], b: &[f64]| {
        let e = rel(a, b);
        worst = worst.max(e);
        println!("  {name:<8} {:>6} values, max |diff| / max |value| {e:.2e}", a.len());
    };
    reals("TB_V14", &f.d(nf1)?, &t.tb_v14);
    for (i, name) in ["TB_V24", "TB_V34", "TB_TPM", "TB_TMP", "TB_FAC"].iter().enumerate() {
        reals(name, &f.d(nconfm)?, &t.tb3[i]);
    }
    let fpw = f.i(dimbuf)?;
    let tpw = f.i(dimbuf)?;
    ints("F_POIN", &fpw, &t.f_poin);
    ints("T_POIN", &tpw, &t.t_poin);
    reals("F_COEF", &f.d(dimbuf)?, &t.f_coef);
    reals("F_PROJ", &f.d(dimbuf)?, &t.f_proj);
    reals("TB_SCA", &f.d(dimbuf)?, &t.tb_sca);
    let sig: Vec<f64> = f.r(nk)?.iter().map(|&x| x as f64).collect();
    let cg: Vec<f64> = f.r(nk)?.iter().map(|&x| x as f64).collect();
    let ns = nk * nth;
    let (mut es, mut ed) = (0f64, 0f64);
    for isp in 0..nsp {
        let a: Vec<f64> = f.r(ns)?.iter().map(|&x| x as f64).collect();
        let sw: Vec<f64> = f.r(ns)?.iter().map(|&x| x as f64).collect();
        let dw: Vec<f64> = f.r(ns)?.iter().map(|&x| x as f64).collect();
        // as single precision, as WW3 returns them
        let (s, d) = t.snl(&a, &cg, &sig, dth);
        let (s, d): (Vec<f64>, Vec<f64>) = (s.iter().map(|&x| x as f32 as f64).collect(), d.iter().map(|&x| x as f32 as f64).collect());
        let (e1, e2) = (rel(&sw, &s), rel(&dw, &d));
        let smax = sw.iter().fold(0f64, |m, x| m.max(x.abs()));
        println!("  spectrum {isp:>2}: max |S| {smax:.3e}, S {e1:.2e}, D {e2:.2e}");
        es = es.max(e1);
        ed = ed.max(e2);
    }
    println!("tables: {bad} integer tables differ, real tables {worst:.2e}; W3SNLGQM: S {es:.2e}, D {ed:.2e} (max |diff| / max |value| per spectrum)");
    if bad > 0 || worst > 1e-12 || es > 1e-5 || ed > 1e-5 {
        anyhow::bail!("GQM differs from WW3");
    }
    Ok(())
}

/// `check-gqm-tl`: the tangent and the adjoint of the GQM
/// (`GqmTables::snl_tl`, `GqmTables::snl_adj`) on the CPU at the spectra of
/// the harness nodes, with the GQM of the parameter file `params`: per node,
/// the dot-product test `<L dx, y> = <dx, L^T y>` (random `dx` relative to
/// the spectrum, random cotangents of `S` and `D`), and, as a diagnostic, the
/// tangent against central differences of `GqmTables::snl64` with the
/// relative steps `h` and `h / 10` (a node where these differ by more than
/// `1e-6` of the largest derivative has crossed a branch, the frequency mask
/// or the row of `ACCMAX`, and is counted apart). With `GQMDIA = 1`, the
/// derivatives of the weight `RAT` in `EMEAN` and `U10` against central
/// differences at the nodes of the blend.
fn check_gqm_tl(path: PathBuf, params: PathBuf, h1: f64) -> Result<()> {
    use hww3_wave::sources::{snl_gqmdia_d, snl_gqmdia_jump, snl_gqmdia_kink, snl_gqmdia_weights};
    // reproducible numbers in [0, 1)
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
    }
    let h = Harness::read(&path)?;
    let q = SrcePar::new(&Params::read(&params)?)?;
    let g = q.gqm.as_ref().ok_or_else(|| anyhow::anyhow!("{}: no GQM (IQTPE > 0)", params.display()))?;
    let bound = q.gqmdia_bound;
    let (nk, nth) = (h.nk, h.nth);
    if (g.nk, g.nth) != (nk, nth) {
        bail!("the GQM tables are on NK = {}, NTH = {}, the harness on NK = {nk}, NTH = {nth}", g.nk, g.nth);
    }
    let ns = nk * nth;
    let sig = &q.st.sig[1..=nk];
    let dth = q.st.dth;
    let pct = |v: &mut Vec<f64>, p: f64| -> f64 {
        if v.is_empty() {
            return f64::NAN;
        }
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[((v.len() - 1) as f64 * p).round() as usize]
    };
    let mut rng = Lcg(2027);
    let (mut e_dot, mut e_s, mut e_r) = (vec![], vec![], vec![]);
    let (mut worst, mut silent) = ((0f64, 0usize), 0usize);
    let (mut t_val, mut t_tl, mut t_adj) = (0f64, 0f64, 0f64);
    let (mut rat_e, mut nblend) = (vec![], 0usize);
    let (mut near, mut kink) = ([0usize; 4], [0usize; 4]);
    for node in &h.nodes {
        let inp = &node.inputs;
        let a: Vec<f64> = inp.spec.iter().map(|&x| x as f64).collect();
        let cg: Vec<f64> = inp.cg.iter().map(|&x| x as f64).collect();
        let dx: Vec<f64> = a.iter().map(|x| x * (2.0 * rng.next() - 1.0)).collect();
        let t0 = std::time::Instant::now();
        let (s, d) = g.snl64(&a, &cg, sig, dth);
        t_val += t0.elapsed().as_secs_f64();
        let t0 = std::time::Instant::now();
        let (_, _, ds, dd) = g.snl_tl(&a, &dx, &cg, sig, dth);
        t_tl += t0.elapsed().as_secs_f64();
        let ms = s.iter().fold(0f64, |m, x| m.max(x.abs()));
        let md = d.iter().fold(0f64, |m, x| m.max(x.abs()));
        if ms == 0.0 && md == 0.0 {
            silent += 1;
            continue;
        }
        let sb: Vec<f64> = (0..ns).map(|_| (2.0 * rng.next() - 1.0) / ms.max(1e-300)).collect();
        let db: Vec<f64> = (0..ns).map(|_| (2.0 * rng.next() - 1.0) / md.max(1e-300)).collect();
        let t0 = std::time::Instant::now();
        let ab = g.snl_adj(&a, &sb, &db, &cg, sig, dth);
        t_adj += t0.elapsed().as_secs_f64();
        let lhs: f64 = (0..ns).map(|i| ds[i] * sb[i] + dd[i] * db[i]).sum();
        let rhs: f64 = (0..ns).map(|i| dx[i] * ab[i]).sum();
        e_dot.push((lhs - rhs).abs() / lhs.abs().max(rhs.abs()).max(1e-300));
        // central differences (diagnostic)
        let fd = |hh: f64| -> Vec<f64> {
            let p: Vec<f64> = a.iter().zip(&dx).map(|(x, d)| x + hh * d).collect();
            let m: Vec<f64> = a.iter().zip(&dx).map(|(x, d)| x - hh * d).collect();
            let ((sp, dp), (sm, dm)) = (g.snl64(&p, &cg, sig, dth), g.snl64(&m, &cg, sig, dth));
            (0..ns).map(|i| (sp[i] - sm[i]) / (2.0 * hh)).chain((0..ns).map(|i| (dp[i] - dm[i]) / (2.0 * hh))).collect()
        };
        let (f1, f2) = (fd(h1), fd(h1 / 10.0));
        let tl: Vec<f64> = ds.iter().chain(dd.iter()).cloned().collect();
        // S and D apart, each relative to its largest derivative
        let mut e = 0f64;
        let mut rough = 0f64;
        for part in [0..ns, ns..2 * ns] {
            let fm = part.clone().map(|i| f2[i].abs()).fold(0f64, f64::max).max(1e-300);
            e = e.max(part.clone().map(|i| (tl[i] - f2[i]).abs()).fold(0f64, f64::max) / fm);
            rough = rough.max(part.map(|i| (f1[i] - f2[i]).abs()).fold(0f64, f64::max) / fm);
        }
        if rough <= 1e-6 {
            e_s.push(e);
            if e > worst.0 {
                worst = (e, node.isea);
            }
        } else {
            e_r.push(e);
        }
        if let Some((hthr, wthr)) = q.gqmdia {
            let emean: f64 = (0..nk).map(|ik| (0..nth).map(|th| a[ik * nth + th]).sum::<f64>() * q.st.dden[ik] / cg[ik]).sum();
            let u = inp.v[3] as f64;
            let (wd, wg) = snl_gqmdia_weights(emean, u, hthr, wthr, bound);
            // the relative distance to the jumps of the weights (not differentiated)
            // and to the kinks of the bound
            let dist = snl_gqmdia_jump(emean, u, hthr, wthr);
            let dk = snl_gqmdia_kink(emean, u, hthr, wthr);
            for (k, lim) in [0.01, 0.02, 0.05, 0.10].iter().enumerate() {
                near[k] += (dist < *lim) as usize;
                kink[k] += (dk < *lim) as usize;
            }
            if wd != 0.0 && wg != 0.0 {
                nblend += 1;
                let (de, du) = snl_gqmdia_d(emean, u, hthr, wthr, bound);
                let w = |e: f64, u: f64| snl_gqmdia_weights(e, u, hthr, wthr, bound).1;
                let (he, hu) = (emean * 1e-6, u.abs().max(1.0) * 1e-6);
                let fe = (w(emean + he, u) - w(emean - he, u)) / (2.0 * he);
                let fu = (w(emean, u + hu) - w(emean, u - hu)) / (2.0 * hu);
                rat_e.push(((de - fe).abs() / fe.abs().max(1e-12)).max((du - fu).abs() / fu.abs().max(1e-12)));
            }
        }
    }
    let n = h.nodes.len();
    println!(
        "GQM tangent and adjoint on the CPU, {} nodes ({silent} without interactions), NCONF {}, {} (GQMDIA {:?})",
        n,
        g.nconf(),
        params.display(),
        q.gqmdia
    );
    println!(
        "  dot product <L dx, y> against <dx, L^T y> per node: median {:.2e}, p99 {:.2e}, max {:.2e}, above 1e-10 {}",
        pct(&mut e_dot.clone(), 0.5),
        pct(&mut e_dot.clone(), 0.99),
        pct(&mut e_dot.clone(), 1.0),
        e_dot.iter().filter(|&&e| e > 1e-10).count()
    );
    println!(
        "  tangent against central differences (diagnostic, h = {h1:e} and {:e}): {} smooth nodes, max |tl - fd| / max |fd| median {:.2e}, p99 {:.2e}, max {:.2e} (ISEA {}); {} nodes across a branch, median {:.2e}",
        h1 / 10.0,
        e_s.len(),
        pct(&mut e_s.clone(), 0.5),
        pct(&mut e_s.clone(), 0.99),
        worst.0,
        worst.1,
        e_r.len(),
        pct(&mut e_r, 0.5)
    );
    if q.gqmdia.is_some() {
        println!(
            "  GQMDIA = 1: {nblend} nodes in the blend (H_s of the input spectrum), d RAT / d EMEAN and d RAT / d U10 against central differences: max {:.2e}",
            pct(&mut rat_e, 1.0)
        );
        println!(
            "  GQMDIA = 1: nodes near a jump of the weights (H_s = 1.33333 HTHR or U10 = 1.33333 WTHR, not differentiated) within 1 %: {}, 2 %: {}, 5 %: {}, 10 %: {}",
            near[0], near[1], near[2], near[3]
        );
        if bound {
            println!("  the weight of the GQM is bounded to [0, 1]: nodes near a kink of the bound (RAT = 0) within 1 %: {}, 2 %: {}, 5 %: {}, 10 %: {}", kink[0], kink[1], kink[2], kink[3]);
        }
    }
    println!("  time per node on one core: value {:.2} ms, tangent {:.2} ms, adjoint {:.2} ms", 1e3 * t_val / n as f64, 1e3 * t_tl / n as f64, 1e3 * t_adj / n as f64);
    if e_dot.iter().any(|&e| e > 1e-10) {
        bail!("the adjoint of the GQM is not the transpose of its tangent");
    }
    Ok(())
}

fn build_params(grid_dir: PathBuf, nml: PathBuf, out: PathBuf, grid_nml: Option<PathBuf>, check: Option<PathBuf>) -> Result<()> {
    use hww3_wave::ww3grid::{check_namelists, compare, source_params, GridSetup, Namelists};
    let g = hww3_wave::grid::Grid::read(&grid_dir)?;
    let gn = Namelists::read(&grid_nml.unwrap_or_else(|| grid_dir.join("ww3_grid.nml")))?;
    let s = &g.spec;
    let setup = GridSetup {
        nk: s.nk,
        nth: s.nth,
        fr1: s.freq1,
        xfr: s.xfr,
        thoff: s.thoff,
        dmin: s.dmin,
        dtmax: gn.f("TIMESTEPS_NML", "TIMESTEPS%DTMAX", 600.0)?,
        dtmin: gn.f("TIMESTEPS_NML", "TIMESTEPS%DTMIN", 10.0)?,
        nsea: g.lon.len(),
    };
    let t0 = std::time::Instant::now();
    let rn = Namelists::read(&nml)?;
    let ignored = check_namelists(&rn)?;
    if !ignored.is_empty() {
        eprintln!("build-params: left out (WW3 outputs only): {}", ignored.join(", "));
    }
    let p = source_params(&setup, &rn)?;
    println!("{:?}: {} records in {:.2} s", setup, p.map.len(), t0.elapsed().as_secs_f64());
    p.write(&out)?;
    if let Some(c) = check {
        let r = Params::read(&c)?;
        for (name, line) in compare(&p, &r) {
            println!("  {name:<14} {line}");
        }
    }
    Ok(())
}

/// The ice terms (`hww3_wave::ice`) against the second harness
/// (`harness/src_harness2.F90`): `W3SIS2`, `W3SIC2` on the restart
/// spectra, then the full `W3SRCE` without ice and reflection (the ST4 of
/// `params`, built by `build-params` from the same namelists) and with ice
/// (`srce` then the ice step after the loop), on the nodes without a
/// reflection coefficient. With `data` (the directory of the grid files),
/// also the reflection (`hww3_wave::ref1`): the geometry of `W3SETREF`
/// against the inputs WW3 passed, `W3SREF`, and the full `W3SRCE` with ice
/// and reflection on every node.
/// What the checks of the ice and reflection terms read: the second
/// harness, the ST4 parameters, the ice parameters and, with the grid
/// files, the reflection parameters and geometry.
struct IceSetup {
    h: hww3_wave::harness2::Harness2,
    q: SrcePar,
    ip: hww3_wave::ice::IceParams,
    refl: Option<(hww3_wave::ref1::Ref1Params, hww3_wave::ref1::Ref1Geometry)>,
}

/// Read the inputs of [`check_ice`] and `check_ice_gpu` and print the
/// summary of the harness.
fn ice_setup(path: &PathBuf, params: &PathBuf, nml: &PathBuf, grid_nml: &PathBuf, data: Option<&PathBuf>) -> Result<IceSetup> {
    use hww3_wave::harness2::Harness2;
    use hww3_wave::ice::IceParams;
    use hww3_wave::ww3grid::Namelists;
    let h = Harness2::read(path)?;
    let q = SrcePar::new(&Params::read(params)?)?;
    let gs = hww3_wave::structgrid::spectrum(&Namelists::read(grid_nml)?)?;
    let sp = hww3_wave::spec::Spec::new(gs.nk, gs.nth, gs.freq1 as f32, gs.xfr as f32, gs.thoff as f32);
    let ip = IceParams::from_namelists(&Namelists::read(nml)?, &sp)?;
    anyhow::ensure!(h.nk == gs.nk && h.nth == gs.nth, "harness {}x{}, grid {}x{}", h.nk, h.nth, gs.nk, gs.nth);
    let nice = h.nodes.iter().filter(|n| n.ice > 0.0).count();
    let nref = h.nodes.iter().filter(|n| n.reflec[0] > 0.0 || n.reflec[1] > 0.0).count();
    println!(
        "harness {}: {} nodes ({} with ice, {} with reflection), NK {}, NTH {}, restart {:?}, wind {:?}",
        path.display(),
        h.nodes.len(),
        nice,
        nref,
        h.nk,
        h.nth,
        h.restart_time,
        h.wind_time
    );
    // reflection: parameters and the geometry of the structured grid
    let refl = match data {
        Some(d) => {
            use hww3_wave::ref1::{flagtr, read_obstructions, reflection_geometry_trn, Ref1Params};
            let rn = Namelists::read(nml)?;
            let gn = Namelists::read(grid_nml)?;
            let g = hww3_wave::structgrid::StructGrid::read(grid_nml, d)?;
            let rp = Ref1Params::from_namelists(&rn, &gs)?;
            let trn = read_obstructions(&gn, flagtr(&rn)?, d, g.nx, g.ny)?;
            let geo = reflection_geometry_trn(&g, &rp, trn.as_ref())?;
            println!("reflection geometry of {}: {} sea points", g.name, geo.ij.len());
            Some((rp, geo))
        }
        None => None,
    };
    Ok(IceSetup { h, q, ip, refl })
}

/// The inputs of the full `W3SRCE` at a node of the second harness, with
/// the ice concentration `ice`.
fn srce_in2(n: &hww3_wave::harness2::Node2, dtg: f32, ice: f64) -> hww3_wave::sources::SrceIn {
    hww3_wave::sources::SrceIn {
        start: false,
        dtg: dtg as f64,
        depth: n.dw as f64,
        u10: n.u10 as f64,
        u10dir: n.u10dir as f64,
        ice,
        d50: n.d50 as f64,
        psic: n.psic as f64,
        coef: n.asf as f64,
    }
}

/// The ice inputs of a node of the second harness, as `check_ice` gives
/// them to `ice_after_loop`.
fn ice_in2(n: &hww3_wave::harness2::Node2) -> hww3_wave::ice::IceIn {
    hww3_wave::ice::IceIn {
        ice: n.ice as f64,
        iceh: n.iceh as f64,
        icedmax: n.icedmax as f64,
        depth: n.depth as f64,
        ice_read: true,
        icei: n.ice as f64,
        southern_rlg: false,
    }
}

fn check_ice(path: PathBuf, params: PathBuf, nml: PathBuf, grid_nml: PathBuf, data: Option<PathBuf>) -> Result<()> {
    use hww3_wave::ice::{ice_after_loop, sic2, sis2};
    let IceSetup { h, q, ip, refl } = ice_setup(&path, &params, &nml, &grid_nml, data.as_ref())?;
    let f = |v: &[f32]| -> Vec<f64> { v.iter().map(|&x| x as f64).collect() };
    let mut r = Report { rows: vec![] };
    let mut geo_bad = 0usize;
    for n in &h.nodes {
        let isea = n.isea as usize;
        let (a, wn, cg) = (f(&n.spec0), f(&n.wn), f(&n.cg));
        let (depth, ice) = (n.depth as f64, n.ice as f64);
        if ice > 0.0 {
            let o = sis2(&ip, &a, depth, ice, n.iceh as f64, n.icef as f64, n.icedmax as f64, &wn, &cg, &wn, &cg);
            r.vector("sis2 S", &o.s, &n.sis2_s, isea);
            r.vector("sis2 D", &o.d, &n.sis2_d, isea);
            r.vector("sis2 DISSIP", &o.dissip, &n.sis2_dissip, isea);
            r.vector("sis2 R", &o.r, &n.sis2_r, isea);
            r.scalar("sis2 ICEF", o.icef, n.sis2_icef, isea);
            let (s, d) = sic2(&ip, &a, depth, n.iceh as f64, n.icef as f64, &cg, &wn, &wn, &cg, &o.r, Some(ice), false)?;
            r.vector("sic2 S", &s, &n.sic2_s, isea);
            r.vector("sic2 D", &d, &n.sic2_d, isea);
        }
        let si = srce_in2(n, h.dtg, 0.0);
        let mut s0 = a.clone();
        let o0 = srce(&q, &si, &mut s0, &wn, &cg, n.ust as f64);
        r.vector("srce0 SPEC", &s0, &n.srce0_spec, isea);
        r.scalar("srce0 DTDYN", o0.dtdyn, n.srce0_dtdyn, isea);
        let has_ref = n.reflec[0] > 0.0 || n.reflec[1] > 0.0;
        // the reflection inputs and source of this node
        let mut vref: Option<Vec<f64>> = None;
        if let Some((rp, geo)) = &refl {
            let k = isea - 1;
            let ww3_lc = [n.reflec[0] as f64, n.reflec[1] as f64, n.reflec[2] as f64, n.reflec[3] as f64];
            let ours_lc = hww3_wave::ref1::reflec(&geo.reflc[k], n.berg as f64);
            if ours_lc.iter().zip(&ww3_lc).any(|(a, b)| (a - b).abs() > 1e-6 * b.abs().max(1e-6)) || geo.refld[k] != n.refled {
                geo_bad += 1;
                if geo_bad <= 5 {
                    println!("  ISEA {isea}: REFLEC {:?} REFLED {:?} against WW3 {:?} {:?}", ours_lc, geo.refld[k], ww3_lc, n.refled);
                }
            }
            r.scalar("ref1 DELX", geo.delx[k], n.delx, isea);
            r.scalar("ref1 DELY", geo.dely[k], n.dely, isea);
            r.scalar("ref1 TRNX", geo.trnx[k], n.trnx, isea);
            r.scalar("ref1 TRNY", geo.trny[k], n.trny, isea);
            if has_ref {
                let v = hww3_wave::ref1::sref(
                    rp,
                    &a,
                    &cg,
                    &ours_lc,
                    &geo.refld[k],
                    geo.delx[k],
                    geo.dely[k],
                    geo.trnx[k],
                    geo.trny[k],
                    n.berg as f64,
                );
                r.vector("sref S", &v, &n.sref, isea);
                vref = Some(v);
            }
        }
        if has_ref && vref.is_none() {
            continue;
        }
        let si = hww3_wave::sources::SrceIn { ice, ..si };
        let mut s1 = a.clone();
        let o1 = srce(&q, &si, &mut s1, &wn, &cg, n.ust as f64);
        let mut icef = n.icef as f64;
        let inp = ice_in2(n);
        let fl = ice_after_loop(&ip, &mut s1, &inp, &mut icef, &wn, &cg, h.dtg as f64)?;
        if let Some((rp, geo)) = &refl {
            // W3SREF on the spectrum after the ice terms, SPEC += DTG VREF
            let k = isea - 1;
            let lc = hww3_wave::ref1::reflec(&geo.reflc[k], n.berg as f64);
            if hww3_wave::ref1::is_called(&lc, n.berg as f64) {
                let v = hww3_wave::ref1::sref(rp, &s1, &cg, &lc, &geo.refld[k], geo.delx[k], geo.dely[k], geo.trnx[k], geo.trny[k], n.berg as f64);
                for (x, d) in s1.iter_mut().zip(&v) {
                    *x += h.dtg as f64 * d;
                }
            }
        }
        let tag = match (ice > 0.0, has_ref) {
            (true, true) => "srce ice+ref",
            (true, false) => "srce ice",
            (false, true) => "srce ref",
            (false, false) => "srce open",
        };
        r.vector(&format!("{tag} SPEC"), &s1, &n.srce_spec, isea);
        r.scalar(&format!("{tag} DTDYN"), o1.dtdyn, n.srce_dtdyn, isea);
        if ice > 0.0 {
            r.scalar("srce ice ICEF", icef, n.srce_icef, isea);
            r.scalar("srce ice PHICE", fl.phice, n.srce_phice, isea);
            r.vector("srce ice TAUICE", &fl.tauice, &n.srce_tauice, isea);
        }
    }
    r.print();
    if refl.is_some() {
        println!("reflection inputs (REFLEC, REFLED) unlike WW3's at {geo_bad} of {} nodes", h.nodes.len());
    }
    Ok(())
}

/// The GPU kernel of the ice step and the reflection
/// (`hww3_wave::srce_ice`) on every node of the second harness: from the
/// CPU spectrum after `srce` with ice (as in [`check_ice`]), one launch of
/// the kernel against `ice_after_loop` then `W3SREF` on the CPU, by kind of
/// node, with `ICEF`; the spectra are also compared with WW3's.
#[cfg(feature = "cubecl")]
fn check_ice_gpu<F: hww3_wave::device::Real>(path: PathBuf, params: PathBuf, nml: PathBuf, grid_nml: PathBuf, data: PathBuf, nu: usize) -> Result<()> {
    use burn::tensor::Device;
    use cubecl::prelude::CubeElement;
    use hww3_wave::srce_ice::{IceRefArgs, IceRefKernel};
    let IceSetup { h, q, ip, refl } = ice_setup(&path, &params, &nml, &grid_nml, Some(&data))?;
    let (rp, geo) = refl.expect("reflection geometry");
    let IceGpuIn { va, wn, cg, depth, ice, icef, reflc, refld, delx, dely, trnx, trny, berg, cpu, cpu_icef, kind } = ice_gpu_inputs(&h, &q, &ip, &rp, &geo)?;
    let (nk, nth) = (h.nk, h.nth);
    let nspec = nk * nth;
    let n = h.nodes.len();
    let dtg = h.dtg;
    // the kernel
    let device = Device::cuda(0);
    let client = hww3_wave::burn_ext::client(&device)?;
    let kern = IceRefKernel::<F>::new(&client, Some(&ip), Some(&rp), nu)?;
    let up = |v: &[f64]| {
        let w: Vec<F> = v.iter().map(|&x| F::of_f64(x)).collect();
        client.create_from_slice(F::as_bytes(&w))
    };
    let (d_va, d_wn, d_cg, d_depth, d_ice, d_icef) = (up(&va), up(&wn), up(&cg), up(&depth), up(&ice), up(&icef));
    let (d_reflc, d_delx, d_dely, d_trnx, d_trny, d_berg) = (up(&reflc), up(&delx), up(&dely), up(&trnx), up(&trny), up(&berg));
    let d_refld = client.create_from_slice(u32::as_bytes(&refld));
    let d_nflag = client.create_from_slice(u32::as_bytes(&vec![4u32; n]));
    let args = IceRefArgs {
        va: &d_va,
        wn: &d_wn,
        cg: &d_cg,
        nflag: &d_nflag,
        depth: Some(&d_depth),
        ice: Some(&d_ice),
        icef: Some(&d_icef),
        reflc: Some(&d_reflc),
        refld: Some(&d_refld),
        delx: Some(&d_delx),
        dely: Some(&d_dely),
        trnx: Some(&d_trnx),
        trny: Some(&d_trny),
        berg: Some(&d_berg),
    };
    let sync = || futures_lite::future::block_on(client.sync()).expect("device sync");
    let down = |hd: &cubecl::server::Handle| -> Vec<f64> {
        let b = client.read_one(hd.clone()).expect("device read");
        F::from_bytes(&b).iter().map(|&x| x.as_f64()).collect()
    };
    let t0 = std::time::Instant::now();
    kern.launch(&client, &args, n, nk, nth, dtg)?;
    sync();
    let first = t0.elapsed().as_secs_f64();
    let gva = down(&d_va);
    let gicef = down(&d_icef);
    // second launch on a fresh copy, for the time
    let d_va2 = up(&va);
    let d_icef2 = up(&icef);
    let args2 = IceRefArgs { va: &d_va2, icef: Some(&d_icef2), ..args };
    let t1 = std::time::Instant::now();
    kern.launch(&client, &args2, n, nk, nth, dtg)?;
    sync();
    let second = t1.elapsed().as_secs_f64();
    let names = ["open", "ice", "ref", "ice+ref"];
    let mut r = Report { rows: vec![] };
    let mut rw = Report { rows: vec![] };
    for (j, nd) in h.nodes.iter().enumerate() {
        let g: Vec<f64> = (0..nspec).map(|is| gva[((is / nth) * n + j) * nth + is % nth]).collect();
        // relative to the largest |CPU| value of the node
        let scale = cpu[j].iter().fold(0f64, |m, &x| m.max(x.abs())).max(1e-30);
        let err = g.iter().zip(&cpu[j]).fold(0f64, |m, (&a, &b)| m.max((a - b).abs())) / scale;
        r.stat(&format!("gpu-cpu {} SPEC", names[kind[j]])).add(err, nd.isea as usize);
        rw.vector(&format!("gpu-ww3 {} SPEC", names[kind[j]]), &g, &nd.srce_spec, nd.isea as usize);
        if nd.ice > 0.0 {
            let e = (gicef[j] - cpu_icef[j]).abs() / cpu_icef[j].abs().max(1e-12);
            r.stat("gpu-cpu ICEF").add(e, nd.isea as usize);
            rw.scalar("gpu-ww3 ICEF", gicef[j], nd.srce_icef, nd.isea as usize);
        } else {
            let e = (gicef[j] - cpu_icef[j]).abs();
            r.stat("gpu-cpu ICEF (no ice, abs)").add(e, nd.isea as usize);
        }
    }
    println!(
        "GPU {} ({} units per cube), {} nodes: first launch {:.3} s (with compilation), second {:.5} s",
        F::NAME,
        nu,
        n,
        first,
        second
    );
    r.print();
    rw.print();
    Ok(())
}

/// The inputs of the GPU kernel of the ice step and the reflection for
/// every node of the second harness (laid out as on the device, in f64),
/// with the CPU result of each node and its kind (bit 0: ice, bit 1:
/// reflection).
#[cfg(feature = "cubecl")]
struct IceGpuIn {
    va: Vec<f64>,
    wn: Vec<f64>,
    cg: Vec<f64>,
    depth: Vec<f64>,
    ice: Vec<f64>,
    icef: Vec<f64>,
    reflc: Vec<f64>,
    refld: Vec<u32>,
    delx: Vec<f64>,
    dely: Vec<f64>,
    trnx: Vec<f64>,
    trny: Vec<f64>,
    berg: Vec<f64>,
    cpu: Vec<Vec<f64>>,
    cpu_icef: Vec<f64>,
    kind: Vec<usize>,
}

/// Build [`IceGpuIn`]: the spectrum of each node is the CPU spectrum after
/// `srce` with ice (as in [`check_ice`]), the CPU result `ice_after_loop`
/// then `W3SREF`.
#[cfg(feature = "cubecl")]
fn ice_gpu_inputs(
    h: &hww3_wave::harness2::Harness2,
    q: &SrcePar,
    ip: &hww3_wave::ice::IceParams,
    rp: &hww3_wave::ref1::Ref1Params,
    geo: &hww3_wave::ref1::Ref1Geometry,
) -> Result<IceGpuIn> {
    use hww3_wave::ice::ice_after_loop;
    use hww3_wave::ref1::{is_called, reflec, sref};
    let (nk, nth) = (h.nk, h.nth);
    let nspec = nk * nth;
    let n = h.nodes.len();
    let dtg = h.dtg;
    let f = |v: &[f32]| -> Vec<f64> { v.iter().map(|&x| x as f64).collect() };
    // inputs and the CPU result of every node
    let mut va = vec![0f64; nspec * n];
    let mut wn = vec![0f64; (nk + 2) * n];
    let mut cg = vec![0f64; (nk + 2) * n];
    let (mut depth, mut ice, mut icef) = (vec![0f64; n], vec![0f64; n], vec![0f64; n]);
    let (mut reflc, mut refld) = (vec![0f64; 4 * n], vec![0u32; 6 * n]);
    let (mut delx, mut dely, mut trnx, mut trny, mut berg) = (vec![0f64; n], vec![0f64; n], vec![0f64; n], vec![0f64; n], vec![0f64; n]);
    let mut cpu = Vec::with_capacity(n);
    let mut cpu_icef = vec![0f64; n];
    let mut kind = vec![0usize; n];
    let mut off_const = 0usize;
    for (j, nd) in h.nodes.iter().enumerate() {
        let k = nd.isea as usize - 1;
        let (a, wnk, cgk) = (f(&nd.spec0), f(&nd.wn), f(&nd.cg));
        let si = srce_in2(nd, dtg, nd.ice as f64);
        let mut s1 = a.clone();
        srce(&q, &si, &mut s1, &wnk, &cgk, nd.ust as f64);
        for ik in 0..nk {
            for th in 0..nth {
                va[(ik * n + j) * nth + th] = s1[ik * nth + th];
            }
            wn[(ik + 1) * n + j] = wnk[ik];
            cg[(ik + 1) * n + j] = cgk[ik];
        }
        depth[j] = nd.depth as f64;
        ice[j] = nd.ice as f64;
        icef[j] = nd.icef as f64;
        let lc = reflec(&geo.reflc[k], nd.berg as f64);
        reflc[4 * j..4 * j + 4].copy_from_slice(&lc);
        for (m, &v) in geo.refld[k].iter().enumerate() {
            anyhow::ensure!(v >= 0, "negative REFLD at ISEA {}", nd.isea);
            refld[6 * j + m] = v as u32;
        }
        delx[j] = geo.delx[k];
        dely[j] = geo.dely[k];
        trnx[j] = geo.trnx[k];
        trny[j] = geo.trny[k];
        berg[j] = nd.berg as f64;
        // the CPU reference: ice_after_loop then W3SREF
        let inp = ice_in2(nd);
        if nd.ice > 0.0 && (nd.iceh as f64 != ip.iicehinit || nd.icedmax != 1000.0) {
            off_const += 1;
        }
        let mut ic = nd.icef as f64;
        ice_after_loop(&ip, &mut s1, &inp, &mut ic, &wnk, &cgk, dtg as f64)?;
        let called = is_called(&lc, nd.berg as f64);
        if called {
            let v = sref(&rp, &s1, &cgk, &lc, &geo.refld[k], geo.delx[k], geo.dely[k], geo.trnx[k], geo.trny[k], nd.berg as f64);
            for (x, d) in s1.iter_mut().zip(&v) {
                *x += dtg as f64 * d;
            }
        }
        kind[j] = (nd.ice > 0.0) as usize + 2 * called as usize;
        cpu.push(s1);
        cpu_icef[j] = ic;
    }
    if off_const > 0 {
        println!("warning: {off_const} ice nodes with ICEH or ICEDMAX unlike the kernel's constants (ICEHINIT = {}, 1000 m)", ip.iicehinit);
    }
    Ok(IceGpuIn { va, wn, cg, depth, ice, icef, reflc, refld, delx, dely, trnx, trny, berg, cpu, cpu_icef, kind })
}

/// The tangent kernel of the ice step and the reflection
/// (`hww3_wave::srce_ice::ice_ref_tl`) in double precision against the
/// central differences `(f(x + h dx) - f(x - h dx)) / 2h` of the value
/// kernel, from the spectra of `check_ice_gpu`, along two directions: a
/// random tangent of the spectrum scaled by the spectrum (fixed seed), then
/// a random tangent of `ICEF` scaled by `ICEF`. Per kind of node, the
/// relative L2 error of the spectrum tangent over the nodes where the
/// differences with `h` and `h / 10` agree to 1e-6 ("smooth", as in
/// `check_tl`), and the same for the tangent of `ICEF` at the ice nodes.
#[cfg(feature = "cubecl")]
#[allow(clippy::too_many_arguments)]
fn check_ice_tl(path: PathBuf, params: PathBuf, nml: PathBuf, grid_nml: PathBuf, data: PathBuf, nu: usize, h1: f64) -> Result<()> {
    use burn::tensor::Device;
    use cubecl::prelude::CubeElement;
    use hww3_wave::srce_ice::{IceRefArgs, IceRefKernel, IceRefTangent};
    let IceSetup { h, q, ip, refl } = ice_setup(&path, &params, &nml, &grid_nml, Some(&data))?;
    let (rp, geo) = refl.expect("reflection geometry");
    let g = ice_gpu_inputs(&h, &q, &ip, &rp, &geo)?;
    let (nk, nth) = (h.nk, h.nth);
    let nspec = nk * nth;
    let n = h.nodes.len();
    let dtg = h.dtg;
    let device = Device::cuda(0);
    let client = hww3_wave::burn_ext::client(&device)?;
    let kern = IceRefKernel::<f64>::new(&client, Some(&ip), Some(&rp), nu)?;
    let up = |v: &[f64]| client.create_from_slice(f64::as_bytes(v));
    let sync = || futures_lite::future::block_on(client.sync()).expect("device sync");
    let down = |hd: &cubecl::server::Handle| -> Vec<f64> { f64::from_bytes(&client.read_one(hd.clone()).expect("device read")).to_vec() };
    let (d_wn, d_cg, d_depth, d_ice) = (up(&g.wn), up(&g.cg), up(&g.depth), up(&g.ice));
    let (d_reflc, d_delx, d_dely, d_trnx, d_trny, d_berg) = (up(&g.reflc), up(&g.delx), up(&g.dely), up(&g.trnx), up(&g.trny), up(&g.berg));
    let d_refld = client.create_from_slice(u32::as_bytes(&g.refld));
    let d_nflag = client.create_from_slice(u32::as_bytes(&vec![4u32; n]));
    type Out = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, f64);
    // one launch of the value kernel (tl = None) or of the tangent kernel
    let run = |v: &[f64], f: &[f64], tl: Option<(&[f64], &[f64])>| -> Result<Out> {
        let (d_va, d_icef) = (up(v), up(f));
        let args = IceRefArgs {
            va: &d_va,
            wn: &d_wn,
            cg: &d_cg,
            nflag: &d_nflag,
            depth: Some(&d_depth),
            ice: Some(&d_ice),
            icef: Some(&d_icef),
            reflc: Some(&d_reflc),
            refld: Some(&d_refld),
            delx: Some(&d_delx),
            dely: Some(&d_dely),
            trnx: Some(&d_trnx),
            trny: Some(&d_trny),
            berg: Some(&d_berg),
        };
        let dt = tl.map(|(dv, df)| (up(dv), up(df)));
        sync();
        let t = std::time::Instant::now();
        match &dt {
            None => kern.launch(&client, &args, n, nk, nth, dtg)?,
            Some((d_vad, d_icefd)) => {
                let d = IceRefTangent { vad: d_vad, icefd: Some(d_icefd) };
                kern.launch_tl(&client, &args, &d, n, nk, nth, dtg)?;
            }
        }
        sync();
        let s = t.elapsed().as_secs_f64();
        let out = match &dt {
            None => (vec![], vec![]),
            Some((d_vad, d_icefd)) => (down(d_vad), down(d_icefd)),
        };
        Ok((down(&d_va), down(&d_icef), out.0, out.1, s))
    };
    // the first launches compile the kernels
    let zs = vec![0f64; nspec * n];
    let zf = vec![0f64; n];
    let (v_first, ..) = run(&g.va, &g.icef, None)?;
    let (v_base, f_base, _, _, t_val) = run(&g.va, &g.icef, None)?;
    if v_first != v_base {
        println!("  two launches of the value kernel differ");
    }
    run(&g.va, &g.icef, Some((&zs, &zf)))?;
    let at = |v: &[f64], j: usize, isp: usize| v[((isp / nth) * n + j) * nth + isp % nth];
    let l2 = |v: &[f64], w: Option<&[f64]>, j: usize| -> f64 { (0..nspec).map(|i| (at(v, j, i) - w.map_or(0.0, |w| at(w, j, i))).powi(2)).sum::<f64>().sqrt() };
    let pct = |v: &mut Vec<f64>, p: f64| -> f64 {
        if v.is_empty() {
            return f64::NAN;
        }
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[((v.len() - 1) as f64 * p).round() as usize]
    };
    let nice = (0..n).filter(|&j| g.ice[j] > 0.0).count();
    println!("value kernel {:.5} s per launch; {nice} ice nodes; relative steps h = {h1:e} and {:e}; relative L2 errors", t_val, h1 / 10.0);
    let rnd: Vec<f64> = (0..nspec * n).map(|i| ((i * 7919 + 13) % 2001) as f64 / 1000.0 - 1.0).collect();
    let rndf: Vec<f64> = (0..n).map(|j| ((j * 104729 + 7) % 2001) as f64 / 1000.0 - 1.0).collect();
    let names = ["open", "ice", "ref", "ice+ref"];
    println!(
        "{:<9} {:<8} {:>6} {:>9} {:>7} {:>10} {:>10} {:>10} {:>6} {:>10} {:>10}",
        "direction", "nodes", "count", "sensitive", "smooth", "tl median", "tl p99", "tl max", ">1e-4", "rough med", "worst ISEA"
    );
    for dir in ["spectrum", "ICEF"] {
        let (dv, df): (Vec<f64>, Vec<f64>) = match dir {
            "spectrum" => (g.va.iter().zip(&rnd).map(|(a, r)| a * r).collect(), zf.clone()),
            _ => (zs.clone(), (0..n).map(|j| if g.ice[j] > 0.0 { g.icef[j] * rndf[j] } else { 0.0 }).collect()),
        };
        let pert = |s: f64| -> Result<(Vec<f64>, Vec<f64>)> {
            let v: Vec<f64> = g.va.iter().zip(&dv).map(|(a, d)| a + s * d).collect();
            let f: Vec<f64> = g.icef.iter().zip(&df).map(|(a, d)| a + s * d).collect();
            let (a, b, ..) = run(&v, &f, None)?;
            Ok((a, b))
        };
        let fd = |hh: f64| -> Result<(Vec<f64>, Vec<f64>)> {
            let ((pv, pf), (mv, mf)) = (pert(hh)?, pert(-hh)?);
            let c = |p: &[f64], m: &[f64]| -> Vec<f64> { p.iter().zip(m).map(|(a, b)| (a - b) / (2.0 * hh)).collect() };
            Ok((c(&pv, &mv), c(&pf, &mf)))
        };
        let ((fv1, ff1), (fv2, ff2)) = (fd(h1)?, fd(h1 / 10.0)?);
        let (val, valf, tl, tlf, t_tl) = run(&g.va, &g.icef, Some((&dv, &df)))?;
        // the values of the tangent kernel against those of the value kernel
        let mut vdiff = 0f64;
        let mut fdiff = 0f64;
        for j in 0..n {
            let vmax = (0..nspec).map(|i| at(&v_base, j, i).abs()).fold(0f64, f64::max).max(1e-300);
            vdiff = vdiff.max((0..nspec).map(|i| (at(&val, j, i) - at(&v_base, j, i)).abs()).fold(0f64, f64::max) / vmax);
            fdiff = fdiff.max((valf[j] - f_base[j]).abs());
        }
        // per kind of node (row 4: the ICEF tangent at the ice nodes)
        let mut es: Vec<Vec<f64>> = vec![vec![]; 5];
        let mut er: Vec<Vec<f64>> = vec![vec![]; 5];
        let mut cnt = [0usize; 5];
        let mut sens = [0usize; 5];
        let mut worst = [(0f64, 0usize); 5];
        let mut moved = 0usize;
        for j in 0..n {
            let k = g.kind[j];
            let isea = h.nodes[j].isea as usize;
            cnt[k] += 1;
            let vn = l2(&v_base, None, j).max(1e-300);
            let (fn2, tn) = (l2(&fv2, None, j), l2(&tl, None, j));
            if fn2 >= 1e-9 * vn || tn >= 1e-9 * vn {
                sens[k] += 1;
                let fm = fn2.max(1e-9 * vn);
                let e = l2(&tl, Some(&fv2), j) / fm;
                let rough = l2(&fv1, Some(&fv2), j) / fm;
                if rough <= 1e-6 {
                    es[k].push(e);
                    if e > worst[k].0 {
                        worst[k] = (e, isea);
                    }
                } else {
                    er[k].push(e);
                }
            }
            if g.ice[j] > 0.0 {
                cnt[4] += 1;
                let fs = g.icef[j].abs().max(1e-300);
                if tlf[j] != df[j] {
                    moved += 1;
                }
                if ff2[j].abs() >= 1e-9 * fs || tlf[j].abs() >= 1e-9 * fs {
                    sens[4] += 1;
                    let fm = ff2[j].abs().max(1e-9 * fs);
                    let e = (tlf[j] - ff2[j]).abs() / fm;
                    let rough = (ff1[j] - ff2[j]).abs() / fm;
                    if rough <= 1e-6 {
                        es[4].push(e);
                        if e > worst[4].0 {
                            worst[4] = (e, isea);
                        }
                    } else {
                        er[4].push(e);
                    }
                }
            }
        }
        for k in 0..5 {
            let label = if k < 4 { names[k] } else { "ICEF" };
            let above = es[k].iter().filter(|&&e| e > 1e-4).count();
            println!(
                "{:<9} {:<8} {:>6} {:>9} {:>7} {:>10.2e} {:>10.2e} {:>10.2e} {:>6} {:>10.2e} {:>10}",
                dir,
                label,
                cnt[k],
                sens[k],
                es[k].len(),
                pct(&mut es[k].clone(), 0.5),
                pct(&mut es[k].clone(), 0.99),
                worst[k].0,
                above,
                pct(&mut er[k], 0.5),
                worst[k].1
            );
        }
        println!(
            "          values of the tangent kernel against the value kernel: SPEC {vdiff:.1e} (relative), ICEF {fdiff:.1e} m; ICEF tangent changed at {moved} ice nodes; tangent kernel {t_tl:.5} s ({:.2} times the value kernel)",
            t_tl / t_val
        );
    }
    Ok(())
}

/// `adj-ice`: the CUDA C adjoint of the ice step and the reflection
/// (`hww3_wave::cuda_ice`) against the CubeCL tangent
/// (`hww3_wave::srce_ice::ice_ref_tl`), in double precision, from the
/// spectra of `check_ice_gpu`: for the kernels with both parts, the ice
/// step alone and the reflection alone, `<y, T x>` against `<A y, x>` per
/// node and summed over the nodes, for `x` a random change of the spectrum
/// scaled by the spectrum, of `ICEF` scaled by `ICEF` at the ice nodes, and
/// both, and `y` a random cotangent of the spectrum (scaled by the inverse
/// of the largest value of the node) and of `ICEF` (by its inverse). Per
/// kind of node, the median and largest of `|<y, T x> - <A y, x>|` over
/// `sum |y T x|`.
#[cfg(all(feature = "cubecl", feature = "cuda-c"))]
fn adj_ice(path: PathBuf, params: PathBuf, nml: PathBuf, grid_nml: PathBuf, data: PathBuf, nu: usize) -> Result<()> {
    use burn::tensor::Device;
    use cubecl::prelude::CubeElement;
    use hww3_wave::cuda_ice::{IceAdjCuda, IceHost};
    use hww3_wave::srce_ice::{IceRefArgs, IceRefKernel, IceRefTangent};
    let IceSetup { h, q, ip, refl } = ice_setup(&path, &params, &nml, &grid_nml, Some(&data))?;
    let (rp, geo) = refl.expect("reflection geometry");
    let g = ice_gpu_inputs(&h, &q, &ip, &rp, &geo)?;
    let (nk, nth) = (h.nk, h.nth);
    let nspec = nk * nth;
    let n = h.nodes.len();
    let dtg = h.dtg;
    let device = Device::cuda(0);
    let client = hww3_wave::burn_ext::client(&device)?;
    let up = |v: &[f64]| client.create_from_slice(f64::as_bytes(v));
    let sync = || futures_lite::future::block_on(client.sync()).expect("device sync");
    let down = |hd: &cubecl::server::Handle| -> Vec<f64> { f64::from_bytes(&client.read_one(hd.clone()).expect("device read")).to_vec() };
    let (d_wn, d_cg, d_depth, d_ice) = (up(&g.wn), up(&g.cg), up(&g.depth), up(&g.ice));
    let (d_reflc, d_delx, d_dely, d_trnx, d_trny, d_berg) = (up(&g.reflc), up(&g.delx), up(&g.dely), up(&g.trnx), up(&g.trny), up(&g.berg));
    let d_refld = client.create_from_slice(u32::as_bytes(&g.refld));
    let nflag = vec![4u32; n];
    let d_nflag = client.create_from_slice(u32::as_bytes(&nflag));
    let at = |v: &[f64], j: usize, isp: usize| v[((isp / nth) * n + j) * nth + isp % nth];
    let rnd = |s: usize, len: usize| -> Vec<f64> { (0..len).map(|i| (((i + s) * 7919 + 13 * s + 1) % 2001) as f64 / 1000.0 - 1.0).collect() };
    let pct = |v: &mut Vec<f64>, p: f64| -> f64 {
        if v.is_empty() {
            return f64::NAN;
        }
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[((v.len() - 1) as f64 * p).round() as usize]
    };
    let names = ["open", "ice", "ref", "ice+ref"];
    // the cotangent y: spectrum and ICEF
    let r1 = rnd(3, nspec * n);
    let mut yb = vec![0f64; nspec * n];
    for j in 0..n {
        let m = (0..nspec).map(|i| at(&g.va, j, i).abs()).fold(0f64, f64::max).max(1e-300);
        for i in 0..nspec {
            let k = ((i / nth) * n + j) * nth + i % nth;
            yb[k] = r1[k] / m;
        }
    }
    let r2 = rnd(5, n);
    let ybf: Vec<f64> = (0..n).map(|j| r2[j] / g.icef[j].abs().max(1e-12)).collect();
    let rs = rnd(7, nspec * n);
    let rf = rnd(11, n);
    println!("{n} nodes ({} ice), {nk} x {nth}, {nu} threads per node; dot products <y, T x> against <A y, x>", g.ice.iter().filter(|&&c| c > 0.0).count());
    println!(
        "{:<8} {:<9} {:<8} {:>6} {:>10} {:>10} {:>22} {:>22} {:>9}",
        "kernel", "direction", "nodes", "count", "median", "max", "sum <y,Tx>", "sum <Ay,x>", "rel sum"
    );
    for (label, with_ice, with_ref) in [("ice+ref", true, true), ("ice", true, false), ("ref", false, true)] {
        let kern = IceRefKernel::<f64>::new(&client, if with_ice { Some(&ip) } else { None }, if with_ref { Some(&rp) } else { None }, nu)?;
        let adj = IceAdjCuda::new(&client, &kern)?;
        // the adjoint
        let host = IceHost {
            va: &g.va,
            wn: &g.wn,
            cg: &g.cg,
            nflag: &nflag,
            ice: &g.ice,
            icef: &g.icef,
            reflc: &g.reflc,
            refld: &g.refld,
            delx: &g.delx,
            dely: &g.dely,
            trnx: &g.trnx,
            trny: &g.trny,
            berg: &g.berg,
        };
        let mut xb = yb.clone();
        let mut xbf = ybf.clone();
        adj.adjoint_host(&host, n, dtg as f64, &mut xb, &mut xbf)?;
        let mut xb2 = yb.clone();
        let mut xbf2 = ybf.clone();
        let t_adj = adj.adjoint_host(&host, n, dtg as f64, &mut xb2, &mut xbf2)?;
        if xb2 != xb || (with_ice && xbf2 != xbf) {
            println!("  two launches of the adjoint differ");
        }
        if !with_ice {
            xbf = vec![0.0; n];
        }
        let mut t_tl = 0f64;
        for dir in ["spectrum", "ICEF", "both"] {
            if dir != "spectrum" && !with_ice {
                continue;
            }
            let dv: Vec<f64> = if dir == "ICEF" { vec![0.0; nspec * n] } else { g.va.iter().zip(&rs).map(|(a, r)| a * r).collect() };
            let df: Vec<f64> = if dir == "spectrum" { vec![0.0; n] } else { (0..n).map(|j| if g.ice[j] > 0.0 { g.icef[j] * rf[j] } else { 0.0 }).collect() };
            // the tangent
            let (d_va, d_icef, d_vad, d_icefd) = (up(&g.va), up(&g.icef), up(&dv), up(&df));
            let args = IceRefArgs {
                va: &d_va,
                wn: &d_wn,
                cg: &d_cg,
                nflag: &d_nflag,
                depth: Some(&d_depth),
                ice: Some(&d_ice),
                icef: Some(&d_icef),
                reflc: Some(&d_reflc),
                refld: Some(&d_refld),
                delx: Some(&d_delx),
                dely: Some(&d_dely),
                trnx: Some(&d_trnx),
                trny: Some(&d_trny),
                berg: Some(&d_berg),
            };
            let d = IceRefTangent { vad: &d_vad, icefd: Some(&d_icefd) };
            sync();
            let t0 = std::time::Instant::now();
            kern.launch_tl(&client, &args, &d, n, nk, nth, dtg)?;
            sync();
            t_tl = t0.elapsed().as_secs_f64();
            let (tl, tlf) = (down(&d_vad), down(&d_icefd));
            let mut es: Vec<Vec<f64>> = vec![vec![]; 4];
            let (mut sl, mut sr) = (0f64, 0f64);
            for j in 0..n {
                let mut lhs = 0f64;
                let mut rhs = 0f64;
                let mut scale = 0f64;
                for i in 0..nspec {
                    let p = at(&yb, j, i) * at(&tl, j, i);
                    lhs += p;
                    scale += p.abs();
                    rhs += at(&xb, j, i) * at(&dv, j, i);
                }
                if with_ice {
                    let p = ybf[j] * tlf[j];
                    lhs += p;
                    scale += p.abs();
                    rhs += xbf[j] * df[j];
                }
                sl += lhs;
                sr += rhs;
                es[g.kind[j]].push((lhs - rhs).abs() / scale.max(1e-300));
            }
            for (k, e) in es.iter_mut().enumerate() {
                let c = e.len();
                println!(
                    "{:<8} {:<9} {:<8} {:>6} {:>10.2e} {:>10.2e} {:>22.15e} {:>22.15e} {:>9.2e}",
                    label,
                    dir,
                    names[k],
                    c,
                    pct(&mut e.clone(), 0.5),
                    e.iter().cloned().fold(0f64, f64::max),
                    sl,
                    sr,
                    (sl - sr).abs() / sl.abs().max(1e-300)
                );
            }
        }
        println!("         adjoint kernel {t_adj:.5} s, tangent kernel {t_tl:.5} s ({:.2} times)", t_adj / t_tl);
    }
    Ok(())
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let opt = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).cloned();
    let _ = &opt;
    match (a.get(1).map(|s| s.as_str()), a.get(2)) {
        (Some("check"), Some(f)) => check(PathBuf::from(f)),
        (Some("check-gqm"), Some(f)) => check_gqm(PathBuf::from(f)),
        (Some("check-gqm-tl"), Some(f)) => {
            let p = opt("--params").map(PathBuf::from).ok_or_else(|| anyhow::anyhow!("check-gqm-tl HARNESS --params P [--h H]"))?;
            let h: f64 = opt("--h").map(|s| s.parse()).transpose()?.unwrap_or(1e-4);
            check_gqm_tl(PathBuf::from(f), p, h)
        }
        (Some("build-params"), Some(gd)) => {
            let usage = "build-params GRID_DIR NAMELISTS.nml OUT.params [--grid-nml WW3_GRID.nml] [--check BASE.params]";
            let nml = a.get(3).ok_or_else(|| anyhow::anyhow!(usage))?;
            let out = a.get(4).ok_or_else(|| anyhow::anyhow!(usage))?;
            build_params(PathBuf::from(gd), PathBuf::from(nml), PathBuf::from(out), opt("--grid-nml").map(PathBuf::from), opt("--check").map(PathBuf::from))
        }
        (Some("check-ice"), Some(f)) => {
            let usage = "check-ice HARNESS2 --params ST4.params --nml NAMELISTS.nml --grid-nml WW3_GRID.nml [--data DIR]";
            let need = |k: &str| opt(k).map(PathBuf::from).ok_or_else(|| anyhow::anyhow!(usage));
            check_ice(PathBuf::from(f), need("--params")?, need("--nml")?, need("--grid-nml")?, opt("--data").map(PathBuf::from))
        }
        (Some("tables"), Some(_)) => tables(&a[2..].iter().map(PathBuf::from).collect::<Vec<_>>()),
        (Some("params"), Some(f)) => {
            let out = a.get(3).ok_or_else(|| anyhow::anyhow!("params BASE.params OUT.params [--betamax B] [--scale-par NAME:F+NAME:F] [--gqm NAMELISTS] [--gqmdia-bound 0|1] [--tauwbug T]"))?;
            let b: Option<f64> = opt("--betamax").map(|s| s.parse()).transpose()?;
            let mut sc = vec![];
            if let Some(v) = opt("--scale-par") {
                for item in v.split('+') {
                    let (n, x) = item.split_once(':').ok_or_else(|| anyhow::anyhow!("--scale-par wants NAME:FACTOR, got {item}"))?;
                    sc.push((n.to_string(), x.parse::<f64>()?));
                }
            }
            let tb: Option<f64> = opt("--tauwbug").map(|s| s.parse()).transpose()?;
            let bd = match opt("--gqmdia-bound").as_deref() {
                None => None,
                Some("0") => Some(false),
                Some("1") => Some(true),
                Some(x) => bail!("--gqmdia-bound {x}: 0 or 1"),
            };
            params(PathBuf::from(f), PathBuf::from(out), b, &sc, opt("--gqm").map(PathBuf::from), bd, tb)
        }
        #[cfg(feature = "cubecl")]
        (Some("check-gpu"), Some(f)) => {
            let nu: usize = opt("--units").map(|s| s.parse()).transpose()?.unwrap_or(128);
            let rep: usize = opt("--replicate").map(|s| s.parse()).transpose()?.unwrap_or(1);
            let pr = a.iter().any(|x| x == "--par-red");
            let ud = a.iter().any(|x| x == "--dia-unit-dn");
            let pf = opt("--params").map(PathBuf::from);
            let nn: Option<usize> = opt("--nodes").map(|s| s.parse()).transpose()?;
            let ga: u32 = opt("--gqm-alg").map(|s| s.parse()).transpose()?.unwrap_or(2);
            if a.iter().any(|x| x == "--f64") {
                check_gpu::<f64>(PathBuf::from(f), nu, rep, pr, ud, pf, nn, ga)
            } else {
                check_gpu::<f32>(PathBuf::from(f), nu, rep, pr, ud, pf, nn, ga)
            }
        }
        #[cfg(feature = "cuda-c")]
        (Some("ptx-src"), Some(f)) => {
            // compile the CUDA C kernels of the source terms for each parameter
            // file (NVRTC, no device needed)
            for pf in std::iter::once(f.as_str()).chain(a.iter().skip(3).map(|s| s.as_str())) {
                let p = Params::read(&PathBuf::from(pf))?;
                let q = SrcePar::new(&p)?;
                let t = hww3_wave::sources::SrceTables::new(&q)?;
                let (nk, nth) = (p.i1("NK")? as usize, p.i1("NTH")? as usize);
                let ptx = hww3_wave::cuda_adj::srce_ptx(&t, nk, nth)?;
                println!(
                    "{pf}: NK {nk}, NTH {nth}, GQM {}{}, GQMDIA {}{}, TAUWBUG0 {}: PTX of {} bytes",
                    t.gqi[0] > 0,
                    if hww3_wave::cuda_adj::gqm_gathers(&t, nk, nth) { " (by gathering)" } else { "" },
                    t.gqmdia,
                    if t.gqmdia_bound { " (bounded)" } else { "" },
                    t.par[hww3_wave::sources::P_SINTAILPAR + 3] < 0.5,
                    ptx.to_src().len()
                );
            }
            Ok(())
        }
        #[cfg(all(feature = "cubecl", feature = "cuda-c"))]
        (Some("adj-src"), Some(f)) => {
            let rep: usize = opt("--replicate").map(|s| s.parse()).transpose()?.unwrap_or(1);
            let bu = opt("--betau").map(|k| (k, opt("--betau-grid").unwrap_or_else(|| "0.75:0.25:13".to_string())));
            let bd = opt("--betadu").map(|k| (k, opt("--betau-grid").unwrap_or_else(|| "0.75:0.25:13".to_string())));
            let masks: Vec<u32> = opt("--masks")
                .unwrap_or_else(|| "0,158,157,155,151,143,31,159,32,64".to_string())
                .split(',')
                .map(|x| x.trim().parse())
                .collect::<std::result::Result<_, _>>()?;
            adj_src(PathBuf::from(f), rep, bu, bd, &masks, opt("--params").map(PathBuf::from))
        }
        #[cfg(feature = "cubecl")]
        (Some("adj-dia"), Some(f)) => {
            let nu: usize = opt("--units").map(|s| s.parse()).transpose()?.unwrap_or(128);
            let rep: usize = opt("--replicate").map(|s| s.parse()).transpose()?.unwrap_or(200);
            let rb: usize = opt("--burn-replicate").map(|s| s.parse()).transpose()?.unwrap_or(4);
            let reps: usize = opt("--reps").map(|s| s.parse()).transpose()?.unwrap_or(3);
            let only = opt("--only").unwrap_or_default();
            adj_dia(PathBuf::from(f), nu, rep, rb, reps, &only, a.iter().any(|x| x == "--dia-unit-dn"))
        }
        #[cfg(feature = "cubecl")]
        (Some("check-ice-gpu"), Some(f)) => {
            let usage = "check-ice-gpu HARNESS2 --params ST4.params --nml NAMELISTS.nml --grid-nml WW3_GRID.nml --data DIR [--f64] [--units N]";
            let need = |k: &str| opt(k).map(PathBuf::from).ok_or_else(|| anyhow::anyhow!(usage));
            let nu: usize = opt("--units").map(|s| s.parse()).transpose()?.unwrap_or(128);
            let (p, nml, gn, d) = (need("--params")?, need("--nml")?, need("--grid-nml")?, need("--data")?);
            if a.iter().any(|x| x == "--f64") {
                check_ice_gpu::<f64>(PathBuf::from(f), p, nml, gn, d, nu)
            } else {
                check_ice_gpu::<f32>(PathBuf::from(f), p, nml, gn, d, nu)
            }
        }
        #[cfg(feature = "cubecl")]
        (Some("check-ice-tl"), Some(f)) => {
            let usage = "check-ice-tl HARNESS2 --params ST4.params --nml NAMELISTS.nml --grid-nml WW3_GRID.nml --data DIR [--h H] [--units N]";
            let need = |k: &str| opt(k).map(PathBuf::from).ok_or_else(|| anyhow::anyhow!(usage));
            let nu: usize = opt("--units").map(|s| s.parse()).transpose()?.unwrap_or(128);
            let h: f64 = opt("--h").map(|s| s.parse()).transpose()?.unwrap_or(1e-4);
            check_ice_tl(PathBuf::from(f), need("--params")?, need("--nml")?, need("--grid-nml")?, need("--data")?, nu, h)
        }
        #[cfg(all(feature = "cubecl", feature = "cuda-c"))]
        (Some("adj-ice"), Some(f)) => {
            let usage = "adj-ice HARNESS2 --params ST4.params --nml NAMELISTS.nml --grid-nml WW3_GRID.nml --data DIR [--units N]";
            let need = |k: &str| opt(k).map(PathBuf::from).ok_or_else(|| anyhow::anyhow!(usage));
            let nu: usize = opt("--units").map(|s| s.parse()).transpose()?.unwrap_or(64);
            adj_ice(PathBuf::from(f), need("--params")?, need("--nml")?, need("--grid-nml")?, need("--data")?, nu)
        }
        #[cfg(feature = "cubecl")]
        (Some("check-tl"), Some(f)) => {
            let nu: usize = opt("--units").map(|s| s.parse()).transpose()?.unwrap_or(128);
            let h: f64 = opt("--h").map(|s| s.parse()).transpose()?.unwrap_or(1e-4);
            let cut: f64 = opt("--tl-nlcut").map(|s| s.parse()).transpose()?.unwrap_or(0.0);
            check_tl(PathBuf::from(f), nu, h, cut, a.iter().any(|x| x == "--tl-nlnode"), a.iter().any(|x| x == "--dia-unit-dn"), opt("--params").map(PathBuf::from))
        }
        _ => bail!(
            "usage: hww3-src check HARNESS | check-gqm GQM_HARNESS.bin | check-gqm-tl HARNESS --params P [--h H] | tables BASE.params [OTHER.params ...] | params BASE.params OUT.params [--betamax B] [--scale-par NAME:F+...] [--gqm NAMELISTS] [--gqmdia-bound 0|1] [--tauwbug T] | build-params GRID_DIR NAMELISTS.nml OUT.params [--grid-nml F] [--check BASE.params] | check-ice-gpu HARNESS2 --params P --nml N --grid-nml G --data D [--f64] [--units N] | check-ice-tl HARNESS2 --params P --nml N --grid-nml G --data D [--h H] [--units N] | adj-ice HARNESS2 --params P --nml N --grid-nml G --data D [--units N] | check-gpu HARNESS [--f64] [--units N] [--replicate R] [--par-red] [--dia-unit-dn] [--params P] [--nodes N] [--gqm-alg 0|1|2] | check-tl HARNESS [--units N] [--h H] [--tl-nlcut C [--tl-nlnode]] [--dia-unit-dn] [--params P] | ptx-src PARAMS [PARAMS ...] | adj-src HARNESS [--replicate R] [--betau KNOTS:COEFS] [--betadu KNOTS:COEFS] [--betau-grid B0:DB:N] [--masks M,...] [--params P] | adj-dia HARNESS [--units N] [--replicate R] [--burn-replicate RB] [--reps K] [--only cubecl|burn] [--dia-unit-dn]"
        ),
    }
}

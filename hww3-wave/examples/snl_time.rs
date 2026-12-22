//! CPU time of the nonlinear interactions and of the whole source step of
//! HWW3 (double precision) on the nodes of a source-term harness, shared
//! among the rayon threads (`RAYON_NUM_THREADS`): the counterpart of
//! `harness/snl_time_harness.F90`, which times the routines of WW3 on the
//! same spectra.
//!
//! `snl_time HARNESS REPS PARAMS [PARAMS ...]`: for each parameter file (the
//! DIA, the GQM or GQMDIA = 1, see `hww3-src params --gqm`), the wall time
//! per node of one call of the nonlinear term and of one source step, with
//! the mean number of dynamic sub-steps.

use anyhow::{bail, Context, Result};
use hww3_wave::harness::{Harness, Params};
use hww3_wave::sources::{snl1, snl_gqmdia, srce, SrceIn, SrcePar};
use rayon::prelude::*;
use std::path::Path;
use std::time::Instant;

/// One harness node in double precision.
struct Node {
    inp: SrceIn,
    spec: Vec<f64>,
    wn: Vec<f64>,
    cg: Vec<f64>,
    ustar: f64,
    emean: f64,
    kdmean: f64,
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.len() < 3 {
        bail!("usage: snl_time HARNESS REPS PARAMS [PARAMS ...]");
    }
    let h = Harness::read(Path::new(&a[0]))?;
    let reps: usize = a[1].parse().context("REPS")?;
    let f = |v: &[f32]| -> Vec<f64> { v.iter().map(|&x| x as f64).collect() };
    let nodes: Vec<Node> = h
        .nodes
        .iter()
        .map(|n| {
            let v = &n.inputs.v;
            Node {
                inp: SrceIn {
                    start: false,
                    dtg: h.dtg as f64,
                    depth: v[0] as f64,
                    u10: v[3] as f64,
                    u10dir: v[4] as f64,
                    ice: v[7] as f64,
                    d50: v[10] as f64,
                    psic: v[11] as f64,
                    coef: v[8] as f64,
                },
                spec: f(&n.inputs.spec),
                wn: f(&n.inputs.wn),
                cg: f(&n.inputs.cg),
                ustar: v[5] as f64,
                emean: n.spr4a.v[0] as f64,
                kdmean: n.spr4a.v[3] as f64 * v[1] as f64,
            }
        })
        .collect();
    let calls = (reps * nodes.len()) as f64;
    println!("{} nodes, NK {}, NTH {}, {} threads, {reps} reps", nodes.len(), h.nk, h.nth, rayon::current_num_threads());
    for file in &a[2..] {
        let p = Params::read(Path::new(file))?;
        if (p.i1("NK")? as usize, p.i1("NTH")? as usize) != (h.nk, h.nth) {
            bail!("{file} is on another spectral grid than the harness");
        }
        let q = SrcePar::new(&p)?;
        let sig = &q.st.sig[1..=h.nk];
        // the selection of sources::srce at the first sub-step
        let snl = |n: &Node| -> f64 {
            let (wd, wg) = match (&q.gqm, q.gqmdia) {
                (Some(_), Some((ht, wt))) => snl_gqmdia(n.emean, n.inp.u10, ht, wt),
                (Some(_), None) => (0.0, 1.0),
                (None, _) => (1.0, 0.0),
            };
            let mut c = 0.0;
            if wd != 0.0 {
                c += wd * snl1(&q.dia, &n.spec, &n.cg, n.kdmean).0[0];
            }
            if wg != 0.0 {
                c += wg * q.gqm.as_ref().map_or(0.0, |g| g.snl(&n.spec, &n.cg, sig, q.st.dth).0[0]);
            }
            c
        };
        let sweep = || -> f64 { nodes.par_iter().with_max_len(8).map(snl).sum() };
        let step = |n: &Node| -> (usize, f64) {
            let mut x = n.spec.clone();
            let o = srce(&q, &n.inp, &mut x, &n.wn, &n.cg, n.ustar);
            (o.nsteps, x[0])
        };
        let mut chk = sweep();
        let t = Instant::now();
        for _ in 0..reps {
            chk += sweep();
        }
        let t_snl = t.elapsed().as_secs_f64() / calls * 1e6;
        let t = Instant::now();
        let mut ns = 0;
        for _ in 0..reps {
            let (n, c) = nodes.par_iter().with_max_len(8).map(step).reduce(|| (0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));
            ns += n;
            chk += c;
        }
        let t_step = t.elapsed().as_secs_f64() / calls * 1e6;
        println!(
            "{file}: snl {t_snl:.3} us per node and call, source step {t_step:.3} us per node, {:.2} sub-steps, checksum {chk:.5e}",
            ns as f64 / calls
        );
    }
    Ok(())
}

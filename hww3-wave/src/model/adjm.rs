//! Milestone M4: the CUDA C adjoint of the propagation ([`crate::cuda_prop`])
//! on the buffers of the model. CubeCL and `cudarc` share the primary context
//! of the device, so the CUDA C kernels run on the raw pointers of the
//! model's buffers (`get_resource`), with a synchronisation of each side
//! before the other reads.

use super::*;
use crate::adjoint::Lcg;
use crate::cuda_prop::{GeoPtrs, Ktp3Ptrs, PropCuda};

mod lean;

// The CUDA server of CubeCL, for `get_resource` (CubeCL 0.11 exports the
// `Runtime` trait to its macros only).
type CudaSrv = <cubecl::cuda::CudaRuntime as cubecl::__private::Runtime>::Server;

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

impl<F: Real> Model<F> {
    /// The raw device pointer of a buffer of the model.
    pub(crate) fn dptr(&self, h: &Handle) -> u64 {
        self.client.get_resource::<CudaSrv>(h.clone()).expect("a CUDA buffer").resource().ptr
    }

    /// The arrays of `W3KTP3` for [`PropCuda::theta`] and [`PropCuda::kshift`].
    pub(crate) fn ktp3_ptrs(&self) -> Ktp3Ptrs {
        Ktp3Ptrs {
            wn: self.dptr(&self.d_wn),
            cg: self.dptr(&self.d_cg),
            sig: self.dptr(&self.d_sig),
            dsip: self.dptr(&self.d_dsip),
            dw: self.dptr(&self.d_dw),
            dddx: self.dptr(&self.d_dddx),
            dddy: self.dptr(&self.d_dddy),
            cx: self.dptr(&self.d_cx),
            cy: self.dptr(&self.d_cy),
            dcxdx: self.dptr(&self.d_dcxdx),
            dcxdy: self.dptr(&self.d_dcxdy),
            dcydx: self.dptr(&self.d_dcydx),
            dcydy: self.dptr(&self.d_dcydy),
            cthg0: self.dptr(&self.d_cthg0),
            nflag: self.dptr(&self.d_nflag),
            ecos: self.dptr(&self.d_ecos),
            esin: self.dptr(&self.d_esin),
            es2: self.dptr(&self.d_es2),
            ec2: self.dptr(&self.d_ec2),
            esc: self.dptr(&self.d_esc),
            ctmax: self.cfg.ctmax as f64,
            flcur: if self.cur.is_some() { 1.0 } else { 0.0 },
            fachfa: self.sp.fachfa as f64,
            dmin: self.dmin as f64,
            np: self.np as u32,
        }
    }

    /// The arrays of the geographic sub-steps for [`PropCuda::geographic_adj`].
    pub(crate) fn geo_ptrs(&self) -> GeoPtrs {
        let (rd10, rd20) = self.boundary_rd();
        GeoPtrs {
            coef: self.dptr(&self.d_coef),
            ccoef: self.dptr(&self.d_ccoef),
            ecos: self.dptr(&self.d_ecos),
            esin: self.dptr(&self.d_esin),
            dtk: self.dptr(&self.d_dtk),
            iter: self.dptr(&self.d_iter),
            si_inv: self.dptr(&self.d_si_inv),
            mlo: self.dptr(&self.d_mlo),
            mhi: self.dptr(&self.d_mhi),
            start: self.dptr(&self.d_start),
            slot: self.dptr(&self.d_slot),
            bidx: self.dptr(&self.d_bidx),
            ine: self.dptr(&self.d_ine),
            bb0: self.dptr(&self.d_bb0),
            bbn: self.dptr(&self.d_bbn),
            clats: self.dptr(&self.d_clats),
            rd10: rd10 as f64,
            rd20: rd20 as f64,
            dtg: self.cfg.dtg as f64,
            np: self.np as u32,
            ne: self.ne as u32,
            ridx: self.dptr(&self.d_ridx),
            rcoef: self.rg.as_ref().map_or(self.dptr(&self.d_ridx), |r| self.dptr(&r.d_rcoef)),
            rccoef: self.rg.as_ref().map_or(self.dptr(&self.d_ridx), |r| self.dptr(&r.d_rccoef)),
            rtri: self.rg.as_ref().map_or(self.dptr(&self.d_ridx), |r| self.dptr(&r.d_rtri)),
            rratio: self.rg.as_ref().map_or(self.dptr(&self.d_ridx), |r| self.dptr(&r.d_rratio)),
            rshift: self.rg.as_ref().map_or(self.dptr(&self.d_ridx), |r| self.dptr(&r.d_rshift)),
            rw: self.rg.as_ref().map_or(self.dptr(&self.d_ridx), |r| self.dptr(&r.d_rw)),
            rnodes: self.rg.as_ref().map_or(self.dptr(&self.d_ridx), |r| self.dptr(&r.d_rnodes)),
            rstart: self.rg.as_ref().map_or(self.dptr(&self.d_ridx), |r| self.dptr(&r.d_rstart)),
            rslot: self.rg.as_ref().map_or(self.dptr(&self.d_ridx), |r| self.dptr(&r.d_rslot)),
            nr: self.rg.as_ref().map_or(0, |r| r.nr as u32),
            nrn: self.rg.as_ref().map_or(0, |r| r.nrn as u32),
        }
    }

    /// The arrays of the UQ scheme of the step for
    /// [`crate::cuda_uq::UqAdjCuda`], if the model runs it.
    /// The arrays of the UQ scheme for [`crate::cuda_uq::UqAdjCuda`], with
    /// `bb` the cotangents of the boundary data (none: they do not depend on
    /// the state).
    pub(crate) fn uq_ptrs(&self, bb: Option<(u64, u64)>) -> Option<crate::cuda_uq::UqPtrs> {
        let u = self.uq.as_ref()?;
        let (dt0, dtn) = self.boundary_rd();
        let pp = &u.pg.params;
        Some(crate::cuda_uq::UqPtrs {
            gsea: self.dptr(&u.d_gsea),
            ksea: self.dptr(&u.d_ksea),
            gfl: self.dptr(&u.d_gfl),
            gpos: self.dptr(&u.d_gpos),
            atrn: self.dptr(&u.d_atrn),
            met: [0, 1, 2, 3, 4, 5].map(|j| self.dptr(&u.d_met[j])),
            ptab: self.dptr(&u.d_ptab),
            cg: self.dptr(&self.d_cg),
            cx: self.dptr(&self.d_cx),
            cy: self.dptr(&self.d_cy),
            bsea: self.dptr(&self.d_bnode),
            bb0: self.dptr(&self.d_bb0),
            bbn: self.dptr(&self.d_bbn),
            bb0b: bb.map_or(0, |b| b.0),
            bbnb: bb.map_or(0, |b| b.1),
            np: self.np as u32,
            nx: u.tables.nx as u32,
            ny: u.tables.ny as u32,
            closed: u.tables.closed,
            flcur: self.cur.is_some(),
            flcx: self.cfg.flcx && pp.flcx,
            flcy: self.cfg.flcx && pp.flcy,
            nbnd: self.nbnd as u32,
            dt0,
            dtn,
            dtg: self.cfg.dtg,
        })
    }

    /// The adjoint of the geographic step of frequency `ik`: `va` the spectra
    /// before it, `ab` the cotangent after it, replaced by that before it;
    /// the UQ scheme with `ku` when the model runs it, otherwise the N scheme
    /// on the triangles. With the UQ scheme and boundary data that depend on
    /// the state (coupled grids), `bb` gets the cotangents of `BBPI0 / CG`
    /// and `BBPIN / CG` added.
    pub(crate) fn geographic_adj(&self, pc: &PropCuda, ku: Option<&crate::cuda_uq::UqAdjCuda>, ik: usize, va: u64, ab: u64, bb: Option<(u64, u64)>) -> Result<()> {
        match (ku, self.uq.as_ref(), self.uq_ptrs(bb)) {
            (Some(ku), Some(u), Some(p)) => {
                let secs = (self.time.secs() - Time(self.time.0, 0).secs()) as f64;
                let yf0 = crate::uqgrid::yfirst(secs, self.cfg.dtg as f64);
                self.sync();
                ku.geographic_adj(&p, ik, u.max_ntloc(ik), yf0, va, ab)?;
            }
            (None, Some(_), _) => bail!("the adjoint of the UQ scheme needs its kernels"),
            _ => {
                // the coefficients of frequency ik, written by CubeCL before
                // the CUDA C kernels read them
                self.coef_for(ik);
                self.sync();
                let g = self.geo_ptrs();
                pc.geographic_adj(ik, self.max_iter(ik) as usize, va, ab, self.dptr(&self.d_cg), &g)?;
            }
        }
        Ok(())
    }

    /// The adjoint of one call of `W3KTP3` ([`Model::ktp3`]): `va` the
    /// spectra before the call (the CUDA C value of the first part is
    /// recomputed from it into `work`), `ab` the cotangent after the call,
    /// replaced by the cotangent before it.
    pub(crate) fn ktp3_adj(&self, pc: &PropCuda, va: &Handle, work: &Handle, ab: &Handle, facth: f32, fack: f32) -> Result<()> {
        let kp = self.ktp3_ptrs();
        let (pva, pw, pab) = (self.dptr(va), self.dptr(work), self.dptr(ab));
        let n = self.nk * self.np * self.nth;
        let k_first = self.itstep % 2 == 0;
        let (th, kk) = (self.cfg.flcth, self.cfg.flck);
        self.sync();
        unsafe {
            cudarc::driver::result::memcpy_dtod_async(pw, pva, n * 8, pc.st.cu_stream())?;
        }
        if k_first {
            if kk {
                pc.kshift(pw, None, &kp, fack as f64)?;
            }
            if th {
                pc.theta(pw, Some(pab), &kp, facth as f64)?;
            }
            if kk {
                pc.kshift(pva, Some(pab), &kp, fack as f64)?;
            }
        } else {
            if th {
                pc.theta(pw, None, &kp, facth as f64)?;
            }
            if kk {
                pc.kshift(pw, Some(pab), &kp, fack as f64)?;
            }
            if th {
                pc.theta(pva, Some(pab), &kp, facth as f64)?;
            }
        }
        pc.st.synchronize()?;
        Ok(())
    }

    /// For the checks of the adjoint of boundary data that depend on the
    /// state, as in the coupled grids (`hww3-prop adj-prop --boundary`,
    /// `adj-step --boundary`): the boundary points of a structured grid
    /// (`MAPSTA = 2`) get `BBPI0 / CG` at the time of the model and
    /// `BBPIN / CG` two hours later, the spectra of the model at those points
    /// (the mean spectrum of the sea points at those where it is zero, as in
    /// a grid run alone, which gets no boundary data) over their group
    /// velocity times random factors in [0.5, 1.5], and random tangents
    /// relative to them. Returns the number of boundary points and the
    /// number of them whose spectra were zero.
    pub fn uq_boundary_test_data(&mut self) -> Result<(usize, usize)> {
        if self.uq.is_none() {
            bail!("boundary data that depend on the state need the UQ scheme of a structured grid");
        }
        let nb = self.uq_boundary_init();
        if nb == 0 {
            bail!("the grid has no boundary points (MAPSTA = 2)");
        }
        let (np, nk, nth) = (self.np, self.nk, self.nth);
        let nspec = nk * nth;
        let va = self.download_f64(&self.d_va);
        let cg = self.download_f64(&self.d_cg);
        let mut rng = Lcg(2028);
        let bnode = self.bnode.clone();
        // the spectrum of a boundary point, or the mean spectrum of the sea
        // points where it is zero (a grid run alone gets no boundary data,
        // and its boundary points may hold none)
        let mut mean = vec![0.0; nspec];
        for ik in 0..nk {
            for i in 0..np {
                for th in 0..nth {
                    mean[ik * nth + th] += va[(ik * np + i) * nth + th] / np as f64;
                }
            }
        }
        let empty: Vec<bool> = bnode.iter().map(|&i| (0..nspec).all(|isp| va[((isp / nth) * np + i as usize) * nth + isp % nth] == 0.0)).collect();
        let nempty = empty.iter().filter(|&&e| e).count();
        let data = |rng: &mut Lcg| -> (Vec<f64>, Vec<f64>) {
            let r = rng.vec(nb * nspec, 0.5, 1.5);
            let v: Vec<f64> = (0..nb * nspec)
                .map(|o| {
                    let (b, isp) = (o / nspec, o % nspec);
                    let (ik, th) = (isp / nth, isp % nth);
                    let i = bnode[b] as usize;
                    let e = if empty[b] { mean[isp] } else { va[(ik * np + i) * nth + th] };
                    e / cg[(ik + 1) * np + i] * r[o]
                })
                .collect();
            let d = rng.vec(nb * nspec, -1.0, 1.0).iter().zip(&v).map(|(a, b)| a * b).collect();
            (v, d)
        };
        let t = self.time;
        for tt in [t, Time::from_secs(t.secs() + 7200)] {
            let (v, d) = data(&mut rng);
            let (hv, hd) = (self.upd(&v), self.upd(&d));
            self.uq_push_boundary(hv, Some(hd), tt);
        }
        Ok((nb, nempty))
    }

    /// Milestone M4 (`hww3-prop adj-prop`): the dot-product tests of the CUDA
    /// C adjoint of the propagation against the tangent kernels of
    /// [`crate::prop_tl`] on the state after [`Model::prepare`], for the
    /// refraction, the frequency shift, the geographic propagation of three
    /// frequencies and the whole propagation of the step
    /// ([`Model::propagate`]): `<adjoint(y), x>` against `<y, tangent(x)>`
    /// for random `x` (relative to the spectra) and `y`, with the times of
    /// the tangent and of the adjoint.
    ///
    /// `only` keeps the parts named (`theta`, `k`, `geo`, `propagate`). On a
    /// structured grid with boundary data that depend on the state
    /// ([`Model::uq_boundary_test_data`]), `x` also changes `BBPI0 / CG` and
    /// `BBPIN / CG` along their tangents, and `<adjoint(y), x>` adds the
    /// products of their cotangents.
    pub fn adj_prop_check(&mut self, only: Option<&[String]>) -> Result<serde_json::Value> {
        if std::mem::size_of::<F>() != 8 {
            bail!("adj-prop needs the model in double precision (--f64)");
        }
        let (np, ne, nk, nth) = (self.np, self.ne, self.nk, self.nth);
        let n = np * nth;
        let ntot = nk * n;
        let (ntloc, itloch, facth, fack) = self.prepare()?;
        let pc = PropCuda::new(nk, nth)?;
        let ku = if self.uq.is_some() { Some(crate::cuda_uq::UqAdjCuda::new(nk, nth)?) } else { None };
        let va0 = self.download_f64(&self.d_va);
        let mut rng = Lcg(2026);
        let dva: Vec<f64> = rng.vec(ntot, -1.0, 1.0).iter().zip(&va0).map(|(r, x)| r * x).collect();
        let ybar = rng.vec(ntot, -1.0, 1.0);
        let fb = std::mem::size_of::<F>();
        let e = |k: usize| self.client.empty(k.max(1) * fb);
        // the tangent of the model if it has one (a model of the UQ scheme is
        // built with one, for the tangent buffers of the scheme), otherwise
        // one for the check; its spectra are set for each part
        let ours = self.tl.is_none();
        if ours {
            self.tl = Some(Tangent {
                wind: false,
                d_vad: e(1),
                d_dac: e(n),
                d_dac2: e(n),
                d_dut: e(ne * nth),
                d_du10: e(np),
                d_du10d: e(np),
                d_dlnb: e(np),
                d_dpar: e(1),
                d_dtauhf: e(1),
                d_dhs: e(np),
                d_dt02: e(np),
                d_den: e(np),
            });
        }
        // the tangents of the boundary data, with their cotangents
        let nbs = self.nbnd * nk * nth;
        let dbb = match (&self.uq, &self.tl_bb) {
            (Some(_), Some((d0, dn))) if self.nbnd > 0 => Some((self.download_f64(d0), self.download_f64(dn))),
            _ => None,
        };
        let mut rows = vec![];
        let geo_ik = [0usize, nk / 2, nk - 1];
        let mut parts: Vec<(String, Option<usize>)> = vec![("theta".into(), None), ("k".into(), None)];
        if self.cfg.flcx {
            for ik in geo_ik {
                parts.push((format!("geographic ik={ik}"), Some(ik)));
            }
        }
        parts.push(("propagate".into(), None));
        if let Some(o) = only {
            parts.retain(|(name, gik)| o.iter().any(|x| x == name.as_str() || (x == "geo" && gik.is_some())));
        }
        println!(
            "adj-prop at {}: NTLOC {ntloc}, ITLOCH {itloch}, FACTH {facth}, FACK {fack}, refraction {}, frequency shift {}, geographic {}",
            self.time, self.cfg.flcth, self.cfg.flck, self.cfg.flcx
        );
        println!("{:<22} {:>14} {:>14} {:>10} {:>10} {:>10}", "part", "<adj(y),x>", "<y,tl(x)>", "rel", "tl (s)", "adj (s)");
        for (name, gik) in parts {
            // the tangent from va0 along dva
            self.d_va = self.upd(&va0);
            let h = self.upd(&dva);
            if let Some(t) = self.tl.as_mut() {
                t.d_vad = h;
            }
            self.sync();
            let t0 = std::time::Instant::now();
            match (name.as_str(), gik) {
                ("theta", _) => self.ktp3_theta(facth),
                ("k", _) => self.ktp3_k(fack),
                (_, Some(ik)) => self.geographic(ik),
                _ => self.propagate(ntloc, itloch, facth, fack),
            }
            self.sync();
            let t_tl = t0.elapsed().as_secs_f64();
            let tlout = self.download_f64(&self.tl.as_ref().expect("tangent").d_vad);
            let rhs = dot(&ybar, &tlout);
            // the adjoint of ybar at va0
            let d_va0 = self.upd(&va0);
            let d_ab = self.upd(&ybar);
            let d_w = if gik.is_some() { self.client.empty(8) } else { self.upd(&va0) };
            let bbb = match dbb {
                Some(_) => Some((pc.st.alloc_zeros::<f64>(nbs)?, pc.st.alloc_zeros::<f64>(nbs)?)),
                None => None,
            };
            let pbb = bbb.as_ref().map(|(a, b)| (raw_ptr(a, &pc.st), raw_ptr(b, &pc.st)));
            self.sync();
            let t1 = std::time::Instant::now();
            let kp = self.ktp3_ptrs();
            match (name.as_str(), gik) {
                ("theta", _) => {
                    pc.theta(self.dptr(&d_va0), Some(self.dptr(&d_ab)), &kp, facth as f64)?;
                    pc.st.synchronize()?;
                }
                ("k", _) => {
                    pc.kshift(self.dptr(&d_va0), Some(self.dptr(&d_ab)), &kp, fack as f64)?;
                    pc.st.synchronize()?;
                }
                (_, Some(ik)) => {
                    self.geographic_adj(&pc, ku.as_ref(), ik, self.dptr(&d_va0), self.dptr(&d_ab), pbb)?;
                }
                _ => {
                    // the values of the step from va0 (the model without its
                    // tangent), the spectra kept before each W3KTP3 call and
                    // before the geographic propagation, then the transposes
                    let tl = self.tl.take();
                    self.d_va = self.upd(&va0);
                    let mut before = vec![];
                    for _ in 0..itloch {
                        before.push(self.upd(&self.download_f64(&self.d_va)));
                        self.ktp3(facth, fack);
                    }
                    let d_g = self.upd(&self.download_f64(&self.d_va));
                    if self.cfg.flcx {
                        for ik in 0..nk {
                            self.geographic(ik);
                        }
                    }
                    for _ in itloch..ntloc {
                        before.push(self.upd(&self.download_f64(&self.d_va)));
                        self.ktp3(facth, fack);
                    }
                    self.tl = tl;
                    self.sync();
                    for c in (itloch..ntloc).rev() {
                        self.ktp3_adj(&pc, &before[c], &d_w, &d_ab, facth, fack)?;
                    }
                    if self.cfg.flcx {
                        for ik in (0..nk).rev() {
                            self.geographic_adj(&pc, ku.as_ref(), ik, self.dptr(&d_g), self.dptr(&d_ab), pbb)?;
                        }
                    }
                    for c in (0..itloch).rev() {
                        self.ktp3_adj(&pc, &before[c], &d_w, &d_ab, facth, fack)?;
                    }
                }
            }
            let t_adj = t1.elapsed().as_secs_f64();
            let abar = self.download_f64(&d_ab);
            let mut lhs = dot(&abar, &dva);
            if let (Some((b0, bn)), Some((d0, dn))) = (bbb.as_ref(), dbb.as_ref()) {
                lhs += dot(&pc.st.clone_dtoh(b0)?, d0) + dot(&pc.st.clone_dtoh(bn)?, dn);
            }
            let rel = (lhs - rhs).abs() / rhs.abs().max(1e-300);
            println!("{name:<22} {lhs:>14.6e} {rhs:>14.6e} {rel:>10.2e} {t_tl:>10.4} {t_adj:>10.4}");
            rows.push(serde_json::json!({"part": name, "adj": lhs, "tl": rhs, "rel": rel, "t_tl": t_tl, "t_adj": t_adj}));
        }
        if ours {
            self.tl = None;
        }
        self.d_va = self.upd(&va0);
        Ok(serde_json::json!({"time": self.time.to_string(), "ntloc": ntloc, "itloch": itloch, "uq": self.uq.is_some(), "boundary": dbb.is_some(), "rows": rows}))
    }
}

// ---------------------------------------------------------------------------
// Checkpoints of the model and the adjoint of a whole step
// ---------------------------------------------------------------------------

/// The state of the model at the start of a step, all that a step reads from
/// the steps before it: a checkpoint of the adjoint. The spectra, wavenumbers
/// and group speeds are kept exactly (double precision), with the floe
/// diameter `ICEF` of the ice step; the forcing readers are kept as the times
/// of their records and reopened on restore.
pub struct Snap {
    pub(crate) time: Time,
    itstep: u64,
    pub(crate) va: Vec<f64>,
    /// A bound of the dynamic sub-steps of the source terms of each node in
    /// the step (known once the step has run; empty otherwise).
    pub(crate) nsub: Vec<u32>,
    /// The end of the step (known once the step has run).
    pub(crate) t_end: Option<Time>,
    /// The global steps of the UQ scheme (`W3Steps` carries the call under
    /// way from step to step).
    uq_steps: Option<crate::uqgrid::W3Steps>,
    /// The global steps of `W3WAVE` on an unstructured grid with
    /// `Config::dtmax_steps` (the call under way, as `uq_steps`).
    ug_steps: Option<crate::uqgrid::W3Steps>,
    /// `BBPI0 / CG` and `BBPIN / CG` of a structured grid fed by another one
    /// (in double precision; their times in `tbpi0`, `tbpin`).
    uq_bb: Option<(Vec<f64>, Vec<f64>)>,
    wn: Vec<f64>,
    pub(crate) cg: Vec<f64>,
    icef: Vec<f64>,
    dw: Vec<f32>,
    wlv: Vec<f32>,
    mapsta: Vec<i32>,
    mapst2: Vec<i32>,
    ice_c: Vec<f32>,
    tlev: Time,
    tice: Time,
    lev: Option<(Option<Time>, bool)>,
    ice: Option<(Option<Time>, bool)>,
    tc0: Option<Time>,
    tcn: Option<Time>,
    c0: (Vec<f32>, Vec<f32>),
    cn: (Vec<f32>, Vec<f32>),
    tw0: Option<Time>,
    twn: Option<Time>,
    w0: (Vec<f32>, Vec<f32>),
    wnx: (Vec<f32>, Vec<f32>),
    /// With `BETAMAX(dU/dt)`, the record of the wind file before `tw0` (its
    /// time and speeds); `None` in a state read from disk, which finds it in
    /// the file.
    wprev: Option<(Time, Vec<f32>)>,
    tbpi0: Option<Time>,
    tbpin: Option<Time>,
    bbpi0: Vec<f32>,
    bbpin: Vec<f32>,
}

impl Snap {
    /// Host memory of the checkpoint (bytes).
    pub fn bytes(&self) -> usize {
        8 * (self.va.len() + self.wn.len() + self.cg.len() + self.icef.len())
            + 4 * (self.dw.len() + self.wlv.len() + self.mapsta.len() + self.mapst2.len() + self.ice_c.len())
            + 4 * (self.c0.0.len() * 4 + self.w0.0.len() * 4 + self.bbpi0.len() + self.bbpin.len())
            + self.wprev.as_ref().map_or(0, |(_, v)| 4 * v.len())
            + self.uq_bb.as_ref().map_or(0, |(a, b)| 8 * (a.len() + b.len()))
    }

    /// Model time at the start of the step.
    pub fn time(&self) -> Time {
        self.time
    }
}

/// The record of the wind file `p` before `tw0`: its time and wind speeds
/// (for `BETAMAX(dU/dt)` after a state read from disk); `None` at the start
/// of the file or without `tw0`.
fn wind_record_before(p: &PathBuf, tw0: Option<Time>) -> Result<Option<(Time, Vec<f32>)>> {
    let Some(t0) = tw0 else { return Ok(None) };
    let mut f = Fields::open(p)?;
    let mut last = None;
    while f.advance()? {
        let (t, v) = f.next.take().expect("a record");
        if t >= t0 {
            break;
        }
        last = Some((t, v));
    }
    Ok(last.map(|(t, v)| (t, record_speeds(&v[0], &v[1]))))
}

/// A forcing file reopened and read up to the record of time `until` (none:
/// nothing read), then to its end when `eof`.
fn reopen(p: &PathBuf, until: Option<Time>, eof: bool) -> Result<Fields> {
    let mut f = Fields::open(p)?;
    if let Some(t) = until {
        loop {
            if !f.advance()? {
                bail!("{}: no record at {t}", p.display());
            }
            if f.tnext() == Some(t) {
                break;
            }
        }
    }
    if eof {
        while f.advance()? {}
    }
    Ok(f)
}

/// The cotangents of the boundary data of a grid fed by another one
/// (`BBPI0 / CG`, `BBPIN / CG`, `[b nspec + isp]`), added to by the adjoint
/// of the UQ scheme.
pub struct BoundaryBar {
    /// The cotangent of `BBPI0 / CG`.
    pub b0: cudarc::driver::CudaSlice<f64>,
    /// The cotangent of `BBPIN / CG`.
    pub bn: cudarc::driver::CudaSlice<f64>,
}

impl std::fmt::Debug for BoundaryBar {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "BoundaryBar({} values)", self.b0.len())
    }
}

impl BoundaryBar {
    /// Zero cotangents of `n` values on the stream `st`.
    pub fn zeros(st: &std::sync::Arc<cudarc::driver::CudaStream>, n: usize) -> Result<BoundaryBar> {
        Ok(BoundaryBar { b0: st.alloc_zeros::<f64>(n)?, bn: st.alloc_zeros::<f64>(n)? })
    }

    /// The raw pointers of the two cotangents.
    pub fn ptrs(&self, st: &cudarc::driver::CudaStream) -> (u64, u64) {
        (raw_ptr(&self.b0, st), raw_ptr(&self.bn, st))
    }
}

/// The cotangents gathered over the steps by the adjoint.
#[derive(Debug)]
pub struct StepBar {
    /// Cotangents of `BETAMAX`, `SDSC2`, `NLPROP`, `BJGAM` and of the
    /// coefficients of `BETAMAX(U)` ([`crate::cuda_adj::NPB`] values, summed
    /// over the nodes and the steps).
    pub par: Vec<f64>,
    /// Cotangents of the coefficients `d_k` of `BETAMAX(dU/dt)`
    /// ([`crate::sources::BU_MAXK`] values, summed over the nodes and the
    /// steps; zeros without it).
    pub bdu: Vec<f64>,
    /// Time of the adjoint of the source terms, of the propagation and of the
    /// recomputed steps (s).
    pub secs: [f64; 3],
    /// Time of the value runs of the driver (the run keeping the
    /// checkpoints of the segments, then the segments run again keeping the
    /// checkpoints of their steps) and of the checkpoints themselves (s).
    pub secs_runs: [f64; 3],
    /// Cotangent of the floe diameter `ICEF` (per node) at the start of the
    /// steps taken back so far; empty without the ice step.
    pub icef: Vec<f64>,
    /// The parts of the adjoint steps ([`STEP_PARTS`], s).
    pub parts: [f64; 8],
    /// Time the driver waited for the copies of the checkpoints to the host
    /// (s; part of the time of the checkpoints).
    pub wait: f64,
    /// The adjoint of the source terms: the time of its value passes and of
    /// its adjoint kernel (s), its batches of nodes, the batches run again
    /// (a node with more sub-steps than its tape held) and the steps whose
    /// sub-steps were counted by a value pass of their own.
    pub srce: [f64; 5],
    /// The cotangents of the boundary data of a grid fed by another one (the
    /// UQ scheme with boundary data that depend on the state); `None`: they
    /// do not depend on the state.
    pub bb: Option<BoundaryBar>,
    /// The steps taken back with the tight plan of the memory
    /// ([`StepAdj::tight`]).
    pub tight: usize,
    /// The least free memory of the device seen in the adjoint steps
    /// (bytes; `usize::MAX`: none seen yet).
    pub free_min: usize,
    /// The smallest bound of the tape of a batch of the adjoint of the
    /// source terms taken ([`crate::cuda_adj::AdjInfo::tape_cap`], bytes;
    /// `usize::MAX`: none yet).
    pub tape_cap: usize,
    /// The steps taken back with the lean plan of the memory
    /// ([`StepAdj::lean`]), their batches of nodes in all, the largest batch
    /// and the geographic sub-steps recomputed for want of room to keep
    /// them.
    pub lean: usize,
    /// See [`StepBar::lean`].
    pub lean_batches: usize,
    /// See [`StepBar::lean`].
    pub lean_cap: usize,
    /// See [`StepBar::lean`].
    pub geo_again: usize,
    /// The cotangents per node, when asked for (`Model::step_bar`).
    pub fields: Option<NodeFields>,
}

/// The cotangents per node of the inputs of the source terms, summed over
/// the steps taken back: the gradient of the cost for controls that are
/// fields (a parameter, the wind, per node or per region), whatever their
/// basis.
#[derive(Debug)]
pub struct NodeFields {
    /// The parameters of the source terms ([`crate::cuda_adj::NPB`] per
    /// node, as [`StepBar::par`]).
    pub par: Vec<f64>,
    /// The cotangent of a relative change of the forcing wind of the node
    /// at every step (before `WCOR` and the current, as the tangent `WIND`
    /// of a run changes it).
    pub wind: Vec<f64>,
    /// The cotangent of the direction of the wind the source terms see
    /// (rad) at every step.
    pub wdir: Vec<f64>,
}

impl StepBar {
    /// The cotangents of the parameters of the source terms of the nodes
    /// `i0 ..` of a step (`pb`, [`crate::cuda_adj::NPB`] per node) added to
    /// [`StepBar::par`]; with [`StepBar::fields`], those per node too, with
    /// those of the wind speed `ub` and direction `udb` the source terms
    /// see, and the tangents `du`, `dd` of that speed and direction along a
    /// relative change of the forcing wind.
    fn add_source(&mut self, i0: usize, pb: &[f64], ub: &[f64], udb: &[f64], du: &[f64], dd: &[f64]) {
        use crate::cuda_adj::NPB;
        let nb = pb.len() / NPB;
        for i in 0..nb {
            for j in 0..NPB {
                self.par[j] += pb[i * NPB + j];
            }
        }
        if let Some(f) = self.fields.as_mut() {
            for (a, b) in f.par[i0 * NPB..(i0 + nb) * NPB].iter_mut().zip(pb) {
                *a += b;
            }
            for i in 0..nb {
                f.wind[i0 + i] += ub[i] * du[i] + udb[i] * dd[i];
                f.wdir[i0 + i] += udb[i];
            }
        }
    }

    /// `BETAMAX(dU/dt)` (`bd`): the cotangents of its coefficients from
    /// those of the source terms of the nodes `i0 ..` of a step (`pb`), the
    /// trends `udot` of the step (all the nodes) and `BETAMAX` of the run
    /// `bbeta`. With it on, `pb[0] bbeta` is the cotangent of `ln BETAMAX` of
    /// the node, so that of `d_k` is its sum times the hat function `k` of
    /// the trend; with [`StepBar::fields`], the cotangent of a relative
    /// change of the forcing wind gets that of the trend it scales.
    fn add_betadu(&mut self, i0: usize, pb: &[f64], udot: &[f64], bbeta: f64, bd: &crate::sources::BetaDu) {
        use crate::cuda_adj::NPB;
        let nb = pb.len() / NPB;
        let nk = bd.knots.len();
        for i in 0..nb {
            let g = pb[i * NPB] * bbeta;
            let r = udot[i0 + i];
            for k in 0..nk {
                self.bdu[k] += g * crate::sources::hat_phi(&bd.knots, r, k);
            }
            if let Some(f) = self.fields.as_mut() {
                f.wind[i0 + i] += g * bd.dln(r) * r;
            }
        }
    }
}

/// The names of the parts of [`StepBar::parts`]: the restore of the
/// checkpoint, the forcing of the step, the propagation recomputed, the
/// source terms recomputed (with the ice step, or for the outputs), then
/// the adjoints of the ice step, of the source terms, of the propagation and
/// of the forcing.
pub const STEP_PARTS: [&str; 8] = ["restore", "forcing", "propagation", "sources", "ice adjoint", "source adjoint", "propagation adjoint", "forcing adjoint"];

impl StepBar {
    /// No cotangent and no time yet.
    pub fn new() -> StepBar {
        StepBar {
            par: vec![0.0; crate::cuda_adj::NPB],
            bdu: vec![0.0; crate::sources::BU_MAXK],
            secs: [0.0; 3],
            secs_runs: [0.0; 3],
            icef: vec![],
            parts: [0.0; 8],
            wait: 0.0,
            srce: [0.0; 5],
            bb: None,
            tight: 0,
            free_min: usize::MAX,
            tape_cap: usize::MAX,
            lean: 0,
            lean_batches: 0,
            lean_cap: 0,
            geo_again: 0,
            fields: None,
        }
    }

    /// Note the free memory of the device now.
    pub fn note_free(&mut self) {
        self.free_min = self.free_min.min(crate::cuda_adj::free_mem());
    }

    /// The least free memory of the device and the smallest tape bound, as
    /// text.
    pub fn mem_text(&self) -> String {
        let gb = |b: usize| if b == usize::MAX { "-".to_string() } else { format!("{:.2} GB", b as f64 / 1e9) };
        format!("least free memory of the device {}, tape of a batch of the source terms at most {}", gb(self.free_min), gb(self.tape_cap))
    }

    /// The parts of the adjoint steps as text.
    pub fn parts_text(&self) -> String {
        let p = STEP_PARTS.iter().zip(&self.parts).map(|(n, t)| format!("{n} {t:.1}")).collect::<Vec<_>>().join(", ");
        let s = &self.srce;
        format!(
            "{p} s (source adjoint: value passes {:.1} s, adjoint kernel {:.1} s, {} batches, {} run again, {} steps counted); {} steps in the tight plan of the memory, {} in the lean plan ({} batches of at most {} nodes, {} geographic sub-steps recomputed); {}",
            s[0],
            s[1],
            s[2],
            s[3],
            s[4],
            self.tight,
            self.lean,
            self.lean_batches,
            self.lean_cap,
            self.geo_again,
            self.mem_text()
        )
    }
}

impl Default for StepBar {
    fn default() -> StepBar {
        StepBar::new()
    }
}

/// The copies of the spectra of the checkpoints to host memory in a thread
/// of their own, while the model goes on: the spectra are copied on the
/// device to a staging buffer, then from there through the pinned buffer
/// into host memory, taken from a pool of the buffers of the checkpoints
/// already used (no new pages to fault in).
pub struct SnapCopier {
    ctx: std::sync::Arc<cudarc::driver::CudaContext>,
    st: std::sync::Arc<cudarc::driver::CudaStream>,
    n: usize,
    stage: Option<cudarc::driver::CudaSlice<f64>>,
    pool: Vec<Vec<f64>>,
    pending: Option<std::thread::JoinHandle<Result<Vec<f64>>>>,
    wait: f64,
}

impl SnapCopier {
    /// A copier of spectra of `n` values (its staging buffer on the device
    /// allocated at the first copy, freed by [`SnapCopier::release`]).
    pub fn new(n: usize) -> Result<SnapCopier> {
        let ctx = cudarc::driver::CudaContext::new(0)?;
        let st = ctx.new_stream()?;
        Ok(SnapCopier { ctx, st, n, stage: None, pool: vec![], pending: None, wait: 0.0 })
    }

    /// The copy under way finished, the staging buffer freed (for the
    /// memory of the adjoint steps).
    pub fn release(&mut self) -> Result<()> {
        if self.pending.is_some() {
            bail!("the copy of a checkpoint is not joined");
        }
        self.stage = None;
        Ok(())
    }

    /// The spectra of the checkpoint whose copy is under way, once copied.
    pub fn join(&mut self) -> Result<Option<Vec<f64>>> {
        match self.pending.take() {
            Some(h) => {
                let t = std::time::Instant::now();
                let v = h.join().map_err(|_| anyhow!("the copy thread of a checkpoint failed"))??;
                self.wait += t.elapsed().as_secs_f64();
                Ok(Some(v))
            }
            None => Ok(None),
        }
    }

    /// A buffer of spectra back to the pool.
    pub fn recycle(&mut self, v: Vec<f64>) {
        if v.capacity() > 0 {
            self.pool.push(v);
        }
    }
}

impl Drop for SnapCopier {
    fn drop(&mut self) {
        // the thread reads the staging buffer: let it finish first
        let _ = self.join();
    }
}

/// The CUDA C kernels of the adjoint of a step.
pub struct StepAdj {
    /// The propagation.
    pub prop: PropCuda,
    /// The source terms.
    pub srce: crate::cuda_adj::SrceCuda,
    /// The ice step and the reflection after the source terms, if they run.
    pub ice: Option<crate::cuda_ice::IceAdjCuda>,
    /// The UQ scheme of a structured grid, if the model runs it.
    pub uq: Option<crate::cuda_uq::UqAdjCuda>,
    /// Size of the tape of the source terms per batch of nodes (bytes).
    pub tape_max: usize,
    /// The plan of the memory of the steps: tight (`Some(true)`: only the
    /// spectra at the start of the step kept, as for IRIGLOB-7M in double
    /// precision), roomy (`Some(false)`), or tight only when the roomy plan
    /// does not fit (`None`).
    pub tight: Option<bool>,
    /// The lean plan (`Some(true)`, unstructured grids only): besides the
    /// model and the cotangent, only buffers of a batch of nodes and, in the
    /// geographic adjoint, the slices of the model's spectra already taken
    /// back (`glob_hpx1024` in double precision). `None`: when the
    /// shoreline reflection of the unstructured grid runs, whose adjoint
    /// only this plan has, or when the tight plan does not fit either;
    /// `Some(false)`: never.
    pub lean: Option<bool>,
    /// Nodes per batch of the lean plan (0: from the free memory).
    pub batch: usize,
    /// The kernels of the lean plan (unstructured grids).
    pub lean_k: Option<crate::cuda_lean::LeanCuda>,
}

impl<F: Real> Model<F> {
    /// A buffer of the model to the host in double precision: for the model
    /// in double precision, a copy through the pinned staging buffer.
    fn to_host(&self, h: &Handle, n: usize) -> Vec<f64> {
        if std::mem::size_of::<F>() != 8 {
            return self.download_f64(h);
        }
        self.sync();
        let mut v: Vec<f64> = Vec::with_capacity(n);
        // SAFETY: every element is written below before it is read
        unsafe { v.set_len(n) };
        with_pinned(n, |buf| {
            unsafe { cudarc::driver::result::memcpy_dtoh_sync(&mut buf[..n], self.dptr(h)) }.expect("copy to the host");
            par_copy(&mut v, &buf[..n]);
        });
        v
    }

    /// Host values into a buffer of the model, in place (a raw copy for the
    /// model in double precision; otherwise a new buffer).
    fn to_device(&mut self, which: u8, v: &[f64]) {
        if std::mem::size_of::<F>() != 8 {
            let h = self.upd(v);
            match which {
                0 => self.d_va = h,
                1 => self.d_wn = h,
                _ => self.d_cg = h,
            }
            return;
        }
        self.sync();
        let h = match which {
            0 => &self.d_va,
            1 => &self.d_wn,
            _ => &self.d_cg,
        };
        let p = self.dptr(h);
        with_pinned(v.len(), |buf| {
            par_copy(&mut buf[..v.len()], v);
            unsafe { cudarc::driver::result::memcpy_htod_sync(p, &buf[..v.len()]) }.expect("copy to the device");
        });
    }

    /// A small buffer of the model to the host in double precision, by a
    /// direct copy (not through the pinned buffer, which the copies of the
    /// spectra may hold).
    fn to_host_direct(&self, h: &Handle, n: usize) -> Vec<f64> {
        if std::mem::size_of::<F>() != 8 {
            return self.download_f64(h);
        }
        self.sync();
        let mut v = vec![0f64; n];
        unsafe { cudarc::driver::result::memcpy_dtoh_sync(&mut v[..], self.dptr(h)) }.expect("copy to the host");
        v
    }

    /// The checkpoint of the state at the start of the next step.
    pub fn snapshot(&self) -> Snap {
        let nsp = self.nk * self.np * self.nth;
        self.snapshot_with(self.to_host(&self.d_va, nsp))
    }

    /// [`Model::snapshot`] with the copy of the spectra started in the
    /// thread of `cp` (after the copy before it is done): the spectra of the
    /// checkpoint returned are empty and come from [`SnapCopier::join`].
    fn snapshot_async(&self, cp: &mut SnapCopier) -> Result<Snap> {
        if std::mem::size_of::<F>() != 8 {
            return Ok(self.snapshot());
        }
        if cp.pending.is_some() {
            bail!("the copy of the checkpoint before is not joined");
        }
        let n = self.nk * self.np * self.nth;
        if cp.n != n {
            bail!("a copier of {} values for spectra of {n}", cp.n);
        }
        if cp.stage.is_none() {
            cp.stage = Some(cp.st.alloc_zeros::<f64>(n)?);
        }
        self.sync();
        let pst = raw_ptr(cp.stage.as_ref().expect("staging buffer"), &cp.st);
        unsafe { cudarc::driver::result::memcpy_dtod_async(pst, self.dptr(&self.d_va), n * 8, cp.st.cu_stream())? };
        cp.st.synchronize()?;
        let mut buf = cp.pool.pop().unwrap_or_default();
        let (ctx, st) = (cp.ctx.clone(), cp.st.clone());
        cp.pending = Some(std::thread::spawn(move || -> Result<Vec<f64>> {
            ctx.bind_to_thread()?;
            buf.clear();
            buf.reserve_exact(n);
            // SAFETY: every element is written below before it is read
            unsafe { buf.set_len(n) };
            with_pinned(n, |pin| -> Result<()> {
                unsafe { cudarc::driver::result::memcpy_dtoh_async(&mut pin[..n], pst, st.cu_stream())? };
                st.synchronize()?;
                par_copy(&mut buf, &pin[..n]);
                Ok(())
            })?;
            Ok(buf)
        }));
        Ok(self.snapshot_with(vec![]))
    }

    /// The checkpoint with the spectra `va`.
    fn snapshot_with(&self, va: Vec<f64>) -> Snap {
        let rd = |f: &Option<Fields>| f.as_ref().map(|x| (x.tnext(), x.eof));
        let nw = (self.nk + 2) * self.np;
        Snap {
            time: self.time,
            itstep: self.itstep,
            va,
            nsub: vec![],
            t_end: None,
            uq_steps: self.uq.as_ref().map(|u| u.steps.clone()),
            ug_steps: self.ug_steps.clone(),
            uq_bb: if self.uq.is_some() && self.nbnd > 0 && self.tbpin.is_some() {
                let nb = self.nbnd * self.nk * self.nth;
                Some((self.to_host_direct(&self.d_bb0, nb), self.to_host_direct(&self.d_bbn, nb)))
            } else {
                None
            },
            wn: self.to_host_direct(&self.d_wn, nw),
            cg: self.to_host_direct(&self.d_cg, nw),
            icef: self.iceref.as_ref().and_then(|ir| ir.icef.as_ref()).map(|h| self.to_host_direct(h, self.np)).unwrap_or_default(),
            dw: self.dw.clone(),
            wlv: self.wlv.clone(),
            mapsta: self.mapsta.clone(),
            mapst2: self.mapst2.clone(),
            ice_c: self.ice_c.clone(),
            tlev: self.tlev,
            tice: self.tice,
            lev: rd(&self.lev),
            ice: rd(&self.ice),
            tc0: self.tc0,
            tcn: self.tcn,
            c0: self.c0.clone(),
            cn: self.cn.clone(),
            tw0: self.tw0,
            twn: self.twn,
            w0: self.w0.clone(),
            wnx: self.wnx.clone(),
            wprev: self.bdu.as_ref().and_then(|b| b.prev.clone()),
            tbpi0: self.tbpi0,
            tbpin: self.tbpin,
            bbpi0: self.bbpi0.clone(),
            bbpin: self.bbpin.clone(),
        }
    }

    /// Back to the checkpoint `s`, the forcing files of `inp` reopened and
    /// read up to the records the model held then; the next step then gives
    /// the same values bit for bit as the run the checkpoint was taken from.
    pub fn restore(&mut self, s: &Snap, inp: &Inputs) -> Result<()> {
        if self.cfg.host_level && inp.level.is_some() {
            bail!("the adjoint restores the device level update only (not --host-level, as the UQ scheme has it, with levels)");
        }
        self.time = s.time;
        self.itstep = s.itstep;
        if let (Some(u), Some(w)) = (self.uq.as_mut(), s.uq_steps.as_ref()) {
            u.steps = w.clone();
        }
        // (a state read from disk, at a whole hour, keeps the call the model
        // starts there)
        if let (Some(m), Some(w)) = (self.ug_steps.as_mut(), s.ug_steps.as_ref()) {
            *m = w.clone();
        }
        if let Some((b0, bn)) = s.uq_bb.as_ref() {
            self.d_bb0 = self.upd(b0);
            self.d_bbn = self.upd(bn);
            self.tbpi0 = s.tbpi0;
            self.tbpin = s.tbpin;
        }
        // a checkpoint read from disk (Model::read_state) brings its spectra
        // apart
        if !s.va.is_empty() {
            self.to_device(0, &s.va);
        }
        self.to_device(1, &s.wn);
        self.to_device(2, &s.cg);
        if !s.icef.is_empty() {
            let h = self.upd(&s.icef);
            if let Some(ir) = self.iceref.as_mut() {
                ir.icef = Some(h);
            }
        }
        self.dw = s.dw.clone();
        self.wlv = s.wlv.clone();
        self.mapsta = s.mapsta.clone();
        self.mapst2 = s.mapst2.clone();
        self.ice_c = s.ice_c.clone();
        self.tlev = s.tlev;
        self.tice = s.tice;
        if let (Some(p), Some((t, e))) = (&inp.level, s.lev) {
            self.lev = Some(reopen(p, t, e)?);
        }
        if let (Some(p), Some((t, e))) = (&inp.ice, s.ice) {
            self.ice = Some(reopen(p, t, e)?);
        }
        if let Some(p) = &inp.current {
            let mut f = reopen(p, s.tcn, false)?;
            f.next = None;
            self.cur = Some(f);
            self.tc0 = s.tc0;
            self.tcn = s.tcn;
            self.c0 = s.c0.clone();
            self.cn = s.cn.clone();
            if s.tcn.is_some() {
                self.current_coefficients();
            }
        }
        if let Some(p) = &inp.wind {
            let mut f = reopen(p, s.twn, false)?;
            f.next = None;
            // BETAMAX(dU/dt): the record after TWN read ahead, as the run
            // holds it, and the record before TW0
            if self.bdu.is_some() && s.twn.is_some() {
                f.advance()?;
            }
            self.wnd = Some(f);
            self.tw0 = s.tw0;
            self.twn = s.twn;
            self.w0 = s.w0.clone();
            self.wnx = s.wnx.clone();
            if self.bdu.is_some() {
                let prev = match &s.wprev {
                    Some(w) => Some(w.clone()),
                    None => wind_record_before(p, s.tw0)?,
                };
                self.bdu.as_mut().expect("BETAMAX(dU/dt)").prev = prev;
            }
            if s.twn.is_some() {
                self.wind_coefficients();
            }
        }
        if let Some(p) = &inp.nest {
            let mut nf = NestFile::open(p)?;
            if let Some(t) = s.tbpin {
                loop {
                    match nf.next()? {
                        Some((tt, _)) if tt == t => break,
                        Some(_) => {}
                        None => bail!("{}: no boundary record at {t}", p.display()),
                    }
                }
            }
            self.nest = Some(nf);
            self.tbpi0 = s.tbpi0;
            self.tbpin = s.tbpin;
            self.bbpi0 = s.bbpi0.clone();
            self.bbpin = s.bbpin.clone();
            if s.tbpin.is_some() {
                self.d_bb0 = self.upf(&self.bbpi0);
                self.d_bbn = self.upf(&self.bbpin);
            }
        }
        self.d_dw = self.upf(&self.dw);
        self.upload_flags();
        self.depth_kernels();
        self.d_ice = self.upf(&self.ice_c);
        Ok(())
    }

    /// The derivative of the tail-stress table of the source kernel in
    /// `BETAMAX` (`TABU_TAUHF2` in double precision at the model's `BETAMAX`,
    /// from the stress tables of the parameter file of `inp`), laid out as
    /// the table; zeros with tables in
    /// `BETAMAX` ([`crate::sources::P_BT_N`] > 1), whose derivative the kernels
    /// interpolate themselves.
    pub fn dtauhf_unit(&self, inp: &Inputs) -> Result<Vec<f64>> {
        use crate::sources::{tabu_tauhf2, P_BT_N};
        let t = self.src_tables.as_ref().ok_or_else(|| anyhow!("the adjoint needs the source terms (--sources)"))?;
        if t.par[P_BT_N] > 1.0 {
            return Ok(vec![0.0; t.tauhf.len()]);
        }
        let p = inp.sources.as_ref().ok_or_else(|| anyhow!("no parameter file of the sources"))?;
        let q = SrcePar::new(&Params::read(p)?)?;
        let stt = q.st.tables.as_ref().ok_or_else(|| anyhow!("no stress tables (SINTABLE = 0)"))?;
        let (_, d1, _, d2) = tabu_tauhf2(&q.st, stt, q.st.sig[q.st.nk], t.par[crate::sources::P_BBETA]);
        let d = if q.st.ttauwshelter > 0.0 { d2 } else { d1 };
        if d.len() != t.tauhf.len() {
            bail!("tail-stress table of {} values against {}", d.len(), t.tauhf.len());
        }
        Ok(d)
    }

    /// The parameters of the source kernel ([`crate::sources::SrceTables`]
    /// `par`), if the source terms are on.
    pub fn source_par(&self) -> Option<Vec<f64>> {
        self.src_tables.as_ref().map(|t| t.par.clone())
    }

    /// The CUDA C kernels of the adjoint of a step for this model: the
    /// propagation, the source terms (with the tables of the source
    /// kernel and `dtauhf`, the derivative of the tail-stress table in
    /// `BETAMAX`, laid out as the table) and the ice step and reflection
    /// after them when they run.
    pub fn step_adj_kernels(&self, dtauhf: &[f64], tape_max: usize) -> Result<StepAdj> {
        if std::mem::size_of::<F>() != 8 {
            bail!("the adjoint needs the model in double precision (--f64)");
        }
        let t = self.src_tables.as_ref().ok_or_else(|| anyhow!("the adjoint needs the source terms (--sources)"))?;
        let mut srce = crate::cuda_adj::SrceCuda::new(t, self.nk, self.nth)?;
        srce.set_dtauhf(dtauhf)?;
        let ice = match self.iceref.as_ref() {
            Some(ir) => Some(crate::cuda_ice::IceAdjCuda::new(&self.client, &ir.kernel)?),
            None => None,
        };
        let uq = if self.uq.is_some() { Some(crate::cuda_uq::UqAdjCuda::new(self.nk, self.nth)?) } else { None };
        let lean_k = if self.uq.is_none() { Some(crate::cuda_lean::LeanCuda::new(self.nk, self.nth)?) } else { None };
        Ok(StepAdj { prop: PropCuda::new(self.nk, self.nth)?, srce, ice, uq, tape_max, tight: None, lean: None, batch: 0, lean_k })
    }

    /// A device copy (`cudarc`) of the `n` values of a buffer of the model.
    fn copy_dev(&self, h: &Handle, n: usize, st: &std::sync::Arc<cudarc::driver::CudaStream>) -> Result<cudarc::driver::CudaSlice<f64>> {
        let c = st.alloc_zeros::<f64>(n)?;
        let pc = raw_ptr(&c, st);
        self.sync();
        unsafe { cudarc::driver::result::memcpy_dtod_async(pc, self.dptr(h), n * 8, st.cu_stream())? };
        st.synchronize()?;
        Ok(c)
    }

    /// A device copy (`cudarc`) of the model's spectra.
    fn copy_va(&self, st: &std::sync::Arc<cudarc::driver::CudaStream>) -> Result<cudarc::driver::CudaSlice<f64>> {
        let n = self.nk * self.np * self.nth;
        let c = st.alloc_zeros::<f64>(n)?;
        let pc = raw_ptr(&c, st);
        self.sync();
        unsafe { cudarc::driver::result::memcpy_dtod_async(pc, self.dptr(&self.d_va), n * 8, st.cu_stream())? };
        st.synchronize()?;
        Ok(c)
    }

    /// Add the cotangents of the parameters to
    /// [`StepBar::par`] (and with [`StepBar::fields`], the cotangents per
    /// node) from those of the source terms of a step on the whole grid.
    fn add_source_bar(&self, bar: &mut StepBar, pb: &[f64], d_ub: &cudarc::driver::CudaSlice<f64>, d_udb: &cudarc::driver::CudaSlice<f64>, st: &std::sync::Arc<cudarc::driver::CudaStream>) -> Result<()> {
        if bar.fields.is_some() {
            let (du, dd) = self.wind_factor_tl(self.np);
            bar.add_source(0, pb, &st.clone_dtoh(d_ub)?, &st.clone_dtoh(d_udb)?, &du, &dd);
        } else {
            bar.add_source(0, pb, &[], &[], &[], &[]);
        }
        self.add_betadu_bar(bar, 0, pb);
        Ok(())
    }

    /// With `BETAMAX(dU/dt)`, [`StepBar::add_betadu`] for the nodes `i0 ..`
    /// of the step (the trends of the step as [`Model::prepare`] left them).
    pub(crate) fn add_betadu_bar(&self, bar: &mut StepBar, i0: usize, pb: &[f64]) {
        if let (Some(b), Some(bd), Some(t)) = (self.bdu.as_ref(), self.cfg.betadu.as_ref(), self.src_tables.as_ref()) {
            bar.add_betadu(i0, pb, &b.udot, t.par[crate::sources::P_BBETA], bd);
        }
    }

    /// The tangent of the wind speed and direction of the step the source
    /// terms see along a relative change of the forcing wind (the tangent
    /// `WIND` of a run, `W3UWND` with `WCOR` and the current), after
    /// [`Model::prepare`]; zero without wind records.
    pub(crate) fn wind_factor_tl(&self, np: usize) -> (Vec<f64>, Vec<f64>) {
        let rd = match (self.tw0, self.twn) {
            (Some(a), Some(b)) => (self.time.secs() - a.secs()) as f32 / ((b.secs() - a.secs()) as f32).max(1e-7),
            _ => return (vec![0.0; np], vec![0.0; np]),
        };
        let wcor = self.cfg.wcor.unwrap_or((f32::INFINITY, 0.0));
        let fb = std::mem::size_of::<F>();
        let (du, dd) = (self.client.empty(np * fb), self.client.empty(np * fb));
        let (c, d) = self.dims(np);
        unsafe {
            prop_tl::wind_interp_tl::launch_unchecked::<F>(
                &self.client,
                c,
                d,
                bf(&self.d_ua0, np),
                bf(&self.d_uai, np),
                bf(&self.d_ud0, np),
                bf(&self.d_udi, np),
                bf(&self.d_cx, np),
                bf(&self.d_cy, np),
                bf(&du, np),
                bf(&dd, np),
                rd,
                self.cfg.rwindc,
                self.cur.is_some() as u32,
                wcor.0,
                wcor.1,
                np,
            );
        }
        (self.download_f64(&du), self.download_f64(&dd))
    }

    /// The spectra of the model in double precision on the host (through
    /// the pinned buffer of the checkpoints).
    pub fn spectra_host(&self) -> Vec<f64> {
        self.to_host(&self.d_va, self.nk * self.np * self.nth)
    }

    /// The cotangents of a window to take back: those of the parameters,
    /// and with `fields` those per node ([`Model::adjoint_window`]).
    pub fn step_bar(&self, fields: bool) -> StepBar {
        let mut b = StepBar::new();
        if fields {
            b.fields = Some(NodeFields { par: vec![0.0; self.np * crate::cuda_adj::NPB], wind: vec![0.0; self.np], wdir: vec![0.0; self.np] });
        }
        b
    }

    /// The adjoint of one step from the checkpoint `s` at its start: the
    /// step is recomputed from `s` (the spectra kept before each part), then
    /// `ab`, the cotangent of the spectra at the end of the step, becomes the
    /// cotangent at its start, through the transposes of the source terms,
    /// the propagation and the parts of the forcing that change the spectra
    /// (the open boundary, the ice and drying transitions, the level remap),
    /// after that of the ice step and the reflection when they run (which
    /// also takes `bar.icef`, the cotangent of `ICEF` at the end of the step,
    /// to that at its start). The cotangents of the parameters are added to
    /// `bar`. With `seed`, the
    /// cotangents of `H_s` and `T_m02` at the end of the step (per node) are
    /// first added to `ab` through the transpose of the outputs.
    pub fn step_adj(&mut self, k: &StepAdj, s: &Snap, inp: &Inputs, ab: &mut cudarc::driver::CudaSlice<f64>, bar: &mut StepBar, seed: Option<(&[f64], &[f64])>) -> Result<()> {
        use crate::cuda_adj::{SrceDev, NPB};
        let (np, nk, nth) = (self.np, self.nk, self.nth);
        let n = nk * np * nth;
        let pc = &k.prop;
        let st = pc.st.clone();
        let t0 = std::time::Instant::now();
        let mut tp = t0;
        // the time since the last call to part j (none for j = 8: the lean
        // plan counts its parts itself)
        let mut part = |bar: &mut StepBar, j: usize| {
            let t = std::time::Instant::now();
            if j < 8 {
                bar.parts[j] += (t - tp).as_secs_f64();
            }
            tp = t;
        };
        self.restore(s, inp)?;
        self.sync();
        part(bar, 0);
        let (ntloc, itloch, facth, fack) = self.prepare()?;
        // what the forcing did to the spectra: the open boundary (every
        // step), the ice transitions, then the level update (drying and
        // wetting nodes zeroed, then the remap of the other nodes)
        let mut zero_ice = vec![];
        let mut zero_lev = vec![];
        let mut mode = vec![0u32; np];
        let level_done = self.tlev != s.tlev;
        for i in 0..np {
            let (b0, b1) = (s.mapst2[i] & 1, self.mapst2[i] & 1);
            let mid2 = if b0 != b1 { s.mapst2[i] ^ 1 } else { s.mapst2[i] };
            if b0 != b1 && (b1 == 1 || mid2 == 0) {
                zero_ice.push(i as u32);
            }
            if level_done && !self.deep[i] {
                let mut msa = s.mapsta[i];
                if b0 != b1 {
                    msa = if b1 == 1 { -msa.abs() } else if mid2 == 0 { msa.abs() } else { msa };
                }
                let dry = mid2 & 2 == 2;
                if self.wlv[i] - self.zb[i] <= 0.0 {
                    mode[i] = 1;
                    if !dry {
                        zero_lev.push(i as u32);
                    }
                } else if dry {
                    mode[i] = 1;
                    zero_lev.push(i as u32);
                } else {
                    mode[i] = if msa < 0 { 1 } else { 2 };
                }
            }
        }
        self.sync();
        part(bar, 1);
        // the plan of the memory: the spectra kept before one W3KTP3 call in
        // `s_k` of each chain and before the geographic part (roomy), or
        // only those at the start of the step, the others recomputed (tight:
        // four buffers of spectra, the model's, the cotangent and two more,
        // one of them the buffer of the value passes of the adjoint of the
        // source terms), when the roomy plan (with that buffer, the tape and
        // the scratch of that adjoint) does not fit in the free memory of
        // the device
        let s_k = ((ntloc as f64).sqrt().ceil() as usize).max(1);
        let ice_on = k.ice.is_some() && self.src.is_some();
        // the lean plan: by default with the shoreline reflection of the
        // unstructured grid, or when the tight plan (two buffers of spectra
        // more and a tape) does not fit either
        let lean = match k.lean {
            Some(l) => l,
            None => {
                k.lean_k.is_some() && self.uq.is_none() && {
                    let (free, _) = cudarc::driver::result::mem_get_info()?;
                    self.rug.as_ref().is_some_and(|r| r.nc > 0) || free < 2 * n * 8 + (1 << 29) + crate::cuda_adj::ADJ_RESERVE
                }
            }
        };
        let tight = !lean
            && match k.tight {
                Some(t) => t,
                None => {
                    let nbuf = itloch.div_ceil(s_k) + (ntloc - itloch).div_ceil(s_k) + 3 + seed.is_some() as usize + ice_on as usize + (s_k > 1) as usize;
                    let (free, _) = cudarc::driver::result::mem_get_info()?;
                    free < nbuf * n * 8 + 2 * k.tape_max + crate::cuda_adj::ADJ_RESERVE
                }
            };
        bar.tight += tight as usize;
        if !lean && self.rug.as_ref().is_some_and(|r| r.nc > 0) {
            bail!("the adjoint of the shoreline reflection of an unstructured grid (--ref1-ug) runs in the lean plan only");
        }
        let t2 = if lean {
            bar.secs[2] += t0.elapsed().as_secs_f64();
            let tp = self.step_adj_lean(k, s, ab, bar, seed, ntloc, itloch, facth, fack)?;
            part(bar, 8);
            std::time::Instant::now().checked_sub(std::time::Duration::from_secs_f64(tp)).unwrap_or_else(std::time::Instant::now)
        } else if !tight {
            // the propagation: the spectra kept before one W3KTP3 call in `s_k`
            // of each chain (the calls before the geographic part, those after
            // it; the others are recomputed in the adjoint) and before the
            // geographic part; then the source terms
            let mut before: Vec<Option<cudarc::driver::CudaSlice<f64>>> = vec![];
            for c in 0..itloch {
                before.push(if c % s_k == 0 { Some(self.copy_va(&st)?) } else { None });
                self.ktp3(facth, fack);
            }
            let d_g = self.copy_va(&st)?;
            bar.note_free();
            if self.cfg.flcx {
                for ik in 0..nk {
                    self.geographic(ik);
                }
            }
            for c in itloch..ntloc {
                before.push(if (c - itloch) % s_k == 0 { Some(self.copy_va(&st)?) } else { None });
                self.ktp3(facth, fack);
            }
            // the spectra before the source terms: those of the model, unless the
            // outputs below change them (a copy then)
            let d_src = if seed.is_some() { Some(self.copy_va(&st)?) } else { None };
            self.sync();
            let p_src = match d_src.as_ref() {
                Some(c) => raw_ptr(c, &st),
                None => self.dptr(&self.d_va),
            };
            part(bar, 2);
            let d = SrceDev {
                wn: self.dptr(&self.d_wn),
                cg: self.dptr(&self.d_cg),
                dw: self.dptr(&self.d_dw),
                u10: self.dptr(&self.d_u10),
                u10d: self.dptr(&self.d_u10d),
                ice: self.dptr(&self.d_ice),
                d50: self.dptr(&self.d_d50),
                psic: self.dptr(&self.d_psic),
                lnb: self.dptr(&self.d_lnb),
                nflag: self.dptr(&self.d_nflag),
            };
            // with the ice step and the reflection: ICEF at the start of the step
            // and the spectra after the source terms (the value pass of their
            // adjoint), before that step
            let mut ice_in = None;
            if k.ice.is_some() && self.src.is_some() {
                let icef0 = match self.iceref.as_ref().and_then(|ir| ir.icef.as_ref()) {
                    Some(h) => Some(self.copy_dev(h, np, &st)?),
                    None => None,
                };
                let d_ir = self.copy_va(&st)?;
                k.srce.forward_dev(&d, raw_ptr(&d_ir, &st), self.cfg.dtg as f64, np)?;
                ice_in = Some((d_ir, icef0));
            }
            if let Some((hsb, t02b)) = seed {
                // the spectra at the end of the step, for the outputs
                match (ice_in.as_ref(), self.iceref.as_ref()) {
                    (Some((d_ir, _)), Some(ir)) => {
                        self.sync();
                        unsafe { cudarc::driver::result::memcpy_dtod_async(self.dptr(&self.d_va), raw_ptr(d_ir, &st), n * 8, st.cu_stream())? };
                        st.synchronize()?;
                        ir.launch(&self.client, &self.d_va, &self.d_wn, &self.d_cg, &self.d_nflag, &self.d_dw, &self.d_ice, np, nk, nth, self.cfg.dtg)?
                    }
                    _ => self.sources(),
                }
                self.sync();
                let (d_h, d_t) = (st.clone_htod(hsb)?, st.clone_htod(t02b)?);
                pc.outputs_adj(
                    self.dptr(&self.d_va),
                    self.dptr(&self.d_cg),
                    self.dptr(&self.d_sig),
                    self.dptr(&self.d_dden),
                    self.dptr(&self.d_nflag),
                    raw_ptr(&d_h, &st),
                    raw_ptr(&d_t, &st),
                    raw_ptr(ab, &st),
                    self.sp.fte as f64,
                    self.sp.dth as f64,
                    np as u32,
                )?;
                st.synchronize()?;
            }
            part(bar, 3);
            let t1 = std::time::Instant::now();
            bar.secs[2] += (t1 - t0).as_secs_f64();
            // the ice step and the reflection
            if let (Some(ka), Some((d_ir, icef0)), Some(ir)) = (k.ice.as_ref(), ice_in.as_ref(), self.iceref.as_ref()) {
                use crate::cuda_ice::IcePtrs;
                if ka.ice && bar.icef.len() != np {
                    bar.icef = vec![0.0; np];
                }
                let d_ifb = if ka.ice { Some(st.clone_htod(&bar.icef)?) } else { None };
                let r = ir.refl.as_ref();
                let rp = |j: usize| r.map_or(0, |a| self.dptr(&a[j]));
                let p = IcePtrs {
                    va: raw_ptr(d_ir, &st),
                    vb: raw_ptr(ab, &st),
                    wn: self.dptr(&self.d_wn),
                    cg: self.dptr(&self.d_cg),
                    nflag: self.dptr(&self.d_nflag),
                    ice: self.dptr(&self.d_ice),
                    icef: icef0.as_ref().map_or(0, |c| raw_ptr(c, &st)),
                    icefb: d_ifb.as_ref().map_or(0, |c| raw_ptr(c, &st)),
                    reflc: rp(0),
                    refld: rp(1),
                    delx: rp(2),
                    dely: rp(3),
                    trnx: rp(4),
                    trny: rp(5),
                    berg: rp(6),
                };
                self.sync();
                ka.adjoint(&p, np, self.cfg.dtg as f64)?;
                st.synchronize()?;
                if let Some(d) = d_ifb {
                    bar.icef = st.clone_dtoh(&d)?;
                }
            }
            drop(ice_in);
            part(bar, 4);
            // the source terms
            let ab2 = st.alloc_zeros::<f64>(n)?;
            let d_ub = st.alloc_zeros::<f64>(np)?;
            let d_udb = st.alloc_zeros::<f64>(np)?;
            let d_pb = st.alloc_zeros::<f64>(np * NPB)?;
            if self.src.is_some() {
                self.sync();
                let info = k.srce.adjoint_dev(
                    &d,
                    p_src,
                    raw_ptr(ab, &st),
                    raw_ptr(&ab2, &st),
                    raw_ptr(&d_ub, &st),
                    raw_ptr(&d_udb, &st),
                    raw_ptr(&d_pb, &st),
                    None,
                    None,
                    self.cfg.dtg as f64,
                    np,
                    k.tape_max,
                    if s.nsub.is_empty() { None } else { Some(&s.nsub) },
                )?;
                bar.srce[0] += info.secs_fwd;
                bar.srce[1] += info.secs_adj;
                bar.srce[2] += info.batches as f64;
                bar.srce[3] += info.reruns as f64;
                bar.srce[4] += info.counted as u32 as f64;
                bar.free_min = bar.free_min.min(info.free_min);
                bar.tape_cap = bar.tape_cap.min(info.tape_cap);
                let pb = st.clone_dtoh(&d_pb)?;
                self.add_source_bar(bar, &pb, &d_ub, &d_udb, &st)?;
                unsafe { cudarc::driver::result::memcpy_dtod_async(raw_ptr(ab, &st), raw_ptr(&ab2, &st), n * 8, st.cu_stream())? };
            }
            st.synchronize()?;
            part(bar, 5);
            let t2 = std::time::Instant::now();
            bar.secs[0] += (t2 - t1).as_secs_f64();
            // the propagation (the scratch of W3KTP3 in ab2, free now), with the
            // cotangents of the boundary data of a coupled grid
            drop(d_src);
            let pbb = bar.bb.as_ref().map(|b| b.ptrs(&st));
            let w = ab2;
            let mut work = None;
            let pab = raw_ptr(ab, &st);
            for c in (itloch..ntloc).rev() {
                let pb = self.ktp3_before(pc, &before, c, itloch, s_k, &mut work, facth, fack)?;
                self.ktp3_adj_raw(pc, pb, raw_ptr(&w, &st), pab, facth, fack)?;
            }
            if self.cfg.flcx {
                for ik in (0..nk).rev() {
                    self.geographic_adj(pc, k.uq.as_ref(), ik, raw_ptr(&d_g, &st), pab, pbb)?;
                }
            }
            for c in (0..itloch).rev() {
                let pb = self.ktp3_before(pc, &before, c, 0, s_k, &mut work, facth, fack)?;
                self.ktp3_adj_raw(pc, pb, raw_ptr(&w, &st), pab, facth, fack)?;
            }
            st.synchronize()?;
            part(bar, 6);
            t2
        } else {
            // tight: the spectra at the start of the step (a0) and one buffer
            // of spectra more (x); the spectra of the other parts are
            // recomputed in the model's buffer from a0
            let n8 = n * 8;
            let pva = self.dptr(&self.d_va);
            let dtod = |dst: u64, src: u64| -> Result<()> {
                unsafe { cudarc::driver::result::memcpy_dtod_async(dst, src, n8, st.cu_stream())? };
                st.synchronize()?;
                Ok(())
            };
            let a0 = self.copy_va(&st)?;
            let pa0 = raw_ptr(&a0, &st);
            self.propagate(ntloc, itloch, facth, fack);
            self.sync();
            part(bar, 2);
            let d = SrceDev {
                wn: self.dptr(&self.d_wn),
                cg: self.dptr(&self.d_cg),
                dw: self.dptr(&self.d_dw),
                u10: self.dptr(&self.d_u10),
                u10d: self.dptr(&self.d_u10d),
                ice: self.dptr(&self.d_ice),
                d50: self.dptr(&self.d_d50),
                psic: self.dptr(&self.d_psic),
                lnb: self.dptr(&self.d_lnb),
                nflag: self.dptr(&self.d_nflag),
            };
            let x = st.alloc_zeros::<f64>(n)?;
            bar.note_free();
            // with the ice step and the reflection: ICEF at the start of the
            // step, and in x the spectra after the source terms (the value
            // pass of their adjoint), before that step
            let mut icef0 = None;
            if ice_on {
                icef0 = match self.iceref.as_ref().and_then(|ir| ir.icef.as_ref()) {
                    Some(h) => Some(self.copy_dev(h, np, &st)?),
                    None => None,
                };
                dtod(raw_ptr(&x, &st), pva)?;
                k.srce.forward_dev(&d, raw_ptr(&x, &st), self.cfg.dtg as f64, np)?;
            }
            // the outputs at the end of the step: the spectra there in the
            // model's buffer (those before the source terms kept in x, or
            // recomputed below after the ice step)
            let mut src_lost = false;
            if let Some((hsb, t02b)) = seed {
                match (ice_on, self.iceref.as_ref()) {
                    (true, Some(ir)) => {
                        dtod(pva, raw_ptr(&x, &st))?;
                        ir.launch(&self.client, &self.d_va, &self.d_wn, &self.d_cg, &self.d_nflag, &self.d_dw, &self.d_ice, np, nk, nth, self.cfg.dtg)?;
                        src_lost = true;
                    }
                    _ => {
                        dtod(raw_ptr(&x, &st), pva)?;
                        self.sources();
                    }
                }
                self.sync();
                let (d_h, d_t) = (st.clone_htod(hsb)?, st.clone_htod(t02b)?);
                pc.outputs_adj(
                    pva,
                    self.dptr(&self.d_cg),
                    self.dptr(&self.d_sig),
                    self.dptr(&self.d_dden),
                    self.dptr(&self.d_nflag),
                    raw_ptr(&d_h, &st),
                    raw_ptr(&d_t, &st),
                    raw_ptr(ab, &st),
                    self.sp.fte as f64,
                    self.sp.dth as f64,
                    np as u32,
                )?;
                st.synchronize()?;
                if !src_lost {
                    dtod(pva, raw_ptr(&x, &st))?;
                }
            }
            part(bar, 3);
            let t1 = std::time::Instant::now();
            bar.secs[2] += (t1 - t0).as_secs_f64();
            // the ice step and the reflection (x the spectra before it)
            if let (Some(ka), true, Some(ir)) = (k.ice.as_ref(), ice_on, self.iceref.as_ref()) {
                use crate::cuda_ice::IcePtrs;
                if ka.ice && bar.icef.len() != np {
                    bar.icef = vec![0.0; np];
                }
                let d_ifb = if ka.ice { Some(st.clone_htod(&bar.icef)?) } else { None };
                let r = ir.refl.as_ref();
                let rp = |j: usize| r.map_or(0, |a| self.dptr(&a[j]));
                let p = IcePtrs {
                    va: raw_ptr(&x, &st),
                    vb: raw_ptr(ab, &st),
                    wn: self.dptr(&self.d_wn),
                    cg: self.dptr(&self.d_cg),
                    nflag: self.dptr(&self.d_nflag),
                    ice: self.dptr(&self.d_ice),
                    icef: icef0.as_ref().map_or(0, |c| raw_ptr(c, &st)),
                    icefb: d_ifb.as_ref().map_or(0, |c| raw_ptr(c, &st)),
                    reflc: rp(0),
                    refld: rp(1),
                    delx: rp(2),
                    dely: rp(3),
                    trnx: rp(4),
                    trny: rp(5),
                    berg: rp(6),
                };
                self.sync();
                ka.adjoint(&p, np, self.cfg.dtg as f64)?;
                st.synchronize()?;
                if let Some(d) = d_ifb {
                    bar.icef = st.clone_dtoh(&d)?;
                }
            }
            drop(icef0);
            part(bar, 4);
            // the spectra before the source terms again, if the outputs took
            // the model's buffer
            if src_lost {
                self.sync();
                dtod(pva, pa0)?;
                self.propagate(ntloc, itloch, facth, fack);
                self.sync();
            }
            // the source terms: the cotangent before them in place in ab
            // (each node's block reads its cotangent before writing it), x
            // the buffer of the value passes
            let d_ub = st.alloc_zeros::<f64>(np)?;
            let d_udb = st.alloc_zeros::<f64>(np)?;
            let d_pb = st.alloc_zeros::<f64>(np * NPB)?;
            if self.src.is_some() {
                self.sync();
                let info = k.srce.adjoint_dev(
                    &d,
                    pva,
                    raw_ptr(ab, &st),
                    raw_ptr(ab, &st),
                    raw_ptr(&d_ub, &st),
                    raw_ptr(&d_udb, &st),
                    raw_ptr(&d_pb, &st),
                    None,
                    Some(raw_ptr(&x, &st)),
                    self.cfg.dtg as f64,
                    np,
                    k.tape_max,
                    if s.nsub.is_empty() { None } else { Some(&s.nsub) },
                )?;
                bar.srce[0] += info.secs_fwd;
                bar.srce[1] += info.secs_adj;
                bar.srce[2] += info.batches as f64;
                bar.srce[3] += info.reruns as f64;
                bar.srce[4] += info.counted as u32 as f64;
                bar.free_min = bar.free_min.min(info.free_min);
                bar.tape_cap = bar.tape_cap.min(info.tape_cap);
                let pb = st.clone_dtoh(&d_pb)?;
                self.add_source_bar(bar, &pb, &d_ub, &d_udb, &st)?;
                st.synchronize()?;
            }
            drop((d_ub, d_udb, d_pb));
            st.synchronize()?;
            part(bar, 5);
            let t2 = std::time::Instant::now();
            bar.secs[0] += (t2 - t1).as_secs_f64();
            // the propagation: x the spectra after the geographic part, the
            // start of the W3KTP3 calls after it
            let pab = raw_ptr(ab, &st);
            let pbb = bar.bb.as_ref().map(|b| b.ptrs(&st));
            self.sync();
            dtod(pva, pa0)?;
            for _ in 0..itloch {
                self.ktp3(facth, fack);
            }
            if self.cfg.flcx {
                for ik in 0..nk {
                    self.geographic(ik);
                }
            }
            self.sync();
            dtod(raw_ptr(&x, &st), pva)?;
            // a scratch buffer for the transposes of W3KTP3 if it fits
            let (free, _) = cudarc::driver::result::mem_get_info()?;
            let w = if free > n8 + (3 << 30) { Some(st.alloc_zeros::<f64>(n)?) } else { None };
            for c in (itloch..ntloc).rev() {
                self.ktp3_adj_recomputed(pc, raw_ptr(&x, &st), c - itloch, w.as_ref().map(|w| raw_ptr(w, &st)), pab, facth, fack)?;
            }
            drop(w);
            // the geographic part, from the spectra before it (x freed for
            // the sub-steps of the UQ scheme)
            drop(x);
            self.sync();
            dtod(pva, pa0)?;
            for _ in 0..itloch {
                self.ktp3(facth, fack);
            }
            self.sync();
            bar.note_free();
            if self.cfg.flcx {
                for ik in (0..nk).rev() {
                    self.geographic_adj(pc, k.uq.as_ref(), ik, pva, pab, pbb)?;
                }
            }
            // the W3KTP3 calls before it, with x as their scratch
            let x = st.alloc_zeros::<f64>(n)?;
            for c in (0..itloch).rev() {
                self.ktp3_adj_recomputed(pc, pa0, c, Some(raw_ptr(&x, &st)), pab, facth, fack)?;
            }
            st.synchronize()?;
            part(bar, 6);
            t2
        };
        let pab = raw_ptr(ab, &st);
        // the forcing: level remap, drying and wetting, ice, open boundary
        if level_done {
            let d_wno = st.clone_htod(&s.wn)?;
            let d_cgo = st.clone_htod(&s.cg)?;
            let d_mode = st.clone_htod(&mode)?;
            pc.ulev_node_adj(pab, raw_ptr(&d_wno, &st), raw_ptr(&d_cgo, &st), self.dptr(&self.d_wn), self.dptr(&self.d_cg), raw_ptr(&d_mode, &st), self.dptr(&self.d_dsip), self.sp.fachfa as f64, np as u32)?;
            if !zero_lev.is_empty() {
                let d_z = st.clone_htod(&zero_lev)?;
                pc.zero_nodes(pab, raw_ptr(&d_z, &st), np as u32, zero_lev.len())?;
            }
        }
        if !zero_ice.is_empty() {
            let d_z = st.clone_htod(&zero_ice)?;
            pc.zero_nodes(pab, raw_ptr(&d_z, &st), np as u32, zero_ice.len())?;
        }
        // (the UQ scheme sets the open boundary itself, in W3XYP3)
        if self.nbnd > 0 && self.uq.is_none() {
            pc.zero_nodes(pab, self.dptr(&self.d_bnode), np as u32, self.nbnd)?;
        }
        st.synchronize()?;
        part(bar, 7);
        bar.secs[1] += t2.elapsed().as_secs_f64();
        Ok(())
    }

    /// The source terms of one step of a value run by the CUDA C value
    /// kernel ([`Config::srce_cuda`]), then the ice step and the reflection
    /// when they run, as [`Model::sources`] does with the CubeCL kernel.
    pub(crate) fn sources_cuda(&mut self) {
        let mut t = std::time::Instant::now();
        if self.srce_cu.is_none() {
            let tables = self.src_tables.as_ref().expect("the tables of the source terms");
            self.srce_cu = Some(crate::cuda_adj::SrceCuda::new(tables, self.nk, self.nth).expect("the CUDA C kernels of the source terms"));
        }
        let d = crate::cuda_adj::SrceDev {
            wn: self.dptr(&self.d_wn),
            cg: self.dptr(&self.d_cg),
            dw: self.dptr(&self.d_dw),
            u10: self.dptr(&self.d_u10),
            u10d: self.dptr(&self.d_u10d),
            ice: self.dptr(&self.d_ice),
            d50: self.dptr(&self.d_d50),
            psic: self.dptr(&self.d_psic),
            lnb: self.dptr(&self.d_lnb),
            nflag: self.dptr(&self.d_nflag),
        };
        let (pva, pust, pdt) = (self.dptr(&self.d_va), self.dptr(&self.d_ust), self.dptr(&self.d_dtdyn));
        self.sync();
        let k = self.srce_cu.as_ref().expect("CUDA C source terms");
        k.forward_into(&d, pva, pust, pdt, self.cfg.dtg as f64, self.np).expect("the CUDA C source terms");
        if self.profile {
            self.tick(5, &mut t);
            self.substep_stats();
            t = std::time::Instant::now();
        }
        if let Some(ir) = self.iceref.as_ref() {
            ir.launch(&self.client, &self.d_va, &self.d_wn, &self.d_cg, &self.d_nflag, &self.d_dw, &self.d_ice, self.np, self.nk, self.nth, self.cfg.dtg)
                .expect("ice and reflection step");
        }
        self.ref1_ug_step();
        self.tick(if self.profile { 6 } else { 5 }, &mut t);
    }

    /// A bound of the dynamic sub-steps of the source terms of each node in
    /// the step just run, the size of the tape of their adjoint (empty
    /// without the source terms): `DTDYN` is the mean of the steps of the
    /// limiter, and each sub-step but the last is at least that step /
    /// 2.0001 (the remainder split in `1 + INT(0.99 REM / DT)` parts) and the
    /// last at least 0.99 times it, so that the sub-steps are at most
    /// `2.0001 DTG / DTDYN`.
    pub(crate) fn nsub_bound(&self) -> Vec<u32> {
        if self.src.is_none() {
            return vec![];
        }
        let g = self.cfg.dtg as f64;
        self.download_f64(&self.d_dtdyn).iter().map(|&x| if x > 0.0 { (2.0001 * g / x).floor() as u32 + 1 } else { 0 }).collect()
    }

    /// One call of `W3KTP3` ([`Model::ktp3`]) in CUDA C on the spectra at
    /// `pw`, in place.
    fn ktp3_fwd_raw(&self, pc: &PropCuda, pw: u64, facth: f32, fack: f32) -> Result<()> {
        let kp = self.ktp3_ptrs();
        let (th, kk) = (self.cfg.flcth, self.cfg.flck);
        if self.itstep % 2 == 0 {
            if kk {
                pc.kshift(pw, None, &kp, fack as f64)?;
            }
            if th {
                pc.theta(pw, None, &kp, facth as f64)?;
            }
        } else {
            if th {
                pc.theta(pw, None, &kp, facth as f64)?;
            }
            if kk {
                pc.kshift(pw, None, &kp, fack as f64)?;
            }
        }
        pc.st.synchronize()?;
        Ok(())
    }

    /// The spectra before `W3KTP3` call `c` of the chain of calls starting at
    /// `c0`: the copy kept in `before` (one call in `s` of the chain), or the
    /// spectra recomputed into `work` from the last copy before it.
    #[allow(clippy::too_many_arguments)]
    fn ktp3_before(
        &self,
        pc: &PropCuda,
        before: &[Option<cudarc::driver::CudaSlice<f64>>],
        c: usize,
        c0: usize,
        s: usize,
        work: &mut Option<cudarc::driver::CudaSlice<f64>>,
        facth: f32,
        fack: f32,
    ) -> Result<u64> {
        let st = &pc.st;
        let cb = c0 + ((c - c0) / s) * s;
        let src = before[cb].as_ref().ok_or_else(|| anyhow!("no copy of the spectra before W3KTP3 call {cb}"))?;
        if cb == c {
            return Ok(raw_ptr(src, st));
        }
        let n = self.nk * self.np * self.nth;
        if work.is_none() {
            *work = Some(st.alloc_zeros::<f64>(n)?);
        }
        let pw = raw_ptr(work.as_ref().expect("work buffer"), st);
        unsafe { cudarc::driver::result::memcpy_dtod_async(pw, raw_ptr(src, st), n * 8, st.cu_stream())? };
        for _ in cb..c {
            self.ktp3_fwd_raw(pc, pw, facth, fack)?;
        }
        Ok(pw)
    }

    /// The transpose of the `W3KTP3` call whose spectra before it are those
    /// after `m` calls from `anchor`, recomputed in the model's buffer: with
    /// the scratch `work` as [`Model::ktp3_adj`]; without it, the first part
    /// of the call is run in place for the transpose of the second, then the
    /// spectra before the call are recomputed for the transpose of the
    /// first.
    #[allow(clippy::too_many_arguments)]
    fn ktp3_adj_recomputed(&mut self, pc: &PropCuda, anchor: u64, m: usize, work: Option<u64>, pab: u64, facth: f32, fack: f32) -> Result<()> {
        let n8 = self.nk * self.np * self.nth * 8;
        let pva = self.dptr(&self.d_va);
        let fill = |this: &mut Self| -> Result<()> {
            this.sync();
            unsafe { cudarc::driver::result::memcpy_dtod_async(pva, anchor, n8, pc.st.cu_stream())? };
            pc.st.synchronize()?;
            for _ in 0..m {
                this.ktp3(facth, fack);
            }
            this.sync();
            Ok(())
        };
        fill(self)?;
        if let Some(pw) = work {
            return self.ktp3_adj_raw(pc, pva, pw, pab, facth, fack);
        }
        let kp = self.ktp3_ptrs();
        let (th, kk) = (self.cfg.flcth, self.cfg.flck);
        if self.itstep % 2 == 0 {
            if kk {
                pc.kshift(pva, None, &kp, fack as f64)?;
            }
            if th {
                pc.theta(pva, Some(pab), &kp, facth as f64)?;
            }
            if kk {
                pc.st.synchronize()?;
                fill(self)?;
                pc.kshift(pva, Some(pab), &kp, fack as f64)?;
            }
        } else {
            if th {
                pc.theta(pva, None, &kp, facth as f64)?;
            }
            if kk {
                pc.kshift(pva, Some(pab), &kp, fack as f64)?;
            }
            if th {
                pc.st.synchronize()?;
                fill(self)?;
                pc.theta(pva, Some(pab), &kp, facth as f64)?;
            }
        }
        pc.st.synchronize()?;
        Ok(())
    }

    /// [`Model::ktp3_adj`] on raw pointers (`va` the spectra before the call,
    /// `work` scratch, `ab` the cotangent).
    fn ktp3_adj_raw(&self, pc: &PropCuda, pva: u64, pw: u64, pab: u64, facth: f32, fack: f32) -> Result<()> {
        let kp = self.ktp3_ptrs();
        let n = self.nk * self.np * self.nth;
        let k_first = self.itstep % 2 == 0;
        let (th, kk) = (self.cfg.flcth, self.cfg.flck);
        unsafe { cudarc::driver::result::memcpy_dtod_async(pw, pva, n * 8, pc.st.cu_stream())? };
        if k_first {
            if kk {
                pc.kshift(pw, None, &kp, fack as f64)?;
            }
            if th {
                pc.theta(pw, Some(pab), &kp, facth as f64)?;
            }
            if kk {
                pc.kshift(pva, Some(pab), &kp, fack as f64)?;
            }
        } else {
            if th {
                pc.theta(pw, None, &kp, facth as f64)?;
            }
            if kk {
                pc.kshift(pw, Some(pab), &kp, fack as f64)?;
            }
            if th {
                pc.theta(pva, Some(pab), &kp, facth as f64)?;
            }
        }
        pc.st.synchronize()?;
        Ok(())
    }

    /// The adjoint of the `nsteps` steps from the present state, with two
    /// levels of checkpoints in host memory: a value run keeps the state
    /// every `k1` steps; then, from the last segment back, each segment is
    /// run again from its checkpoint keeping the state at the start of each
    /// of its steps, and its steps are taken in reverse ([`Model::step_adj`]).
    /// `ab` holds the cotangent of the spectra at the end on entry and at the
    /// start on return; `seeds` gives the cotangents of `H_s` and `T_m02` at
    /// the end of a step (none: no observation then). Returns the cotangents
    /// of the parameters and the largest number of checkpoints held at once.
    /// The spectra of the checkpoints go to the host in a thread while the
    /// next step runs (`SnapCopier`), when the device has room for their
    /// staging buffer.
    pub fn adjoint_run(
        &mut self,
        k: &StepAdj,
        inp: &Inputs,
        nsteps: usize,
        k1: usize,
        ab: &mut cudarc::driver::CudaSlice<f64>,
        seeds: &dyn Fn(Time) -> Result<Option<(Vec<f64>, Vec<f64>)>>,
    ) -> Result<(StepBar, usize)> {
        let (bar, held, _) = self.adjoint_window(k, inp, WindowEnd::Steps(nsteps), k1, ab, seeds, None)?;
        Ok((bar, held))
    }

    /// [`Model::adjoint_run`] up to `end` (a number of steps, or the first
    /// step that ends at or after a time: the global steps of an
    /// unstructured grid with `DTMAX` vary), the cotangents `bar` of the
    /// parameters and of `ICEF` at the end given when `bar` is (those of a
    /// later part of a window, [`Model::read_cotangent`]; otherwise zero)
    /// and added to. Returns them, the largest number of checkpoints held at
    /// once and the number of steps.
    #[allow(clippy::too_many_arguments)]
    pub fn adjoint_window(
        &mut self,
        k: &StepAdj,
        inp: &Inputs,
        end: WindowEnd,
        k1: usize,
        ab: &mut cudarc::driver::CudaSlice<f64>,
        seeds: &dyn Fn(Time) -> Result<Option<(Vec<f64>, Vec<f64>)>>,
        bar: Option<StepBar>,
    ) -> Result<(StepBar, usize, usize)> {
        let k1 = k1.max(1);
        let mut bar = bar.unwrap_or_else(StepBar::new);
        if bar.bb.is_none() && self.uq.is_some() && self.nbnd > 0 && self.tbpin.is_some() {
            bar.bb = Some(BoundaryBar::zeros(&k.prop.st, self.nbnd * self.nk * self.nth)?);
        }
        let nsp = self.nk * self.np * self.nth;
        let mut cp = SnapCopier::new(nsp)?;
        // the copies of the checkpoints in a thread go through a staging
        // buffer of spectra on the device: without room for it (the lean
        // plan), synchronous copies
        let async_cp = crate::cuda_adj::free_mem() > nsp * 8 + crate::cuda_adj::ADJ_RESERVE;
        let snap = |this: &Self, cp: &mut SnapCopier| -> Result<Snap> {
            if async_cp {
                this.snapshot_async(cp)
            } else {
                Ok(this.snapshot())
            }
        };
        // the spectra of the last checkpoint of `l`, once copied
        let fill = |cp: &mut SnapCopier, l: &mut Vec<Snap>| -> Result<()> {
            if let Some(v) = cp.join()? {
                l.last_mut().ok_or_else(|| anyhow!("no checkpoint"))?.va = v;
            }
            Ok(())
        };
        let mut l1 = vec![];
        let t0 = std::time::Instant::now();
        let done = |n: usize, t: Time| match end {
            WindowEnd::Steps(m) => n >= m,
            WindowEnd::Time(s) => t >= s,
        };
        let mut n = 0usize;
        while !done(n, self.time) {
            if n % k1 == 0 {
                // the time of the checkpoint alone, the step before done
                self.sync();
                let ts = std::time::Instant::now();
                fill(&mut cp, &mut l1)?;
                l1.push(snap(self, &mut cp)?);
                bar.secs_runs[2] += ts.elapsed().as_secs_f64();
            }
            self.step()?;
            n += 1;
        }
        let nsteps = n;
        self.sync();
        let ts = std::time::Instant::now();
        fill(&mut cp, &mut l1)?;
        bar.secs_runs[2] += ts.elapsed().as_secs_f64();
        bar.secs_runs[0] += t0.elapsed().as_secs_f64();
        let held = l1.len() + k1.min(nsteps);
        let dtg = self.cfg.dtg as i64;
        for (j, c) in l1.iter().enumerate().rev() {
            let (n0, n1) = (j * k1, ((j + 1) * k1).min(nsteps));
            let t1 = std::time::Instant::now();
            self.restore(c, inp)?;
            let mut l2 = vec![];
            for _ in n0..n1 {
                self.sync();
                let ts = std::time::Instant::now();
                fill(&mut cp, &mut l2)?;
                l2.push(snap(self, &mut cp)?);
                bar.secs_runs[2] += ts.elapsed().as_secs_f64();
                self.step()?;
                l2.last_mut().ok_or_else(|| anyhow!("no checkpoint"))?.t_end = Some(self.time);
                // a bound of the sub-steps of the source terms in the step,
                // the size of the tape
                if self.src.is_some() {
                    l2.last_mut().ok_or_else(|| anyhow!("no checkpoint"))?.nsub = self.nsub_bound();
                }
            }
            self.sync();
            let ts = std::time::Instant::now();
            fill(&mut cp, &mut l2)?;
            cp.release()?;
            bar.secs_runs[2] += ts.elapsed().as_secs_f64();
            bar.secs_runs[1] += t1.elapsed().as_secs_f64();
            while let Some(sn) = l2.pop() {
                let t_end = sn.t_end.unwrap_or_else(|| Time::from_secs(sn.time.secs() + dtg));
                let sd = seeds(t_end)?;
                self.step_adj(k, &sn, inp, ab, &mut bar, sd.as_ref().map(|(h, t)| (h.as_slice(), t.as_slice())))?;
                if async_cp {
                    cp.recycle(sn.va);
                }
            }
        }
        bar.wait = cp.wait;
        Ok((bar, held, nsteps))
    }

    /// The cotangents at the start `t` of a part of a window into `dir`, for
    /// the part before it ([`Model::read_cotangent`]): `ab.f64` (the
    /// spectra), `icefb.f64` (`ICEF`, when the ice step runs), `bar.json`
    /// (the time, the cotangents of the parameters summed over the parts so
    /// far) and, when they are kept, those per node summed so far
    /// (`field_par.f64`, `field_wind.f64`, `field_wdir.f64`).
    pub fn write_cotangent(&self, dir: &std::path::Path, t: Time, ab: &cudarc::driver::CudaSlice<f64>, st: &std::sync::Arc<cudarc::driver::CudaStream>, bar: &StepBar) -> Result<()> {
        std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
        let v = st.clone_dtoh(ab)?;
        write_raw(dir, "ab.f64", &v)?;
        if !bar.icef.is_empty() {
            write_raw(dir, "icefb.f64", &bar.icef)?;
        }
        if let Some(f) = bar.fields.as_ref() {
            write_raw(dir, "field_par.f64", &f.par)?;
            write_raw(dir, "field_wind.f64", &f.wind)?;
            write_raw(dir, "field_wdir.f64", &f.wdir)?;
        }
        let j = serde_json::json!({"time": time_json(t), "np": self.np, "nk": self.nk, "nth": self.nth, "par": bar.par, "betadu": bar.bdu});
        std::fs::write(dir.join("bar.json"), serde_json::to_string_pretty(&j)?)?;
        Ok(())
    }

    /// The cotangents that [`Model::write_cotangent`] wrote in `dir`, at the
    /// time `t` (the end of this part): those of the spectra, and a
    /// `StepBar` with those of `ICEF` and of the parameters.
    pub fn read_cotangent(&self, dir: &std::path::Path, t: Time) -> Result<(Vec<f64>, StepBar)> {
        let j: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("bar.json")).with_context(|| format!("read {}/bar.json", dir.display()))?)?;
        let tc = json_time(&j["time"])?;
        if tc != t {
            bail!("{}: cotangents at {tc}, not at the end of this part {t}", dir.display());
        }
        let ab: Vec<f64> = read_raw(dir, "ab.f64")?;
        if ab.len() != self.nk * self.np * self.nth {
            bail!("{}: {} values of the spectra against {}", dir.display(), ab.len(), self.nk * self.np * self.nth);
        }
        let mut bar = StepBar::new();
        if let Some(p) = j["par"].as_array() {
            for (b, x) in bar.par.iter_mut().zip(p) {
                *b = x.as_f64().unwrap_or(0.0);
            }
        }
        if let Some(p) = j["betadu"].as_array() {
            for (b, x) in bar.bdu.iter_mut().zip(p) {
                *b = x.as_f64().unwrap_or(0.0);
            }
        }
        if dir.join("icefb.f64").exists() {
            bar.icef = read_raw(dir, "icefb.f64")?;
        }
        if dir.join("field_par.f64").exists() {
            bar.fields = Some(NodeFields { par: read_raw(dir, "field_par.f64")?, wind: read_raw(dir, "field_wind.f64")?, wdir: read_raw(dir, "field_wdir.f64")? });
        }
        Ok((ab, bar))
    }

    /// With the GQM, the source nodes by the interactions they use, from the
    /// spectra of the model and the wind of its last step: all the GQM, or
    /// with `GQMDIA = 1` by the weights of [`crate::sources::snl_gqmdia`]
    /// (`EMEAN` with its tail as in `W3SPR4`), and the nodes near a jump of
    /// these weights and, with the weight bounded, near a kink of the bound
    /// (the nodes with `RAT < 0` then use the DIA alone), then the dynamic sub-steps of each group over the last
    /// step (the global step over the mean dynamic step of the node), and for
    /// the tangent `dva` of the spectra its largest value in each group, with
    /// the nodes and bins where it is largest. Prints nothing with the DIA.
    /// Returns the nodes with `RAT < 0` at the end or in the spectra `va0` of
    /// the start (with the wind of the end).
    fn print_gqm_regimes(&self, va0: &[f64], dva: &[f64]) -> Vec<bool> {
        use crate::sources::{snl_gqmdia, snl_gqmdia_jump, snl_gqmdia_kink, snl_gqmdia_weights, P_FTE};
        let mut neg = vec![false; self.np];
        let Some(t) = self.src_tables.as_ref().filter(|t| t.gqi[0] > 0) else { return neg };
        let (np, nk, nth) = (self.np, self.nk, self.nth);
        let flag = self.download_u32(&self.d_nflag);
        let nodes: Vec<usize> = (0..np).filter(|&i| flag[i] & prop::FLAG_SEA != 0).collect();
        let dt = self.download_f64(&self.d_dtdyn);
        let nsub = |i: usize| if dt[i] > 0.0 { self.cfg.dtg as f64 / dt[i] } else { 0.0 };
        // number, sum and largest number of sub-steps of a group
        let text = |g: &[f64; 3]| format!("{:.1} (at most {:.0}, {:.2e} in all)", g[1] / g[0].max(1.0), g[2], g[1]);
        let add = |g: &mut [f64; 3], x: f64| *g = [g[0] + 1.0, g[1] + x, g[2].max(x)];
        if !t.gqmdia {
            let mut g = [0.0; 3];
            nodes.iter().for_each(|&i| add(&mut g, nsub(i)));
            println!("nonlinear interactions at the end of the steps: the GQM at the {} source nodes; sub-steps per node {}", nodes.len(), text(&g));
            return neg;
        }
        let (hthr, wthr) = (t.gq[6], t.gq[7]);
        let va = self.download_f64(&self.d_va);
        let u = self.download_f64(&self.d_u10);
        // DIA, blend, GQM, RAT < 0, within 1 % and 5 % of a jump, then of a
        // kink of the bound
        let mut c = [0usize; 8];
        let bound = t.gqmdia_bound;
        // the sub-steps: DIA, blend with RAT >= 0, blend with RAT < 0, GQM
        let mut g = [[0.0; 3]; 4];
        let emean = |va: &[f64], i: usize| {
            let mut e = 0.0;
            for k in 0..nk {
                let j = (k * np + i) * nth;
                let b = va[j..j + nth].iter().sum::<f64>() / self.cg[(k + 1) * np + i] as f64;
                e += b * (t.dden[k] + if k == nk - 1 { t.par[P_FTE] } else { 0.0 });
            }
            e.max(0.0)
        };
        // the largest tangent of each node: value, node, frequency, direction, group, H_s, RAT
        let mut big = vec![];
        for &i in &nodes {
            let e = emean(&va, i);
            let raw = snl_gqmdia(e, u[i], hthr, wthr).1;
            let (wd, wg) = snl_gqmdia_weights(e, u[i], hthr, wthr, bound);
            neg[i] = raw < 0.0 || snl_gqmdia(emean(va0, i), u[i], hthr, wthr).1 < 0.0;
            let mut m = (0.0f64, 0, 0);
            for k in 0..nk {
                for (j, x) in dva[(k * np + i) * nth..][..nth].iter().enumerate() {
                    // a NaN counts as infinite
                    let x = if x.is_nan() { f64::INFINITY } else { x.abs() };
                    if x > m.0 {
                        m = (x, k + 1, j + 1);
                    }
                }
            }
            big.push((m.0, i, m.1, m.2, neg[i], 4.0 * e.sqrt(), wg));
            c[if wg == 0.0 { 0 } else if wd == 0.0 { 2 } else { 1 }] += 1;
            c[3] += (raw < 0.0) as usize;
            add(&mut g[if raw < 0.0 { 2 } else if wg == 0.0 { 0 } else if wd == 0.0 { 3 } else { 1 }], nsub(i));
            let d = snl_gqmdia_jump(e, u[i], hthr, wthr);
            c[4] += (d < 0.01) as usize;
            c[5] += (d < 0.05) as usize;
            let d = snl_gqmdia_kink(e, u[i], hthr, wthr);
            c[6] += (d < 0.01) as usize;
            c[7] += (d < 0.05) as usize;
        }
        println!(
            "nonlinear interactions at the end of the steps, GQMDIA = 1 (H_s {hthr} m, U10 {wthr} m/s), {} source nodes: DIA {}, blend {} ({} with RAT < 0), GQM {}; near a jump of the weights (not differentiated) within 1 %: {}, 5 %: {}",
            nodes.len(), c[0], c[1], c[3], c[2], c[4], c[5]
        );
        if bound {
            println!(
                "the weight of the GQM is bounded to [0, 1]: the {} nodes with RAT < 0 are among those of the DIA; near a kink of the bound (RAT = 0) within 1 %: {}, 5 %: {}",
                c[3], c[6], c[7]
            );
        }
        println!(
            "sub-steps per node over the last step: DIA {}; blend with RAT >= 0 {}; {} {}; GQM {}",
            text(&g[0]), text(&g[1]), if bound { "RAT < 0 bounded to 0" } else { "blend with RAT < 0" }, text(&g[2]), text(&g[3])
        );
        big.sort_by(|a, b| b.0.total_cmp(&a.0));
        for (name, sel) in [("RAT < 0 at the start or the end", true), ("the others", false)] {
            let of = || big.iter().filter(|b| b.4 == sel);
            let above = |x: f64| of().filter(|b| b.0 > x).count();
            println!(
                "tangent of the spectra, nodes with {name}: {}, above 1e2 in {}, 1e4 {}, 1e8 {}, 1e16 {}, 1e32 {}; the largest:",
                of().count(), above(1e2), above(1e4), above(1e8), above(1e16), above(1e32)
            );
            for b in of().take(10) {
                println!("  node {} (from 1) frequency {} direction {}: {:.2e}; H_s {:.3} m, U10 {:.3} m/s, weight of the GQM {:.3}, {:.0} sub-steps", b.1 + 1, b.2, b.3, b.0, b.5, u[b.1], b.6, nsub(b.1));
            }
        }
        neg
    }

    /// Milestone M4 (`hww3-prop adj-step`): the dot-product tests of the
    /// adjoint of `nsteps` whole steps from the state of the model, against
    /// the tangent of the same steps ([`crate::prop_tl`], [`crate::srce_tl`]):
    /// `<adjoint(y), x>` against `<y, tangent(x)>` for `x` a random change of
    /// the spectra at the start, then a relative change of `BETAMAX`, `SDSC2`,
    /// `NLPROP` and `BJGAM` each and, with the ice step, a random change of
    /// `ICEF` at the ice nodes, and `y` a random cotangent of the spectra
    /// at the end. `dtauhf` is the derivative of the tail-stress table in
    /// `BETAMAX` (for the tangent of `BETAMAX`, laid out as the table). On a
    /// structured grid with boundary data that depend on the state
    /// ([`Model::uq_boundary_test_data`]), the boundary data along their
    /// tangents are one more direction; with `BETAMAX(dU/dt)`, a random
    /// change of the coefficients of its curve and a relative change of the
    /// forcing wind at every node (which changes the trend of the speed as
    /// well) are two more. `only` keeps some of the directions (with the GQM
    /// a tangent takes minutes per step). With `y_rat_pos`, `y` is 0 at the
    /// nodes where the GQM has a negative weight at the start or the end of
    /// the steps (a diagnostic of `GQMDIA = 1`, whose sub-steps are unstable
    /// there; the model is unchanged).
    #[allow(clippy::too_many_arguments)]
    pub fn adj_step_check(&mut self, inp: &Inputs, nsteps: usize, k1: usize, dtauhf: &[f64], tight: Option<bool>, lean: Option<bool>, batch: usize, only: Option<&[String]>, y_rat_pos: bool) -> Result<serde_json::Value> {
        use crate::sources::{NPAR, P_BBETA, P_BT_N, P_SDBC2, P_SDSC2, P_SNLC1};
        let (np, ne, nk, nth) = (self.np, self.ne, self.nk, self.nth);
        let n = nk * np * nth;
        let mut k = self.step_adj_kernels(dtauhf, 8 << 30)?;
        k.tight = tight;
        k.lean = lean;
        k.batch = batch;
        let st = k.prop.st.clone();
        // the check sets its own tangents: the one the model may have been
        // built with (UQ scheme) is dropped, with its memory
        self.tl = None;
        let s0 = self.snapshot();
        let dbb = match (&self.uq, &self.tl_bb) {
            (Some(_), Some((d0, dn))) if self.nbnd > 0 => Some((self.download_f64(d0), self.download_f64(dn))),
            _ => None,
        };
        let mut rng = Lcg(2027);
        let dva: Vec<f64> = rng.vec(n, -1.0, 1.0).iter().zip(&s0.va).map(|(r, x)| r * x).collect();
        let mut ybar = rng.vec(n, -1.0, 1.0);
        // a change of ICEF at the ice nodes, with the ice step
        let dicef: Vec<f64> = if s0.icef.is_empty() {
            vec![]
        } else {
            rng.vec(np, -1.0, 1.0).iter().zip(&s0.icef).zip(&s0.ice_c).map(|((r, f), &c)| if c > 0.0 { r * f } else { 0.0 }).collect()
        };
        let par = self.src_tables.as_ref().expect("sources").par.clone();
        let fb = std::mem::size_of::<F>();
        let client = self.client.clone();
        let e = |c: usize| client.empty(c.max(1) * fb);
        let mut classes = vec!["spectrum", "BETAMAX", "SDSC2", "NLPROP", "BJGAM"];
        if dicef.iter().any(|&x| x != 0.0) {
            classes.push("ICEF");
        } else if !dicef.is_empty() {
            // IRIGLOB-7M takes no ice forcing in ww3_multi.nml: no ice node
            println!("no ice node in the state: no change of ICEF");
        }
        if dbb.is_some() {
            classes.push("boundary");
        }
        // BETAMAX(dU/dt): random coefficients of its curve, and the forcing
        // wind (relative change at every node), whose tangent changes the
        // trend too
        let rbd = match self.cfg.betadu.as_ref() {
            Some(b) => {
                classes.push("BETADU");
                classes.push("WIND");
                rng.vec(b.knots.len(), -1.0, 1.0)
            }
            None => vec![],
        };
        if let Some(o) = only {
            if let Some(x) = o.iter().find(|x| !classes.contains(&x.as_str())) {
                bail!("--only {x}: the directions here are {}", classes.join(","));
            }
            classes.retain(|c| o.iter().any(|x| x == c));
        }
        let gqm = self.src_tables.as_ref().is_some_and(|t| t.gqi[0] > 0);
        if y_rat_pos && !(gqm && classes[0] == "spectrum") {
            bail!("--y-rat-pos needs the GQM and the direction spectrum");
        }
        let mut rhs = vec![];
        let mut t_tl = 0.0;
        for &name in &classes {
            let mut dpar = vec![0f64; NPAR];
            let mut dtab = vec![0f64; dtauhf.len().max(1)];
            let dv = if name == "spectrum" { dva.clone() } else { vec![0f64; n] };
            match name {
                "BETAMAX" => {
                    dpar[P_BBETA] = par[P_BBETA];
                    if par[P_BT_N] <= 1.0 {
                        dtab = dtauhf.iter().map(|x| x * par[P_BBETA]).collect();
                    }
                }
                "SDSC2" => dpar[P_SDSC2] = par[P_SDSC2],
                "NLPROP" => dpar[P_SNLC1] = par[P_SNLC1],
                "BJGAM" => dpar[P_SDBC2] = par[P_SDBC2],
                _ => {}
            }
            self.restore(&s0, inp)?;
            if let Some(b) = self.bdu.as_mut() {
                b.dcoef = if name == "BETADU" { rbd.clone() } else { vec![0.0; rbd.len()] };
            }
            let tl = Tangent {
                wind: name == "WIND",
                d_vad: self.upd(&dv),
                d_dac: e(np * nth),
                d_dac2: e(np * nth),
                d_dut: e(ne * nth),
                d_du10: self.upd(&vec![0.0; np]),
                d_du10d: self.upd(&vec![0.0; np]),
                d_dlnb: self.upd(&vec![0.0; np]),
                d_dpar: self.upd(&dpar),
                d_dtauhf: self.upd(&dtab),
                d_dhs: e(np),
                d_dt02: e(np),
                d_den: e(np),
            };
            let saved = self.tl.replace(tl);
            if let Some((d0, dn)) = dbb.as_ref() {
                let z = vec![0.0; d0.len()];
                let on = name == "boundary";
                self.tl_bb = Some((self.upd(if on { d0 } else { &z }), self.upd(if on { dn } else { &z })));
            }
            if !dicef.is_empty() {
                let h = if name == "ICEF" { self.upd(&dicef) } else { self.upd(&vec![0.0; np]) };
                if let Some(ir) = self.iceref.as_mut() {
                    ir.icefd = Some(h);
                }
            }
            self.sync();
            let t = std::time::Instant::now();
            for _ in 0..nsteps {
                self.step()?;
            }
            self.sync();
            t_tl += t.elapsed().as_secs_f64();
            if gqm {
                println!("tangent along {name}: {:.1} s", t.elapsed().as_secs_f64());
            }
            let out = self.download_f64(&self.tl.as_ref().expect("tangent").d_vad);
            self.tl = saved;
            if name == "spectrum" && gqm {
                let neg = self.print_gqm_regimes(&s0.va, &out);
                if y_rat_pos {
                    for (j, y) in ybar.iter_mut().enumerate() {
                        if neg[(j / nth) % np] {
                            *y = 0.0;
                        }
                    }
                    println!("y is 0 at the {} nodes with RAT < 0 at the start or the end", neg.iter().filter(|&&x| x).count());
                }
            }
            rhs.push((name, dot(&ybar, &out), dpar));
        }
        // the adjoint through the driver with two levels of checkpoints (the
        // memory of the tangents released for it)
        let saved = self.tl.take();
        let free0 = crate::cuda_adj::free_mem();
        let _ = self.client.memory_cleanup();
        println!(
            "device memory free: {:.2} GB after the tangent runs, {:.2} GB once their buffers are released",
            free0 as f64 / 1e9,
            crate::cuda_adj::free_mem() as f64 / 1e9
        );
        if let Some(b) = self.bdu.as_mut() {
            b.dcoef = vec![0.0; rbd.len()];
        }
        self.restore(&s0, inp)?;
        let mut ab = st.clone_htod(&ybar)?;
        let t = std::time::Instant::now();
        // the cotangent of the wind per node for the direction WIND
        let bar0 = if rbd.is_empty() { None } else { Some(self.step_bar(true)) };
        let (bar, held, _) = self.adjoint_window(&k, inp, WindowEnd::Steps(nsteps), k1, &mut ab, &|_| Ok(None), bar0)?;
        let t_adj = t.elapsed().as_secs_f64();
        let t_fwd = t_tl / classes.len() as f64;
        self.tl = saved;
        let abar = st.clone_dtoh(&ab)?;
        println!(
            "adj-step from {}: {nsteps} steps, checkpoints every {k1} steps ({held} held at most); tangent {t_fwd:.2} s per direction, adjoint with its value runs {t_adj:.2} s (value run {:.2}, segments again {:.2}, of which checkpoints {:.2}; adjoint steps: sources {:.2}, propagation and forcing {:.2}, recomputed steps {:.2}); checkpoints of {:.2} GB",
            s0.time,
            bar.secs_runs[0],
            bar.secs_runs[1],
            bar.secs_runs[2],
            bar.secs[0],
            bar.secs[1],
            bar.secs[2],
            s0.bytes() as f64 / 1e9
        );
        println!("adjoint steps: {}; waits for the copies of the checkpoints {:.2} s", bar.parts_text(), bar.wait);
        println!("{:<10} {:>14} {:>14} {:>10}", "direction", "<adj(y),x>", "<y,tl(x)>", "rel");
        let mut rows = vec![];
        for (name, r, dpar) in rhs {
            let l = match name {
                "spectrum" => dot(&abar, &dva),
                "BETAMAX" => bar.par[0] * dpar[P_BBETA],
                "SDSC2" => bar.par[1] * dpar[P_SDSC2],
                "NLPROP" => bar.par[2] * dpar[P_SNLC1],
                "BJGAM" => bar.par[3] * dpar[P_SDBC2],
                "boundary" => match (bar.bb.as_ref(), dbb.as_ref()) {
                    (Some(b), Some((d0, dn))) => dot(&st.clone_dtoh(&b.b0)?, d0) + dot(&st.clone_dtoh(&b.bn)?, dn),
                    _ => bail!("no cotangents of the boundary data"),
                },
                "BETADU" => dot(&bar.bdu[..rbd.len()], &rbd),
                "WIND" => bar.fields.as_ref().map_or(0.0, |f| f.wind.iter().sum()),
                _ => dot(&bar.icef, &dicef),
            };
            let rel = (l - r).abs() / r.abs().max(1e-300);
            println!("{name:<10} {l:>14.6e} {r:>14.6e} {rel:>10.2e}");
            rows.push(serde_json::json!({"direction": name, "adj": l, "tl": r, "rel": rel}));
        }
        Ok(serde_json::json!({"start": s0.time.to_string(), "steps": nsteps, "k1": k1, "held": held, "t_tl": t_fwd, "t_adj": t_adj, "secs": bar.secs, "secs_runs": bar.secs_runs, "parts": bar.parts, "wait": bar.wait, "srce": bar.srce, "tight": bar.tight, "lean": bar.lean, "lean_batches": bar.lean_batches, "lean_cap": bar.lean_cap, "geo_again": bar.geo_again, "free_min": bar.free_min, "tape_cap": bar.tape_cap, "snap_gb": s0.bytes() as f64 / 1e9, "rows": rows}))
    }
}

/// The pinned host buffer of the copies of the checkpoints (allocated once,
/// grown when needed): its address and its length in values.
static PINNED: std::sync::Mutex<(usize, usize)> = std::sync::Mutex::new((0, 0));

/// `f` on a pinned host buffer of at least `n` values (page-locked memory,
/// so that the copies from and to the device run at the bus's speed).
fn with_pinned<R>(n: usize, f: impl FnOnce(&mut [f64]) -> R) -> R {
    let mut g = PINNED.lock().expect("pinned buffer");
    if g.1 < n {
        if g.0 != 0 {
            unsafe { cudarc::driver::result::free_host(g.0 as *mut std::ffi::c_void) }.expect("free the pinned buffer");
        }
        let p = unsafe { cudarc::driver::result::malloc_host(n * 8, 0) }.expect("pinned host memory");
        *g = (p as usize, n);
    }
    // SAFETY: the buffer holds g.1 >= n values and the lock keeps it to us
    let buf = unsafe { std::slice::from_raw_parts_mut(g.0 as *mut f64, n) };
    f(buf)
}

/// A copy of `src` into `dst` by the threads of the host.
fn par_copy(dst: &mut [f64], src: &[f64]) {
    dst.par_chunks_mut(1 << 20).zip(src.par_chunks(1 << 20)).for_each(|(d, s)| d.copy_from_slice(s));
}

/// The raw pointer of a `cudarc` buffer.
pub(crate) fn raw_ptr<T>(s: &cudarc::driver::CudaSlice<T>, st: &cudarc::driver::CudaStream) -> u64 {
    use cudarc::driver::DevicePtr;
    let (p, _g) = s.device_ptr(st);
    p
}

// ---------------------------------------------------------------------------
// The state of a run on disk: a run continued in another job bit for bit
// ---------------------------------------------------------------------------

/// Values per chunk of the raw copies between the device and the files of
/// [`Model::write_state`] and [`Model::read_state`] (512 MB).
const STATE_CHUNK: usize = 1 << 26;

/// The CUDA context of the device (its primary context, which CubeCL uses)
/// made current on this thread, for the raw copies of cudarc between the
/// buffers of the model and the host. Building the CUDA C kernels of the
/// adjoint does it; a run without them (`run --state-out`, `--state-in`)
/// never does, and the copies then fail with `CUDA_ERROR_INVALID_CONTEXT`.
fn cuda_current() -> Result<std::sync::Arc<cudarc::driver::CudaContext>> {
    let ctx = cudarc::driver::CudaContext::new(0)?;
    ctx.bind_to_thread()?;
    Ok(ctx)
}

use anyhow::Context as _;

fn raw_bytes<T: Copy>(v: &[T]) -> &[u8] {
    // SAFETY: plain numbers (f64, f32, i32), read as their bytes
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

fn raw_bytes_mut<T: Copy>(v: &mut [T]) -> &mut [u8] {
    // SAFETY: plain numbers (f64, f32, i32), any bytes being a value
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, std::mem::size_of_val(v)) }
}

fn write_raw<T: Copy>(dir: &std::path::Path, name: &str, v: &[T]) -> Result<()> {
    std::fs::write(dir.join(name), raw_bytes(v)).with_context(|| format!("write {}", dir.join(name).display()))
}

fn read_raw<T: Copy + Default>(dir: &std::path::Path, name: &str) -> Result<Vec<T>> {
    let p = dir.join(name);
    let b = std::fs::read(&p).with_context(|| format!("read {}", p.display()))?;
    let w = std::mem::size_of::<T>();
    if b.len() % w != 0 {
        bail!("{}: {} bytes, not a whole number of values of {w} bytes", p.display(), b.len());
    }
    let mut v = vec![T::default(); b.len() / w];
    raw_bytes_mut(&mut v).copy_from_slice(&b);
    Ok(v)
}

fn time_json(t: Time) -> serde_json::Value {
    serde_json::json!([t.0, t.1])
}

fn otime_json(t: Option<Time>) -> serde_json::Value {
    t.map_or(serde_json::Value::Null, time_json)
}

fn json_time(v: &serde_json::Value) -> Result<Time> {
    match v.as_array().map(|a| a.as_slice()) {
        Some([d, s]) => Ok(Time(
            d.as_i64().ok_or_else(|| anyhow!("time {v}"))? as i32,
            s.as_i64().ok_or_else(|| anyhow!("time {v}"))? as i32,
        )),
        _ => bail!("time {v}"),
    }
}

fn json_otime(v: &serde_json::Value) -> Result<Option<Time>> {
    if v.is_null() {
        Ok(None)
    } else {
        json_time(v).map(Some)
    }
}

impl<F: Real> Model<F> {
    /// The time of the state written in `dir` by [`Model::write_state`].
    pub fn state_time(dir: &std::path::Path) -> Result<Time> {
        let p = dir.join("state.json");
        let j: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&p).with_context(|| format!("read {}", p.display()))?)?;
        json_time(&j["time"])
    }

    /// The state of the run after its last step, in double precision, in
    /// the directory `dir`, so that another job continues the run bit for
    /// bit ([`Model::read_state`]):
    /// - the checkpoint of the adjoint (`Snap`: time, `ITSTEP`, the
    ///   forcing records held and the positions in their files, depths,
    ///   levels, masks, ice, floe diameters, wavenumbers and group speeds),
    ///   with its times in `state.json` and its arrays in raw files;
    /// - the spectra (`va.f64`) and, in a tangent run, their tangent
    ///   (`vad.f64`) and that of the floe diameters (`icefd.f64`): NSPEC x
    ///   NSEA values each, 31 GB on 3 M nodes, copied by chunks.
    ///
    /// At a whole hour only, where the global steps of `W3WAVE` start a
    /// call; not with the UQ scheme.
    pub fn write_state(&self, dir: &std::path::Path) -> Result<()> {
        use std::io::Write;
        if std::mem::size_of::<F>() != 8 {
            bail!("the state of a run is written in double precision (--f64)");
        }
        if self.uq.is_some() {
            bail!("the state of a run of the UQ scheme is not written");
        }
        if self.time.secs() % 3600 != 0 {
            bail!("the state of a run is written at a whole hour, not at {}", self.time);
        }
        let _ctx = cuda_current()?;
        std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
        let s = self.snapshot_with(vec![]);
        write_raw(dir, "wn.f64", &s.wn)?;
        write_raw(dir, "cg.f64", &s.cg)?;
        write_raw(dir, "icef.f64", &s.icef)?;
        write_raw(dir, "dw.f32", &s.dw)?;
        write_raw(dir, "wlv.f32", &s.wlv)?;
        write_raw(dir, "mapsta.i32", &s.mapsta)?;
        write_raw(dir, "mapst2.i32", &s.mapst2)?;
        write_raw(dir, "ice_c.f32", &s.ice_c)?;
        write_raw(dir, "c0x.f32", &s.c0.0)?;
        write_raw(dir, "c0y.f32", &s.c0.1)?;
        write_raw(dir, "cnx.f32", &s.cn.0)?;
        write_raw(dir, "cny.f32", &s.cn.1)?;
        write_raw(dir, "w0x.f32", &s.w0.0)?;
        write_raw(dir, "w0y.f32", &s.w0.1)?;
        write_raw(dir, "wnx.f32", &s.wnx.0)?;
        write_raw(dir, "wny.f32", &s.wnx.1)?;
        write_raw(dir, "bbpi0.f32", &s.bbpi0)?;
        write_raw(dir, "bbpin.f32", &s.bbpin)?;
        let n = self.nk * self.np * self.nth;
        let dump = |h: &Handle, name: &str| -> Result<()> {
            self.sync();
            let base = self.dptr(h);
            let p = dir.join(name);
            let mut f = std::io::BufWriter::with_capacity(1 << 24, std::fs::File::create(&p).with_context(|| format!("create {}", p.display()))?);
            let mut buf = vec![0f64; STATE_CHUNK.min(n)];
            let mut i0 = 0;
            while i0 < n {
                let m = (n - i0).min(STATE_CHUNK);
                unsafe { cudarc::driver::result::memcpy_dtoh_sync(&mut buf[..m], base + (i0 * 8) as u64) }?;
                f.write_all(raw_bytes(&buf[..m]))?;
                i0 += m;
            }
            f.flush()?;
            Ok(())
        };
        dump(&self.d_va, "va.f64")?;
        if let Some(tl) = self.tl.as_ref() {
            dump(&tl.d_vad, "vad.f64")?;
        }
        if let Some(h) = self.iceref.as_ref().and_then(|ir| ir.icefd.as_ref()) {
            write_raw(dir, "icefd.f64", &self.to_host_direct(h, self.np))?;
        }
        let rdf = |x: Option<(Option<Time>, bool)>| x.map_or(serde_json::Value::Null, |(t, e)| serde_json::json!([otime_json(t), e]));
        let j = serde_json::json!({
            "time": time_json(s.time), "itstep": s.itstep, "np": self.np, "nk": self.nk, "nth": self.nth,
            "tangent": self.tl.is_some(), "tlev": time_json(s.tlev), "tice": time_json(s.tice),
            "lev": rdf(s.lev), "ice": rdf(s.ice), "tc0": otime_json(s.tc0), "tcn": otime_json(s.tcn),
            "tw0": otime_json(s.tw0), "twn": otime_json(s.twn), "tbpi0": otime_json(s.tbpi0), "tbpin": otime_json(s.tbpin),
        });
        std::fs::write(dir.join("state.json"), serde_json::to_string_pretty(&j)?)?;
        Ok(())
    }

    /// Back to the state written in `dir` by [`Model::write_state`] (the
    /// model built from calm at its time, with the same inputs `inp`):
    /// [`Model::restore`] of its checkpoint, then its spectra and, in a
    /// tangent run, their tangent and that of the floe diameters.
    pub fn read_state(&mut self, dir: &std::path::Path, inp: &Inputs) -> Result<()> {
        use std::io::Read;
        if std::mem::size_of::<F>() != 8 {
            bail!("the state of a run is read in double precision (--f64)");
        }
        if self.uq.is_some() {
            bail!("the state of a run of the UQ scheme is not read");
        }
        let _ctx = cuda_current()?;
        let p = dir.join("state.json");
        let j: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&p).with_context(|| format!("read {}", p.display()))?)?;
        for (k, v) in [("np", self.np), ("nk", self.nk), ("nth", self.nth)] {
            if j[k].as_u64() != Some(v as u64) {
                bail!("{}: {k} {} for {v} of the model", p.display(), j[k]);
            }
        }
        if j["tangent"].as_bool() != Some(self.tl.is_some()) {
            bail!("{}: a state of a {} run for a {} run", p.display(), if self.tl.is_some() { "value" } else { "tangent" }, if self.tl.is_some() { "tangent" } else { "value" });
        }
        let jrd = |v: &serde_json::Value| -> Result<Option<(Option<Time>, bool)>> {
            if v.is_null() {
                return Ok(None);
            }
            Ok(Some((json_otime(&v[0])?, v[1].as_bool().ok_or_else(|| anyhow!("{v}"))?)))
        };
        let s = Snap {
            time: json_time(&j["time"])?,
            itstep: j["itstep"].as_u64().ok_or_else(|| anyhow!("{}: itstep", p.display()))?,
            va: vec![],
            nsub: vec![],
            t_end: None,
            uq_steps: None,
            ug_steps: None,
            uq_bb: None,
            wn: read_raw(dir, "wn.f64")?,
            cg: read_raw(dir, "cg.f64")?,
            icef: read_raw(dir, "icef.f64")?,
            dw: read_raw(dir, "dw.f32")?,
            wlv: read_raw(dir, "wlv.f32")?,
            mapsta: read_raw(dir, "mapsta.i32")?,
            mapst2: read_raw(dir, "mapst2.i32")?,
            ice_c: read_raw(dir, "ice_c.f32")?,
            tlev: json_time(&j["tlev"])?,
            tice: json_time(&j["tice"])?,
            lev: jrd(&j["lev"])?,
            ice: jrd(&j["ice"])?,
            tc0: json_otime(&j["tc0"])?,
            tcn: json_otime(&j["tcn"])?,
            c0: (read_raw(dir, "c0x.f32")?, read_raw(dir, "c0y.f32")?),
            cn: (read_raw(dir, "cnx.f32")?, read_raw(dir, "cny.f32")?),
            tw0: json_otime(&j["tw0"])?,
            twn: json_otime(&j["twn"])?,
            w0: (read_raw(dir, "w0x.f32")?, read_raw(dir, "w0y.f32")?),
            wnx: (read_raw(dir, "wnx.f32")?, read_raw(dir, "wny.f32")?),
            wprev: None,
            tbpi0: json_otime(&j["tbpi0"])?,
            tbpin: json_otime(&j["tbpin"])?,
            bbpi0: read_raw(dir, "bbpi0.f32")?,
            bbpin: read_raw(dir, "bbpin.f32")?,
        };
        if s.time.secs() % 3600 != 0 {
            bail!("{}: a state at {}, not at a whole hour", p.display(), s.time);
        }
        self.restore(&s, inp)?;
        let n = self.nk * self.np * self.nth;
        let load = |h: &Handle, name: &str| -> Result<()> {
            let p = dir.join(name);
            let len = std::fs::metadata(&p).with_context(|| format!("read {}", p.display()))?.len();
            if len != (n * 8) as u64 {
                bail!("{}: {len} bytes for {n} values", p.display());
            }
            self.sync();
            let base = self.dptr(h);
            let mut f = std::io::BufReader::with_capacity(1 << 24, std::fs::File::open(&p)?);
            let mut buf = vec![0f64; STATE_CHUNK.min(n)];
            let mut i0 = 0;
            while i0 < n {
                let m = (n - i0).min(STATE_CHUNK);
                f.read_exact(raw_bytes_mut(&mut buf[..m]))?;
                unsafe { cudarc::driver::result::memcpy_htod_sync(base + (i0 * 8) as u64, &buf[..m]) }?;
                i0 += m;
            }
            Ok(())
        };
        load(&self.d_va, "va.f64")?;
        if let Some(tl) = self.tl.as_ref() {
            load(&tl.d_vad, "vad.f64")?;
        }
        if dir.join("icefd.f64").exists() {
            let v: Vec<f64> = read_raw(dir, "icefd.f64")?;
            let h = self.upd(&v);
            match self.iceref.as_mut() {
                Some(ir) if ir.icefd.is_some() => ir.icefd = Some(h),
                _ => bail!("{}: a tangent of the floe diameters for a run without it", dir.display()),
            }
        }
        Ok(())
    }
}

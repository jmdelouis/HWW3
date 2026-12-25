//! The lean plan of the memory of the adjoint of a step
//! ([`StepAdj::lean`]), for grids whose spectra in double precision fill
//! most of the device: on `glob_hpx1024`, 31.1 GB per buffer of spectra,
//! about 40.5 GB for the model and 31.1 GB more for the cotangent, so that
//! the roomy and tight plans (three or four buffers of spectra) do not fit.
//! Besides the model and the cotangent, the lean plan holds only buffers of
//! a batch of nodes and, in the geographic adjoint, the slices of the
//! model's spectra already taken back:
//! 1. the spectra after the geographic part are recomputed in the model's
//!    buffer from the checkpoint (the `W3KTP3` calls before it, then the
//!    geographic sub-steps of every frequency);
//! 2. the parts of the step that act node by node after it (the `W3KTP3`
//!    calls after it, the source terms, the ice step, the shoreline
//!    reflection of an unstructured grid, the outputs) run forward and back
//!    on batches of consecutive nodes, in compact copies of their arrays
//!    ([`crate::cuda_lean`]): the cotangent of each batch becomes that after
//!    the geographic part;
//! 3. the spectra before the geographic part are recomputed in the model's
//!    buffer, and the geographic adjoint of each frequency, from the
//!    highest, keeps the states of its sub-steps in the slices of the
//!    frequencies already done (and of its own) and in buffers of the free
//!    memory ([`PropCuda::geographic_adj_slots`]);
//! 4. the `W3KTP3` calls before the geographic part are taken back batch by
//!    batch, from the spectra of the checkpoint in host memory.
//!
//! The values recomputed are those of the run (the CubeCL kernels of the
//! model for the propagation of the whole grid, the ice step and the
//! reflection; the CUDA C value kernels for `W3KTP3` and the source terms of
//! a batch, as in the other plans).

use super::*;
use crate::cuda_adj::{SrceDev, NPB};
use crate::cuda_lean::{LeanCuda, Ref1Ptrs};
use crate::cuda_prop::Ktp3Ptrs;

/// The per-node arrays of the model gathered for a batch, in `F`: depth,
/// wind speed and direction, ice concentration, sediment (`D50`, `PSIC`),
/// depth gradients, currents, current gradients, the great-circle term and
/// the extra `ln BETAMAX` of the node (`BETAMAX(dU/dt)`).
const NODE_F: usize = 16;

/// Compact copies of the arrays of a batch of at most `cap` nodes (CubeCL
/// buffers of the model's client, which the CUDA C kernels read and write
/// through their raw pointers): the batch now held is the nodes
/// `i0 .. i0 + nb`.
struct Batch {
    cap: usize,
    nb: usize,
    i0: usize,
    wn: Handle,
    cg: Handle,
    nflag: Handle,
    /// [`NODE_F`] arrays.
    f: Vec<Handle>,
    /// With the ice step: `ICEF` for the value pass (which changes it),
    /// `ICEF` at the start of the step and its cotangent.
    icef: Option<[Handle; 3]>,
    /// With the reflection of the ice kernel: its seven per-node arrays.
    refl: Option<[Handle; 7]>,
    /// Buffers of spectra.
    sp: Vec<Handle>,
}

/// The coastal nodes of the shoreline reflection of an unstructured grid
/// on the host (their index, `REFLD(1:2)` and the words of their `IOBPD`).
struct Coast {
    cnode: Vec<u32>,
    crd: Vec<u32>,
    cmlo: Vec<u32>,
    cmhi: Vec<u32>,
}

/// The coastal nodes of a batch, in the compact numbering of the batch.
struct CoastBatch {
    nc: usize,
    cnode: Handle,
    crd: Handle,
    cmlo: Handle,
    cmhi: Handle,
    em: Handle,
    rb: Handle,
}

impl<F: Real> Model<F> {
    /// The per-node arrays of [`NODE_F`], in its order.
    fn node_arrays(&self) -> [&Handle; NODE_F] {
        [
            &self.d_dw,
            &self.d_u10,
            &self.d_u10d,
            &self.d_ice,
            &self.d_d50,
            &self.d_psic,
            &self.d_dddx,
            &self.d_dddy,
            &self.d_cx,
            &self.d_cy,
            &self.d_dcxdx,
            &self.d_dcxdy,
            &self.d_dcydx,
            &self.d_dcydy,
            &self.d_cthg0,
            &self.d_lnb,
        ]
    }

    /// The buffers of a batch of at most `cap` nodes with `nsp` buffers of
    /// spectra (with `ice`, those of `ICEF` when the ice step runs).
    fn batch_new(&self, cap: usize, nsp: usize, ice: bool) -> Batch {
        let ice = ice && self.iceref.as_ref().is_some_and(|ir| ir.icef.is_some());
        let (nk, nth) = (self.nk, self.nth);
        let e = |n: usize| self.client.empty(n.max(1) * 8);
        let refl = self.iceref.as_ref().and_then(|ir| ir.refl.as_ref()).map(|_| [e(4 * cap), self.client.empty(6 * cap * 4), e(cap), e(cap), e(cap), e(cap), e(cap)]);
        Batch {
            cap,
            nb: 0,
            i0: 0,
            wn: e((nk + 2) * cap),
            cg: e((nk + 2) * cap),
            nflag: self.client.empty(cap.max(1) * 4),
            f: (0..NODE_F).map(|_| e(cap)).collect(),
            icef: if ice { Some([e(cap), e(cap), e(cap)]) } else { None },
            refl,
            sp: (0..nsp).map(|_| e(nk * cap * nth)).collect(),
        }
    }

    /// The nodes `i0 .. i0 + nb` of the model's arrays into the batch `b`.
    fn batch_gather(&self, lk: &LeanCuda, b: &mut Batch, i0: usize, nb: usize) -> Result<()> {
        if nb > b.cap {
            bail!("a batch of {nb} nodes in buffers of {}", b.cap);
        }
        let (np, nk) = (self.np, self.nk);
        b.i0 = i0;
        b.nb = nb;
        self.sync();
        lk.gather(self.dptr(&self.d_wn), self.dptr(&b.wn), np, i0, nb, nk + 2, 1)?;
        lk.gather(self.dptr(&self.d_cg), self.dptr(&b.cg), np, i0, nb, nk + 2, 1)?;
        lk.gather_u32(self.dptr(&self.d_nflag), self.dptr(&b.nflag), np, i0, nb, 1, 1)?;
        for (src, dst) in self.node_arrays().iter().zip(&b.f) {
            lk.gather(self.dptr(src), self.dptr(dst), np, i0, nb, 1, 1)?;
        }
        if let (Some(h), Some(ir)) = (b.icef.as_ref(), self.iceref.as_ref()) {
            if let Some(src) = ir.icef.as_ref() {
                lk.gather(self.dptr(src), self.dptr(&h[0]), np, i0, nb, 1, 1)?;
                lk.gather(self.dptr(src), self.dptr(&h[1]), np, i0, nb, 1, 1)?;
            }
        }
        if let (Some(h), Some(r)) = (b.refl.as_ref(), self.iceref.as_ref().and_then(|ir| ir.refl.as_ref())) {
            lk.gather(self.dptr(&r[0]), self.dptr(&h[0]), np, i0, nb, 1, 4)?;
            lk.gather_u32(self.dptr(&r[1]), self.dptr(&h[1]), np, i0, nb, 1, 6)?;
            for j in 2..7 {
                lk.gather(self.dptr(&r[j]), self.dptr(&h[j]), np, i0, nb, 1, 1)?;
            }
        }
        lk.st.synchronize()?;
        Ok(())
    }

    /// The arrays of `W3KTP3` of the batch `b`.
    fn batch_ktp3_ptrs(&self, b: &Batch) -> Ktp3Ptrs {
        let mut k = self.ktp3_ptrs();
        let f = |j: usize| self.dptr(&b.f[j]);
        k.wn = self.dptr(&b.wn);
        k.cg = self.dptr(&b.cg);
        k.dw = f(0);
        k.dddx = f(6);
        k.dddy = f(7);
        k.cx = f(8);
        k.cy = f(9);
        k.dcxdx = f(10);
        k.dcxdy = f(11);
        k.dcydx = f(12);
        k.dcydy = f(13);
        k.cthg0 = f(14);
        k.nflag = self.dptr(&b.nflag);
        k.np = b.nb as u32;
        k
    }

    /// The arrays of the source terms of the batch `b`.
    fn batch_srce(&self, b: &Batch) -> SrceDev {
        let f = |j: usize| self.dptr(&b.f[j]);
        SrceDev {
            wn: self.dptr(&b.wn),
            cg: self.dptr(&b.cg),
            dw: f(0),
            u10: f(1),
            u10d: f(2),
            ice: f(3),
            d50: f(4),
            psic: f(5),
            lnb: f(15),
            nflag: self.dptr(&b.nflag),
        }
    }

    /// One call of `W3KTP3` in CUDA C on the spectra at `pw` (in place) with
    /// the arrays `kp`.
    fn ktp3_call(&self, pc: &PropCuda, kp: &Ktp3Ptrs, pw: u64, facth: f32, fack: f32) -> Result<()> {
        let (th, kk) = (self.cfg.flcth, self.cfg.flck);
        if self.itstep % 2 == 0 {
            if kk {
                pc.kshift(pw, None, kp, fack as f64)?;
            }
            if th {
                pc.theta(pw, None, kp, facth as f64)?;
            }
        } else {
            if th {
                pc.theta(pw, None, kp, facth as f64)?;
            }
            if kk {
                pc.kshift(pw, None, kp, fack as f64)?;
            }
        }
        Ok(())
    }

    /// The transpose of [`Model::ktp3_call`] (`va` the spectra before the
    /// call, `n` values; `work` scratch of `n` values; `ab` the cotangent
    /// after the call, replaced by that before it).
    #[allow(clippy::too_many_arguments)]
    fn ktp3_call_adj(&self, pc: &PropCuda, kp: &Ktp3Ptrs, pva: u64, pw: u64, pab: u64, n: usize, facth: f32, fack: f32) -> Result<()> {
        let (th, kk) = (self.cfg.flcth, self.cfg.flck);
        unsafe { cudarc::driver::result::memcpy_dtod_async(pw, pva, n * 8, pc.st.cu_stream())? };
        if self.itstep % 2 == 0 {
            if kk {
                pc.kshift(pw, None, kp, fack as f64)?;
            }
            if th {
                pc.theta(pw, Some(pab), kp, facth as f64)?;
            }
            if kk {
                pc.kshift(pva, Some(pab), kp, fack as f64)?;
            }
        } else {
            if th {
                pc.theta(pw, None, kp, facth as f64)?;
            }
            if kk {
                pc.kshift(pw, Some(pab), kp, fack as f64)?;
            }
            if th {
                pc.theta(pva, Some(pab), kp, facth as f64)?;
            }
        }
        Ok(())
    }

    /// The coastal nodes of the shoreline reflection of the unstructured
    /// grid on the host, if it runs.
    fn coast_host(&self) -> Option<Coast> {
        let r = self.rug.as_ref()?;
        if r.nc == 0 {
            return None;
        }
        let rd = |h: &Handle, n: usize| self.download_u32(h)[..n].to_vec();
        Some(Coast { cnode: rd(&r.d_cnode, r.nc), crd: rd(&r.d_crd, 2 * r.nc), cmlo: rd(&r.d_cmlo, r.nc), cmhi: rd(&r.d_cmhi, r.nc) })
    }

    /// The coastal nodes of the nodes `i0 .. i1` (none: no coastal node
    /// there).
    fn coast_batch(&self, c: &Coast, i0: usize, i1: usize) -> Option<CoastBatch> {
        let j0 = c.cnode.partition_point(|&i| (i as usize) < i0);
        let j1 = c.cnode.partition_point(|&i| (i as usize) < i1);
        if j1 == j0 {
            return None;
        }
        let nc = j1 - j0;
        let up = |v: &[u32]| self.client.create_from_slice(u32::as_bytes(v));
        let local: Vec<u32> = c.cnode[j0..j1].iter().map(|&i| i - i0 as u32).collect();
        Some(CoastBatch {
            nc,
            cnode: up(&local),
            crd: up(&c.crd[2 * j0..2 * j1]),
            cmlo: up(&c.cmlo[j0..j1]),
            cmhi: up(&c.cmhi[j0..j1]),
            em: self.client.empty(4 * nc * 8),
            rb: self.client.empty(nc * self.nk * 8),
        })
    }

    /// The means of the shoreline reflection of the coastal nodes `cb` of
    /// the batch `b` from the spectra `va` of the batch, then, with `band`,
    /// the reflection itself on `va` (the CubeCL kernels of the run, with
    /// the scalars `p`); with `vad`, their tangent along `vad` too.
    fn ref1_batch(&self, b: &Batch, cb: &CoastBatch, va: &Handle, vad: Option<&Handle>, p: &Handle, band: bool) {
        let (nb, nk, nth) = (b.nb, self.nk, self.nth);
        let n = nk * nb * nth;
        let tang = vad.is_some() as u32;
        let vad = vad.unwrap_or(va);
        let (c, d) = self.dims(cb.nc);
        unsafe {
            crate::ref1_ug::ref1_ug_mean::launch_unchecked::<F>(
                &self.client,
                c,
                d,
                crate::prop::address(n),
                crate::srce::bfl(va, n),
                crate::srce::bfl(vad, n),
                bf(&b.cg, (nk + 2) * nb),
                bf(&self.d_sig, nk + 2),
                bf(&self.d_dden, nk),
                bf(&cb.cnode, cb.nc),
                bf(&cb.em, 4 * cb.nc),
                nb,
                cb.nc,
                tang,
                nk,
                nth,
            );
        }
        if !band {
            return;
        }
        let (c, d) = self.dims(cb.nc * nk);
        unsafe {
            crate::ref1_ug::ref1_ug_band::launch_unchecked::<F>(
                &self.client,
                c,
                d,
                crate::prop::address(n),
                crate::srce::bfl(va, n),
                crate::srce::bfl(vad, n),
                bf(&self.d_ecos, nth),
                bf(&self.d_sig, nk + 2),
                bf(&cb.cnode, cb.nc),
                bf(&cb.crd, 2 * cb.nc),
                bf(&cb.cmlo, cb.nc),
                bf(&cb.cmhi, cb.nc),
                bf(&b.nflag, nb),
                bf(&cb.em, 4 * cb.nc),
                bf(p, crate::ref1_ug::NP),
                nb,
                cb.nc,
                tang,
                nk,
                nth,
            );
        }
    }

    /// The nodes of a batch: `StepAdj::batch` when set, otherwise as many as
    /// let `nsp` buffers of spectra and the arrays of a batch take a third
    /// of the free memory of the device beyond the reserve of the adjoint
    /// of the source terms (the rest for its tape and scratch).
    fn batch_nodes(&self, k: &StepAdj, nsp: usize) -> usize {
        if k.batch > 0 {
            return k.batch.min(self.np);
        }
        let per = 8 * (nsp * self.nk * self.nth + 2 * (self.nk + 2) + NODE_F + 20);
        let free = crate::cuda_adj::free_mem().saturating_sub(crate::cuda_adj::ADJ_RESERVE);
        (free / 3 / per).clamp(1024, 1 << 16).min(self.np)
    }

    /// The step of [`Model::step_adj`] in the lean plan, after the restore of
    /// the checkpoint `s` and [`Model::prepare`]: the propagation, the source
    /// terms, the ice step and the reflections (and with `seed` the outputs)
    /// taken back, `ab` from the cotangent at the end of the step to that at
    /// its start before the forcing. Returns the time of the propagation
    /// adjoint (s), the rest added to `bar`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn step_adj_lean(
        &mut self,
        k: &StepAdj,
        s: &Snap,
        ab: &mut cudarc::driver::CudaSlice<f64>,
        bar: &mut StepBar,
        seed: Option<(&[f64], &[f64])>,
        ntloc: usize,
        itloch: usize,
        facth: f32,
        fack: f32,
    ) -> Result<f64> {
        use std::time::Instant;
        if self.uq.is_some() {
            bail!("the lean plan of the adjoint is for unstructured grids (the UQ scheme takes the tight or roomy plan)");
        }
        if s.va.is_empty() {
            bail!("the lean plan reads the spectra of the checkpoint from host memory");
        }
        let lk = k.lean_k.as_ref().ok_or_else(|| anyhow!("the lean plan needs its kernels (StepAdj::lean_k)"))?;
        let pc = &k.prop;
        let st = pc.st.clone();
        let (np, nk, nth) = (self.np, self.nk, self.nth);
        let nspec = nk * nth;
        let dtg = self.cfg.dtg;
        let pab = raw_ptr(ab, &st);
        let mut t_prop_adj = 0.0;
        // 1. the spectra after the geographic part
        let t = Instant::now();
        for _ in 0..itloch {
            self.ktp3(facth, fack);
        }
        if self.cfg.flcx {
            for ik in 0..nk {
                self.geographic(ik);
            }
        }
        self.sync();
        bar.parts[2] += t.elapsed().as_secs_f64();
        bar.secs[2] += t.elapsed().as_secs_f64();
        bar.note_free();
        // 2. the parts after it, batch by batch: buffers of spectra xs (before
        // the sources), xi (after them), xr (after the ice step), xo (after
        // the reflection, for the outputs), the cotangent, the scratch of
        // W3KTP3 and its states
        let na = ntloc - itloch;
        let ice = k.ice.is_some() && self.iceref.is_some();
        let coast = self.coast_host();
        let outs = seed.is_some();
        let (i_xs, i_xi, i_ab, i_w) = (0, 1, 2, 3);
        let i_xr = if ice { 4 } else { i_xi };
        let i_xo = if outs && coast.is_some() { 4 + ice as usize } else { i_xr };
        let i_st = 4 + ice as usize + (outs && coast.is_some()) as usize;
        let nsp = i_st + na;
        let cap = self.batch_nodes(k, nsp);
        let mut b = self.batch_new(cap, nsp, ice);
        let ice_ka = k.ice.as_ref();
        if ice_ka.is_some_and(|ka| ka.ice) && bar.icef.len() != np {
            bar.icef = vec![0.0; np];
        }
        // the raw pointers of the batch's buffers (through a clone of the
        // client: the model is borrowed mutably below)
        let client = self.client.clone();
        let pd = move |h: &Handle| -> u64 { client.get_resource::<CudaSrv>(h.clone()).expect("a CUDA buffer").resource().ptr };
        // the tangent of the wind of the step along the forcing wind, for the
        // cotangents per node
        let wtl = if bar.fields.is_some() { Some(self.wind_factor_tl(np)) } else { None };
        let mut nbatch = 0usize;
        let mut i0 = 0usize;
        while i0 < np {
            let nb = cap.min(np - i0);
            let nbs = nspec * nb;
            let t = Instant::now();
            self.batch_gather(lk, &mut b, i0, nb)?;
            let kp = self.batch_ktp3_ptrs(&b);
            let d = self.batch_srce(&b);
            let bp: Vec<u64> = b.sp.iter().map(|h| pd(h)).collect();
            let dtod = |dst: u64, src: u64| -> Result<()> {
                unsafe { cudarc::driver::result::memcpy_dtod_async(dst, src, nbs * 8, st.cu_stream())? };
                Ok(())
            };
            // the W3KTP3 calls after the geographic part, keeping the spectra
            // before each
            lk.gather(pd(&self.d_va), bp[i_xs], np, i0, nb, nk, nth)?;
            lk.st.synchronize()?;
            for c in 0..na {
                dtod(bp[i_st + c], bp[i_xs])?;
                self.ktp3_call(pc, &kp, bp[i_xs], facth, fack)?;
            }
            dtod(bp[i_xi], bp[i_xs])?;
            st.synchronize()?;
            // the source terms, the ice step and the reflection
            k.srce.forward_dev(&d, bp[i_xi], dtg as f64, nb)?;
            if ice {
                dtod(bp[i_xr], bp[i_xi])?;
                st.synchronize()?;
                let ir = self.iceref.as_ref().expect("ice step");
                let fh = |j: usize| &b.f[j];
                let ih = b.icef.as_ref();
                let rh = b.refl.as_ref();
                let args = crate::srce_ice::IceRefArgs {
                    va: &b.sp[i_xr],
                    wn: &b.wn,
                    cg: &b.cg,
                    nflag: &b.nflag,
                    depth: Some(fh(0)),
                    ice: ir.icef.as_ref().map(|_| fh(3)),
                    icef: ih.map(|h| &h[0]),
                    reflc: rh.map(|a| &a[0]),
                    refld: rh.map(|a| &a[1]),
                    delx: rh.map(|a| &a[2]),
                    dely: rh.map(|a| &a[3]),
                    trnx: rh.map(|a| &a[4]),
                    trny: rh.map(|a| &a[5]),
                    berg: rh.map(|a| &a[6]),
                };
                ir.kernel.launch(&self.client, &args, nb, nk, nth, dtg)?;
                self.sync();
            }
            let cb = coast.as_ref().and_then(|c| self.coast_batch(c, i0, i0 + nb));
            if let Some(cb) = cb.as_ref() {
                if outs {
                    dtod(bp[i_xo], bp[i_xr])?;
                    st.synchronize()?;
                }
                // the means from the spectra before the reflection (in xo
                // before its band changes it)
                let r = self.rug.as_ref().expect("REF1 on the unstructured grid");
                self.ref1_batch(&b, cb, &b.sp[if outs { i_xo } else { i_xr }], None, &r.d_p, outs);
                self.sync();
            }
            let t1 = Instant::now();
            bar.parts[3] += (t1 - t).as_secs_f64();
            bar.secs[2] += (t1 - t).as_secs_f64();
            // the cotangent of the batch, then the outputs, the reflection and
            // the ice step taken back
            lk.gather(pab, bp[i_ab], np, i0, nb, nk, nth)?;
            if let Some((hsb, t02b)) = seed {
                let (d_h, d_t) = (st.clone_htod(&hsb[i0..i0 + nb])?, st.clone_htod(&t02b[i0..i0 + nb])?);
                lk.st.synchronize()?;
                let xo = if cb.is_some() { i_xo } else { i_xr };
                pc.outputs_adj(bp[xo], pd(&b.cg), pd(&self.d_sig), pd(&self.d_dden), pd(&b.nflag), raw_ptr(&d_h, &st), raw_ptr(&d_t, &st), bp[i_ab], self.sp.fte as f64, self.sp.dth as f64, nb as u32)?;
                st.synchronize()?;
            }
            if let Some(cb) = cb.as_ref() {
                let r = self.rug.as_ref().expect("REF1 on the unstructured grid");
                let rp = Ref1Ptrs {
                    cg: pd(&b.cg),
                    sig: pd(&self.d_sig),
                    dden: pd(&self.d_dden),
                    ecos: pd(&self.d_ecos),
                    cnode: pd(&cb.cnode),
                    crd: pd(&cb.crd),
                    cmlo: pd(&cb.cmlo),
                    cmhi: pd(&cb.cmhi),
                    nflag: pd(&b.nflag),
                    em: pd(&cb.em),
                    p: pd(&r.d_p),
                    np: nb as u32,
                    nc: cb.nc as u32,
                };
                lk.st.synchronize()?;
                lk.ref1_adj(bp[i_xr], bp[i_ab], &rp, pd(&cb.rb))?;
            }
            lk.st.synchronize()?;
            if let (Some(ka), true) = (ice_ka, ice) {
                use crate::cuda_ice::IcePtrs;
                let ih = b.icef.as_ref();
                if let (true, Some(h)) = (ka.ice, ih) {
                    unsafe { cudarc::driver::result::memcpy_htod_sync(pd(&h[2]), &bar.icef[i0..i0 + nb]) }?;
                    // (a copy from pageable memory may return before its DMA
                    // ends, and the streams do not wait for the null stream)
                    st.context().synchronize()?;
                }
                let rp = |j: usize| b.refl.as_ref().map_or(0, |a| pd(&a[j]));
                let p = IcePtrs {
                    va: bp[i_xi],
                    vb: bp[i_ab],
                    wn: pd(&b.wn),
                    cg: pd(&b.cg),
                    nflag: pd(&b.nflag),
                    ice: pd(&b.f[3]),
                    icef: ih.map_or(0, |h| pd(&h[1])),
                    icefb: ih.map_or(0, |h| pd(&h[2])),
                    reflc: rp(0),
                    refld: rp(1),
                    delx: rp(2),
                    dely: rp(3),
                    trnx: rp(4),
                    trny: rp(5),
                    berg: rp(6),
                };
                ka.adjoint(&p, nb, dtg as f64)?;
                ka.st.synchronize()?;
                if let (true, Some(h)) = (ka.ice, ih) {
                    unsafe { cudarc::driver::result::memcpy_dtoh_sync(&mut bar.icef[i0..i0 + nb], pd(&h[2])) }?;
                }
            }
            let t2 = Instant::now();
            bar.parts[4] += (t2 - t1).as_secs_f64();
            bar.secs[0] += (t2 - t1).as_secs_f64();
            // the source terms, in place in the cotangent (xi, free now, the
            // buffer of their value passes)
            if self.src.is_some() {
                let d_ub = st.alloc_zeros::<f64>(nb)?;
                let d_udb = st.alloc_zeros::<f64>(nb)?;
                let d_pb = st.alloc_zeros::<f64>(nb * NPB)?;
                let hint = if s.nsub.len() == np { Some(&s.nsub[i0..i0 + nb]) } else { None };
                let info = k.srce.adjoint_dev(
                    &d,
                    bp[i_xs],
                    bp[i_ab],
                    bp[i_ab],
                    raw_ptr(&d_ub, &st),
                    raw_ptr(&d_udb, &st),
                    raw_ptr(&d_pb, &st),
                    None,
                    Some(bp[i_xi]),
                    dtg as f64,
                    nb,
                    k.tape_max,
                    hint,
                )?;
                bar.srce[0] += info.secs_fwd;
                bar.srce[1] += info.secs_adj;
                bar.srce[2] += info.batches as f64;
                bar.srce[3] += info.reruns as f64;
                bar.srce[4] += info.counted as u32 as f64;
                bar.free_min = bar.free_min.min(info.free_min);
                bar.tape_cap = bar.tape_cap.min(info.tape_cap);
                let pb = st.clone_dtoh(&d_pb)?;
                match wtl.as_ref() {
                    Some((du, dd)) => bar.add_source(i0, &pb, &st.clone_dtoh(&d_ub)?, &st.clone_dtoh(&d_udb)?, &du[i0..i0 + nb], &dd[i0..i0 + nb]),
                    None => bar.add_source(i0, &pb, &[], &[], &[], &[]),
                }
                self.add_betadu_bar(bar, i0, &pb);
            }
            st.synchronize()?;
            let t3 = Instant::now();
            bar.parts[5] += (t3 - t2).as_secs_f64();
            bar.secs[0] += (t3 - t2).as_secs_f64();
            // the W3KTP3 calls after the geographic part
            for c in (0..na).rev() {
                self.ktp3_call_adj(pc, &kp, bp[i_st + c], bp[i_w], bp[i_ab], nbs, facth, fack)?;
            }
            st.synchronize()?;
            lk.scatter(bp[i_ab], pab, np, i0, nb, nk, nth)?;
            lk.st.synchronize()?;
            let dt = t3.elapsed().as_secs_f64();
            bar.parts[6] += dt;
            t_prop_adj += dt;
            nbatch += 1;
            i0 += nb;
        }
        drop(b);
        let _ = self.client.memory_cleanup();
        bar.note_free();
        // 3. the spectra before the geographic part, then its adjoint, from
        // the highest frequency (the fewest sub-steps), the states of the
        // sub-steps in the slices of the frequencies done and in buffers of
        // the free memory
        let t = Instant::now();
        self.to_device(0, &s.va);
        for _ in 0..itloch {
            self.ktp3(facth, fack);
        }
        self.sync();
        let dt = t.elapsed().as_secs_f64();
        bar.parts[2] += dt;
        bar.secs[2] += dt;
        let t = Instant::now();
        let mut again = 0usize;
        if self.cfg.flcx {
            let pva = self.dptr(&self.d_va);
            let slice = (np * nth * 8) as u64;
            // the buffers needed beyond the slices of the frequencies done:
            // the states of the sub-steps and three of scratch, six slots at
            // least (PropCuda::geographic_adj_slots)
            let need = (0..nk).map(|ik| (self.max_iter(ik) as usize + 4).max(6).saturating_sub(nk - ik)).max().unwrap_or(0);
            // and at least those of the highest frequency, which has only its
            // own slice
            let least = 5;
            let ut = 2 * self.ne * nth * 8 + 2 * (3 * self.rg.as_ref().map_or(0, |r| r.nr) * nth * 8);
            let room = crate::cuda_adj::free_mem().saturating_sub(ut + (2 << 30)) / (slice as usize);
            let nx = need.min(room);
            anyhow::ensure!(nx >= least.min(need), "the geographic adjoint needs {} buffers of {} GB, the device has room for {room}", least.min(need), slice as f64 / 1e9);
            let mut extra = vec![];
            for _ in 0..nx {
                extra.push(st.alloc_zeros::<f64>(np * nth)?);
            }
            bar.note_free();
            for ik in (0..nk).rev() {
                let mut slots: Vec<u64> = (ik..nk).map(|j| pva + j as u64 * slice).collect();
                slots.extend(extra.iter().map(|x| raw_ptr(x, &st)));
                self.coef_for(ik);
                self.sync();
                let g = self.geo_ptrs();
                again += pc.geographic_adj_slots(ik, self.max_iter(ik) as usize, pva, pab, self.dptr(&self.d_cg), &g, &slots)?;
            }
            drop(extra);
        }
        let dt = t.elapsed().as_secs_f64();
        bar.parts[6] += dt;
        t_prop_adj += dt;
        // 4. the W3KTP3 calls before it, from the spectra of the checkpoint
        let t = Instant::now();
        if itloch > 0 {
            let nsp = 3 + itloch;
            let cap = self.batch_nodes(k, nsp);
            let mut b = self.batch_new(cap, nsp, false);
            let bp: Vec<u64> = b.sp.iter().map(|h| pd(h)).collect();
            let mut i0 = 0usize;
            while i0 < np {
                let nb = cap.min(np - i0);
                let nbs = nspec * nb;
                self.batch_gather(lk, &mut b, i0, nb)?;
                let kp = self.batch_ktp3_ptrs(&b);
                for ik in 0..nk {
                    let o = (ik * np + i0) * nth;
                    unsafe { cudarc::driver::result::memcpy_htod_sync(bp[0] + (ik * nb * nth * 8) as u64, &s.va[o..o + nb * nth]) }?;
                }
                st.context().synchronize()?;
                for c in 0..itloch {
                    unsafe { cudarc::driver::result::memcpy_dtod_async(bp[3 + c], bp[0], nbs * 8, st.cu_stream())? };
                    self.ktp3_call(pc, &kp, bp[0], facth, fack)?;
                }
                lk.gather(pab, bp[1], np, i0, nb, nk, nth)?;
                lk.st.synchronize()?;
                st.synchronize()?;
                for c in (0..itloch).rev() {
                    self.ktp3_call_adj(pc, &kp, bp[3 + c], bp[2], bp[1], nbs, facth, fack)?;
                }
                st.synchronize()?;
                lk.scatter(bp[1], pab, np, i0, nb, nk, nth)?;
                lk.st.synchronize()?;
                i0 += nb;
            }
            drop(b);
            let _ = self.client.memory_cleanup();
        }
        let dt = t.elapsed().as_secs_f64();
        bar.parts[6] += dt;
        t_prop_adj += dt;
        bar.lean += 1;
        bar.lean_batches += nbatch;
        bar.lean_cap = bar.lean_cap.max(cap);
        bar.geo_again += again;
        Ok(t_prop_adj)
    }

    /// Milestone M4 (`hww3-prop adj-lean`): the dot-product tests of the
    /// kernels of the lean plan on the state after [`Model::prepare`], for
    /// grids whose spectra fill the device: `<adjoint(y), x>` against
    /// `<y, tangent(x)>` for random `x` (relative to the spectra) and `y`,
    /// - for one call of `W3KTP3`, taken back batch by batch of `cap` nodes
    ///   (0: 32,768) by the CUDA C transposes on the compact arrays of the
    ///   batches, against the CubeCL tangent of the whole grid;
    /// - for the geographic propagation of the frequencies `iks`, taken back
    ///   by [`PropCuda::geographic_adj_slots`] with all the states of the
    ///   sub-steps kept, then again with the fewest slots that keep one
    ///   state in `c` (its cotangent must be the same to the bit);
    /// - for the shoreline reflection of the unstructured grid, if it runs,
    ///   on the coastal nodes, with the scalars of the run and again with
    ///   the frequency ramp of `REFFREQ` on.
    pub fn adj_lean_check(&mut self, iks: &[usize], cap: usize) -> Result<serde_json::Value> {
        use std::time::Instant;
        if std::mem::size_of::<F>() != 8 {
            bail!("adj-lean needs the model in double precision (--f64)");
        }
        let (np, ne, nk, nth) = (self.np, self.ne, self.nk, self.nth);
        let nspec = nk * nth;
        let n = nspec * np;
        let nsl = np * nth;
        let (ntloc, itloch, facth, fack) = self.prepare()?;
        let pc = PropCuda::new(nk, nth)?;
        let lk = LeanCuda::new(nk, nth)?;
        let st = pc.st.clone();
        let cap = if cap > 0 { cap.min(np) } else { (1 << 15).min(np) };
        let va0 = self.to_host(&self.d_va, n);
        let mut rng = Lcg(2030);
        let mut rows = vec![];
        let client = self.client.clone();
        let pd = move |h: &Handle| -> u64 { client.get_resource::<CudaSrv>(h.clone()).expect("a CUDA buffer").resource().ptr };
        let tangent = |this: &Self, vad: Handle| -> Tangent {
            let e = |k: usize| crate::model::empty_buffer(&this.client, k.max(1) * 8);
            Tangent {
                wind: false,
                d_vad: vad,
                d_dac: e(nsl),
                d_dac2: e(nsl),
                d_dut: e(ne * nth),
                d_du10: e(np),
                d_du10d: e(np),
                d_dlnb: e(np),
                d_dpar: e(1),
                d_dtauhf: e(1),
                d_dhs: e(np),
                d_dt02: e(np),
                d_den: e(np),
            }
        };
        let htod = |p: u64, v: &[f64]| -> Result<()> {
            unsafe { cudarc::driver::result::memcpy_htod_sync(p, v) }?;
            st.context().synchronize()?;
            Ok(())
        };
        let dtoh = |v: &mut [f64], p: u64| -> Result<()> {
            unsafe { cudarc::driver::result::memcpy_dtoh_sync(v, p) }?;
            Ok(())
        };
        let row = |rows: &mut Vec<serde_json::Value>, part: &str, lhs: f64, rhs: f64, t_tl: f64, t_adj: f64, extra: serde_json::Value| {
            let rel = (lhs - rhs).abs() / rhs.abs().max(1e-300);
            println!("{part:<34} {lhs:>14.6e} {rhs:>14.6e} {rel:>10.2e} {t_tl:>9.3} {t_adj:>9.3}");
            rows.push(serde_json::json!({"part": part, "adj": lhs, "tl": rhs, "rel": rel, "t_tl": t_tl, "t_adj": t_adj, "extra": extra}));
        };
        println!("adj-lean at {}: NTLOC {ntloc}, ITLOCH {itloch}, batches of {cap} nodes", self.time);
        println!("{:<34} {:>14} {:>14} {:>10} {:>9} {:>9}", "part", "<adj(y),x>", "<y,tl(x)>", "rel", "tl (s)", "adj (s)");
        // one call of W3KTP3
        {
            let dva: Vec<f64> = rng.vec(n, -1.0, 1.0).iter().zip(&va0).map(|(r, x)| r * x).collect();
            let ybar = rng.vec(n, -1.0, 1.0);
            let vad = self.upd(&dva);
            self.tl = Some(tangent(self, vad));
            self.sync();
            let t0 = Instant::now();
            self.ktp3(facth, fack);
            self.sync();
            let t_tl = t0.elapsed().as_secs_f64();
            let tlout = self.to_host(&self.tl.as_ref().expect("tangent").d_vad, n);
            let rhs = dot(&ybar, &tlout);
            drop(tlout);
            self.tl = None;
            let _ = self.client.memory_cleanup();
            self.to_device(0, &va0);
            let mut b = self.batch_new(cap, 3, false);
            let bp: Vec<u64> = b.sp.iter().map(|h| pd(h)).collect();
            let mut abb = vec![0.0; nspec * cap];
            let mut lhs = 0.0;
            let t1 = Instant::now();
            let mut i0 = 0usize;
            while i0 < np {
                let nb = cap.min(np - i0);
                self.batch_gather(&lk, &mut b, i0, nb)?;
                lk.gather(self.dptr(&self.d_va), bp[0], np, i0, nb, nk, nth)?;
                lk.st.synchronize()?;
                for ik in 0..nk {
                    let o = (ik * np + i0) * nth;
                    htod(bp[1] + (ik * nb * nth * 8) as u64, &ybar[o..o + nb * nth])?;
                }
                let kp = self.batch_ktp3_ptrs(&b);
                self.ktp3_call_adj(&pc, &kp, bp[0], bp[2], bp[1], nspec * nb, facth, fack)?;
                st.synchronize()?;
                dtoh(&mut abb[..nspec * nb], bp[1])?;
                for ik in 0..nk {
                    let o = (ik * np + i0) * nth;
                    lhs += dot(&abb[ik * nb * nth..(ik + 1) * nb * nth], &dva[o..o + nb * nth]);
                }
                i0 += nb;
            }
            let t_adj = t1.elapsed().as_secs_f64();
            drop(b);
            let _ = self.client.memory_cleanup();
            row(&mut rows, "W3KTP3 call (batches)", lhs, rhs, t_tl, t_adj, serde_json::json!({"cap": cap}));
        }
        // the geographic propagation of the frequencies iks
        if self.cfg.flcx {
            for &ik in iks.iter().filter(|&&ik| ik < nk) {
                self.to_device(0, &va0);
                let x: Vec<f64> = rng.vec(nsl, -1.0, 1.0).iter().zip(&va0[ik * nsl..(ik + 1) * nsl]).map(|(r, v)| r * v).collect();
                let y = rng.vec(nsl, -1.0, 1.0);
                // the tangent: x in the slice of ik (the others are not read),
                // a dedicated allocation as those of the model (a page of a
                // pool cannot hold the spectra of a large grid)
                let vad = crate::model::empty_buffer(&self.client, n * 8);
                htod(self.dptr(&vad) + (ik * nsl * 8) as u64, &x)?;
                self.tl = Some(tangent(self, vad));
                self.sync();
                let t0 = Instant::now();
                self.geographic(ik);
                self.sync();
                let t_tl = t0.elapsed().as_secs_f64();
                let mut tl = vec![0.0; nsl];
                dtoh(&mut tl, self.dptr(&self.tl.as_ref().expect("tangent").d_vad) + (ik * nsl * 8) as u64)?;
                let rhs = dot(&y, &tl);
                self.tl = None;
                let _ = self.client.memory_cleanup();
                // the adjoint: the cotangent of the slice in a buffer of its
                // own, passed as the slice ik of a whole array of spectra
                self.to_device(0, &va0);
                let nsub = self.max_iter(ik) as usize;
                let pva = self.dptr(&self.d_va);
                let slice = (nsl * 8) as u64;
                let vab = st.alloc_zeros::<f64>(nsl)?;
                let pvab = raw_ptr(&vab, &st).wrapping_sub(ik as u64 * slice);
                let mut slots: Vec<u64> = std::iter::once(ik).chain((0..nk).filter(|&j| j != ik)).map(|j| pva + j as u64 * slice).collect();
                let ut = 2 * ne * nth * 8 + 6 * self.rg.as_ref().map_or(0, |r| r.nr) * nth * 8;
                let room = crate::cuda_adj::free_mem().saturating_sub(ut + (2 << 30)) / nsl / 8;
                let mut extra = vec![];
                for _ in 0..(nsub + 4).saturating_sub(nk).min(room) {
                    extra.push(st.alloc_zeros::<f64>(nsl)?);
                }
                slots.extend(extra.iter().map(|e| raw_ptr(e, &st)));
                let run = |this: &Self, slots: &[u64]| -> Result<(Vec<f64>, f64, usize)> {
                    htod(pva + ik as u64 * slice, &va0[ik * nsl..(ik + 1) * nsl])?;
                    htod(raw_ptr(&vab, &st), &y)?;
                    this.coef_for(ik);
                    this.sync();
                    let g = this.geo_ptrs();
                    let t = Instant::now();
                    let again = pc.geographic_adj_slots(ik, nsub, pva, pvab, this.dptr(&this.d_cg), &g, slots)?;
                    let secs = t.elapsed().as_secs_f64();
                    let mut ab = vec![0.0; nsl];
                    dtoh(&mut ab, raw_ptr(&vab, &st))?;
                    Ok((ab, secs, again))
                };
                let (ab_a, t_adj, _) = run(self, &slots)?;
                let lhs = dot(&ab_a, &x);
                let c_a = PropCuda::geo_interval(nsub, slots.len() - 3);
                row(&mut rows, &format!("geographic ik={ik} ({nsub} sub-steps)"), lhs, rhs, t_tl, t_adj, serde_json::json!({"ik": ik, "nsub": nsub, "slots": slots.len(), "c": c_a}));
                // again with the fewest slots that keep one state in c
                let few = (2..=nsub.max(2)).filter_map(|c| (nsub >= 2 * c).then(|| nsub.div_ceil(c) + (c - 1).max(2))).min();
                if let Some(k) = few.filter(|&k| k + 3 <= slots.len()) {
                    let (ab_b, t_b, again) = run(self, &slots[..k + 3])?;
                    let dmax = ab_a.iter().zip(&ab_b).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
                    let c = PropCuda::geo_interval(nsub, k);
                    println!("  ik={ik}: {k} slots of states (one in {} kept, {again} sub-steps recomputed, {t_b:.3} s): largest |difference| from all kept {dmax:e}", c.unwrap_or(0));
                    rows.push(serde_json::json!({"part": format!("geographic ik={ik}, few slots"), "slots": k, "c": c, "again": again, "t_adj": t_b, "max_diff": dmax}));
                }
                drop(extra);
            }
        }
        // the shoreline reflection of the unstructured grid
        if let Some(coast) = self.coast_host() {
            self.to_device(0, &va0);
            let pva = self.dptr(&self.d_va);
            let p0 = self.download_f64(&self.rug.as_ref().expect("REF1").d_p);
            for (case, rf) in [("REF1 (scalars of the run)", None), ("REF1 (REFFREQ 1)", Some(1.0))] {
                let mut p = p0.clone();
                if let Some(v) = rf {
                    p[crate::ref1_ug::P_REFFREQ] = v;
                }
                let d_p = self.upd(&p);
                let mut b = self.batch_new(cap, 4, false);
                let bp: Vec<u64> = b.sp.iter().map(|h| pd(h)).collect();
                let (mut lhs, mut rhs, mut nc) = (0.0, 0.0, 0usize);
                let (mut t_tl, mut t_adj) = (0.0, 0.0);
                let mut i0 = 0usize;
                while i0 < np {
                    let nb = cap.min(np - i0);
                    let Some(cb) = self.coast_batch(&coast, i0, i0 + nb) else {
                        i0 += nb;
                        continue;
                    };
                    nc += cb.nc;
                    let nbs = nspec * nb;
                    self.batch_gather(&lk, &mut b, i0, nb)?;
                    lk.gather(pva, bp[0], np, i0, nb, nk, nth)?;
                    lk.st.synchronize()?;
                    let mut vb = vec![0.0; nbs];
                    dtoh(&mut vb, bp[0])?;
                    let mut is_c = vec![false; nb];
                    for &i in coast.cnode.iter().filter(|&&i| (i as usize) >= i0 && (i as usize) < i0 + nb) {
                        is_c[i as usize - i0] = true;
                    }
                    let (rx, ry) = (rng.vec(nbs, -1.0, 1.0), rng.vec(nbs, -1.0, 1.0));
                    let x: Vec<f64> = (0..nbs).map(|q| if is_c[(q / nth) % nb] { rx[q] * vb[q] } else { 0.0 }).collect();
                    let y: Vec<f64> = (0..nbs).map(|q| if is_c[(q / nth) % nb] { ry[q] } else { 0.0 }).collect();
                    // the tangent from the spectra of the batch along x
                    unsafe { cudarc::driver::result::memcpy_dtod_async(bp[1], bp[0], nbs * 8, st.cu_stream())? };
                    htod(bp[2], &x)?;
                    st.synchronize()?;
                    let t = Instant::now();
                    self.ref1_batch(&b, &cb, &b.sp[1], Some(&b.sp[2]), &d_p, true);
                    self.sync();
                    t_tl += t.elapsed().as_secs_f64();
                    let mut tl = vec![0.0; nbs];
                    dtoh(&mut tl, bp[2])?;
                    rhs += dot(&y, &tl);
                    // the adjoint of y at the spectra of the batch
                    htod(bp[3], &y)?;
                    let t = Instant::now();
                    self.ref1_batch(&b, &cb, &b.sp[0], None, &d_p, false);
                    self.sync();
                    let rp = Ref1Ptrs {
                        cg: pd(&b.cg),
                        sig: pd(&self.d_sig),
                        dden: pd(&self.d_dden),
                        ecos: pd(&self.d_ecos),
                        cnode: pd(&cb.cnode),
                        crd: pd(&cb.crd),
                        cmlo: pd(&cb.cmlo),
                        cmhi: pd(&cb.cmhi),
                        nflag: pd(&b.nflag),
                        em: pd(&cb.em),
                        p: pd(&d_p),
                        np: nb as u32,
                        nc: cb.nc as u32,
                    };
                    lk.ref1_adj(bp[0], bp[3], &rp, pd(&cb.rb))?;
                    lk.st.synchronize()?;
                    t_adj += t.elapsed().as_secs_f64();
                    let mut ab = vec![0.0; nbs];
                    dtoh(&mut ab, bp[3])?;
                    lhs += dot(&ab, &x);
                    i0 += nb;
                }
                drop(b);
                let _ = self.client.memory_cleanup();
                row(&mut rows, case, lhs, rhs, t_tl, t_adj, serde_json::json!({"coastal": nc, "reffreq": p[crate::ref1_ug::P_REFFREQ]}));
            }
        }
        self.to_device(0, &va0);
        Ok(serde_json::json!({"time": self.time.to_string(), "ntloc": ntloc, "itloch": itloch, "cap": cap, "rows": rows}))
    }
}

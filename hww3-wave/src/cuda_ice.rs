//! Milestone M4: the adjoint of the ice step and the reflection in CUDA C.
//! The kernel of `src/cuda/w3ice_adj.cu` is the transpose of
//! [`crate::srce_ice::ice_ref_tl()`]: from the spectra before the step and
//! the floe diameter `ICEF` before it, it recomputes the values, then takes
//! the cotangents of the spectra and of `ICEF` after the step back to those
//! before it. It runs on raw device pointers, like [`crate::cuda_adj`] and
//! [`crate::cuda_prop`], with the tables of the CubeCL kernel
//! ([`IceRefKernel`]) copied once.

use crate::device::Real;
use crate::srce_ice::*;
use anyhow::{anyhow, bail, Result};
use cubecl::client::Client;
use cubecl::server::Handle;
use cudarc::driver::sys::CUfunction_attribute_enum;
use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use std::sync::Arc;

/// The CUDA C adjoint of the ice step and the reflection.
pub const W3ICE_ADJ: &str = include_str!("cuda/w3ice_adj.cu");

/// The device arrays of one launch (raw pointers, the layouts of
/// [`IceRefArgs`]): the spectra before the step `va`, the cotangent of the
/// spectra after it `vb` (replaced by that before it), the wavenumbers
/// `wn`, the group velocities `cg`, the node flags `nflag`; with the ice
/// step the concentration `ice`, `ICEF` before the step `icef` and the
/// cotangent of `ICEF` after it `icefb` (replaced by that before it); with
/// the reflection `reflc`, `refld`, `delx`, `dely`, `trnx`, `trny`, `berg`.
/// The pointers of a part that does not run are not read.
#[derive(Clone, Copy, Debug, Default)]
pub struct IcePtrs {
    /// See [`IcePtrs`].
    pub va: u64,
    /// See [`IcePtrs`].
    pub vb: u64,
    /// See [`IcePtrs`].
    pub wn: u64,
    /// See [`IcePtrs`].
    pub cg: u64,
    /// See [`IcePtrs`].
    pub nflag: u64,
    /// See [`IcePtrs`].
    pub ice: u64,
    /// See [`IcePtrs`].
    pub icef: u64,
    /// See [`IcePtrs`].
    pub icefb: u64,
    /// See [`IcePtrs`].
    pub reflc: u64,
    /// See [`IcePtrs`].
    pub refld: u64,
    /// See [`IcePtrs`].
    pub delx: u64,
    /// See [`IcePtrs`].
    pub dely: u64,
    /// See [`IcePtrs`].
    pub trnx: u64,
    /// See [`IcePtrs`].
    pub trny: u64,
    /// See [`IcePtrs`].
    pub berg: u64,
}

/// The host arrays of [`IceAdjCuda::adjoint_host`], laid out as on the
/// device (see [`IcePtrs`]); those of a part that does not run may be
/// empty.
pub struct IceHost<'a> {
    /// See [`IcePtrs`].
    pub va: &'a [f64],
    /// See [`IcePtrs`].
    pub wn: &'a [f64],
    /// See [`IcePtrs`].
    pub cg: &'a [f64],
    /// See [`IcePtrs`].
    pub nflag: &'a [u32],
    /// See [`IcePtrs`].
    pub ice: &'a [f64],
    /// See [`IcePtrs`].
    pub icef: &'a [f64],
    /// See [`IcePtrs`].
    pub reflc: &'a [f64],
    /// See [`IcePtrs`].
    pub refld: &'a [u32],
    /// See [`IcePtrs`].
    pub delx: &'a [f64],
    /// See [`IcePtrs`].
    pub dely: &'a [f64],
    /// See [`IcePtrs`].
    pub trnx: &'a [f64],
    /// See [`IcePtrs`].
    pub trny: &'a [f64],
    /// See [`IcePtrs`].
    pub berg: &'a [f64],
}

/// The adjoint kernel of the ice step and the reflection, compiled for the
/// spectral grid and the parts of one [`IceRefKernel`], with its tables.
pub struct IceAdjCuda {
    /// The stream (of the primary context of device 0).
    pub st: Arc<CudaStream>,
    f: CudaFunction,
    smem: u32,
    tabs: Vec<CudaSlice<f64>>,
    /// Frequencies.
    pub nk: usize,
    /// Directions.
    pub nth: usize,
    /// Threads per block (one block per node).
    pub nu: usize,
    /// Whether the ice step runs.
    pub ice: bool,
    /// Whether the reflection runs.
    pub refl: bool,
}

/// The raw device pointer of a `cudarc` buffer.
fn raw<T>(s: &CudaSlice<T>, st: &CudaStream) -> u64 {
    let (p, _g) = s.device_ptr(st);
    p
}

impl IceAdjCuda {
    /// Compile the kernel for the parts and the spectral grid of `k` and copy
    /// its tables (read from the device through `client`).
    pub fn new<F: Real>(client: &Client, k: &IceRefKernel<F>) -> Result<IceAdjCuda> {
        if !k.ice && !k.refl {
            bail!("neither the ice step nor the reflection runs");
        }
        let rd = |h: &Handle| -> Vec<f64> {
            let b = client.read_one(h.clone()).expect("device read");
            F::from_bytes(&b).iter().map(|&x| x.as_f64()).collect()
        };
        let host = [rd(&k.par), rd(&k.ktab), rd(&k.rsig), rd(&k.recos), rd(&k.resin), rd(&k.idave), rd(&k.fwtab)];
        let nfw = host[6].len();
        if k.ice && nfw < 2 {
            bail!("empty friction factor table");
        }
        let (nk, nth, nu) = (k.nk, k.nth, k.nu);
        let slots = [
            ("P_IS2", P_IS2),
            ("P_IC2", P_IC2),
            ("P_ICEDMAX", P_ICEDMAX),
            ("P_ICEDMIN", P_ICEDMIN),
            ("P_RC", P_RC),
            ("P_CTS", P_CTS),
            ("P_STRC", P_STRC),
            ("P_DFF", P_DFF),
            ("P_CREEP", P_CREEP),
            ("P_NSUM", P_NSUM),
            ("P_PI", P_PI),
            ("P_TPI", P_TPI),
            ("P_VISCM", P_VISCM),
            ("P_GRAV", P_GRAV),
            ("P_GAM", P_GAM),
            ("P_DELAB", P_DELAB),
            ("P_ABMIN", P_ABMIN),
            ("P_NOICE", P_NOICE),
            ("P_INVLN10", P_INVLN10),
            ("P_REF", P_REF),
            ("P_FAC1", P_FAC1),
            ("P_FAC2", P_FAC2),
            ("P_FAC3", P_FAC3),
            ("P_NRS", P_NRS),
            ("P_TPIINV", P_TPIINV),
            ("P_C", P_C),
            ("T_SIG", T_SIG),
            ("T_DDEN", T_DDEN),
            ("T_ALPH", T_ALPH),
            ("T_SQ", T_SQ),
            ("T_ANEL", T_ANEL),
            ("T_RDDEN", T_RDDEN),
        ];
        let mut defs: Vec<String> = slots.iter().map(|(n, v)| format!("-D{n}={v}u")).collect();
        defs.extend([
            format!("-DNK={nk}u"),
            format!("-DNTH={nth}u"),
            format!("-DNU={nu}u"),
            format!("-DNFW={nfw}u"),
            format!("-DICE={}", k.ice as u32),
            format!("-DREFL={}", k.refl as u32),
            "-lineinfo".to_string(),
        ]);
        let ctx = CudaContext::new(0)?;
        let opts = CompileOptions { arch: Some("compute_80"), options: defs, ..Default::default() };
        let ptx = compile_ptx_with_opts(W3ICE_ADJ, opts).map_err(|e| anyhow!("NVRTC: {e:?}"))?;
        let module = ctx.load_module(ptx)?;
        let f = module.load_function("ice_ref_adj")?;
        // SMEM_DOUBLES of the kernel
        let smem = ((3 * nk * nth + 33 * nk + 32 + nu + 1) * 8) as u32;
        f.set_attribute(CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem as i32)
            .map_err(|e| anyhow!("ice adjoint kernel with {smem} B of shared memory: {e:?}"))?;
        let st = ctx.default_stream();
        let mut tabs = vec![];
        for v in &host {
            tabs.push(st.clone_htod(if v.is_empty() { &[0.0][..] } else { &v[..] })?);
        }
        Ok(IceAdjCuda { st, f, smem, tabs, nk, nth, nu, ice: k.ice, refl: k.refl })
    }

    /// The adjoint of the step on `np` nodes for the global step `dtg`
    /// (asynchronous, on [`IceAdjCuda::st`]).
    pub fn adjoint(&self, p: &IcePtrs, np: usize, dtg: f64) -> Result<()> {
        if np == 0 {
            return Ok(());
        }
        let t: Vec<u64> = self.tabs.iter().map(|s| raw(s, &self.st)).collect();
        let npu = np as u32;
        let mut b = self.st.launch_builder(&self.f);
        b.arg(&p.va).arg(&p.vb).arg(&p.wn).arg(&p.cg).arg(&p.ice).arg(&p.icef).arg(&p.icefb);
        b.arg(&p.reflc).arg(&p.refld).arg(&p.delx).arg(&p.dely).arg(&p.trnx).arg(&p.trny).arg(&p.berg).arg(&p.nflag);
        for x in &t {
            b.arg(x);
        }
        b.arg(&dtg).arg(&npu);
        let cfg = LaunchConfig { grid_dim: (npu, 1, 1), block_dim: (self.nu as u32, 1, 1), shared_mem_bytes: self.smem };
        unsafe { b.launch(cfg) }?;
        Ok(())
    }

    /// [`IceAdjCuda::adjoint`] on host arrays: `vb` (the cotangent of the
    /// spectra after the step) and `icefb` (that of `ICEF` after it, `np`
    /// values; ignored without the ice step) are replaced by the cotangents
    /// before the step. Returns the time of the kernel (s).
    pub fn adjoint_host(&self, h: &IceHost, np: usize, dtg: f64, vb: &mut [f64], icefb: &mut [f64]) -> Result<f64> {
        let st = &self.st;
        let upd = |v: &[f64]| st.clone_htod(if v.is_empty() { &[0.0][..] } else { v });
        let upu = |v: &[u32]| st.clone_htod(if v.is_empty() { &[0u32][..] } else { v });
        let (d_va, d_wn, d_cg, d_nflag) = (upd(h.va)?, upd(h.wn)?, upd(h.cg)?, upu(h.nflag)?);
        let (d_ice, d_icef) = (upd(h.ice)?, upd(h.icef)?);
        let (d_reflc, d_refld, d_delx, d_dely) = (upd(h.reflc)?, upu(h.refld)?, upd(h.delx)?, upd(h.dely)?);
        let (d_trnx, d_trny, d_berg) = (upd(h.trnx)?, upd(h.trny)?, upd(h.berg)?);
        let d_vb = upd(vb)?;
        let d_icefb = upd(if self.ice { &icefb[..] } else { &[][..] })?;
        let p = IcePtrs {
            va: raw(&d_va, st),
            vb: raw(&d_vb, st),
            wn: raw(&d_wn, st),
            cg: raw(&d_cg, st),
            nflag: raw(&d_nflag, st),
            ice: raw(&d_ice, st),
            icef: raw(&d_icef, st),
            icefb: raw(&d_icefb, st),
            reflc: raw(&d_reflc, st),
            refld: raw(&d_refld, st),
            delx: raw(&d_delx, st),
            dely: raw(&d_dely, st),
            trnx: raw(&d_trnx, st),
            trny: raw(&d_trny, st),
            berg: raw(&d_berg, st),
        };
        st.synchronize()?;
        let t0 = std::time::Instant::now();
        self.adjoint(&p, np, dtg)?;
        st.synchronize()?;
        let secs = t0.elapsed().as_secs_f64();
        vb.copy_from_slice(&st.clone_dtoh(&d_vb)?);
        if self.ice {
            icefb.copy_from_slice(&st.clone_dtoh(&d_icefb)?);
        }
        Ok(secs)
    }
}

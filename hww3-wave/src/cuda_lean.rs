//! Milestone M4: the kernels of the lean plan of the adjoint of a step
//! (`src/cuda/w3lean.cu`), for grids whose spectra in double precision fill
//! most of the device (`glob_hpx1024`, 31.1 GB per buffer of spectra): the
//! gathers and scatters of a batch of consecutive nodes between the arrays
//! of the model and the compact arrays of the batch, and the adjoint of the
//! shoreline reflection of the unstructured grids ([`crate::ref1_ug`]), the
//! transpose of the tangent of [`crate::ref1_ug::ref1_ug_mean()`] and
//! [`crate::ref1_ug::ref1_ug_band()`]. Like [`crate::cuda_prop`], the kernels
//! run on raw device pointers.

use anyhow::{anyhow, Result};
use cudarc::driver::{CudaContext, CudaFunction, CudaStream, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use std::sync::Arc;

/// The CUDA C kernels of the lean plan.
pub const W3LEAN: &str = include_str!("cuda/w3lean.cu");

/// Threads per block.
const GB: u32 = 128;

/// The device arrays of the shoreline reflection of an unstructured grid
/// for [`LeanCuda::ref1_adj`] (raw pointers, the layouts of the CubeCL
/// kernels of [`crate::ref1_ug`] on `np` nodes, `nc` of them coastal).
#[derive(Clone, Copy, Debug)]
pub struct Ref1Ptrs {
    /// Group velocities `[j np + i]`, `j = 0 .. nk + 1`.
    pub cg: u64,
    /// Radian frequencies (`nk + 2`).
    pub sig: u64,
    /// `DDEN` (`nk`).
    pub dden: u64,
    /// `cos` of the directions.
    pub ecos: u64,
    /// The coastal nodes.
    pub cnode: u64,
    /// `REFLD(1:2)` of the coastal nodes.
    pub crd: u64,
    /// The words of their `IOBPD`.
    pub cmlo: u64,
    /// See [`Ref1Ptrs::cmlo`].
    pub cmhi: u64,
    /// Node flags.
    pub nflag: u64,
    /// `EMEANA` and `FMEANA` of the coastal nodes (from
    /// [`crate::ref1_ug::ref1_ug_mean()`]).
    pub em: u64,
    /// The scalars of [`crate::ref1_ug`].
    pub p: u64,
    /// Nodes.
    pub np: u32,
    /// Coastal nodes.
    pub nc: u32,
}

/// The kernels of the lean plan on a `cudarc` context.
pub struct LeanCuda {
    /// The context (the primary context of device 0).
    pub ctx: Arc<CudaContext>,
    /// Its stream.
    pub st: Arc<CudaStream>,
    f: Vec<(&'static str, CudaFunction)>,
    /// Frequencies.
    pub nk: usize,
    /// Directions.
    pub nth: usize,
}

impl LeanCuda {
    /// Compile the kernels for `nk` frequencies and `nth` directions.
    pub fn new(nk: usize, nth: usize) -> Result<LeanCuda> {
        use crate::ref1_ug::{P_FAC3, P_NRS, P_POW, P_REFCOAST, P_REFFREQ, P_RMAX, P_SLOPE};
        let mut defs = vec![format!("-DNK={nk}u"), format!("-DNTH={nth}u"), format!("-DGB={GB}")];
        for (n, v) in [("P_REFCOAST", P_REFCOAST), ("P_SLOPE", P_SLOPE), ("P_REFFREQ", P_REFFREQ), ("P_NRS", P_NRS), ("P_RMAX", P_RMAX), ("P_POW", P_POW), ("P_FAC3", P_FAC3)] {
            defs.push(format!("-D{n}={v}u"));
        }
        let ctx = CudaContext::new(0)?;
        let opts = CompileOptions { arch: Some("compute_80"), options: defs, ..Default::default() };
        let ptx = compile_ptx_with_opts(W3LEAN, opts).map_err(|e| anyhow!("NVRTC: {e:?}"))?;
        let module = ctx.load_module(ptx)?;
        let mut f = vec![];
        for n in ["gather_f64", "scatter_f64", "gather_u32", "ref1_ug_adj_band", "ref1_ug_adj_mean"] {
            f.push((n, module.load_function(n)?));
        }
        let st = ctx.default_stream();
        Ok(LeanCuda { ctx, st, f, nk, nth })
    }

    fn func(&self, name: &str) -> &CudaFunction {
        &self.f.iter().find(|(n, _)| *n == name).expect("kernel").1
    }

    fn cfg(n: usize) -> LaunchConfig {
        LaunchConfig { grid_dim: (n.div_ceil(GB as usize).max(1) as u32, 1, 1), block_dim: (GB, 1, 1), shared_mem_bytes: 0 }
    }

    #[allow(clippy::too_many_arguments)]
    fn rows(&self, name: &str, src: u64, dst: u64, np: usize, i0: usize, nb: usize, rows: usize, w: usize) -> Result<()> {
        if nb == 0 || rows == 0 || w == 0 {
            return Ok(());
        }
        let (np, i0, nb, rows32, w32) = (np as u32, i0 as u32, nb as u32, rows as u32, w as u32);
        let mut b = self.st.launch_builder(self.func(name));
        b.arg(&src).arg(&dst).arg(&np).arg(&i0).arg(&nb).arg(&rows32).arg(&w32);
        unsafe { b.launch(Self::cfg(rows * nb as usize * w)) }?;
        Ok(())
    }

    /// The nodes `i0 .. i0 + nb` of the array `src` of `np` nodes (`rows`
    /// rows of `np w` values, `[(r np + i) w + c]`) into the compact array
    /// `dst` (`[(r nb + j) w + c]`), in double precision (asynchronous).
    #[allow(clippy::too_many_arguments)]
    pub fn gather(&self, src: u64, dst: u64, np: usize, i0: usize, nb: usize, rows: usize, w: usize) -> Result<()> {
        self.rows("gather_f64", src, dst, np, i0, nb, rows, w)
    }

    /// The reverse of [`LeanCuda::gather`]: the compact array `src` back
    /// into the nodes `i0 .. i0 + nb` of `dst`.
    #[allow(clippy::too_many_arguments)]
    pub fn scatter(&self, src: u64, dst: u64, np: usize, i0: usize, nb: usize, rows: usize, w: usize) -> Result<()> {
        self.rows("scatter_f64", src, dst, np, i0, nb, rows, w)
    }

    /// [`LeanCuda::gather`] for 32-bit words.
    #[allow(clippy::too_many_arguments)]
    pub fn gather_u32(&self, src: u64, dst: u64, np: usize, i0: usize, nb: usize, rows: usize, w: usize) -> Result<()> {
        self.rows("gather_u32", src, dst, np, i0, nb, rows, w)
    }

    /// The adjoint of the shoreline reflection of an unstructured grid: `va`
    /// the spectra before it, `ab` the cotangent of the spectra after it,
    /// replaced by that before it; `rb` scratch of `nc nk` values
    /// (asynchronous).
    pub fn ref1_adj(&self, va: u64, ab: u64, r: &Ref1Ptrs, rb: u64) -> Result<()> {
        if r.nc == 0 {
            return Ok(());
        }
        let mut b = self.st.launch_builder(self.func("ref1_ug_adj_band"));
        b.arg(&va).arg(&ab).arg(&r.ecos).arg(&r.sig).arg(&r.cnode).arg(&r.crd).arg(&r.cmlo).arg(&r.cmhi).arg(&r.nflag).arg(&r.em).arg(&r.p);
        b.arg(&rb).arg(&r.np).arg(&r.nc);
        unsafe { b.launch(Self::cfg(r.nc as usize * self.nk)) }?;
        let mut b = self.st.launch_builder(self.func("ref1_ug_adj_mean"));
        b.arg(&va).arg(&ab).arg(&r.cg).arg(&r.sig).arg(&r.dden).arg(&r.cnode).arg(&r.nflag).arg(&r.p).arg(&rb).arg(&r.np).arg(&r.nc);
        unsafe { b.launch(Self::cfg(r.nc as usize)) }?;
        Ok(())
    }
}

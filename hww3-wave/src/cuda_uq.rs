//! Milestone M4: the adjoint of the UQ scheme of the structured grids in
//! CUDA C (`src/cuda/w3uq_adj.cu`), the transpose of the tangent of
//! [`crate::prop_uq`]: the gathering of `Q = VA CLATS / CG`, the averaging of
//! Booij and Holthuijsen against the Garden-Sprinkler Effect, the two sweeps
//! of `W3QCK3` with the transparencies and the closure in longitude, the
//! boundary spectra and the scatter back to `VA`. The values of the
//! sub-steps of a frequency are recomputed in CUDA C from the spectra before
//! the geographic step and kept on the device (or, when they do not fit, one
//! sub-step in `s` with each segment recomputed in turn), then taken back in
//! reverse. The kernels run on raw device pointers, those of the tables of
//! the model's [`crate::prop_uq::UqState`].

use crate::cuda_prop::W3PROP;
use anyhow::{anyhow, ensure, Result};
use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use std::sync::Arc;

/// The CUDA C kernels of the UQ scheme and their adjoints.
pub const W3UQ_ADJ: &str = include_str!("cuda/w3uq_adj.cu");

/// Threads per block.
const GB: u32 = 256;

/// The device arrays of the UQ scheme for one step (raw pointers, the layouts
/// of [`crate::prop_uq`]) and its scalars.
#[derive(Clone, Copy, Debug, Default)]
pub struct UqPtrs {
    /// Sea point of each grid point (`u32::MAX`: none).
    pub gsea: u64,
    /// Grid point of each sea point.
    pub ksea: u64,
    /// Flags of the grid points.
    pub gfl: u64,
    /// Order of the points of `MAPTRN`.
    pub gpos: u64,
    /// Transparencies `[4 s + c]`.
    pub atrn: u64,
    /// `CLATS`, `DPDX`, `DPDY`, `DQDX`, `DQDY`, `GSQRT` of the sea points.
    pub met: [u64; 6],
    /// Parameters of the sub-steps `[(ik nth + th) 8 + c]`.
    pub ptab: u64,
    /// Group velocities `[j np + i]`.
    pub cg: u64,
    /// Currents.
    pub cx: u64,
    /// See [`UqPtrs::cx`].
    pub cy: u64,
    /// Sea point of each boundary point.
    pub bsea: u64,
    /// `BBPI0 / CG`, `BBPIN / CG` `[b nspec + isp]`.
    pub bb0: u64,
    /// See [`UqPtrs::bb0`].
    pub bbn: u64,
    /// The cotangents of `bb0` and `bbn`, added to by the adjoint (0: the
    /// boundary data do not depend on the state, as for a nest file).
    pub bb0b: u64,
    /// See [`UqPtrs::bb0b`].
    pub bbnb: u64,
    /// Sea points.
    pub np: u32,
    /// The grid.
    pub nx: u32,
    /// See [`UqPtrs::nx`].
    pub ny: u32,
    /// Closed in longitude.
    pub closed: bool,
    /// With currents.
    pub flcur: bool,
    /// Propagation along `x` and `y`.
    pub flcx: bool,
    /// See [`UqPtrs::flcx`].
    pub flcy: bool,
    /// Boundary points (0: none).
    pub nbnd: u32,
    /// `DSEC21(TBPI0, TIME)`, `DSEC21(TBPI0, TBPIN)` and the global step (s).
    pub dt0: f32,
    /// See [`UqPtrs::dt0`].
    pub dtn: f32,
    /// See [`UqPtrs::dt0`].
    pub dtg: f32,
}

/// The kernels of the UQ scheme on a `cudarc` context.
pub struct UqAdjCuda {
    /// The stream (of the primary context of device 0).
    pub st: Arc<CudaStream>,
    f: Vec<(&'static str, CudaFunction)>,
    /// Frequencies.
    pub nk: usize,
    /// Directions.
    pub nth: usize,
}

fn raw<T>(s: &CudaSlice<T>, st: &CudaStream) -> u64 {
    let (p, _g) = s.device_ptr(st);
    p
}

impl UqAdjCuda {
    /// Compile the kernels for `nk` frequencies and `nth` directions.
    pub fn new(nk: usize, nth: usize) -> Result<UqAdjCuda> {
        let defs = vec![format!("-DNK={nk}u"), format!("-DNTH={nth}u"), "-DGB=128".to_string(), "-lineinfo".to_string()];
        let ctx = CudaContext::new(0)?;
        let opts = CompileOptions { arch: Some("compute_80"), options: defs, ..Default::default() };
        let src = [W3PROP, W3UQ_ADJ].join("\n");
        let ptx = compile_ptx_with_opts(src, opts).map_err(|e| anyhow!("NVRTC: {e:?}"))?;
        let module = ctx.load_module(ptx)?;
        let names = [
            "uq_gather_f",
            "uq_average_f",
            "uq_average_adj",
            "uq_sweep_f",
            "uq_sweep_adj1",
            "uq_sweep_adj2",
            "uq_sweep_adj3",
            "uq_boundary_f",
            "uq_boundary_adj",
            "uq_scatter_f",
            "uq_scatter_adj",
            "uq_gather_adj",
        ];
        let mut f = vec![];
        for n in names {
            f.push((n, module.load_function(n)?));
        }
        Ok(UqAdjCuda { st: ctx.default_stream(), f, nk, nth })
    }

    fn func(&self, name: &str) -> &CudaFunction {
        &self.f.iter().find(|(n, _)| *n == name).expect("kernel").1
    }

    fn cfg(n: usize) -> LaunchConfig {
        LaunchConfig { grid_dim: ((n as u32).div_ceil(GB).max(1), 1, 1), block_dim: (GB, 1, 1), shared_mem_bytes: 0 }
    }

    fn average(&self, p: &UqPtrs, ik: u32, sub: u32, src: u64, dst: u64, adj: bool) -> Result<()> {
        let n = self.nth * (p.nx * p.ny) as usize;
        let mut b = self.st.launch_builder(self.func(if adj { "uq_average_adj" } else { "uq_average_f" }));
        b.arg(&src).arg(&dst).arg(&p.gfl).arg(&p.gpos).arg(&p.gsea).arg(&p.cg);
        for m in &p.met {
            b.arg(m);
        }
        let closed = p.closed as u32;
        b.arg(&p.ptab).arg(&p.np).arg(&ik).arg(&p.nx).arg(&p.ny).arg(&closed).arg(&sub);
        unsafe { b.launch(Self::cfg(n)) }?;
        Ok(())
    }

    /// The common arguments of the sweep kernels.
    #[allow(clippy::too_many_arguments)]
    fn sweep_launch(&self, name: &str, ptrs: &[u64], p: &UqPtrs, ik: u32, sub: u32, ydir: u32, on: u32, fin: u32) -> Result<()> {
        let n = self.nth * (p.nx * p.ny) as usize;
        let (m1, m2) = if ydir == 1 { (p.met[3], p.met[4]) } else { (p.met[1], p.met[2]) };
        let flcur = p.flcur as u32;
        let mut b = self.st.launch_builder(self.func(name));
        for x in ptrs {
            b.arg(x);
        }
        b.arg(&p.gfl).arg(&p.gsea).arg(&p.cg).arg(&p.met[0]).arg(&m1).arg(&m2).arg(&p.met[5]).arg(&p.atrn).arg(&p.cx).arg(&p.cy).arg(&p.ptab);
        b.arg(&p.np).arg(&ik).arg(&p.nx).arg(&p.ny).arg(&sub).arg(&ydir).arg(&on).arg(&fin).arg(&flcur);
        unsafe { b.launch(Self::cfg(n)) }?;
        Ok(())
    }

    fn boundary(&self, p: &UqPtrs, ik: u32, sub: u32, q: u64, adj: bool) -> Result<()> {
        if p.nbnd == 0 {
            return Ok(());
        }
        let ng = p.nx * p.ny;
        let mut b = self.st.launch_builder(self.func(if adj { "uq_boundary_adj" } else { "uq_boundary_f" }));
        if adj {
            b.arg(&q).arg(&p.bsea).arg(&p.ksea).arg(&p.bb0b).arg(&p.bbnb).arg(&p.met[0]).arg(&p.ptab).arg(&ik).arg(&ng).arg(&p.nbnd).arg(&sub);
            b.arg(&p.dt0).arg(&p.dtn).arg(&p.dtg);
        } else {
            b.arg(&q).arg(&p.bsea).arg(&p.ksea).arg(&p.bb0).arg(&p.bbn).arg(&p.met[0]).arg(&p.ptab).arg(&ik).arg(&ng).arg(&p.nbnd).arg(&sub);
            b.arg(&p.dt0).arg(&p.dtn).arg(&p.dtg);
        }
        unsafe { b.launch(Self::cfg(self.nth * p.nbnd as usize)) }?;
        Ok(())
    }

    /// The directions of the two sweeps of sub-step `sub` (`YFIRST` of the
    /// first sub-step `yf0`, alternating) and whether each is on.
    fn dirs(p: &UqPtrs, sub: usize, yf0: bool) -> [(u32, u32); 2] {
        let yf = yf0 ^ (sub % 2 == 1);
        let (d1, d2) = if yf { (1u32, 0u32) } else { (0, 1) };
        let on = |d: u32| (if d == 1 { p.flcy } else { p.flcx }) as u32;
        [(d1, on(d1)), (d2, on(d2))]
    }

    /// One sub-step of the values from `src` into `dst`, with the state after
    /// the averaging in `b0` and after the first sweep in `a1`.
    #[allow(clippy::too_many_arguments)]
    fn substep(&self, p: &UqPtrs, ik: usize, sub: usize, yf0: bool, src: u64, b0: u64, a1: u64, dst: u64) -> Result<()> {
        let (ik32, sub32) = (ik as u32, sub as u32);
        let [(d1, on1), (d2, on2)] = Self::dirs(p, sub, yf0);
        self.average(p, ik32, sub32, src, b0, false)?;
        self.sweep_launch("uq_sweep_f", &[b0, a1], p, ik32, sub32, d1, on1, 0)?;
        self.sweep_launch("uq_sweep_f", &[a1, dst], p, ik32, sub32, d2, on2, 1)?;
        self.boundary(p, ik32, sub32, dst, false)
    }

    /// The adjoint of one sweep: `qin` the values before it, `qbout` the
    /// cotangent after it, `qbin` the cotangent before it (`d`, `xl`, `xr`
    /// scratch).
    #[allow(clippy::too_many_arguments)]
    fn sweep_adj(&self, p: &UqPtrs, ik: u32, sub: u32, ydir: u32, on: u32, fin: u32, qin: u64, qbout: u64, qbin: u64, s: [u64; 3]) -> Result<()> {
        let [d, xl, xr] = s;
        self.sweep_launch("uq_sweep_adj1", &[qin, qbout, d, xl, xr], p, ik, sub, ydir, on, fin)?;
        let n = self.nth * (p.nx * p.ny) as usize;
        let mut b = self.st.launch_builder(self.func("uq_sweep_adj2"));
        b.arg(&xl).arg(&xr).arg(&p.nx).arg(&p.ny).arg(&ydir);
        unsafe { b.launch(Self::cfg(n)) }?;
        self.sweep_launch("uq_sweep_adj3", &[qin, d, xr, qbin], p, ik, sub, ydir, on, fin)
    }

    /// `W3XYP3` for every direction of frequency `ik` in CUDA C, in place in
    /// `va` (`nsub` sub-steps, `YFIRST` of the first one `yf0`), as
    /// [`crate::prop_uq::UqState::geographic`] does it.
    pub fn geographic(&self, p: &UqPtrs, ik: usize, nsub: usize, yf0: bool, va: u64) -> Result<()> {
        let st = &self.st;
        let n = self.nth * (p.nx * p.ny) as usize;
        let ik32 = ik as u32;
        let ng = p.nx * p.ny;
        let mut a = st.alloc_zeros::<f64>(n)?;
        let mut c = st.alloc_zeros::<f64>(n)?;
        let b0 = st.alloc_zeros::<f64>(n)?;
        let a1 = st.alloc_zeros::<f64>(n)?;
        let mut g = st.launch_builder(self.func("uq_gather_f"));
        let pa = raw(&a, st);
        g.arg(&va).arg(&pa).arg(&p.cg).arg(&p.met[0]).arg(&p.gsea).arg(&p.np).arg(&ik32).arg(&ng);
        unsafe { g.launch(Self::cfg(n)) }?;
        for sub in 0..nsub {
            self.substep(p, ik, sub, yf0, raw(&a, st), raw(&b0, st), raw(&a1, st), raw(&c, st))?;
            std::mem::swap(&mut a, &mut c);
        }
        let pa = raw(&a, st);
        let mut s = st.launch_builder(self.func("uq_scatter_f"));
        s.arg(&pa).arg(&va).arg(&p.cg).arg(&p.met[0]).arg(&p.gfl).arg(&p.ksea).arg(&p.np).arg(&ik32).arg(&ng);
        unsafe { s.launch(Self::cfg(self.nth * p.np as usize)) }?;
        st.synchronize()?;
        Ok(())
    }

    /// The adjoint of `W3XYP3` for frequency `ik`: `va` the spectra before
    /// the geographic step (not changed), `vab` the cotangent after it,
    /// replaced (for frequency `ik`) by the cotangent before it. The `nsub`
    /// sub-steps are recomputed and kept on the device, or one in `s` of them
    /// with each segment recomputed in turn when they do not fit in the free
    /// memory of the device. Returns `s` (1: all kept).
    pub fn geographic_adj(&self, p: &UqPtrs, ik: usize, nsub: usize, yf0: bool, va: u64, vab: u64) -> Result<usize> {
        let st = &self.st;
        let n = self.nth * (p.nx * p.ny) as usize;
        let ng = p.nx * p.ny;
        let ik32 = ik as u32;
        // the scratch: b0, a1, qb, qo, d, xl, xr and two buffers carrying the
        // state between the checkpoints
        let mut sc: Vec<CudaSlice<f64>> = (0..9).map(|_| st.alloc_zeros::<f64>(n)).collect::<Result<_, _>>()?;
        let (free, _) = cudarc::driver::result::mem_get_info()?;
        let per = n * 8;
        let maxst = free.saturating_sub(1 << 30) / per;
        let stride = if nsub < maxst {
            1
        } else {
            let s = ((nsub as f64).sqrt().ceil() as usize).max(1);
            ensure!(nsub / s + 1 + s <= maxst, "the sub-steps of frequency {ik} do not fit on the device ({nsub} of {:.2} GB, {:.1} GB free)", per as f64 / 1e9, free as f64 / 1e9);
            s
        };
        // the checkpoints: the state at the start of sub-steps 0, s, 2s, ...
        let nck = nsub.div_ceil(stride).max(1);
        let mut ck: Vec<CudaSlice<f64>> = (0..nck).map(|_| st.alloc_zeros::<f64>(n)).collect::<Result<_, _>>()?;
        let p_b0 = raw(&sc[0], st);
        let p_a1 = raw(&sc[1], st);
        {
            let pk = raw(&ck[0], st);
            let mut g = st.launch_builder(self.func("uq_gather_f"));
            g.arg(&va).arg(&pk).arg(&p.cg).arg(&p.met[0]).arg(&p.gsea).arg(&p.np).arg(&ik32).arg(&ng);
            unsafe { g.launch(Self::cfg(n)) }?;
        }
        // the values: the checkpoints, the other states in the two carrying
        // buffers in turn; the final state is the last one
        let carry = [raw(&sc[7], st), raw(&sc[8], st)];
        let mut ci = 0usize;
        let mut cur = raw(&ck[0], st);
        for sub in 0..nsub {
            let dst = if (sub + 1) % stride == 0 && (sub + 1) / stride < nck {
                raw(&ck[(sub + 1) / stride], st)
            } else {
                ci ^= 1;
                carry[ci]
            };
            self.substep(p, ik, sub, yf0, cur, p_b0, p_a1, dst)?;
            cur = dst;
        }
        let fin = cur;
        // the cotangent of Q at the end, from that of VA
        let (mut qb, mut qo) = (raw(&sc[2], st), raw(&sc[3], st));
        unsafe { cudarc::driver::result::memset_d8_async(qb, 0, n * 8, st.cu_stream())? };
        {
            let mut s = st.launch_builder(self.func("uq_scatter_adj"));
            s.arg(&fin).arg(&vab).arg(&qb).arg(&p.cg).arg(&p.met[0]).arg(&p.gfl).arg(&p.ksea).arg(&p.np).arg(&ik32).arg(&ng);
            unsafe { s.launch(Self::cfg(self.nth * p.np as usize)) }?;
        }
        let scr = [raw(&sc[4], st), raw(&sc[5], st), raw(&sc[6], st)];
        // the segments in reverse; the states of a segment recomputed from its
        // checkpoint into a buffer of `stride` states
        let mut seg: Vec<CudaSlice<f64>> = if stride > 1 { (0..stride - 1).map(|_| st.alloc_zeros::<f64>(n)).collect::<Result<_, _>>()? } else { vec![] };
        for j in (0..nck).rev() {
            let s0 = j * stride;
            let s1 = ((j + 1) * stride).min(nsub);
            // states[m] = the state at the start of sub-step s0 + m
            let mut states = vec![raw(&ck[j], st)];
            for m in 1..(s1 - s0) {
                let dst = raw(&seg[m - 1], st);
                self.substep(p, ik, s0 + m - 1, yf0, states[m - 1], p_b0, p_a1, dst)?;
                states.push(dst);
            }
            for sub in (s0..s1).rev() {
                let src = states[sub - s0];
                let (sub32, [(d1, on1), (d2, on2)]) = (sub as u32, Self::dirs(p, sub, yf0));
                // b0 and a1 of this sub-step
                self.average(p, ik32, sub32, src, p_b0, false)?;
                self.sweep_launch("uq_sweep_f", &[p_b0, p_a1], p, ik32, sub32, d1, on1, 0)?;
                self.boundary(p, ik32, sub32, qb, true)?;
                self.sweep_adj(p, ik32, sub32, d2, on2, 1, p_a1, qb, qo, scr)?;
                self.sweep_adj(p, ik32, sub32, d1, on1, 0, p_b0, qo, qb, scr)?;
                self.average(p, ik32, sub32, qb, qo, true)?;
                std::mem::swap(&mut qb, &mut qo);
            }
        }
        seg.clear();
        // the cotangent of VA before the step
        let mut g = st.launch_builder(self.func("uq_gather_adj"));
        g.arg(&qb).arg(&vab).arg(&p.cg).arg(&p.met[0]).arg(&p.ksea).arg(&p.np).arg(&ik32).arg(&ng);
        unsafe { g.launch(Self::cfg(self.nth * p.np as usize)) }?;
        st.synchronize()?;
        sc.clear();
        ck.clear();
        Ok(stride)
    }
}

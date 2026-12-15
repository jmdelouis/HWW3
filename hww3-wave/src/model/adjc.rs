//! Milestone M4: the adjoint of the grids of `ww3_multi` coupled on one GPU
//! (`hww3-prop multi`, the IRI configuration: a regular grid and polar
//! grids). In each sync interval the regular grid takes one step, gives the
//! boundary data of the polar grids from its spectra
//! ([`crate::multi::BoundaryDev::stage`]), the polar grids step to the same
//! time, and their spectra overwrite the receivers of the regular grid
//! ([`crate::multi::FeedbackDev::apply`]).
//!
//! The adjoint takes each interval back in reverse: the cotangents of the
//! outputs of the regular grid at its end, the transpose of the feedback,
//! the adjoint of the steps of each polar grid with the cotangents of its
//! boundary data (`BBPI0 / CG`, `BBPIN / CG`), the transpose of the
//! boundary data, then the adjoint of the step of the regular grid. The
//! boundary data `BBPIN` of an interval are the `BBPI0` of the next one, so
//! the cotangent of `BBPI0` is carried to the interval before. Two levels of
//! checkpoints, as [`Model::adjoint_run`]: the states of all the grids every
//! `k1` intervals (in host memory, or their spectra on disk with
//! [`CplOpts::ckpt_dir`]), then those of the steps of each segment run again
//! (in host memory). The transposes of the exchanges are CUDA C kernels
//! (`src/cuda/w3cpl_adj.cu`) that gather over transposed tables.

use super::adjm::{raw_ptr, BoundaryBar, Snap, StepAdj, StepBar};
use super::*;
use crate::adjoint::Lcg;
use crate::couple::{BoundaryTable, FeedbackTable, ScripLinks};
use crate::cuda_prop::PropCuda;
use crate::multi::{BoundaryDev, FeedbackDev};
use crate::uqgrid::UqSetup;
use cudarc::driver::{CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
use std::path::Path;
use std::sync::Arc;

/// The CUDA C kernels of the transposes of the exchanges.
const W3CPL_ADJ: &str = include_str!("../cuda/w3cpl_adj.cu");

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `<y, x>` over the nodes where the tangent output `x` is defined (not
/// `UNDEF`, where the adjoint of the outputs ignores the cotangent too).
fn dot_out(y: &[f64], x: &[f64]) -> f64 {
    let u = UNDEF as f64;
    y.iter().zip(x).filter(|(_, &v)| (v - u).abs() > 1e-3).map(|(a, b)| a * b).sum()
}

/// The transposed table of the boundary data of one polar grid: for each
/// sea point of the regular grid that is a corner of a boundary point, the
/// corner slots `4 b + k` that read it.
struct BndAdj {
    ns: u32,
    srcs: CudaSlice<u32>,
    start: CudaSlice<u32>,
    slot: CudaSlice<u32>,
    rd: CudaSlice<f64>,
}

impl BndAdj {
    fn new(st: &Arc<CudaStream>, t: &BoundaryTable) -> Result<BndAdj> {
        let mut by: std::collections::BTreeMap<u32, Vec<u32>> = Default::default();
        for (e, &s) in t.src.iter().enumerate() {
            if s != u32::MAX {
                by.entry(s).or_default().push(e as u32);
            }
        }
        let (mut srcs, mut start, mut slot) = (vec![], vec![0u32], vec![]);
        for (s, v) in by {
            srcs.push(s);
            slot.extend(v);
            start.push(slot.len() as u32);
        }
        let ns = srcs.len() as u32;
        let u = |v: &[u32]| if v.is_empty() { st.clone_htod(&[0u32]) } else { st.clone_htod(v) };
        let rd = if t.rd.is_empty() { st.clone_htod(&[0.0f64])? } else { st.clone_htod(&t.rd)? };
        Ok(BndAdj { ns, srcs: u(&srcs)?, start: u(&start)?, slot: u(&slot)?, rd })
    }
}

/// The transposed table of the feedback of one polar grid: for each sea
/// point of the polar grid read by a receiver, its links (receiver, link).
struct FbAdj {
    ns: u32,
    nrec: u32,
    rec: CudaSlice<u32>,
    srcs: CudaSlice<u32>,
    start: CudaSlice<u32>,
    rr: CudaSlice<u32>,
    ll: CudaSlice<u32>,
    w: CudaSlice<f64>,
}

impl FbAdj {
    fn new(st: &Arc<CudaStream>, f: &FeedbackTable, j: usize) -> Result<FbAdj> {
        let (rec, start, src, w) = (&f.rec[j], &f.start[j], &f.src[j], &f.w[j]);
        let mut by: std::collections::BTreeMap<u32, Vec<(u32, u32)>> = Default::default();
        for r in 0..rec.len() {
            for l in start[r]..start[r + 1] {
                by.entry(src[l as usize]).or_default().push((r as u32, l));
            }
        }
        let (mut srcs, mut cs, mut rr, mut ll) = (vec![], vec![0u32], vec![], vec![]);
        for (s, v) in by {
            srcs.push(s);
            for (r, l) in v {
                rr.push(r);
                ll.push(l);
            }
            cs.push(rr.len() as u32);
        }
        let u = |v: &[u32]| if v.is_empty() { st.clone_htod(&[0u32]) } else { st.clone_htod(v) };
        let wd = if w.is_empty() { st.clone_htod(&[0.0f64])? } else { st.clone_htod(w)? };
        Ok(FbAdj { ns: srcs.len() as u32, nrec: rec.len() as u32, rec: u(rec)?, srcs: u(&srcs)?, start: u(&cs)?, rr: u(&rr)?, ll: u(&ll)?, w: wd })
    }
}

/// The CUDA C kernels of the transposes of the exchanges.
struct CplCuda {
    st: Arc<CudaStream>,
    f: Vec<(&'static str, CudaFunction)>,
    nspec: usize,
}

impl CplCuda {
    fn new(nk: usize, nth: usize) -> Result<CplCuda> {
        let ctx = cudarc::driver::CudaContext::new(0)?;
        let opts = cudarc::nvrtc::CompileOptions { arch: Some("compute_80"), options: vec![format!("-DNK={nk}u"), format!("-DNTH={nth}u")], ..Default::default() };
        let ptx = cudarc::nvrtc::compile_ptx_with_opts(W3CPL_ADJ, opts).map_err(|e| anyhow!("NVRTC: {e:?}"))?;
        let module = ctx.load_module(ptx)?;
        let mut f = vec![];
        for n in ["cpl_boundary_adj", "cpl_feedback_adj", "cpl_zero_rec", "cpl_axpy"] {
            f.push((n, module.load_function(n)?));
        }
        Ok(CplCuda { st: ctx.default_stream(), f, nspec: nk * nth })
    }

    fn func(&self, name: &str) -> &CudaFunction {
        &self.f.iter().find(|(n, _)| *n == name).expect("kernel").1
    }

    fn cfg(n: usize) -> LaunchConfig {
        LaunchConfig { grid_dim: ((n as u32).div_ceil(256).max(1), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }
    }

    /// `vab += S^T bbb`: the transpose of the boundary data of one polar
    /// grid, `cg` the group velocities of the regular grid (`np` points).
    fn boundary_adj(&self, t: &BndAdj, bbb: u64, cg: u64, vab: u64, np: u32) -> Result<()> {
        if t.ns == 0 {
            return Ok(());
        }
        let st = &self.st;
        let (ps, pst, psl, prd) = (raw_ptr(&t.srcs, st), raw_ptr(&t.start, st), raw_ptr(&t.slot, st), raw_ptr(&t.rd, st));
        let mut b = st.launch_builder(self.func("cpl_boundary_adj"));
        b.arg(&bbb).arg(&cg).arg(&ps).arg(&pst).arg(&psl).arg(&prd).arg(&vab).arg(&np).arg(&t.ns);
        unsafe { b.launch(Self::cfg(t.ns as usize * self.nspec)) }?;
        st.synchronize()?;
        Ok(())
    }

    /// The transpose of the feedback of one polar grid: `vasb += F^T va1b`
    /// at the receivers, then the cotangent of the receivers zero.
    #[allow(clippy::too_many_arguments)]
    fn feedback_adj(&self, t: &FbAdj, va1b: u64, cg1: u64, vasb: u64, cgs: u64, np1: u32, nps: u32) -> Result<()> {
        if t.nrec == 0 {
            return Ok(());
        }
        let st = &self.st;
        let prec = raw_ptr(&t.rec, st);
        if t.ns > 0 {
            let (ps, pst, prr, pll, pw) = (raw_ptr(&t.srcs, st), raw_ptr(&t.start, st), raw_ptr(&t.rr, st), raw_ptr(&t.ll, st), raw_ptr(&t.w, st));
            let mut b = st.launch_builder(self.func("cpl_feedback_adj"));
            b.arg(&va1b).arg(&cg1).arg(&vasb).arg(&cgs).arg(&prec).arg(&ps).arg(&pst).arg(&prr).arg(&pll).arg(&pw).arg(&np1).arg(&nps).arg(&t.ns);
            unsafe { b.launch(Self::cfg(t.ns as usize * self.nspec)) }?;
        }
        let mut z = st.launch_builder(self.func("cpl_zero_rec"));
        z.arg(&va1b).arg(&prec).arg(&t.nrec).arg(&np1);
        unsafe { z.launch(Self::cfg(t.nrec as usize * self.nspec)) }?;
        st.synchronize()?;
        Ok(())
    }
}

/// Options of the adjoint of the coupled grids (`hww3-prop adj-multi`,
/// `adj-grad-multi`).
#[derive(Debug, Clone, Default)]
pub struct CplOpts {
    /// The floe diameters `ICEF` of IS2 at the start, from `icef_NAME.f64` in
    /// this directory (written by `multi --restart-out`), as `multi
    /// --icef-in` reads them: the run then continues the one that wrote the
    /// restarts.
    pub icef_in: Option<PathBuf>,
    /// The spectra of the first level of checkpoints (the states of all the
    /// grids every `k1` intervals) in files of this directory instead of
    /// host memory, each removed once read back: 21.5 GB per state of the
    /// IRI grids in double precision, so that only the `k1` intervals of a
    /// segment stay in host memory. The values are the same.
    pub ckpt_dir: Option<PathBuf>,
    /// `adj-grad-multi`: only the value run of the adjoint, writing the
    /// hourly `H_s` and `T_m02` of each grid in double precision
    /// (`NAME/hs_`, `t02_YYYYMMDDHH.f64` on the whole grid, as `multi
    /// --out64`) for the derivatives of the cost, the seeds of the adjoint:
    /// the run the adjoint takes back, to the bit.
    pub value_out: Option<PathBuf>,
}

// the checkpoints on disk hold the bytes of the doubles as in memory
const _: () = assert!(cfg!(target_endian = "little"), "the checkpoints on disk assume a little-endian host");

/// `v` written to `p` as raw little-endian doubles.
fn write_raw(p: &Path, v: &[f64]) -> Result<()> {
    use std::io::Write;
    // SAFETY: an f64 slice viewed as its bytes (no padding)
    let b = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 8) };
    let mut f = std::io::BufWriter::with_capacity(1 << 24, std::fs::File::create(p).map_err(|e| anyhow!("{}: {e}", p.display()))?);
    f.write_all(b)?;
    f.flush()?;
    Ok(())
}

/// `n` raw little-endian doubles from `p`.
fn read_raw(p: &Path, n: usize) -> Result<Vec<f64>> {
    use std::io::Read;
    let mut f = std::fs::File::open(p).map_err(|e| anyhow!("{}: {e}", p.display()))?;
    let len = f.metadata()?.len();
    if len != (n * 8) as u64 {
        bail!("{}: {len} bytes for {n} values", p.display());
    }
    let mut v = vec![0f64; n];
    // SAFETY: an f64 slice viewed as its bytes (no padding); every bit
    // pattern is a double
    let b = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, n * 8) };
    f.read_exact(b)?;
    Ok(v)
}

/// The checkpoints of one sync interval run again: the regular grid at its
/// start, each polar grid at the start of each of its steps (after the new
/// boundary data), and the end of the interval.
struct IntervalRec {
    s0: Snap,
    polar: Vec<Vec<Snap>>,
    t1: Time,
}

/// Times of the adjoint of the coupled grids (s).
#[derive(Debug, Default)]
struct CplStats {
    value: f64,
    again: f64,
    steps: Vec<f64>,
    exchanges: f64,
    held: usize,
    /// States of the first level written to disk, their bytes, and the
    /// time of the writes and reads (s).
    on_disk: usize,
    disk_bytes: usize,
    disk_io: f64,
}

impl CplStats {
    /// The first level on disk, if it was.
    fn disk_text(&self) -> String {
        if self.on_disk == 0 {
            String::new()
        } else {
            format!(", {} states on disk, {:.1} GB, written and read in {:.1} s", self.on_disk, self.disk_bytes as f64 / 1e9, self.disk_io)
        }
    }
}

/// The grids of `ww3_multi` coupled on one GPU, in double precision.
struct Coupled {
    names: Vec<String>,
    inps: Vec<Inputs>,
    ms: Vec<Model<f64>>,
    bdev: Vec<BoundaryDev<f64>>,
    fdev: Vec<FeedbackDev<f64>>,
    badj: Vec<BndAdj>,
    fadj: Vec<FbAdj>,
    client: Client,
    stop: Time,
    /// See [`CplOpts::ckpt_dir`].
    ckpt: Option<PathBuf>,
}

impl Coupled {
    /// The grids of the configuration `conf` (the JSON of `hww3-prop multi`)
    /// built as `multi` builds them, with the configuration `cfg`.
    fn build(client: Client, conf_path: &Path, start: Option<Time>, mut cfg: Config, st: &Arc<CudaStream>) -> Result<Coupled> {
        let conf: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(conf_path)?)?;
        let s = |v: &serde_json::Value, k: &str| v.get(k).and_then(|x| x.as_str()).map(PathBuf::from);
        let (mut dirs, mut grids, mut inps, mut names) = (vec![], vec![], vec![], vec![]);
        for g in conf["grids"].as_array().ok_or_else(|| anyhow!("{}: no \"grids\"", conf_path.display()))? {
            let dir = s(g, "dir").ok_or_else(|| anyhow!("grid without \"dir\""))?;
            let grid = Grid::read(&dir)?;
            inps.push(Inputs {
                restart: s(g, "restart").unwrap_or_else(|| PathBuf::from("calm")),
                current: s(g, "current"),
                level: s(g, "level"),
                ice: s(g, "ice"),
                nest: None,
                wind: s(g, "wind"),
                sources: s(g, "sources"),
                start,
                ice_ref: match s(g, "ice_ref") {
                    Some(n) => Some(crate::srce_ice::IceRefInputs::load(&dir, &n, &grid)?),
                    None => None,
                },
            });
            names.push(g["name"].as_str().map(String::from).unwrap_or_else(|| dir.file_name().map(|x| x.to_string_lossy().to_string()).unwrap_or_default()));
            dirs.push(dir);
            grids.push(grid);
        }
        if grids.len() < 2 {
            bail!("a coupled run needs a regular grid and at least one polar grid");
        }
        let setups: Vec<UqSetup> = dirs.iter().map(|d| UqSetup::read(d)).collect::<Result<_>>()?;
        let bnd: Vec<BoundaryTable> = setups[1..].iter().map(|p| BoundaryTable::new(&setups[0].sg, &p.sg)).collect::<Result<_>>()?;
        let scrip: Vec<Option<PathBuf>> = (1..grids.len()).map(|j| conf.get("scrip").and_then(|v| v.get(j - 1)).and_then(|x| x.as_str()).map(PathBuf::from)).collect();
        let fb = if scrip.iter().all(|x| x.is_some()) {
            let links: Vec<ScripLinks> = scrip.iter().map(|d| ScripLinks::read(d.as_ref().expect("SCRIP links"))).collect::<Result<_>>()?;
            let srcs: Vec<(&crate::structgrid::StructGrid, &ScripLinks)> = setups[1..].iter().zip(&links).map(|(p, l)| (&p.sg, l)).collect();
            let br: Vec<&BoundaryTable> = bnd.iter().collect();
            Some(FeedbackTable::new(&setups[0].sg, &srcs, &br)?)
        } else {
            println!("no SCRIP links for every polar grid (\"scrip\"): no feedback into {}", names[0]);
            None
        };
        cfg.steps_multi = true;
        cfg.restart_struct = conf.get("restart_struct").and_then(|v| v.as_bool()).unwrap_or(true);
        let mut ms = vec![];
        for ((grid, setup), inp) in grids.iter().zip(&setups).zip(&inps) {
            ms.push(Model::<f64>::new_uq(client.clone(), grid, setup, inp, cfg.clone())?);
        }
        if let Some(f) = &fb {
            ms[0].mask_points(&f.inferred_land, 4);
        }
        let bdev: Vec<BoundaryDev<f64>> = bnd.iter().map(|t| BoundaryDev::new(&client, t)).collect();
        let fdev: Vec<FeedbackDev<f64>> = match &fb {
            Some(f) => (0..bnd.len()).map(|j| FeedbackDev::new(&client, f, j)).collect(),
            None => vec![],
        };
        for (j, t) in bnd.iter().enumerate() {
            let nb = ms[j + 1].uq_boundary_init();
            if nb != t.nbnd() {
                bail!("{}: {nb} points of MAPSTA = 2 in the model, {} in the table", names[j + 1], t.nbnd());
            }
        }
        let badj = bnd.iter().map(|t| BndAdj::new(st, t)).collect::<Result<_>>()?;
        let fadj = match &fb {
            Some(f) => (0..bnd.len()).map(|j| FbAdj::new(st, f, j)).collect::<Result<_>>()?,
            None => vec![],
        };
        let t0 = ms[0].time;
        for (m, n) in ms.iter().zip(&names) {
            if m.time != t0 {
                bail!("{n} starts at {}, {} at {t0}", m.time, names[0]);
            }
        }
        Ok(Coupled { names, inps, ms, bdev, fdev, badj, fadj, client, stop: t0, ckpt: None })
    }

    /// The options of `opts` that act on the run: `ICEF` at the start from
    /// [`CplOpts::icef_in`], the directory of [`CplOpts::ckpt_dir`].
    fn apply_opts(&mut self, opts: &CplOpts) -> Result<()> {
        if let Some(dir) = &opts.icef_in {
            for (m, n) in self.ms.iter_mut().zip(&self.names) {
                let p = dir.join(format!("icef_{n}.f64"));
                if p.exists() {
                    let v = read_raw(&p, m.np)?;
                    m.set_icef(&v).map_err(|e| anyhow!("{}: {e}", p.display()))?;
                    println!("{n}: ICEF from {}", p.display());
                }
            }
        }
        if let Some(d) = &opts.ckpt_dir {
            std::fs::create_dir_all(d)?;
            println!("first level of checkpoints on disk in {}", d.display());
        }
        self.ckpt = opts.ckpt_dir.clone();
        Ok(())
    }

    /// The hourly `H_s` and `T_m02` of each grid at `t`, in double precision
    /// on the whole grid, in `dirs[m]` (as `multi --out64`).
    fn write_outputs(&mut self, dirs: &[PathBuf], t: Time) -> Result<()> {
        let tag = format!("{:08}{:02}", t.0, t.1 / 10000);
        for (m, d) in self.ms.iter_mut().zip(dirs) {
            let (hs, t02) = m.outputs_f64();
            for (name, v) in [("hs", hs), ("t02", t02)] {
                let w = match m.uq() {
                    Some(u) => u.expand(&v, UNDEF as f64),
                    None => v,
                };
                write_raw(&d.join(format!("{name}_{tag}.f64")), &w)?;
            }
        }
        Ok(())
    }

    /// The boundary data of the polar grids from the spectra of the regular
    /// grid (and their tangents in a tangent run), as `multi` gives them.
    fn push(&mut self) {
        let t = self.ms[0].time;
        let (np0, nk, nth) = (self.ms[0].np, self.ms[0].nk, self.ms[0].nth);
        for j in 0..self.bdev.len() {
            let b = self.bdev[j].stage(&self.client, &self.ms[0].d_va, self.ms[0].cg_handle(), np0, nk, nth);
            let db = self.ms[0].tangent_handle().map(|h| self.bdev[j].stage(&self.client, h, self.ms[0].cg_handle(), np0, nk, nth));
            self.ms[j + 1].uq_push_boundary(b, db, t);
        }
    }

    /// The feedback of the polar grids into the regular grid (and of their
    /// tangents), as `multi` gives it.
    fn feed(&mut self) {
        let (nk, nth) = (self.ms[0].nk, self.ms[0].nth);
        let fdev = &self.fdev;
        for (j, f) in fdev.iter().enumerate() {
            let (a0, rest) = self.ms.split_at_mut(1);
            let (m0, mp) = (&a0[0], &rest[j]);
            f.apply(&self.client, &m0.d_va, m0.cg_handle(), m0.np, &mp.d_va, mp.cg_handle(), mp.np, nk, nth);
            if let (Some(d0), Some(dp)) = (m0.tangent_handle(), mp.tangent_handle()) {
                f.apply(&self.client, d0, m0.cg_handle(), m0.np, dp, mp.cg_handle(), mp.np, nk, nth);
            }
        }
    }

    /// Back to the states `s` of all the grids at a sync time.
    fn restore(&mut self, s: &[Snap]) -> Result<()> {
        for ((m, sn), inp) in self.ms.iter_mut().zip(s).zip(&self.inps) {
            m.restore(sn, inp)?;
        }
        Ok(())
    }

    /// The start of a run from the states `s` (taken before any boundary
    /// data): the boundary data of the polar grids from the regular grid at
    /// the start (`WMINIT`).
    fn start(&mut self, s: &[Snap]) -> Result<()> {
        self.restore(s)?;
        for m in self.ms[1..].iter_mut() {
            m.uq_boundary_init();
        }
        self.push();
        Ok(())
    }

    /// The states of all the grids.
    fn snaps(&self) -> Vec<Snap> {
        self.ms.iter().map(|m| m.snapshot()).collect()
    }

    /// One sync interval of `ww3_multi` from the present state: the step of
    /// the regular grid, the boundary data of the polar grids, their steps to
    /// the same time, then the feedback. With `rec`, the checkpoints of the
    /// steps of the interval are added to it. Returns the end of the
    /// interval.
    fn interval(&mut self, rec: Option<&mut Vec<IntervalRec>>) -> Result<Time> {
        let keep = rec.is_some();
        let mut s0 = if keep { Some(self.ms[0].snapshot()) } else { None };
        self.ms[0].step_end = Some(self.stop);
        self.ms[0].step()?;
        self.ms[0].sync();
        let t1 = self.ms[0].time;
        if let Some(s) = s0.as_mut() {
            s.t_end = Some(t1);
            s.nsub = self.ms[0].nsub_bound();
        }
        self.push();
        let mut polar = vec![];
        for j in 1..self.ms.len() {
            let mut sn: Vec<Snap> = vec![];
            while self.ms[j].time < t1 {
                self.ms[j].step_end = Some(t1);
                if keep {
                    self.ms[j].sync();
                    sn.push(self.ms[j].snapshot());
                }
                self.ms[j].step()?;
                if let Some(l) = sn.last_mut() {
                    self.ms[j].sync();
                    l.t_end = Some(self.ms[j].time);
                    l.nsub = self.ms[j].nsub_bound();
                }
            }
            self.ms[j].sync();
            if self.ms[j].time != t1 {
                bail!("{} at {} after the sync time {t1}", self.names[j], self.ms[j].time);
            }
            polar.push(sn);
        }
        self.feed();
        self.ms[0].sync();
        if let (Some(r), Some(s0)) = (rec, s0) {
            r.push(IntervalRec { s0, polar, t1 });
        }
        Ok(t1)
    }

    /// The adjoint of the sync intervals from the present state to
    /// `self.stop` (the boundary data of the start already given): `abs`
    /// holds the cotangents of the spectra of the grids at the end on entry
    /// and at the start on return; `seeds(m, t)` gives the cotangents of
    /// `H_s` and `T_m02` of grid `m` at the end `t` of an interval (none: no
    /// observation then). Returns the cotangents gathered for each grid.
    #[allow(clippy::type_complexity)]
    fn adjoint(
        &mut self,
        ks: &[StepAdj],
        cpl: &CplCuda,
        k1: usize,
        abs: &mut Vec<CudaSlice<f64>>,
        seeds: &dyn Fn(usize, Time) -> Result<Option<(Vec<f64>, Vec<f64>)>>,
    ) -> Result<(Vec<StepBar>, CplStats, usize)> {
        let k1 = k1.max(1);
        let ng = self.ms.len();
        let st = cpl.st.clone();
        let np0 = self.ms[0].np as u32;
        let nspec = self.ms[0].nk * self.ms[0].nth;
        let mut bars: Vec<StepBar> = (0..ng).map(|_| StepBar::new()).collect();
        let mut stats = CplStats { steps: vec![0.0; ng], ..Default::default() };
        // the value run, keeping the states every k1 intervals
        let t0 = std::time::Instant::now();
        let mut l1: Vec<Vec<Snap>> = vec![];
        let mut nint = 0;
        let ckpt = self.ckpt.clone();
        while self.ms[0].time < self.stop {
            if nint % k1 == 0 {
                let mut s = self.snaps();
                if let Some(d) = &ckpt {
                    let td = std::time::Instant::now();
                    let i = l1.len();
                    for (m, sn) in s.iter_mut().enumerate() {
                        write_raw(&d.join(format!("ckpt_{i}_{m}.f64")), &sn.va)?;
                        stats.disk_bytes += sn.va.len() * 8;
                        sn.va = Vec::new();
                    }
                    stats.on_disk += 1;
                    stats.disk_io += td.elapsed().as_secs_f64();
                }
                l1.push(s);
            }
            self.interval(None)?;
            nint += 1;
        }
        stats.value += t0.elapsed().as_secs_f64();
        stats.held = if ckpt.is_some() { 0 } else { l1.len() };
        let s_first_cg = l1.first().map(|s| s[0].cg.clone()).unwrap_or_default();
        // the cotangents of BBPI0 of the interval after, for each polar grid
        let mut carry: Vec<Option<BoundaryBar>> = (1..ng).map(|_| None).collect();
        for sg in (0..l1.len()).rev() {
            let t1s = std::time::Instant::now();
            if let Some(d) = &ckpt {
                let td = std::time::Instant::now();
                for (m, sn) in l1[sg].iter_mut().enumerate() {
                    let p = d.join(format!("ckpt_{sg}_{m}.f64"));
                    sn.va = read_raw(&p, self.ms[m].nk * self.ms[m].np * self.ms[m].nth)?;
                    std::fs::remove_file(&p)?;
                }
                stats.disk_io += td.elapsed().as_secs_f64();
            }
            self.restore(&l1[sg])?;
            if ckpt.is_some() {
                for sn in l1[sg].iter_mut() {
                    sn.va = Vec::new();
                }
            }
            let mut recs = vec![];
            for _ in sg * k1..((sg + 1) * k1).min(nint) {
                self.interval(Some(&mut recs))?;
            }
            let s0_end = self.ms[0].snapshot();
            let cg_end: Vec<Vec<f64>> = self.ms[1..].iter().map(|m| m.download_f64(m.cg_handle())).collect();
            stats.held = stats.held.max(if ckpt.is_some() { recs.len() } else { l1.len() + recs.len() });
            stats.again += t1s.elapsed().as_secs_f64();
            for q in (0..recs.len()).rev() {
                let t1 = recs[q].t1;
                let last = q + 1 == recs.len();
                let te = std::time::Instant::now();
                // (a) the outputs of the regular grid at the end of the
                // interval, after the feedback (its state at the start of the
                // next interval)
                if let Some((h, t)) = seeds(0, t1)? {
                    let s_next = if last { &s0_end } else { &recs[q + 1].s0 };
                    self.ms[0].restore(s_next, &self.inps[0])?;
                    self.ms[0].seed_adj(&ks[0].prop, &abs[0], &h, &t)?;
                }
                // (b) the feedback at the end of the interval
                let cg0 = if last { s0_end.cg.as_slice() } else { recs[q + 1].s0.cg.as_slice() };
                let d_cg0 = st.clone_htod(cg0)?;
                for j in (0..self.fadj.len()).rev() {
                    let cgs = if last { cg_end[j].as_slice() } else { recs[q + 1].polar[j][0].cg.as_slice() };
                    let d_cgs = st.clone_htod(cgs)?;
                    let (a0, rest) = abs.split_at_mut(1);
                    cpl.feedback_adj(&self.fadj[j], raw_ptr(&a0[0], &st), raw_ptr(&d_cg0, &st), raw_ptr(&rest[j], &st), raw_ptr(&d_cgs, &st), np0, self.ms[j + 1].np as u32)?;
                }
                stats.exchanges += te.elapsed().as_secs_f64();
                // (c) the steps of the polar grids, with the cotangents of
                // their boundary data
                let mut bbs = vec![];
                for j in 1..ng {
                    let ts = std::time::Instant::now();
                    bars[j].bb = Some(BoundaryBar::zeros(&st, self.ms[j].nbnd * nspec)?);
                    let n = recs[q].polar[j - 1].len();
                    for p in (0..n).rev() {
                        let sd = if p + 1 == n { seeds(j, t1)? } else { None };
                        self.ms[j].step_end = Some(t1);
                        let sn = &recs[q].polar[j - 1][p];
                        self.ms[j].step_adj(&ks[j], sn, &self.inps[j], &mut abs[j], &mut bars[j], sd.as_ref().map(|(h, t)| (h.as_slice(), t.as_slice())))?;
                    }
                    bbs.push(bars[j].bb.take().ok_or_else(|| anyhow!("no cotangents of the boundary data"))?);
                    stats.steps[j] += ts.elapsed().as_secs_f64();
                }
                // (d) the boundary data: BBPIN of this interval, and BBPI0 of
                // the next (the same data), from the regular grid after its
                // step
                let te = std::time::Instant::now();
                for (j, b) in bbs.into_iter().enumerate() {
                    cpl.boundary_adj(&self.badj[j], raw_ptr(&b.bn, &st), raw_ptr(&d_cg0, &st), raw_ptr(&abs[0], &st), np0)?;
                    if let Some(c) = carry[j].take() {
                        cpl.boundary_adj(&self.badj[j], raw_ptr(&c.b0, &st), raw_ptr(&d_cg0, &st), raw_ptr(&abs[0], &st), np0)?;
                    }
                    carry[j] = Some(b);
                }
                drop(d_cg0);
                stats.exchanges += te.elapsed().as_secs_f64();
                // (e) the step of the regular grid, the cotangents of the
                // polar grids parked meanwhile in their models' spectra
                let ts = std::time::Instant::now();
                for j in (1..ng).rev() {
                    let a = abs.pop().ok_or_else(|| anyhow!("no cotangent"))?;
                    let m = &self.ms[j];
                    m.sync();
                    unsafe { cudarc::driver::result::memcpy_dtod_async(m.dptr(&m.d_va), raw_ptr(&a, &st), a.len() * 8, st.cu_stream())? };
                    st.synchronize()?;
                }
                self.ms[0].step_end = Some(self.stop);
                let r0 = self.ms[0].step_adj(&ks[0], &recs[q].s0, &self.inps[0], &mut abs[0], &mut bars[0], None);
                for j in 1..ng {
                    let m = &self.ms[j];
                    let a = st.alloc_zeros::<f64>(m.nk * m.np * m.nth)?;
                    unsafe { cudarc::driver::result::memcpy_dtod_async(raw_ptr(&a, &st), m.dptr(&m.d_va), a.len() * 8, st.cu_stream())? };
                    st.synchronize()?;
                    abs.push(a);
                }
                r0?;
                stats.steps[0] += ts.elapsed().as_secs_f64();
            }
        }
        // the boundary data of the first interval, from the spectra at the
        // start
        if !s_first_cg.is_empty() {
            let d_cg0 = st.clone_htod(&s_first_cg)?;
            for (j, c) in carry.iter_mut().enumerate() {
                if let Some(c) = c.take() {
                    cpl.boundary_adj(&self.badj[j], raw_ptr(&c.b0, &st), raw_ptr(&d_cg0, &st), raw_ptr(&abs[0], &st), np0)?;
                }
            }
        }
        Ok((bars, stats, nint))
    }

    /// The kernels of the adjoint of the steps of each grid (`tape_max`
    /// bytes of tape of the source terms per batch of nodes).
    fn kernels(&self, tape_max: usize) -> Result<Vec<StepAdj>> {
        self.ms.iter().zip(&self.inps).map(|(m, inp)| m.step_adj_kernels(&m.dtauhf_unit(inp)?, tape_max)).collect()
    }
}

impl Model<f64> {
    /// The cotangents of `H_s` and `T_m02` (per node) added to `ab` through
    /// the transpose of the outputs, on the spectra of the model.
    fn seed_adj(&self, pc: &PropCuda, ab: &CudaSlice<f64>, hsb: &[f64], t02b: &[f64]) -> Result<()> {
        let st = &pc.st;
        self.sync();
        let (d_h, d_t) = (st.clone_htod(hsb)?, st.clone_htod(t02b)?);
        pc.outputs_adj(
            self.dptr(&self.d_va),
            self.dptr(&self.d_cg),
            self.dptr(&self.d_sig),
            self.dptr(&self.d_dden),
            self.dptr(&self.d_nflag),
            raw_ptr(&d_h, st),
            raw_ptr(&d_t, st),
            raw_ptr(ab, st),
            self.sp.fte as f64,
            self.sp.dth as f64,
            self.np as u32,
        )?;
        st.synchronize()?;
        Ok(())
    }

    /// A tangent for the checks: the spectra along `dva`, the parameters of
    /// the source terms along `dpar` and the tail-stress table along `dtab`,
    /// with no change of `ICEF`.
    fn set_check_tangent(&mut self, dva: &[f64], dpar: &[f64], dtab: &[f64]) {
        let (np, ne, nth) = (self.np, self.ne, self.nth);
        let client = self.client.clone();
        let e = |c: usize| client.empty(c.max(1) * 8);
        self.tl = Some(Tangent {
            wind: false,
            d_vad: self.upd(dva),
            d_dac: e(np * nth),
            d_dac2: e(np * nth),
            d_dut: e(ne * nth),
            d_du10: self.upd(&vec![0.0; np]),
            d_du10d: self.upd(&vec![0.0; np]),
            d_dlnb: self.upd(&vec![0.0; np]),
            d_dpar: self.upd(dpar),
            d_dtauhf: self.upd(dtab),
            d_dhs: e(np),
            d_dt02: e(np),
            d_den: e(np),
        });
        let z = self.upd(&vec![0.0; np]);
        if let Some(ir) = self.iceref.as_mut() {
            if ir.icef.is_some() {
                ir.icefd = Some(z);
            }
        }
    }

    /// Milestone M4 (`hww3-prop adj-multi`): the dot-product tests of the
    /// adjoint of the grids of `ww3_multi` coupled on one GPU (the
    /// configuration `conf` of `hww3-prop multi`) over `hours` hours, against
    /// the tangent of the same run: `<adjoint(y), x>` against `<y,
    /// tangent(x)>` for `x` a random change of the spectra of every grid at
    /// the start, then a relative change of `BETAMAX`, `SDSC2`, `NLPROP` and
    /// `BJGAM` each in every grid (those of `dirs`), and `y` random
    /// cotangents of the spectra of every grid at the end and of `H_s` and
    /// `T_m02` of every grid at each full hour. The adjoint runs with
    /// checkpoints every `k1` intervals, and the options `opts`.
    #[allow(clippy::too_many_arguments)]
    pub fn coupled_adj_check(client: Client, conf: &Path, start: Option<Time>, cfg: Config, hours: f64, k1: usize, dirs: &[String], opts: &CplOpts) -> Result<serde_json::Value> {
        use crate::sources::{NPAR, P_BBETA, P_BT_N, P_SDBC2, P_SDSC2, P_SNLC1};
        let mut cfg = cfg;
        // the tangent buffers of the UQ scheme
        cfg.tangent = Some("INIT".into());
        let t_set = std::time::Instant::now();
        let ctx = cudarc::driver::CudaContext::new(0)?;
        let st0 = ctx.default_stream();
        let mut c = Coupled::build(client.clone(), conf, start, cfg, &st0)?;
        c.apply_opts(opts)?;
        let cpl = CplCuda::new(c.ms[0].nk, c.ms[0].nth)?;
        let t0 = c.ms[0].time;
        c.stop = Time::from_secs(t0.secs() + (hours * 3600.0).round() as i64);
        let ng = c.ms.len();
        for (m, n) in c.ms.iter().zip(&c.names) {
            println!("{n}: {} sea points, {} boundary points", m.np, m.nbnd);
        }
        println!("coupled grids set up in {:.1} s", t_set.elapsed().as_secs_f64());
        let s0 = c.snaps();
        // the random change of the spectra of grid m at the start and the
        // cotangent of its spectra at the end, drawn again each time they
        // are needed rather than kept (21.5 GB each on the IRI grids)
        let dva_of = |m: usize| -> Vec<f64> { Lcg(2029 + m as u64).vec(s0[m].va.len(), -1.0, 1.0).iter().zip(&s0[m].va).map(|(r, x)| r * x).collect() };
        let ybar_of = |m: usize| -> Vec<f64> { Lcg(3029 + m as u64).vec(s0[m].va.len(), -1.0, 1.0) };
        let mut rng = Lcg(4029);
        let pars: Vec<Vec<f64>> = c.ms.iter().map(|m| m.source_par().ok_or_else(|| anyhow!("the adjoint needs the source terms"))).collect::<Result<_>>()?;
        let dtau: Vec<Vec<f64>> = c.ms.iter().zip(&c.inps).map(|(m, inp)| m.dtauhf_unit(inp)).collect::<Result<_>>()?;
        // the seeds of the outputs at each full hour, drawn at the first
        // tangent run
        let mut seeds: std::collections::BTreeMap<(usize, i64), (Vec<f64>, Vec<f64>)> = Default::default();
        let mut rhs = vec![];
        let mut t_tl = 0.0;
        let mut nint = 0;
        for name in dirs {
            let slot = match name.as_str() {
                "spectrum" => None,
                "BETAMAX" => Some(P_BBETA),
                "SDSC2" => Some(P_SDSC2),
                "NLPROP" => Some(P_SNLC1),
                "BJGAM" => Some(P_SDBC2),
                _ => bail!("unknown direction {name} (spectrum, BETAMAX, SDSC2, NLPROP, BJGAM)"),
            };
            c.restore(&s0)?;
            for m in 0..ng {
                let mut dpar = vec![0f64; NPAR];
                let mut dtab = vec![0f64; dtau[m].len().max(1)];
                if let Some(sl) = slot {
                    dpar[sl] = pars[m][sl];
                    if sl == P_BBETA && pars[m][P_BT_N] <= 1.0 {
                        dtab = dtau[m].iter().map(|x| x * pars[m][P_BBETA]).collect();
                    }
                }
                let dv = if slot.is_none() { dva_of(m) } else { vec![0f64; s0[m].va.len()] };
                c.ms[m].set_check_tangent(&dv, &dpar, &dtab);
            }
            for m in c.ms[1..].iter_mut() {
                m.uq_boundary_init();
            }
            c.push();
            let t = std::time::Instant::now();
            let mut jl = 0.0;
            let mut n = 0;
            while c.ms[0].time < c.stop {
                let t1 = c.interval(None)?;
                n += 1;
                if t1.secs() % 3600 == 0 {
                    for m in 0..ng {
                        let (dhs, dt02, _) = c.ms[m].tangent_outputs_f64().ok_or_else(|| anyhow!("no tangent"))?;
                        let key = (m, t1.secs());
                        if !seeds.contains_key(&key) {
                            seeds.insert(key, (rng.vec(dhs.len(), -1.0, 1.0), rng.vec(dhs.len(), -1.0, 1.0)));
                        }
                        let (h, tt) = &seeds[&key];
                        jl += dot_out(h, &dhs) + dot_out(tt, &dt02);
                    }
                }
            }
            for m in 0..ng {
                let d = c.ms[m].download_f64(&c.ms[m].tl.as_ref().expect("tangent").d_vad);
                jl += dot(&ybar_of(m), &d);
            }
            c.ms[0].sync();
            t_tl += t.elapsed().as_secs_f64();
            nint = n;
            println!("tangent along {name}: {n} sync intervals in {:.1} s, <y, tl(x)> {jl:.9e}", t.elapsed().as_secs_f64());
            rhs.push((name.clone(), slot, jl));
        }
        // the adjoint, the tangents dropped with their memory
        for m in c.ms.iter_mut() {
            m.tl = None;
            m.tl_bb = None;
            if let Some(ir) = m.iceref.as_mut() {
                ir.icefd = None;
            }
        }
        let free0 = crate::cuda_adj::free_mem();
        let _ = client.memory_cleanup();
        println!(
            "device memory free: {:.2} GB after the tangent runs, {:.2} GB once their buffers are released",
            free0 as f64 / 1e9,
            crate::cuda_adj::free_mem() as f64 / 1e9
        );
        let ks = c.kernels(4 << 30)?;
        c.start(&s0)?;
        let st = cpl.st.clone();
        let mut abs: Vec<CudaSlice<f64>> = (0..ng).map(|m| st.clone_htod(&ybar_of(m))).collect::<Result<_, _>>()?;
        let t = std::time::Instant::now();
        let sd = |m: usize, t: Time| -> Result<Option<(Vec<f64>, Vec<f64>)>> { Ok(seeds.get(&(m, t.secs())).cloned()) };
        let (bars, stats, n) = c.adjoint(&ks, &cpl, k1, &mut abs, &sd)?;
        let t_adj = t.elapsed().as_secs_f64();
        if n != nint {
            bail!("{n} sync intervals in the adjoint, {nint} in the tangent runs");
        }
        let abar: Vec<Vec<f64>> = abs.iter().map(|a| st.clone_dtoh(a)).collect::<Result<_, _>>()?;
        println!(
            "adj-multi from {t0} to {}: {nint} sync intervals, checkpoints every {k1} intervals ({} held at most in host memory{}); tangent {:.1} s per direction, adjoint {t_adj:.1} s (value run {:.1}, segments again {:.1}, exchanges {:.2}; adjoint steps {})",
            c.stop,
            stats.held,
            stats.disk_text(),
            t_tl / rhs.len().max(1) as f64,
            stats.value,
            stats.again,
            stats.exchanges,
            c.names.iter().zip(&stats.steps).map(|(g, t)| format!("{g} {t:.1} s")).collect::<Vec<_>>().join(", ")
        );
        for (g, b) in c.names.iter().zip(&bars) {
            println!("{g}: {}", b.parts_text());
        }
        println!("{:<10} {:>16} {:>16} {:>10}", "direction", "<adj(y),x>", "<y,tl(x)>", "rel");
        let slots = [P_BBETA, P_SDSC2, P_SNLC1, P_SDBC2];
        let mut rows = vec![];
        for (name, slot, r) in rhs {
            let l = match slot {
                None => (0..ng).map(|m| dot(&abar[m], &dva_of(m))).sum::<f64>(),
                Some(sl) => {
                    let j = slots.iter().position(|&x| x == sl).expect("slot");
                    (0..ng).map(|m| bars[m].par[j] * pars[m][sl]).sum::<f64>()
                }
            };
            let rel = (l - r).abs() / r.abs().max(1e-300);
            println!("{name:<10} {l:>16.9e} {r:>16.9e} {rel:>10.2e}");
            rows.push(serde_json::json!({"direction": name, "adj": l, "tl": r, "rel": rel}));
        }
        Ok(serde_json::json!({
            "start": t0.to_string(), "stop": c.stop.to_string(), "intervals": nint, "k1": k1, "held": stats.held,
            "t_tl": t_tl / rows.len().max(1) as f64, "t_adj": t_adj, "value": stats.value, "again": stats.again,
            "exchanges": stats.exchanges, "steps": stats.steps, "tight": bars.iter().map(|b| b.tight).collect::<Vec<_>>(),
            "free_min": bars.iter().map(|b| b.free_min).collect::<Vec<_>>(), "tape_cap": bars.iter().map(|b| b.tape_cap).collect::<Vec<_>>(),
            "on_disk": stats.on_disk, "disk_bytes": stats.disk_bytes, "disk_io": stats.disk_io,
            "rows": rows,
        }))
    }

    /// Milestone M4 (`hww3-prop adj-grad-multi`): the gradient of a cost of
    /// the hourly `H_s` and `T_m02` of the grids of `ww3_multi` coupled on
    /// one GPU over `hours` hours by the adjoint, from the derivatives of
    /// the cost with respect to those fields of each grid (`hsb_`,
    /// `t02b_YYYYMMDDHH.f64` in `seeds/NAME`, NAME the name of the grid in
    /// the configuration), with checkpoints every `k1` intervals (default the
    /// square root of their number): `dJ/dln p` of `BETAMAX`, `SDSC2`,
    /// `NLPROP`, `BJGAM`, each the sum over the grids, and `dJ/dc_k` of
    /// `BETAMAX(U)`. With [`CplOpts::value_out`], only the value run that
    /// the adjoint takes back, writing the fields of the cost.
    #[allow(clippy::too_many_arguments)]
    pub fn coupled_adj_grad(client: Client, conf: &Path, start: Option<Time>, cfg: Config, hours: f64, k1: Option<usize>, seeds: &Path, opts: &CplOpts) -> Result<serde_json::Value> {
        use crate::sources::{NPAR, P_BBETA, P_BU_NK, P_SDBC2, P_SDSC2, P_SNLC1};
        let mut cfg = cfg;
        cfg.tangent = None;
        let t_set = std::time::Instant::now();
        let ctx = cudarc::driver::CudaContext::new(0)?;
        let st0 = ctx.default_stream();
        let mut c = Coupled::build(client, conf, start, cfg, &st0)?;
        c.apply_opts(opts)?;
        let t0 = c.ms[0].time;
        c.stop = Time::from_secs(t0.secs() + (hours * 3600.0).round() as i64);
        if let Some(out) = &opts.value_out {
            // the value run of the adjoint below (the boundary data of the
            // start, then the intervals), with the outputs of each full hour
            let dirs: Vec<PathBuf> = c.names.iter().map(|n| out.join(n)).collect();
            for d in &dirs {
                std::fs::create_dir_all(d)?;
            }
            c.push();
            let t = std::time::Instant::now();
            if t0.secs() % 3600 == 0 {
                c.write_outputs(&dirs, t0)?;
            }
            let mut nint = 0;
            while c.ms[0].time < c.stop {
                let t1 = c.interval(None)?;
                nint += 1;
                if t1.secs() % 3600 == 0 {
                    c.write_outputs(&dirs, t1)?;
                }
            }
            let secs = t.elapsed().as_secs_f64();
            println!("value run from {t0} to {}: {nint} sync intervals in {secs:.1} s, hourly H_s and T_m02 in {}", c.stop, out.display());
            return Ok(serde_json::json!({"value_out": out.display().to_string(), "start": t0.to_string(), "stop": c.stop.to_string(), "intervals": nint, "secs": secs}));
        }
        let cpl = CplCuda::new(c.ms[0].nk, c.ms[0].nth)?;
        // about one interval per DTMAX and one more per hour
        let est = (hours * 3600.0 / 2520.0).ceil() as usize + hours.ceil() as usize;
        let k1 = k1.unwrap_or(((est as f64).sqrt().ceil() as usize).max(1));
        println!("coupled grids set up in {:.1} s", t_set.elapsed().as_secs_f64());
        let ks = c.kernels(4 << 30)?;
        c.push();
        let st = cpl.st.clone();
        let mut abs: Vec<CudaSlice<f64>> = c.ms.iter().map(|m| st.alloc_zeros::<f64>(m.nk * m.np * m.nth)).collect::<Result<_, _>>()?;
        let nps: Vec<usize> = c.ms.iter().map(|m| m.np).collect();
        let dirs: Vec<PathBuf> = c.names.iter().map(|n| seeds.join(n)).collect();
        let sd = |m: usize, t: Time| crate::cuda_adj::seeds_from_dir(&dirs[m], nps[m], t);
        let t = std::time::Instant::now();
        let (bars, stats, nint) = c.adjoint(&ks, &cpl, k1, &mut abs, &sd)?;
        let secs = t.elapsed().as_secs_f64();
        println!(
            "adj-grad-multi from {t0} to {}: {nint} sync intervals, checkpoints every {k1} intervals ({} held at most in host memory{}), {secs:.0} s (value run {:.0}, segments again {:.0}, exchanges {:.1}; adjoint steps {})",
            c.stop,
            stats.held,
            stats.disk_text(),
            stats.value,
            stats.again,
            stats.exchanges,
            c.names.iter().zip(&stats.steps).map(|(g, t)| format!("{g} {t:.0} s")).collect::<Vec<_>>().join(", ")
        );
        for (g, b) in c.names.iter().zip(&bars) {
            println!("{g}: {}", b.parts_text());
        }
        let pars: Vec<Vec<f64>> = c.ms.iter().map(|m| m.source_par().unwrap_or_else(|| vec![0.0; NPAR])).collect();
        let mut out = serde_json::Map::new();
        let names = ["BETAMAX", "SDSC2", "NLPROP", "BJGAM"];
        let slots = [P_BBETA, P_SDSC2, P_SNLC1, P_SDBC2];
        for j in 0..4 {
            let per: Vec<f64> = (0..c.ms.len()).map(|m| bars[m].par[j] * pars[m][slots[j]]).collect();
            let v: f64 = per.iter().sum();
            println!("dJ/dln {:<10} {v:.6e} ({})", names[j], c.names.iter().zip(&per).map(|(g, x)| format!("{g} {x:.4e}")).collect::<Vec<_>>().join(", "));
            out.insert(names[j].to_string(), serde_json::json!(v));
            out.insert(format!("{}_grids", names[j]), serde_json::json!(per));
        }
        for kk in 0..pars[0][P_BU_NK] as usize {
            let v: f64 = (0..c.ms.len()).map(|m| bars[m].par[4 + kk]).sum();
            println!("dJ/dc{kk:<13} {v:.6e}");
            out.insert(format!("BETAU{kk}"), serde_json::json!(v));
        }
        out.insert("secs".into(), serde_json::json!(secs));
        out.insert("intervals".into(), serde_json::json!(nint));
        out.insert("k1".into(), serde_json::json!(k1));
        out.insert("value".into(), serde_json::json!(stats.value));
        out.insert("again".into(), serde_json::json!(stats.again));
        out.insert("steps".into(), serde_json::json!(stats.steps));
        out.insert("tight".into(), serde_json::json!(bars.iter().map(|b| b.tight).collect::<Vec<_>>()));
        out.insert("free_min".into(), serde_json::json!(bars.iter().map(|b| b.free_min).collect::<Vec<_>>()));
        out.insert("on_disk".into(), serde_json::json!(stats.on_disk));
        out.insert("disk_bytes".into(), serde_json::json!(stats.disk_bytes));
        out.insert("disk_io".into(), serde_json::json!(stats.disk_io));
        Ok(serde_json::Value::Object(out))
    }
}

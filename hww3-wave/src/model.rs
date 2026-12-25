//! WW3 model on one GPU: the time loop of `W3WAVE` for the HWW3 explicit
//! configuration, propagation only (milestone M1, `RUN%FLSOU = F`) or with
//! the source terms of the simplified ST4 (milestone M2a, when the source
//! parameters are given).
//!
//! One global step `DTG` (600 s) ending at `TIME`:
//! 1. currents interpolated in magnitude and direction (`W3UCUR`) and their
//!    gradients (`UG_GRADIENTS`); with the source terms, the wind
//!    interpolated in time and made relative to the current (`W3UWND`);
//! 2. boundary spectra read when `TIME` passes the next record (`W3IOBC`,
//!    `W3UBPT`) and imposed (`APPLY_BOUNDARY_CONDITION_VA`);
//! 3. ice update (`W3UICE`) and water level update (`W3ULEV`) when their next
//!    field is within half a field interval;
//! 4. sub-cycling count of each component (`PDLIB_W3XYPFSN2`, `LCALC`);
//! 5. `NTLOC - ITLOCH` ... : `W3KTP3` `ITLOCH` times, the geographic
//!    propagation of every component (`PDLIB_W3XYPUG`), `W3KTP3` the
//!    remaining `NTLOC - ITLOCH` times;
//! 6. with the source terms, `W3SRCE` at every node with `MAPSTA = 1`
//!    ([`crate::srce`]). The start call of `W3WAVE` (`IT = 0`) is skipped:
//!    it only sets u*, which the next call computes again without using it.
//!
//! With [`Config::tangent`] (milestone M3) the run also carries the tangent
//! of the spectrum for a relative change of the wind or of a source
//! parameter ([`crate::prop_tl`], [`crate::srce_tl`]): every kernel that
//! changes the spectrum is replaced by its tangent version, which updates
//! the values in the same way.
//!
//! Forcing fields are read as `ww3_shel` does at the start of each `W3WAVE`
//! call: currents and winds are kept between the two records around the time, levels
//! and ice keep the first record after the call start (the Copernicus Marine
//! hourly fields of the HWW3 runs are stamped at hh:30).

use crate::device::Real;
use crate::geom::Geometry;
use crate::grid::Grid;
use crate::prop::{self, address};
use crate::harness::Params;
use crate::sources::{sediment, SrcePar, SrceTables};
use crate::spec::{node_wavenumbers, Spec, DERA, RADIUS};
use crate::srce::{SourceKernel, SrceArgs};
use crate::srce_tl::TangentArgs;
use crate::prop_tl;
use crate::ww3io::{FieldFile, NestFile, Restart, Time};
use anyhow::{anyhow, bail, Result};
use cubecl::client::Client;
use cubecl::prelude::*;
use cubecl::server::Handle;
use rayon::prelude::*;
use std::marker::PhantomData;
use std::path::PathBuf;

/// Size in bytes from which a buffer of the model gets a device allocation
/// of its own (see [`upload`]).
pub(crate) const DEDICATED_MIN: usize = 256 << 20;

/// `bytes` in a new buffer of the device. A buffer of [`DEDICATED_MIN`]
/// bytes or more (the spectra and their tangents: 12.3 GB on IRIGLOB-7M in
/// double precision) gets a device allocation of its own, outside CubeCL's
/// pools, freed to the driver with its handle: the pages of those pools
/// take the size of the largest allocation they serve, so with the spectra
/// among them every page held 12.3 GB, and the small buffers that outlive a
/// run kept whole pages (the device held 24 GB more than the buffers of the
/// model after the tangents of `adj-step` on IRIGLOB-7M, job 5631321, and
/// 35 GB more after those of `adj-multi`, job 5633855, which then ran out of
/// memory). The values are the same either way.
pub(crate) fn upload(client: &Client, bytes: &[u8]) -> Handle {
    if bytes.len() < DEDICATED_MIN {
        return client.create_from_slice(bytes);
    }
    let c = client.clone();
    client.memory_dedicated_allocation(bytes, move |b| c.create_from_slice(b))
}

/// An uninitialised device buffer of `bytes` bytes, a dedicated allocation
/// from [`DEDICATED_MIN`] as in [`upload`].
pub(crate) fn empty_buffer(client: &Client, bytes: usize) -> Handle {
    if bytes < DEDICATED_MIN {
        return client.empty(bytes);
    }
    let c = client.clone();
    client.memory_dedicated_allocation(bytes, move |b| c.empty(b))
}

/// Values per chunk of [`upload_chunked`]: 256 MB in single precision.
const UPLOAD_CHUNK: usize = 1 << 26;

/// A device buffer holding `f(i)` for the `n` values `i`, written in chunks
/// of [`UPLOAD_CHUNK`] values, each written and waited for before the next
/// is made: the host never holds more than one chunk in the precision of
/// the model. The spectra are `NSPEC x NSEA` values, 31 GB in double
/// precision on 3 M nodes, of which a whole upload held three copies (the
/// converted array, its copy in `create_from_slice` and the transfer).
pub(crate) fn upload_chunked<F: Real>(client: &Client, n: usize, f: impl Fn(usize) -> F + Sync) -> Handle {
    let fb = std::mem::size_of::<F>();
    if n <= UPLOAD_CHUNK {
        let w: Vec<F> = (0..n).into_par_iter().map(&f).collect();
        return upload(client, F::as_bytes(&w));
    }
    let h = empty_buffer(client, n * fb);
    let mut i0 = 0;
    while i0 < n {
        let i1 = (i0 + UPLOAD_CHUNK).min(n);
        let w: Vec<F> = (i0..i1).into_par_iter().map(&f).collect();
        let part = h.clone().offset_start((i0 * fb) as u64).offset_end(((n - i1) * fb) as u64);
        client.write(&part, cubecl::bytes::Bytes::from_bytes_vec(F::as_bytes(&w).to_vec()));
        drop(w);
        futures_lite::future::block_on(client.sync()).expect("device sync");
        i0 = i1;
    }
    h
}

/// Milestone M4: the CUDA C adjoint on the buffers of the model.
#[cfg(all(feature = "cubecl", feature = "cuda-c"))]
mod adjm;

/// The end of [`Model::adjoint_window`].
#[cfg(all(feature = "cubecl", feature = "cuda-c"))]
#[derive(Clone, Copy, Debug)]
pub enum WindowEnd {
    /// After this number of steps.
    Steps(usize),
    /// After the first step that ends at or after this time.
    Time(Time),
}

/// Milestone M4: the adjoint of the grids of `ww3_multi` coupled on one GPU.
#[cfg(all(feature = "cubecl", feature = "cuda-c"))]
mod adjc;
#[cfg(all(feature = "cubecl", feature = "cuda-c"))]
pub use adjc::CplOpts;

/// Output value where a field is undefined (WW3 `UNDEF`).
pub const UNDEF: f32 = -999.9;

/// The WW3 files a run starts from and reads.
pub struct Inputs {
    /// Restart file (`FULL` from `ww3_shel`, or `COLD` from `ww3_strt`).
    pub restart: PathBuf,
    /// Currents written by `ww3_prnc` (`current.ww3`).
    pub current: Option<PathBuf>,
    /// Water levels written by `ww3_prnc` (`level.ww3`).
    pub level: Option<PathBuf>,
    /// Ice concentrations written by `ww3_prnc` (`ice.ww3`).
    pub ice: Option<PathBuf>,
    /// Open-boundary spectra written by `ww3_bounc` (`nest.ww3`).
    pub nest: Option<PathBuf>,
    /// Winds written by `ww3_prnc` (`wind.ww3`).
    pub wind: Option<PathBuf>,
    /// Parameter file of the source-term harness (`*.params`, written from
    /// the `mod_def.ww3` of the run): the source terms are on
    /// (`RUN%FLSOU = T`) when it is given.
    pub sources: Option<PathBuf>,
    /// Start time, required for a COLD restart (`ww3_strt`), which has none.
    pub start: Option<Time>,
    /// The ice terms and the reflection applied after the source
    /// integration (`IC2`, `IS2`, `REF1`; the IRI configuration), with the
    /// source terms only; `None` in the HWW3 runs.
    pub ice_ref: Option<crate::srce_ice::IceRefInputs>,
}

/// Time steps, switches and launch parameters of a run.
#[derive(Clone)]
pub struct Config {
    /// Global step `DTMAX` (s).
    pub dtg: f32,
    /// Spectral propagation step `DTKTH` (s).
    pub dtkth: f32,
    /// `CFLTM`, the CFL limit of the spectral propagation.
    pub ctmax: f32,
    /// `RUN%FLCX` (and `FLCY`): geographic propagation.
    pub flcx: bool,
    /// `RUN%FLCTH`: refraction (direction shift).
    pub flcth: bool,
    /// `RUN%FLCK`: frequency shift.
    pub flck: bool,
    /// `ITSTEP` before the first step (parity of the k/theta order of `W3KTP3`).
    pub itstep0: u64,
    /// Units per cube of the 1D launches.
    pub block: u32,
    /// Units per (frequency, direction group) for the sub-cycling count.
    pub lanes: usize,
    /// Wavenumbers, group speeds and spectrum remapping of `W3ULEV` on the
    /// host (threads) instead of the device.
    pub host_level: bool,
    /// `FSBCCFL` (namelist `UNST` of `ww3_grid`, `UGBCCFL`, default true): the
    /// sub-cycling count `ITER` takes every wet node, coast and open boundary
    /// included; false counts the interior nodes (`IOBP = 1`) only.
    pub bccfl: bool,
    /// Units per cube of the source kernel (one cube per node).
    pub units: usize,
    /// `RWNDC` (namelist `MISC` of `ww3_grid`): part of the current removed
    /// from the wind.
    pub rwindc: f32,
    /// Source parameters multiplied by a factor, by name (`SDSC2`,
    /// `NLPROP`, `BJGAM`; `BETAMAX` with `SINTABLE = 0` only, since the
    /// stress tables depend on it): finite differences of the parameters.
    pub scale_par: Vec<(String, f64)>,
    /// Factor applied to the wind speed of the forcing (applied in double
    /// precision, so that finite differences get the step they ask for).
    pub wind_factor: f64,
    /// Factor applied to the spectra of the restart.
    pub init_factor: f64,
    /// `BETAMAX` of the run, with the stress tables computed for it in
    /// double precision (`TABU_STRESS`, `TABU_TAUHF2`) instead of those of
    /// the parameter file.
    pub betamax: Option<f64>,
    /// `BETAMAX(U)` ([`crate::sources::BetaU`]): `BETAMAX` depending on the
    /// wind speed at the node, around the `BETAMAX` of the run.
    pub betau: Option<crate::sources::BetaU>,
    /// `BETAMAX(dU/dt)` ([`crate::sources::BetaDu`]): `BETAMAX` depending
    /// on the trend of the speed of the forcing wind at the node (`run` and
    /// `adj-grad` on one grid).
    pub betadu: Option<crate::sources::BetaDu>,
    /// The unstable interactions of the tangent
    /// ([`crate::sources::P_TLNLCUT`]; 0: off).
    pub tl_nlcut: f64,
    /// With `tl_nlcut`, the choice taken for the whole spectrum of a node
    /// ([`crate::sources::P_TLNLNODE`]).
    pub tl_nlnode: bool,
    /// The parallel reductions of the value source kernel
    /// ([`crate::srce::SourceKernel::parred`]; off by default: the results
    /// differ at round-off).
    pub par_red: bool,
    /// Tangent run: the direction of the tangent, a relative change of the
    /// wind speed (`WIND`), of a source parameter (`BETAMAX`, `SDSC2`,
    /// `NLPROP`, `BJGAM`) or of the spectra of the restart (`INIT`, also
    /// without the source terms).
    pub tangent: Option<String>,
    /// With the UQ scheme ([`Model::new_uq`]), the global steps of
    /// `ww3_multi` ([`crate::uqgrid::W3Steps::multi`]) instead of those of
    /// `ww3_shel`; no effect otherwise.
    pub steps_multi: bool,
    /// On an unstructured grid, the global steps of `W3WAVE` with this
    /// `DTMAX` (s, the `TIMESTEPS%DTMAX` of the grid): calls to each hour,
    /// field time or [`Model::step_end`] in equal steps of at most `DTMAX`
    /// ([`crate::uqgrid::W3Steps`], 2 x 1,800 s per hour for 2,520 s), as on
    /// the structured grids; `None`: fixed steps of `dtg` (the grids whose
    /// `DTMAX` is `dtg`, 600 s).
    pub dtmax_steps: Option<f64>,
    /// With the UQ scheme, a restart in WW3's layout of the structured
    /// grids (`MAPSTA` over `NX x NY`, [`Restart::read_struct`]), as
    /// `ww3_shel` and `ww3_multi` write them, instead of one value per sea
    /// point.
    pub restart_struct: bool,
    /// With the UQ scheme, the weights of the averaging of `W3XYP3` found
    /// once per frequency and step ([`crate::prop_uq::UqState::set_weights`])
    /// instead of at each point, neighbour and sub-step; no effect
    /// otherwise.
    pub uq_weights: bool,
    /// Also write the mean wave direction with the hourly outputs
    /// (`dir_*.f32`, [`Model::outputs_dir`], option `--out-dir`); off by
    /// default.
    pub out_dir: bool,
    /// The diagonal of the DIA kept by each unit of the value source kernel
    /// ([`crate::srce::SourceKernel::unit_dn`], option `--dia-unit-dn`):
    /// round-off differences, off by default.
    pub dia_unit_dn: bool,
    /// Loop of the GQM in the value source kernel
    /// ([`crate::srce::SourceKernel::gqm_alg`], option `--gqm-alg`): 2 (the
    /// fastest) by default, 0 and 1 the other loops (round-off differences);
    /// not used without the GQM.
    pub gqm_alg: u32,
    /// In double precision with the feature `cuda-c`, the source terms of
    /// the value runs by the CUDA C value kernel of the adjoint
    /// (`cuda_adj::SrceCuda::forward_into`) instead of the CubeCL
    /// kernel (option `--srce-cuda`): round-off differences, off by default.
    pub srce_cuda: bool,
    /// `WCOR1`, `WCOR2` of `&MISC` with the `WCOR` switch (the bias
    /// correction of the wind speed above `WCOR1`, `W3UWND`); `None`: off
    /// (the HWW3 runs). [`Model::new_uq`] sets it from the namelists of the
    /// grid directory, the IRI build having the switch.
    pub wcor: Option<(f32, f32)>,
    /// The shoreline reflection `REF1` of unstructured grids
    /// ([`crate::ref1::sref_ug`], kernels of [`crate::ref1_ug`]) with these
    /// parameters (`&REF1` of the namelists, option `--ref1-ug`), at the
    /// coastal nodes after the source terms; `None`: off (the default).
    pub ref1_ug: Option<crate::ref1::Ref1Params>,
}

impl Default for Config {
    fn default() -> Config {
        Config {
            dtg: 600.0,
            dtkth: 300.0,
            ctmax: 0.7,
            flcx: true,
            flcth: true,
            flck: true,
            itstep0: 1,
            block: 256,
            lanes: 2048,
            host_level: false,
            bccfl: true,
            units: 128,
            rwindc: 1.0,
            scale_par: vec![],
            wind_factor: 1.0,
            init_factor: 1.0,
            betamax: None,
            betau: None,
            betadu: None,
            tl_nlcut: 0.0,
            tl_nlnode: false,
            par_red: false,
            tangent: None,
            steps_multi: false,
            dtmax_steps: None,
            restart_struct: false,
            uq_weights: false,
            out_dir: false,
            dia_unit_dn: false,
            gqm_alg: 2,
            srce_cuda: false,
            wcor: None,
            ref1_ug: None,
        }
    }
}

struct Fields {
    file: FieldFile,
    /// Last record read: its time and values.
    next: Option<(Time, Vec<Vec<f32>>)>,
    eof: bool,
}

impl Fields {
    fn open(p: &PathBuf) -> Result<Fields> {
        Ok(Fields { file: FieldFile::open(p)?, next: None, eof: false })
    }
    fn advance(&mut self) -> Result<bool> {
        match self.file.next()? {
            Some(r) => {
                self.next = Some(r);
                Ok(true)
            }
            None => {
                self.eof = true;
                Ok(false)
            }
        }
    }
    fn tnext(&self) -> Option<Time> {
        self.next.as_ref().map(|r| r.0)
    }
}

/// Timers of the parts of a step (s, after device synchronisation when profiling).
#[derive(Default, Clone, Debug)]
pub struct Timers {
    /// Reading and applying the forcing fields and boundary spectra.
    pub forcing: f64,
    /// Host part of the level updates (included in `forcing`).
    pub level_host: f64,
    /// Sub-cycling count.
    pub iter: f64,
    /// Spectral propagation (`W3KTP3`).
    pub ktp3: f64,
    /// Theta part of `ktp3` (profiling only).
    pub ktp3_theta: f64,
    /// Geographic propagation.
    pub geographic: f64,
    /// Outputs (H_s, T_m02).
    pub outputs: f64,
    /// Source terms (`W3SRCE`).
    pub sources: f64,
    /// Number of frequency sweeps of the geographic propagation.
    pub sweeps: u64,
    /// The ice and reflection step of a value run (profiling only; part
    /// of `sources` otherwise).
    pub iceref: f64,
    /// Profiling only: the source sub-steps of the nodes, by the wind speed
    /// of the step in [`SUBSTEP_U10`] classes: node-steps, the sum of their
    /// numbers of sub-steps (`DTG / DTDYN`), and the largest.
    pub substep_nodes: [f64; 5],
    /// Sum of the numbers of sub-steps of [`Timers::substep_nodes`].
    pub substep_sum: [f64; 5],
    /// Largest number of sub-steps of a node in a step.
    pub substep_max: f64,
    /// Wall time on the host in [`Model::prepare`] (the forcing and the
    /// sub-cycling count, kernel launches included) outside the wait for
    /// the device, measured without synchronisation: with the UQ scheme the
    /// part before the wait overlaps the kernels still queued.
    pub host_prepare: f64,
    /// Wall time of [`Model::prepare`] spent waiting for the device (the
    /// read of the currents of the step for the sub-steps of `W3XYP3`,
    /// which waits for the kernels queued before it).
    pub host_wait: f64,
}

/// Lower bounds of the wind classes of [`Timers::substep_nodes`] (m/s).
pub const SUBSTEP_U10: [f64; 5] = [0.0, 5.0, 10.0, 15.0, 21.0];

/// Device arrays of the shoreline reflection of an unstructured grid
/// ([`crate::ref1_ug`]): the coastal nodes, their `REFLD(1:2)`, the words of
/// their `IOBPD`, the means of [`crate::ref1_ug::ref1_ug_mean`] and the
/// scalars.
struct Ref1UgDev {
    nc: usize,
    d_cnode: Handle,
    d_crd: Handle,
    d_cmlo: Handle,
    d_cmhi: Handle,
    d_em: Handle,
    d_p: Handle,
}

/// Device arrays of the ring triangles of a grid with direction frames
/// ([`crate::frames`], [`crate::geom::Ring`]) and their buffers.
struct RingDev {
    nr: usize,
    nrn: usize,
    rlanes: usize,
    d_rtri: Handle,
    d_rien: Handle,
    d_rarea: Handle,
    d_rratio: Handle,
    d_rshift: Handle,
    d_rw: Handle,
    d_rcosg: Handle,
    d_rsing: Handle,
    d_rclatis: Handle,
    d_rnodes: Handle,
    d_rstart: Handle,
    d_rslot: Handle,
    d_rcoef: Handle,
    d_rccoef: Handle,
    d_utr: Handle,
    d_dutr: Handle,
}

/// The host side of `BETAMAX(dU/dt)` ([`Config::betadu`]): the record of
/// the wind file before `TW0`, the trends of the wind speed at `TW0` and
/// `TWN` ([`crate::sources::dudt_record`]) and at the nodes in the step, and
/// the tangent of the coefficients of a run along `BETADU<k>`.
struct BduState {
    /// The record before `TW0`: its time and wind speeds.
    prev: Option<(Time, Vec<f32>)>,
    /// The trend at `TW0` (m/s per hour).
    r0: Vec<f64>,
    /// The trend at `TWN`.
    r1: Vec<f64>,
    /// The trend in the step, interpolated as the wind speed.
    udot: Vec<f64>,
    /// Whether a step has computed `udot` (not yet at the start of a run).
    stepped: bool,
    /// The tangent of the coefficients `d_k` (zeros but along `BETADU<k>`).
    dcoef: Vec<f64>,
}

/// The wind speeds of a record of the wind file, as [`Model::wind_coefficients`]
/// computes them.
fn record_speeds(x: &[f32], y: &[f32]) -> Vec<f32> {
    x.iter().zip(y).map(|(a, b)| (a * a + b * b).sqrt()).collect()
}

/// Tangent state of a run with [`Config::tangent`]: the tangent of the
/// spectrum and of its propagated form, the tangent inputs of the source
/// kernel and the tangent outputs.
struct Tangent {
    /// The direction is the wind (`du10`, `du10d` set every step).
    wind: bool,
    d_vad: Handle,
    d_dac: Handle,
    d_dac2: Handle,
    d_dut: Handle,
    d_du10: Handle,
    d_du10d: Handle,
    /// The tangent of the extra `ln BETAMAX` of the node (`BETAMAX(dU/dt)`).
    d_dlnb: Handle,
    d_dpar: Handle,
    d_dtauhf: Handle,
    d_dhs: Handle,
    d_dt02: Handle,
    d_den: Handle,
}

/// Seeds of the tangent direction `name` (`WIND`, or a source parameter of
/// [`crate::sources::par_index`]) for a relative change: the parameter
/// tangents, the tangent of the tail-stress table (`BETAMAX` with the
/// stress tables, from `TABU_TAUHF2` in double precision) and whether the
/// wind is perturbed. The coefficients of `BETAMAX(U)` (`BETAU<k>`) are
/// already logarithms: their tangent is for a change of 1 of `c_k`, and
/// `BETAU` changes all of them at once (with all the hat functions adding
/// up to 1, the same as `BETAMAX`); so are those of `BETAMAX(dU/dt)`
/// (`BETADU<k>`, `BETADU`). With tables in `BETAMAX`
/// ([`crate::sources::P_BT_N`] > 1) the kernel interpolates the derivative
/// of the tables itself.
fn tangent_seeds(name: &str, q: &SrcePar, t: &SrceTables) -> Result<(Vec<f64>, Vec<f64>, bool)> {
    use crate::sources::{par_index, tabu_tauhf2, NPAR, P_BBETA, P_BT_N, P_BU_COEF, P_BU_NK, P_SINTABLE};
    let mut dpar = vec![0.0; NPAR];
    let mut dtab = vec![0.0; t.tauhf.len()];
    let nbk = t.par[P_BU_NK] as usize;
    let nbd = t.par[crate::sources::P_BD_NK] as usize;
    if name == "BETADU" {
        if nbd == 0 {
            bail!("tangent BETADU without BETAMAX(dU/dt) (--betadu)");
        }
        for k in 0..nbd {
            dpar[crate::sources::P_BD_COEF + k] = 1.0;
        }
        eprintln!("tangent: change of 1 of the {nbd} coefficients of ln BETAMAX(dU/dt)");
        return Ok((dpar, dtab, false));
    }
    if name == "BETAU" {
        if nbk == 0 {
            bail!("tangent BETAU without BETAMAX(U) (--betau)");
        }
        for k in 0..nbk {
            dpar[P_BU_COEF + k] = 1.0;
        }
        eprintln!("tangent: change of 1 of the {nbk} coefficients of ln BETAMAX(U)");
        return Ok((dpar, dtab, false));
    }
    if name == "WIND" {
        eprintln!("tangent: relative change of the wind speed");
        return Ok((dpar, dtab, true));
    }
    if name == "INIT" {
        eprintln!("tangent: relative change of the spectra of the restart");
        return Ok((dpar, dtab, false));
    }
    let i = par_index(name)?;
    if i >= crate::sources::P_BD_COEF {
        if i - crate::sources::P_BD_COEF >= nbd {
            bail!("tangent {name}: BETAMAX(dU/dt) has {nbd} knots");
        }
        dpar[i] = 1.0;
        eprintln!("tangent: change of 1 of the coefficient {} of ln BETAMAX(dU/dt) ({})", i - crate::sources::P_BD_COEF, t.par[i]);
        return Ok((dpar, dtab, false));
    }
    if i >= P_BU_COEF {
        if i - P_BU_COEF >= nbk {
            bail!("tangent {name}: BETAMAX(U) has {nbk} knots");
        }
        dpar[i] = 1.0;
        eprintln!("tangent: change of 1 of the coefficient {} of ln BETAMAX(U) ({})", i - P_BU_COEF, t.par[i]);
        return Ok((dpar, dtab, false));
    }
    dpar[i] = t.par[i];
    if i == P_BBETA && t.par[P_SINTABLE] > 0.0 && t.par[P_BT_N] <= 1.0 {
        let st = q.st.tables.as_ref().ok_or_else(|| anyhow!("no stress tables"))?;
        let t0 = std::time::Instant::now();
        let (_, d1, _, d2) = tabu_tauhf2(&q.st, st, q.st.sig[q.st.nk], q.st.bbeta);
        let d = if q.st.ttauwshelter > 0.0 { d2 } else { d1 };
        if d.len() != dtab.len() {
            bail!("tail-stress table of {} values against {}", d.len(), dtab.len());
        }
        dtab = d.iter().map(|x| x * q.st.bbeta).collect();
        eprintln!("tangent: d TAUHF / d BETAMAX in {:.1} s", t0.elapsed().as_secs_f64());
    }
    eprintln!("tangent: relative change of {name} ({})", t.par[i]);
    Ok((dpar, dtab, false))
}

/// The probes of one step ([`Model::step_probed`]): per part of the step,
/// its name, the spectra of the probed nodes and their tangents; and the
/// one-step checks of the source tangent ([`Model::check_srce_step`]).
pub type StepProbe = (Vec<(&'static str, Vec<f64>, Option<Vec<f64>>)>, Option<Vec<[Vec<f64>; 6]>>);

/// The propagation-only model on the GPU: grid, spectral grid, forcing
/// readers and device state.
pub struct Model<F: Real> {
    /// CubeCL client of the device.
    pub client: Client,
    /// Number of nodes.
    pub np: usize,
    /// Number of triangles.
    pub ne: usize,
    /// Number of frequencies.
    pub nk: usize,
    /// Number of directions.
    pub nth: usize,
    /// Spectral grid.
    pub sp: Spec,
    /// Run configuration.
    pub cfg: Config,
    /// Model time (end of the last step).
    pub time: Time,
    /// Step counter `ITSTEP`.
    pub itstep: u64,
    /// Minimum depth `DMIN` (m).
    pub dmin: f32,
    /// Time spent in each part of the steps.
    pub timers: Timers,
    /// Synchronise the device after each part, so that the timers are exact.
    pub profile: bool,
    /// `ITER(ik, ith)` of the current step, copied from the device.
    pub iter_host: Vec<u32>,
    // host copies
    /// Latitude of the nodes (degrees).
    pub lat: Vec<f32>,
    zb: Vec<f32>,
    /// Water depth `DW` (m): bathymetric depth plus water level.
    pub dw: Vec<f32>,
    /// Water level `WLV` (m).
    pub wlv: Vec<f32>,
    /// `MAPSTA` per node.
    pub mapsta: Vec<i32>,
    /// `MAPST2` per node.
    pub mapst2: Vec<i32>,
    iobp: Vec<u8>,
    iobpd: Vec<u64>,
    iobpa: Vec<u8>,
    deep: Vec<bool>,
    /// `WN`, `CG` `[ik][node]` for `ik = 0 .. NK+1`; with the device level
    /// update (default) they stay those of the restart, the device holds the
    /// current ones.
    pub wn: Vec<f32>,
    /// See [`Model::wn`].
    pub cg: Vec<f32>,
    // forcing
    cur: Option<Fields>,
    tc0: Option<Time>,
    tcn: Option<Time>,
    c0: (Vec<f32>, Vec<f32>),
    cn: (Vec<f32>, Vec<f32>),
    lev: Option<Fields>,
    tlev: Time,
    ice: Option<Fields>,
    tice: Time,
    wnd: Option<Fields>,
    tw0: Option<Time>,
    twn: Option<Time>,
    w0: (Vec<f32>, Vec<f32>),
    wnx: (Vec<f32>, Vec<f32>),
    /// Ice concentration per node (`ICE`).
    pub ice_c: Vec<f32>,
    src: Option<SourceKernel<F>>,
    /// The ice and reflection step after the sources, when asked for.
    iceref: Option<crate::srce_ice::IceRefState<F>>,
    /// The CUDA C value kernel of the source terms with
    /// [`Config::srce_cuda`] (built at the first step that needs it).
    #[cfg(all(feature = "cubecl", feature = "cuda-c"))]
    srce_cu: Option<crate::cuda_adj::SrceCuda>,
    /// Length of the tail-stress table of the source kernel.
    src_ntab: usize,
    /// The tables of the source kernel on the host (for the diagnostic
    /// kernels of [`Model::check_srce_step`]).
    src_tables: Option<SrceTables>,
    nest: Option<NestFile>,
    /// `VERINI`, `GNAME` and `TRHO`, `TIC1`, `TIC5` of the restart the run
    /// started from, for [`Model::restart_state`].
    rst_meta: (String, String, [Time; 3]),
    tbpi0: Option<Time>,
    tbpin: Option<Time>,
    abpin: Vec<Vec<f32>>,
    bbpin: Vec<f32>,
    bbpi0: Vec<f32>,
    /// Boundary point -> node, and its RDBPI/IPBPI.
    pub bnode: Vec<u32>,
    ipbpi: Vec<i32>,
    rdbpi: Vec<f32>,
    /// Number of open-boundary points.
    pub nbnd: usize,
    // device: static
    d_ine: Handle,
    d_ien: Handle,
    d_tria: Handle,
    d_start: Handle,
    d_slot: Handle,
    /// Ring triangles of a grid with direction frames.
    rg: Option<RingDev>,
    /// Shoreline reflection of an unstructured grid (`Config::ref1_ug`).
    rug: Option<Ref1UgDev>,
    /// Ring index of each node (`u32::MAX` outside the ring, all without frames).
    d_ridx: Handle,
    /// Ring parts of the node update ([`prop::ring_node_x4`]) of the values
    /// and of the tangents (`nth` values without frames).
    d_strg: Handle,
    d_dstrg: Handle,
    /// Ring parts of the gradients ([`prop::ring_gradient`]).
    d_rgrad: Handle,
    /// Lanes per row of `d_partial`: `cfg.lanes` plus those of the ring nodes.
    pstride: usize,
    d_si: Handle,
    d_si_inv: Handle,
    d_clats: Handle,
    d_clatis: Handle,
    d_cthg0: Handle,
    d_ecos: Handle,
    d_esin: Handle,
    d_es2: Handle,
    d_ec2: Handle,
    d_esc: Handle,
    d_sig: Handle,
    d_dsip: Handle,
    d_dden: Handle,
    d_bidx: Handle,
    d_bnode: Handle,
    // device: hourly
    d_dw: Handle,
    d_wn: Handle,
    d_cg: Handle,
    d_gx: Handle,
    d_gy: Handle,
    d_coef: Handle,
    d_nflag: Handle,
    d_mlo: Handle,
    d_mhi: Handle,
    /// Depth gradient `dd/dx` per node on the device (`UG_GRADIENTS`).
    pub d_dddx: Handle,
    /// Depth gradient `dd/dy` per node on the device.
    pub d_dddy: Handle,
    d_bb0: Handle,
    d_bbn: Handle,
    // device: per step
    d_ca0: Handle,
    d_cai: Handle,
    d_cd0: Handle,
    d_cdi: Handle,
    /// Eastward current per node on the device (m/s).
    pub d_cx: Handle,
    /// Northward current per node on the device (m/s).
    pub d_cy: Handle,
    d_ux: Handle,
    d_uy: Handle,
    /// Current gradient `du/dx` per node on the device.
    pub d_dcxdx: Handle,
    /// Current gradient `du/dy` per node on the device.
    pub d_dcxdy: Handle,
    /// Current gradient `dv/dx` per node on the device.
    pub d_dcydx: Handle,
    /// Current gradient `dv/dy` per node on the device.
    pub d_dcydy: Handle,
    d_ccoef: Handle,
    d_partial: Handle,
    d_iter: Handle,
    d_dtk: Handle,
    // state
    /// Action spectra `VA` on the device, `[(ik np + i) nth + ith]`.
    pub d_va: Handle,
    d_ac: Handle,
    d_ac2: Handle,
    d_ut: Handle,
    d_hs: Handle,
    d_t02: Handle,
    d_en: Handle,
    // device: wind, ice and source outputs
    d_ua0: Handle,
    d_uai: Handle,
    d_ud0: Handle,
    d_udi: Handle,
    /// Wind speed relative to the current per node on the device (`U10`, m/s).
    pub d_u10: Handle,
    /// Direction of that wind (`U10D`, rad, towards).
    pub d_u10d: Handle,
    d_ice: Handle,
    d_d50: Handle,
    d_psic: Handle,
    /// The extra `ln BETAMAX` of the node in the step (`BETAMAX(dU/dt)`;
    /// zeros without it).
    d_lnb: Handle,
    /// The trend of the wind speed of `BETAMAX(dU/dt)` on the host.
    bdu: Option<BduState>,
    /// u* of the last source call per node on the device.
    pub d_ust: Handle,
    /// Mean dynamic step of the last source call per node on the device.
    pub d_dtdyn: Handle,
    tl: Option<Tangent>,
    /// The UQ scheme of a structured grid ([`Model::new_uq`]): the
    /// geographic propagation of `W3XYP3` and the gradients of `W3DZXY` in
    /// place of the triangle kernels, and the global steps of `W3WAVE`.
    uq: Option<crate::prop_uq::UqState<F>>,
    /// The tangents of the boundary spectra `BBPI0 / CG`, `BBPIN / CG` of
    /// the coupled grids ([`Model::uq_push_boundary`]).
    tl_bb: Option<(Handle, Handle)>,
    /// With the UQ scheme, the latest end of the next global steps (the
    /// sync time of `ww3_multi`); `None`: no limit.
    pub step_end: Option<Time>,
    /// On an unstructured grid with [`Config::dtmax_steps`], the global
    /// steps of `W3WAVE`.
    ug_steps: Option<crate::uqgrid::W3Steps>,
    /// A weight per node of the tangent `WIND` ([`Model::set_wind_mask`]).
    wind_mask: Option<Vec<f64>>,
    _f: PhantomData<F>,
}

fn bf(h: &Handle, n: usize) -> BufferArg {
    unsafe { BufferArg::from_raw_parts(h.clone(), crate::prop::len32(n)) }
}

/// As [`bf`] for a kernel that takes the width of its indices from
/// [`address`].
fn bfl(h: &Handle, n: usize) -> BufferArg {
    unsafe { BufferArg::from_raw_parts(h.clone(), n) }
}

fn sca<F: Real>(x: f32) -> F {
    <F as crate::backend::Scalar>::of_f64(x as f64)
}

impl<F: Real> Model<F> {
    /// Read the restart and open the forcing files, copy the grid to the
    /// device and set the state at the restart time.
    pub fn new(client: Client, grid: &Grid, geo: &Geometry, inp: &Inputs, cfg: Config) -> Result<Model<F>> {
        Model::build(client, grid, geo, inp, cfg, None)
    }

    /// [`Model::new`] on a structured grid with the UQ scheme of WW3
    /// (switches `PR3` + `UQ`, [`crate::prop_uq`]): `grid` holds the sea
    /// points of the structured grid in WW3's order (a grid directory of
    /// [`crate::uqgrid`], no triangles) and the restart one spectrum per sea
    /// point. As in `W3INIT` on structured grids, the wavenumbers and group
    /// velocities are those of `WAVNU1` at `max(DMIN, DW)`
    /// ([`crate::pro3::DispTable`]); `W3KTP3` takes the gradients of
    /// `W3DZXY`; `W3XYP3` propagates every component with the sub-steps,
    /// averaging and transparencies of the grid; and the global steps follow
    /// `W3WAVE`: each call (from the time to the next hour or the next time
    /// of a forcing field) in `1 + INT(DTTST / DTMAX - 0.001)` equal steps,
    /// `DTMAX`, `DTKTH` of the grid's `ww3_grid.nml` and `CFLTM` of its
    /// namelists replacing [`Config::dtg`], [`Config::dtkth`] and
    /// [`Config::ctmax`] (`Config::dtg` then holds the step being made). The
    /// boundary spectra of `--nest` (at the points of `MAPSTA = 2`) enter at
    /// the end of each sub-step of `W3XYP3`, not at the start of the step;
    /// without them those points keep their values. The level updates
    /// (`W3ULEV`, on the host, [`Config::host_level`]) take the wavenumbers
    /// of `WAVNU1` and WW3's deep-water test `KDCHCK = WN(1) min(DW_old, DW)
    /// >= 4` instead of `WAVNU3` and the bathymetric test of the triangle
    /// path. The ice fields mask no point (`W3UICE` without the `IC0`
    /// switch, as in the IRI build). A restart in WW3's layout with
    /// [`Config::restart_struct`]. The wind takes the bias correction of
    /// the `WCOR` switch with `WCOR1`, `WCOR2` of the namelists of the grid
    /// directory ([`Config::wcor`], unless already set).
    pub fn new_uq(client: Client, grid: &Grid, setup: &crate::uqgrid::UqSetup, inp: &Inputs, mut cfg: Config) -> Result<Model<F>> {
        cfg.host_level = true;
        anyhow::ensure!(setup.dtmax > 0.0 && setup.dtkth > 0.0, "DTMAX {} and DTKTH {} of the grid", setup.dtmax, setup.dtkth);
        cfg.dtg = setup.dtmax as f32;
        cfg.dtkth = setup.dtkth as f32;
        if cfg.wcor.is_none() {
            cfg.wcor = Some((setup.wcor.0 as f32, setup.wcor.1 as f32));
        }
        cfg.ctmax = setup.cfltm as f32;
        let geo = Geometry::without_triangles(grid);
        Model::build(client, grid, &geo, inp, cfg, Some(setup))
    }

    fn build(client: Client, grid: &Grid, geo: &Geometry, inp: &Inputs, cfg: Config, uq: Option<&crate::uqgrid::UqSetup>) -> Result<Model<F>> {
        let (np, ne, nk, nth) = (geo.np, geo.ne, geo.nk, geo.nth);
        let nspec = nk * nth;
        let s = &grid.spec;
        anyhow::ensure!(nk >= 3, "the W3KTP3 kernels need NK >= 3");
        let sp = Spec::new(nk, nth, s.freq1 as f32, s.xfr as f32, s.thoff as f32);
        let dmin = s.dmin as f32;
        // `calm`: start from calm conditions, as WW3 does without a restart file
        let mut rs = if inp.restart.as_os_str() == "calm" {
            Restart::calm(np, nspec)
        } else if let (Some(setup), true) = (uq, cfg.restart_struct) {
            // WW3's restart of the structured grid
            let sg = &setup.sg;
            let sea: Vec<u32> = (0..sg.nx * sg.ny).filter(|&i| sg.is_sea(i)).map(|i| i as u32).collect();
            Restart::read_struct(&inp.restart, sg.nx, sg.ny, &sea)?
        } else {
            Restart::read(&inp.restart)?
        };
        if rs.nsea != np || rs.nspec != nspec {
            bail!("restart NSEA {} NSPEC {} against grid {} nodes, {} components", rs.nsea, rs.nspec, np, nspec);
        }
        // MAPSTA of the grid (ww3_grid, unstructured): 2 on the open
        // boundary, 1 elsewhere
        let grid_mapsta: Vec<i32> = (0..np).map(|i| if geo.iobp[i] == 2 { 2 } else { 1 }).collect();
        if rs.cold {
            // ww3_strt, or calm conditions: spectra only, no time, levels,
            // ice or masks. W3IORS leaves TLEV(1) = TICE(1) = -1 (not read),
            // so that the first step of W3WAVE applies the first level and
            // ice fields whatever their time (action 'I')
            let t = inp.start.ok_or_else(|| anyhow!("{}: COLD restart without time, give --start", inp.restart.display()))?;
            rs.time = t;
            rs.tlev = Time(-1, 0);
            rs.tice = Time(-1, 0);
            rs.mapsta = grid_mapsta.clone();
        } else if let Some(t) = inp.start {
            if t != rs.time {
                bail!("--start {t} differs from the restart time {}", rs.time);
            }
        }
        eprintln!(
            "restart {}: time {}, TLEV {}, TICE {}, ice nodes {}, MAPSTA<0 {}, MAPSTA unlike the grid's away from ice and dry nodes {}",
            inp.restart.display(),
            rs.time,
            rs.tlev,
            rs.tice,
            rs.mapst2.iter().filter(|&&m| m & 1 == 1).count(),
            rs.mapsta.iter().filter(|&&m| m < 0).count(),
            (0..np).filter(|&i| rs.mapst2[i] == 0 && rs.mapsta[i] != grid_mapsta[i]).count()
        );
        let lat: Vec<f32> = grid.lat.iter().map(|&v| v as f32).collect();
        let zb: Vec<f32> = grid.depth.iter().map(|&d| -(d as f32)).collect();
        let wlv = rs.wlv.clone();
        let dw: Vec<f32> = (0..np).map(|i| (wlv[i] - zb[i]).max(0.0)).collect();
        let mut wn = vec![0f32; (nk + 2) * np];
        let mut cg = vec![0f32; (nk + 2) * np];
        let mut deep = vec![false; np];
        if uq.is_some() {
            // W3INIT on structured grids: WAVNU1 at max(DMIN, DW)
            let tab = crate::pro3::DispTable::new();
            for i in 0..np {
                let depth = dmin.max(dw[i]);
                for ik in 0..nk + 2 {
                    let (k, c) = tab.wavnu1(sp.sig[ik], depth);
                    wn[ik * np + i] = k;
                    cg[ik * np + i] = c;
                }
            }
        } else {
            let mut wnc = vec![0f32; nk + 2];
            let mut cgc = vec![0f32; nk + 2];
            for i in 0..np {
                deep[i] = node_wavenumbers(&sp, dw[i], zb[i], dmin, &mut wnc, &mut cgc);
                for ik in 0..nk + 2 {
                    wn[ik * np + i] = wnc[ik];
                    cg[ik * np + i] = cgc[ik];
                }
            }
        }
        // spectra: restart VA(isp, isea), isp = ith + ik nth -> va[(ik np + i) nth + ith]
        let mut va = vec![0f32; nspec * np];
        va.par_chunks_mut(np * nth).enumerate().for_each(|(ik, blk)| {
            for i in 0..np {
                let src = &rs.va[i * nspec + ik * nth..i * nspec + (ik + 1) * nth];
                blk[i * nth..(i + 1) * nth].copy_from_slice(src);
            }
        });
        // the spectra of the restart are now in `va`: free them (NSPEC x
        // NSEA values, 15.6 GB in single precision on 3 M nodes)
        rs.va = Vec::new();
        let fb = std::mem::size_of::<F>();
        let upf = |v: &[f32]| {
            let w: Vec<F> = v.iter().map(|&x| sca::<F>(x)).collect();
            upload(&client, F::as_bytes(&w))
        };
        let upd = |v: &[f64]| {
            let w: Vec<F> = v.iter().map(|&x| <F as crate::backend::Scalar>::of_f64(x)).collect();
            upload(&client, F::as_bytes(&w))
        };
        let upu = |v: &[u32]| client.create_from_slice(u32::as_bytes(v));
        // the large work buffers of the propagation as dedicated allocations:
        // the pools reserved 14.1 GB beyond them on 3 M nodes in f64
        let emp = |b: usize| empty_buffer(&client, b);
        // a device buffer of `n` zeros, without a host array of its size
        let zeros_dev = |n: usize| -> Handle {
            let h = empty_buffer(&client, n.max(1) * fb);
            let units = n.div_ceil(nth.max(1));
            let b = cfg.block as u32;
            unsafe {
                prop::fill_zero::launch_unchecked::<F>(
                    &client,
                    CubeCount::Static((units as u32).div_ceil(b).max(1), 1, 1),
                    CubeDim::new_1d(b),
                    address(n.max(1)),
                    bfl(&h, n.max(1)),
                    n,
                    nth.max(1),
                );
            }
            h
        };
        // the ring triangles of a grid with direction frames; the kernels
        // take the main fan (without them) in d_start, d_slot
        let rg = geo.ring.as_ref().map(|r| {
            let (nr, nrn) = (r.tris.len(), r.nodes.len());
            RingDev {
                nr,
                nrn,
                rlanes: nrn.clamp(1, 64),
                d_rtri: upu(&r.tris),
                d_rien: upd(&r.ien),
                d_rarea: upd(&r.area),
                d_rratio: upd(&r.ratio),
                d_rshift: upu(&r.shift),
                d_rw: upd(&r.w),
                d_rcosg: upd(&r.cosg),
                d_rsing: upd(&r.sing),
                d_rclatis: upd(&r.clatis),
                d_rnodes: upu(&r.nodes),
                d_rstart: upu(&r.start),
                d_rslot: upu(&r.slot),
                d_rcoef: client.empty(nk * 3 * nr * 12 * fb),
                d_rccoef: upf(&vec![0.0; 3 * nr * 6]),
                d_utr: client.empty(3 * nr * nth * fb),
                d_dutr: upf(&vec![0.0; 3 * nr * nth]),
            }
        });
        // the coastal nodes of the shoreline reflection (REF1 of unstructured
        // grids): IOBP = 0 and wet, REFLD from their IOBPD (SET_UG_IOBP)
        let rug = match cfg.ref1_ug.as_ref() {
            Some(rp) if rp.refpars[0] > 0.0 && ne > 0 => {
                let coast: Vec<usize> = (0..np).filter(|&i| geo.iobp[i] == 0 && geo.iobdp[i] == 1).collect();
                let mut crd = Vec::with_capacity(2 * coast.len());
                for &i in &coast {
                    let r = crate::ref1::ug_shoreline(rp, geo.iobpd[i]);
                    crd.push(r[0] as u32);
                    crd.push(r[1] as u32);
                }
                let nrs = rp.refpars[7].round() as i32;
                let fac3 = 2.0 / rp.ecos.iter().map(|c| c.abs().powi(nrs)).sum::<f64>();
                let p = [rp.refpars[0], 0.0, rp.refpars[5], rp.refpars[7].round(), rp.refpars[8], rp.refpars[9], fac3];
                let p = {
                    let mut q = [0.0f64; crate::ref1_ug::NP];
                    q.copy_from_slice(&p);
                    q[crate::ref1_ug::P_SLOPE] = rp.refpars[6];
                    q
                };
                let nc = coast.len();
                eprintln!(
                    "REF1 on the unstructured grid: {nc} coastal nodes, REFCOAST {}, REFFREQ {}, REFSLOPE {}, REFRMAX {}, REFCOSP_STRAIGHT {}",
                    rp.refpars[0], rp.refpars[5], rp.refpars[6], rp.refpars[8], rp.refpars[7]
                );
                Some(Ref1UgDev {
                    nc,
                    d_cnode: upu(&coast.iter().map(|&i| i as u32).collect::<Vec<u32>>()),
                    d_crd: upu(&crd),
                    d_cmlo: upu(&coast.iter().map(|&i| geo.iobpd[i] as u32).collect::<Vec<u32>>()),
                    d_cmhi: upu(&coast.iter().map(|&i| (geo.iobpd[i] >> 32) as u32).collect::<Vec<u32>>()),
                    d_em: upf(&vec![0.0; 4 * nc.max(1)]),
                    d_p: upd(&p),
                })
            }
            _ => None,
        };
        let ridx: Vec<u32> = geo.ring.as_ref().map_or(vec![u32::MAX; np], |r| r.idx.clone());
        let nrn1 = geo.ring.as_ref().map_or(1, |r| r.nodes.len().max(1));
        let pstride = cfg.lanes + rg.as_ref().map_or(0, |r| r.rlanes);
        let mut slot_main = geo.slot_main.clone();
        slot_main.resize(3 * ne, 0);
        // the spectra of the restart, times `init_factor` in double precision
        let initf = cfg.init_factor;
        let upva = |v: &[f32]| upload_chunked::<F>(&client, v.len(), |i| <F as crate::backend::Scalar>::of_f64(v[i] as f64 * initf));
        let clats: Vec<f32> = lat.iter().map(|&y| (DERA * y).cos()).collect();
        let clatis: Vec<f32> = clats.iter().map(|c| 1.0 / c).collect();
        let cthg0: Vec<f32> = lat.iter().map(|&y| -(DERA * y).tan() / RADIUS).collect();
        let si_inv: Vec<f64> = geo.si.iter().map(|s| 1.0 / s).collect();
        // boundary points
        let (mut nest, mut bnode, mut ipbpi, mut rdbpi) = (None, vec![], vec![], vec![]);
        if let Some(p) = &inp.nest {
            let nf = NestFile::open(p)?;
            if nf.nk != nk || nf.nth != nth {
                bail!("nest file spectra {}x{} against {}x{}", nf.nk, nf.nth, nk, nth);
            }
            let obc: Vec<usize> = (0..np).filter(|&i| geo.iobp[i] == 2).collect();
            for b in 0..nf.nbi {
                let (x, y) = (nf.xbpi[b] as f64, nf.ybpi[b] as f64);
                let (best, d2) = obc
                    .iter()
                    .map(|&i| (i, (grid.lon[i] - x).powi(2) + (grid.lat[i] - y).powi(2)))
                    .fold((usize::MAX, f64::MAX), |a, c| if c.1 < a.1 { c } else { a });
                if d2 > 1e-6 {
                    bail!("boundary point {b} ({x}, {y}) is {:.4} deg from the nearest open-boundary node", d2.sqrt());
                }
                bnode.push(best as u32);
            }
            ipbpi = nf.ipbpi.clone();
            rdbpi = nf.rdbpi.clone();
            eprintln!("nest {}: {} boundary points, {} open-boundary nodes", p.display(), nf.nbi, obc.len());
            nest = Some(nf);
        }
        let nbnd = bnode.len();
        let mut bidx = vec![u32::MAX; np];
        for (b, &i) in bnode.iter().enumerate() {
            bidx[i as usize] = b as u32;
        }
        let nb1 = nbnd.max(1);
        let src = match &inp.sources {
            Some(p) => {
                let par = Params::read(p)?;
                let mut q = SrcePar::new(&par)?;
                if let Some(b) = cfg.betamax {
                    // the stress tables of INSIN4 for this BETAMAX, computed here in double precision
                    let t0 = std::time::Instant::now();
                    let b0 = q.st.bbeta;
                    q.st.bbeta = b;
                    crate::sources::rebuild_stress_tables(&mut q.st)?;
                    eprintln!("sources: BETAMAX {b0} -> {b}, stress tables in {:.1} s", t0.elapsed().as_secs_f64());
                }
                if q.st.nk != nk || q.st.nth != nth {
                    bail!("source parameters for {}x{} spectra against {nk}x{nth}", q.st.nk, q.st.nth);
                }
                let (d50, psic) = sediment(&par)?;
                if d50.len() != np || psic.len() != np {
                    bail!("SED_D50 and SED_PSIC for {} and {} sea points against {np}", d50.len(), psic.len());
                }
                let mut t = SrceTables::new(&q)?;
                for (name, f) in &cfg.scale_par {
                    let i = crate::sources::par_index(name)?;
                    if name == "BETAMAX" && t.par[crate::sources::P_SINTABLE] > 0.0 {
                        bail!("BETAMAX enters the stress tables: perturb it through the parameter file of a perturbed mod_def.ww3");
                    }
                    eprintln!("sources: {name} {} -> {}", t.par[i], t.par[i] * f);
                    t.par[i] *= f;
                }
                if let Some(bu) = &cfg.betau {
                    crate::sources::betau_tables(&q, &mut t, bu)?;
                }
                if let Some(bd) = &cfg.betadu {
                    crate::sources::betadu_tables(&q, &mut t, bd, cfg.betau.as_ref())?;
                }
                if cfg.tl_nlcut != 0.0 {
                    let (w, c) = if cfg.tl_nlcut > 0.0 { ("DTG D_nl", cfg.tl_nlcut) } else { ("DTG |D_nl|", -cfg.tl_nlcut) };
                    let at = if cfg.tl_nlnode { "in every bin of a node where one bin has" } else { "where" };
                    eprintln!("sources: tangent of the DIA left out {at} {w} > {c}");
                    t.par[crate::sources::P_TLNLCUT] = cfg.tl_nlcut;
                    t.par[crate::sources::P_TLNLNODE] = if cfg.tl_nlnode { 1.0 } else { 0.0 };
                }
                // diagnostic: the tangent contributions of the masks of
                // P_TLFREEZE left out (HWW3_TLFREEZE, see srce_tl)
                if let Some(m) = std::env::var("HWW3_TLFREEZE").ok().and_then(|v| v.parse::<f64>().ok()) {
                    eprintln!("sources: tangent contributions of the mask {m} of P_TLFREEZE left out (diagnostic)");
                    t.par[crate::sources::P_TLFREEZE] = m;
                }
                eprintln!("sources: {} (BETAMAX {}, {} units per cube)", p.display(), q.st.bbeta, cfg.units);
                let seeds = match &cfg.tangent {
                    Some(name) => Some(tangent_seeds(name, &q, &t)?),
                    None => None,
                };
                let ntab = t.tauhf.len();
                let mut k = SourceKernel::<F>::new(&client, &t, cfg.units);
                k.parred = cfg.par_red;
                if cfg.par_red {
                    eprintln!("sources: parallel reductions in the value kernel (round-off; --par-red)");
                }
                k.unit_dn = cfg.dia_unit_dn;
                k.gqm_alg = cfg.gqm_alg;
                if cfg.dia_unit_dn {
                    eprintln!("sources: diagonal of the DIA kept by each unit of the value kernel (round-off; --dia-unit-dn)");
                }
                Some((k, d50, psic, seeds, ntab, t))
            }
            None => None,
        };
        let iceref = match (&inp.ice_ref, &src) {
            (Some(ir), Some(_)) => {
                eprintln!(
                    "ice and reflection after the sources: ice terms {}, reflection {}",
                    ir.ice.is_some(),
                    ir.refl.is_some()
                );
                Some(crate::srce_ice::IceRefState::<F>::new(&client, ir, np, cfg.units)?)
            }
            (Some(_), None) => bail!("the ice and reflection step needs the source terms (--sources)"),
            _ => None,
        };
        let (src, d_d50, d_psic, seeds, src_ntab, src_tables) = match src {
            Some((k, d, s, sd, nt, t)) => (Some(k), upf(&d), upf(&s), sd, nt, Some(t)),
            None => (None, upf(&[0.0]), upf(&[0.0]), None, 1, None),
        };
        let seeds = match (seeds, cfg.tangent.as_deref()) {
            (None, Some("INIT")) => Some((vec![0.0; crate::sources::NPAR], vec![0.0], false)),
            (None, Some(_)) => bail!("a tangent run with respect to the wind or a source parameter needs the source terms (--sources)"),
            (s, _) => s,
        };
        let init = cfg.tangent.as_deref() == Some("INIT");
        let tl_dcoef = match (&seeds, &cfg.betadu) {
            (Some((dpar, _, _)), Some(b)) => Some(dpar[crate::sources::P_BD_COEF..crate::sources::P_BD_COEF + b.knots.len()].to_vec()),
            _ => None,
        };
        let tl = seeds.map(|(dpar, dtab, wind)| Tangent {
            wind,
            // INIT: the tangent starts as the spectra themselves
            d_vad: if init { upva(&va) } else { zeros_dev(nspec * np) },
            d_dac: upf(&vec![0.0; np * nth]),
            d_dac2: upf(&vec![0.0; np * nth]),
            d_dut: upf(&vec![0.0; ne.max(1) * nth]),
            d_du10: upf(&vec![0.0; np]),
            d_du10d: upf(&vec![0.0; np]),
            d_dlnb: upf(&vec![0.0; np]),
            d_dpar: upd(&dpar),
            d_dtauhf: upd(&dtab),
            d_dhs: upf(&vec![0.0; np]),
            d_dt02: upf(&vec![0.0; np]),
            d_den: upf(&vec![0.0; np]),
        });
        let mut m = Model {
            np,
            ne,
            nk,
            nth,
            cfg: cfg.clone(),
            time: rs.time,
            itstep: cfg.itstep0,
            dmin,
            timers: Timers::default(),
            profile: false,
            iter_host: vec![1; nspec],
            lat,
            zb,
            dw: dw.clone(),
            wlv,
            mapsta: rs.mapsta.clone(),
            mapst2: rs.mapst2.clone(),
            iobp: geo.iobp.clone(),
            iobpd: geo.iobpd.clone(),
            iobpa: geo.iobpa.clone(),
            deep,
            wn: wn.clone(),
            cg: cg.clone(),
            cur: None,
            tc0: None,
            tcn: None,
            c0: (vec![0.0; np], vec![0.0; np]),
            cn: (vec![0.0; np], vec![0.0; np]),
            lev: None,
            tlev: rs.tlev,
            ice: None,
            tice: rs.tice,
            wnd: None,
            tw0: None,
            twn: None,
            w0: (vec![0.0; np], vec![0.0; np]),
            wnx: (vec![0.0; np], vec![0.0; np]),
            ice_c: rs.ice.clone(),
            src,
            iceref,
            #[cfg(all(feature = "cubecl", feature = "cuda-c"))]
            srce_cu: None,
            src_ntab,
            src_tables,
            nest,
            rst_meta: (rs.version.clone(), rs.gname.clone(), rs.tother),
            tbpi0: None,
            tbpin: None,
            abpin: vec![],
            bbpin: vec![0.0; nb1 * nspec],
            bbpi0: vec![0.0; nb1 * nspec],
            bnode: bnode.clone(),
            ipbpi,
            rdbpi,
            nbnd,
            // (one dummy value without triangles)
            d_ine: if ne > 0 { upu(&geo.ine) } else { upu(&[0]) },
            d_ien: if ne > 0 { upd(&geo.ien) } else { upd(&[0.0]) },
            d_tria: if ne > 0 { upd(&geo.tria) } else { upd(&[0.0]) },
            d_start: upu(&geo.start_main),
            d_slot: if ne > 0 { upu(&slot_main) } else { upu(&[0]) },
            rg,
            rug,
            d_ridx: upu(&ridx),
            d_strg: upf(&vec![0.0; nrn1 * nth]),
            d_dstrg: upf(&vec![0.0; nrn1 * nth]),
            d_rgrad: upf(&vec![0.0; 3 * nrn1]),
            pstride,
            d_si: upd(&geo.si),
            d_si_inv: upd(&si_inv),
            d_clats: upf(&clats),
            d_clatis: upf(&clatis),
            d_cthg0: upf(&cthg0),
            d_ecos: upf(&sp.ecos),
            d_esin: upf(&sp.esin),
            d_es2: upf(&sp.es2),
            d_ec2: upf(&sp.ec2),
            d_esc: upf(&sp.esc),
            d_sig: upf(&sp.sig),
            d_dsip: upf(&sp.dsip),
            d_dden: upf(&sp.dden),
            d_bidx: upu(&bidx),
            d_bnode: upu(if nbnd > 0 { &bnode } else { &[0u32] }),
            d_dw: upf(&dw),
            d_wn: upf(&wn),
            d_cg: upf(&cg),
            d_gx: emp(nk * np * fb),
            d_gy: emp(nk * np * fb),
            // the coefficients of one frequency, computed before each use
            // (Model::coef_for)
            d_coef: emp(ne.max(1) * 12 * fb),
            d_nflag: client.empty(np * 4),
            d_mlo: client.empty(np * 4),
            d_mhi: client.empty(np * 4),
            d_dddx: client.empty(np * fb),
            d_dddy: client.empty(np * fb),
            d_bb0: upf(&vec![0.0; nb1 * nspec]),
            d_bbn: upf(&vec![0.0; nb1 * nspec]),
            d_ca0: upf(&vec![0.0; np]),
            d_cai: upf(&vec![0.0; np]),
            d_cd0: upf(&vec![0.0; np]),
            d_cdi: upf(&vec![0.0; np]),
            d_cx: upf(&vec![0.0; np]),
            d_cy: upf(&vec![0.0; np]),
            d_ux: upf(&vec![0.0; np]),
            d_uy: upf(&vec![0.0; np]),
            d_dcxdx: upf(&vec![0.0; np]),
            d_dcxdy: upf(&vec![0.0; np]),
            d_dcydx: upf(&vec![0.0; np]),
            d_dcydy: upf(&vec![0.0; np]),
            d_ccoef: upf(&vec![0.0; ne.max(1) * 6]),
            d_partial: client.empty(nspec * pstride * fb),
            d_iter: upu(&vec![1u32; nspec]),
            d_dtk: upf(&vec![cfg.dtg; nspec]),
            d_va: upva(&va),
            d_ac: emp(np * nth * fb),
            d_ac2: emp(np * nth * fb),
            d_ut: emp(ne.max(1) * nth * fb),
            d_hs: client.empty(np * fb),
            d_t02: client.empty(np * fb),
            d_en: client.empty(np * fb),
            d_ua0: upf(&vec![0.0; np]),
            d_uai: upf(&vec![0.0; np]),
            d_ud0: upf(&vec![0.0; np]),
            d_udi: upf(&vec![0.0; np]),
            d_u10: upf(&vec![0.0; np]),
            d_u10d: upf(&vec![0.0; np]),
            d_ice: upf(&rs.ice),
            d_d50,
            d_psic,
            d_lnb: upf(&vec![0.0; np]),
            bdu: cfg.betadu.as_ref().map(|b| BduState {
                prev: None,
                r0: vec![0.0; np],
                r1: vec![0.0; np],
                udot: vec![0.0; np],
                stepped: false,
                dcoef: tl_dcoef.clone().unwrap_or_else(|| vec![0.0; b.knots.len()]),
            }),
            d_ust: upf(&vec![0.0; np]),
            d_dtdyn: upf(&vec![0.0; np]),
            tl,
            uq: None,
            tl_bb: None,
            step_end: None,
            wind_mask: None,
            ug_steps: match (uq, cfg.dtmax_steps) {
                (None, Some(d)) => {
                    let mut w = crate::uqgrid::W3Steps::new(d);
                    w.multi = cfg.steps_multi;
                    Some(w)
                }
                _ => None,
            },
            sp,
            client,
            _f: PhantomData,
        };
        drop(va);
        if let Some(setup) = uq {
            let st = crate::prop_uq::UqState::<F>::new(&m.client, setup, &m.mapsta, &m.ice_c, m.tl.is_some())?;
            let c = st.tables.nx * st.tables.ny;
            eprintln!(
                "UQ scheme: {} ({} x {}, {} sea points, closed {}), NCENT {}, MAPTRN {} points, DTMAX {} s, DTKTH {} s, CFLTM {}, WDTHCG {} WDTHTH {}, FLAGTR {}, work buffers {:.2} GB",
                setup.sg.name,
                st.tables.nx,
                st.tables.ny,
                st.tables.nsea,
                st.tables.closed,
                st.pg.ncent(),
                st.tables.gfl.iter().filter(|&&f| f & crate::uqgrid::GF_TRN != 0).count(),
                setup.dtmax,
                setup.dtkth,
                setup.cfltm,
                setup.params.wdthcg,
                setup.params.wdthth,
                setup.params.flagtr,
                (if m.tl.is_some() { 4 } else { 2 } * nth * c * fb) as f64 / 1e9
            );
            let mut st = st;
            st.steps.multi = m.cfg.steps_multi;
            if m.cfg.uq_weights {
                st.set_weights(&m.client, true);
                eprintln!("{}: weights of the averaging once per frequency and step, {:.2} GB", setup.sg.name, (9 * nth * st.tables.nsea * fb) as f64 / 1e9);
            }
            m.uq = Some(st);
        }
        if let Some(p) = &inp.current {
            m.cur = Some(Fields::open(p)?);
        }
        if let Some(p) = &inp.wind {
            m.wnd = Some(Fields::open(p)?);
        }
        if let Some(p) = &inp.level {
            let mut f = Fields::open(p)?;
            // first call of W3FLDG: first record at or after the start
            while f.advance()? {
                if f.tnext().unwrap() >= m.time {
                    break;
                }
            }
            m.lev = Some(f);
        }
        if let Some(p) = &inp.ice {
            let mut f = Fields::open(p)?;
            while f.advance()? {
                if f.tnext().unwrap() >= m.time {
                    break;
                }
            }
            m.ice = Some(f);
        }
        m.upload_flags();
        m.update_depth_dependent();
        Ok(m)
    }

    fn dims(&self, n: usize) -> (CubeCount, CubeDim) {
        let b = self.cfg.block;
        (CubeCount::Static((n as u32).div_ceil(b).max(1), 1, 1), CubeDim::new_1d(b))
    }

    /// The memory the device holds for this client, pool by pool.
    pub fn memory_report(&self) -> cubecl::MemoryReport {
        self.client.memory_report(cubecl::MemoryScope::Device)
    }

    /// Wait for the launched kernels to finish.
    pub fn sync(&self) {
        futures_lite::future::block_on(self.client.sync()).expect("device sync");
    }

    fn upd(&self, v: &[f64]) -> Handle {
        let w: Vec<F> = v.iter().map(|&x| <F as crate::backend::Scalar>::of_f64(x)).collect();
        upload(&self.client, F::as_bytes(&w))
    }

    /// Copy a device array of `F` to the host in double precision.
    pub fn download_f64(&self, h: &Handle) -> Vec<f64> {
        let b = self.client.read_one(h.clone()).expect("device read");
        F::from_bytes(&b).iter().map(|&x| x.as_f64()).collect()
    }

    fn upf(&self, v: &[f32]) -> Handle {
        let w: Vec<F> = v.iter().map(|&x| sca::<F>(x)).collect();
        upload(&self.client, F::as_bytes(&w))
    }

    /// Copy a float buffer to the host, as `f32`.
    pub fn download(&self, h: &Handle) -> Vec<f32> {
        let b = self.client.read_one(h.clone()).expect("device read");
        F::from_bytes(&b).iter().map(|&x| <F as crate::backend::Scalar>::as_f64(x) as f32).collect()
    }

    /// The floe diameter `ICEF` of IS2 at every node (not in the restart
    /// files, as in WW3), if the ice and reflection step is on.
    pub fn icef_state(&self) -> Option<Vec<f64>> {
        self.iceref.as_ref().and_then(|ir| ir.icef.as_ref()).map(|h| self.download_f64(h))
    }

    /// The tangent `WIND` of a run times a weight per node (a region: 1 in
    /// it, 0 elsewhere): the tangent along a relative change of the forcing
    /// wind there, for the check of the gradient per node of the adjoint
    /// (`g_WIND` of `hww3-prop adj-grad --fields-out`).
    pub fn set_wind_mask(&mut self, v: &[f64]) -> Result<()> {
        anyhow::ensure!(v.len() == self.np, "a wind mask of {} nodes for {} nodes", v.len(), self.np);
        anyhow::ensure!(self.tl.as_ref().is_some_and(|t| t.wind), "a wind mask needs the tangent WIND");
        self.wind_mask = Some(v.to_vec());
        Ok(())
    }

    /// Set `ICEF` of every node (from [`Model::icef_state`] of an earlier
    /// run): a run continued from a restart then keeps the floe diameters
    /// instead of starting again from 1000 m. Fails without the ice and
    /// reflection step or with another number of nodes.
    pub fn set_icef(&mut self, v: &[f64]) -> Result<()> {
        anyhow::ensure!(v.len() == self.np, "ICEF of {} nodes for {} nodes", v.len(), self.np);
        let h = self.upd(v);
        let ir = self.iceref.as_mut().ok_or_else(|| anyhow!("no ice and reflection step: no ICEF to set"))?;
        anyhow::ensure!(ir.icef.is_some(), "no IS2 step: no ICEF to set");
        ir.icef = Some(h);
        Ok(())
    }

    /// The state at [`Model::time`] as a `FULL` WW3 restart: the spectra (in
    /// single precision), the water levels, ice and masks with the times of
    /// their fields, u* of the last source call, and the header and `TRHO`,
    /// `TIC1`, `TIC5` of the restart the run started from; no coupling
    /// fields, and `USTDIR`, `FPIS` zero and `ASF` one, which the model does
    /// not compute. A run continues from it with `ITSTEP` =
    /// [`Model::itstep`] (`Config::itstep0`).
    pub fn restart_state(&self) -> Restart {
        let (np, nk, nth) = (self.np, self.nk, self.nth);
        let nspec = nk * nth;
        let dv = self.download(&self.d_va);
        let mut va = vec![0f32; np * nspec];
        va.par_chunks_mut(nspec).enumerate().for_each(|(i, s)| {
            for ik in 0..nk {
                let o = (ik * np + i) * nth;
                s[ik * nth..(ik + 1) * nth].copy_from_slice(&dv[o..o + nth]);
            }
        });
        let (version, gname, tother) = self.rst_meta.clone();
        Restart {
            time: self.time,
            nsea: np,
            nspec,
            va,
            tlev: self.tlev,
            tice: self.tice,
            wlv: self.wlv.clone(),
            ice: self.ice_c.clone(),
            mapsta: self.mapsta.clone(),
            mapst2: self.mapst2.clone(),
            cold: false,
            version,
            gname,
            flogrr: vec![],
            tother,
            ust: self.download(&self.d_ust),
            ustdir: vec![],
            asf: vec![],
            fpis: vec![],
            tail: vec![],
            // the structured grids: MAPSTA over NX x NY, as WW3 writes it
            map_full: self.uq.as_ref().map(|u| {
                let mut full = u.map_base.clone();
                for (s, &i) in u.pg.sea_ij.iter().enumerate() {
                    full[i] = self.mapsta[s] + 8 * self.mapst2[s];
                }
                (u.tables.nx, u.tables.ny, full)
            }),
        }
    }

    /// Copy a `u32` buffer to the host.
    pub fn download_u32(&self, h: &Handle) -> Vec<u32> {
        let b = self.client.read_one(h.clone()).expect("device read");
        u32::from_bytes(&b).to_vec()
    }

    /// Current group speeds `CG[ik][node]`, `ik = 0 .. NK+1`, from the device
    /// (the host copy [`Model::cg`] stays that of the restart).
    pub fn device_cg(&self) -> Vec<f32> {
        self.download(&self.d_cg)
    }

    /// Node flags and mask words from IOBP, DW, MAPSTA (host copies).
    fn upload_flags(&mut self) {
        let np = self.np;
        let nth = self.nth;
        let full: u64 = (1u64 << nth) - 1;
        let mut nflag = vec![0u32; np];
        let mut mlo = vec![0u32; np];
        let mut mhi = vec![0u32; np];
        for i in 0..np {
            let wet = self.dw[i] >= self.dmin + 1e-5;
            let mut f = 0u32;
            if self.iobp[i] == 1 {
                f |= prop::FLAG_INTERIOR;
            }
            if wet {
                f |= prop::FLAG_WET;
            }
            if self.mapsta[i] == 1 {
                f |= prop::FLAG_SEA;
            }
            if self.iobp[i] > 0 {
                f |= prop::FLAG_NOTCOAST;
            }
            if self.mapsta[i] > 0 {
                f |= prop::FLAG_OUTPUT;
            }
            nflag[i] = f;
            let mask = if !wet { 0 } else if self.iobpa[i] == 1 { full } else { self.iobpd[i] };
            mlo[i] = mask as u32;
            mhi[i] = ((mask >> 32) as u32 & 0x7fff_ffff) | ((self.iobpa[i] as u32) << 31);
        }
        self.d_nflag = self.client.create_from_slice(u32::as_bytes(&nflag));
        self.d_mlo = self.client.create_from_slice(u32::as_bytes(&mlo));
        self.d_mhi = self.client.create_from_slice(u32::as_bytes(&mhi));
        if let Some(u) = self.uq.as_mut() {
            // FLMAP of W3WAVE: W3MAP3, W3UTRN, W3MAPT
            u.update_maps(&self.client, &self.mapsta, &self.ice_c).expect("maps of the UQ scheme");
        }
    }

    /// After a depth change on the host: upload depths, wavenumbers and
    /// group speeds, then [`Model::depth_kernels`].
    fn update_depth_dependent(&mut self) {
        self.d_dw = self.upf(&self.dw);
        self.d_wn = self.upf(&self.wn);
        self.d_cg = self.upf(&self.cg);
        self.depth_kernels();
    }

    /// The twelve coefficients of every triangle for frequency `ik`
    /// ([`prop::tri_coef()`]) into `d_coef`, which holds one frequency,
    /// from the group velocities `d_gx`, `d_gy` of [`Model::depth_kernels`]:
    /// the same values as when the coefficients of every frequency were
    /// kept from one depth change to the next (20.5 GB in double precision
    /// on 3 M nodes). Nothing with the UQ scheme.
    pub(crate) fn coef_for(&self, ik: usize) {
        if self.uq.is_some() || self.ne == 0 {
            return;
        }
        let (np, ne, nk) = (self.np, self.ne, self.nk);
        let (c, d) = self.dims(ne);
        unsafe {
            prop::tri_coef::launch_unchecked::<F>(
                &self.client,
                c,
                d,
                bf(&self.d_gx, nk * np),
                bf(&self.d_gy, nk * np),
                bf(&self.d_ine, 3 * ne),
                bf(&self.d_ien, 6 * ne),
                bf(&self.d_coef, ne * 12),
                np,
                ne,
                ik,
            );
        }
    }

    /// After a depth change: group velocities, the coefficients of the ring
    /// triangles, depth gradients.
    fn depth_kernels(&mut self) {
        if let Some(u) = self.uq.as_ref() {
            // W3DZXY of the depth; no triangle coefficients
            u.dzxy(&self.client, &self.d_dw, &self.d_dddx, &self.d_dddy, self.cfg.block);
            return;
        }
        let (np, ne, nk) = (self.np, self.ne, self.nk);
        let facx = 1.0 / (DERA * RADIUS);
        let (c, d) = self.dims(np * nk);
        unsafe {
            prop::group_velocity::launch_unchecked::<F>(
                &self.client,
                c,
                d,
                bf(&self.d_cg, (nk + 2) * np),
                bf(&self.d_clats, np),
                bf(&self.d_nflag, np),
                bf(&self.d_gx, nk * np),
                bf(&self.d_gy, nk * np),
                facx,
                np,
                nk,
            );
        }
        // the coefficients of the triangles: Model::coef_for, before each use
        if let Some(r) = self.rg.as_ref() {
            let (c, d) = self.dims(3 * r.nr);
            for ik in 0..nk {
                unsafe {
                    prop::ring_coef::launch_unchecked::<F>(
                        &self.client,
                        c.clone(),
                        d,
                        bf(&self.d_gx, nk * np),
                        bf(&self.d_gy, nk * np),
                        bf(&self.d_ine, 3 * ne),
                        bf(&r.d_rtri, r.nr),
                        bf(&r.d_rien, 18 * r.nr),
                        bf(&r.d_rratio, 9 * r.nr),
                        bf(&r.d_rcoef, nk * 3 * r.nr * 12),
                        np,
                        r.nr,
                        ik,
                    );
                }
            }
        }
        let dw = self.d_dw.clone();
        let (dx, dy) = (self.d_dddx.clone(), self.d_dddy.clone());
        self.gradient(&dw, &dw, 2, &dx, &dy);
    }

    /// `UG_GRADIENTS` of the scalar `p` (`comp` 2) or of component `comp`
    /// (0: x, 1: y) of the vector `(p, q)`, into `dx`, `dy`; at the ring
    /// nodes of a grid with direction frames, with their ring triangles in
    /// their own frame (the vector turned into it).
    fn gradient(&self, p: &Handle, q: &Handle, comp: u32, dx: &Handle, dy: &Handle) {
        let (np, ne) = (self.np, self.ne);
        let fact = 1.0 / (DERA * RADIUS);
        let par = if comp == 1 { q } else { p };
        if let Some(r) = self.rg.as_ref() {
            let (c, d) = self.dims(r.nrn);
            unsafe {
                prop::ring_gradient::launch_unchecked::<F>(
                    &self.client,
                    c,
                    d,
                    bf(p, np),
                    bf(q, np),
                    bf(&self.d_ine, 3 * ne),
                    bf(&r.d_rtri, r.nr),
                    bf(&r.d_rien, 18 * r.nr),
                    bf(&r.d_rarea, 3 * r.nr),
                    bf(&r.d_rclatis, 9 * r.nr),
                    bf(&r.d_rcosg, 9 * r.nr),
                    bf(&r.d_rsing, 9 * r.nr),
                    bf(&r.d_rstart, r.nrn + 1),
                    bf(&r.d_rslot, 3 * r.nr),
                    bf(&self.d_rgrad, 3 * r.nrn),
                    comp,
                    fact,
                    r.nrn,
                );
            }
        }
        let nrn1 = self.rg.as_ref().map_or(1, |r| r.nrn.max(1));
        let (c, d) = self.dims(np);
        unsafe {
            prop::gradient::launch_unchecked::<F>(
                &self.client,
                c,
                d,
                bf(par, np),
                bf(dx, np),
                bf(dy, np),
                bf(&self.d_ine, 3 * ne),
                bf(&self.d_ien, 6 * ne),
                bf(&self.d_tria, ne),
                bf(&self.d_clatis, np),
                bf(&self.d_start, np + 1),
                bf(&self.d_slot, 3 * ne),
                bf(&self.d_ridx, np),
                bf(&self.d_rgrad, 3 * nrn1),
                fact,
                np,
            );
        }
    }

    // -----------------------------------------------------------------------
    // Forcing
    // -----------------------------------------------------------------------

    /// At the start of an hourly `W3WAVE` call (`t0`): read currents, levels
    /// and ice as `ww3_shel` does.
    fn read_fields(&mut self, t0: Time) -> Result<()> {
        // currents: keep TC0 <= t0 < TCN
        if let Some(f) = self.cur.as_mut() {
            let mut changed = false;
            loop {
                let need = match self.tcn {
                    None => true,
                    Some(t) => t <= t0,
                };
                if !need {
                    break;
                }
                if !f.advance()? {
                    bail!("current file ends before {t0}");
                }
                let (t, flds) = f.next.take().unwrap();
                if self.tcn.is_some() {
                    self.tc0 = self.tcn;
                    std::mem::swap(&mut self.c0, &mut self.cn);
                } else {
                    self.tc0 = Some(t);
                    self.c0 = (flds[0].clone(), flds[1].clone());
                }
                self.tcn = Some(t);
                self.cn = (flds[0].clone(), flds[1].clone());
                changed = true;
            }
            if changed {
                self.current_coefficients();
            }
        }
        // winds: keep TW0 <= t0 < TWN
        if let Some(f) = self.wnd.as_mut() {
            let mut changed = false;
            loop {
                let need = match self.twn {
                    None => true,
                    Some(t) => t <= t0,
                };
                if !need {
                    break;
                }
                // (a record read ahead for BETAMAX(dU/dt) is the next one)
                if f.next.is_none() && !f.advance()? {
                    bail!("wind file ends before {t0}");
                }
                let (t, flds) = f.next.take().unwrap();
                if self.twn.is_some() {
                    if let (Some(b), Some(t0)) = (self.bdu.as_mut(), self.tw0) {
                        if t0 < self.twn.expect("TWN") {
                            b.prev = Some((t0, record_speeds(&self.w0.0, &self.w0.1)));
                        }
                    }
                    self.tw0 = self.twn;
                    std::mem::swap(&mut self.w0, &mut self.wnx);
                } else {
                    self.tw0 = Some(t);
                    self.w0 = (flds[0].clone(), flds[1].clone());
                }
                self.twn = Some(t);
                self.wnx = (flds[0].clone(), flds[1].clone());
                changed = true;
            }
            if changed {
                if self.bdu.is_some() && f.next.is_none() {
                    f.advance()?;
                }
                self.wind_coefficients();
            }
        }
        // levels and ice: read while the last record read is not after t0;
        // not at the first step, whose read is the first call of W3FLDG done
        // when the files were opened (it keeps a record at the start time,
        // which an ice or level field after a cold or calm start is)
        let first_step = self.itstep == self.cfg.itstep0;
        for which in 0..2 {
            if first_step {
                break;
            }
            let f = if which == 0 { self.lev.as_mut() } else { self.ice.as_mut() };
            if let Some(f) = f {
                while !f.eof && f.tnext().map_or(true, |t| t <= t0) {
                    if !f.advance()? {
                        break;
                    }
                }
            }
        }
        Ok(())
    }

    /// `W3UCUR` with `FLFRST`: magnitude and direction of the two current records.
    fn current_coefficients(&mut self) {
        let np = self.np;
        let tpi = 2.0 * std::f32::consts::PI;
        let pi = std::f32::consts::PI;
        let (mut ca0, mut cai, mut cd0, mut cdi) = (vec![0f32; np], vec![0f32; np], vec![0f32; np], vec![0f32; np]);
        for i in 0..np {
            let (x0, y0) = (self.c0.0[i], self.c0.1[i]);
            let (xn, yn) = (self.cn.0[i], self.cn.1[i]);
            let a0 = (x0 * x0 + y0 * y0).sqrt();
            let an = (xn * xn + yn * yn).sqrt();
            let d0 = if a0 > 1e-7 { (tpi + y0.atan2(x0)) % tpi } else { 0.0 };
            let dn = if an > 1e-7 { (tpi + yn.atan2(xn)) % tpi } else { d0 };
            let c0 = if a0 > 1e-7 { d0 } else { dn };
            let mut dd = dn - c0;
            if dd.abs() > pi {
                dd -= tpi * dd.signum();
            }
            ca0[i] = a0;
            cai[i] = an - a0;
            cd0[i] = c0;
            cdi[i] = dd;
        }
        self.d_ca0 = self.upf(&ca0);
        self.d_cai = self.upf(&cai);
        self.d_cd0 = self.upf(&cd0);
        self.d_cdi = self.upf(&cdi);
    }

    fn update_currents(&mut self) {
        let (np, ne) = (self.np, self.ne);
        let rd = match (self.tc0, self.tcn) {
            (Some(a), Some(b)) => (self.time.secs() - a.secs()) as f32 / ((b.secs() - a.secs()) as f32).max(1e-7),
            _ => return,
        };
        let facx = 1.0 / (DERA * RADIUS);
        let (c, d) = self.dims(np);
        unsafe {
            prop::current_interp::launch_unchecked::<F>(
                &self.client,
                c,
                d,
                bf(&self.d_ca0, np),
                bf(&self.d_cai, np),
                bf(&self.d_cd0, np),
                bf(&self.d_cdi, np),
                bf(&self.d_clats, np),
                bf(&self.d_nflag, np),
                bf(&self.d_cx, np),
                bf(&self.d_cy, np),
                bf(&self.d_ux, np),
                bf(&self.d_uy, np),
                rd,
                facx,
                np,
            );
        }
        if let Some(u) = self.uq.as_ref() {
            // W3DZXY of the currents
            u.dzxy(&self.client, &self.d_cx, &self.d_dcxdx, &self.d_dcxdy, self.cfg.block);
            u.dzxy(&self.client, &self.d_cy, &self.d_dcydx, &self.d_dcydy, self.cfg.block);
            return;
        }
        let (cx, cy) = (self.d_cx.clone(), self.d_cy.clone());
        let (a, b, c2, d2) = (self.d_dcxdx.clone(), self.d_dcxdy.clone(), self.d_dcydx.clone(), self.d_dcydy.clone());
        self.gradient(&cx, &cy, 0, &a, &b);
        self.gradient(&cx, &cy, 1, &c2, &d2);
        let (c, d) = self.dims(ne);
        unsafe {
            prop::cur_coef::launch_unchecked::<F>(
                &self.client,
                c,
                d,
                bf(&self.d_ux, np),
                bf(&self.d_uy, np),
                bf(&self.d_ine, 3 * ne),
                bf(&self.d_ien, 6 * ne),
                bf(&self.d_ccoef, ne * 6),
                ne,
            );
        }
        if let Some(r) = self.rg.as_ref() {
            let (c, d) = self.dims(3 * r.nr);
            unsafe {
                prop::ring_cur_coef::launch_unchecked::<F>(
                    &self.client,
                    c,
                    d,
                    bf(&self.d_cx, np),
                    bf(&self.d_cy, np),
                    bf(&self.d_nflag, np),
                    bf(&self.d_ine, 3 * ne),
                    bf(&r.d_rtri, r.nr),
                    bf(&r.d_rien, 18 * r.nr),
                    bf(&r.d_rcosg, 9 * r.nr),
                    bf(&r.d_rsing, 9 * r.nr),
                    bf(&r.d_rclatis, 9 * r.nr),
                    bf(&r.d_rccoef, 18 * r.nr),
                    facx,
                    r.nr,
                );
            }
        }
    }

    /// `W3UWND` with `FLFRST`: speed and direction of the two wind records
    /// (`UA0`, `UAI`, `UD0`, `UDI`).
    fn wind_coefficients(&mut self) {
        let np = self.np;
        let tpi = 2.0 * std::f32::consts::PI;
        let pi = std::f32::consts::PI;
        let (mut ua0, mut uai, mut ud0, mut udi) = (vec![0f64; np], vec![0f64; np], vec![0f32; np], vec![0f32; np]);
        for i in 0..np {
            let (x0, y0) = (self.w0.0[i], self.w0.1[i]);
            let (xn, yn) = (self.wnx.0[i], self.wnx.1[i]);
            let a0 = (x0 * x0 + y0 * y0).sqrt();
            let an = (xn * xn + yn * yn).sqrt();
            let d0 = if a0 > 1e-7 { (tpi + y0.atan2(x0)) % tpi } else { 0.0 };
            let dn = if an > 1e-7 { (tpi + yn.atan2(xn)) % tpi } else { d0 };
            let c0 = if a0 > 1e-7 { d0 } else { dn };
            let mut dd = dn - c0;
            if dd.abs() > pi {
                dd -= tpi * dd.signum();
            }
            ua0[i] = a0 as f64 * self.cfg.wind_factor;
            uai[i] = (an - a0) as f64 * self.cfg.wind_factor;
            ud0[i] = c0;
            udi[i] = dd;
        }
        self.d_ua0 = self.upd(&ua0);
        self.d_uai = self.upd(&uai);
        self.d_ud0 = self.upf(&ud0);
        self.d_udi = self.upf(&udi);
        if self.bdu.is_some() {
            self.wind_trends();
        }
    }

    /// `BETAMAX(dU/dt)`: the trends of the wind speed at `TW0` and `TWN`
    /// from the record before `TW0`, those at `TW0` and `TWN` and the record
    /// after `TWN` read ahead (in the reader of the wind file), with the
    /// factor of the wind speeds ([`Config::wind_factor`]).
    fn wind_trends(&mut self) {
        let (Some(t0), Some(tn)) = (self.tw0, self.twn) else { return };
        let fac = self.cfg.wind_factor;
        let sp = |v: &[f32]| -> Vec<f64> { v.iter().map(|&x| x as f64 * fac).collect() };
        let s0 = sp(&record_speeds(&self.w0.0, &self.w0.1));
        let sn = sp(&record_speeds(&self.wnx.0, &self.wnx.1));
        let ahead = self.wnd.as_ref().and_then(|f| f.next.as_ref()).map(|(t, v)| (*t, sp(&record_speeds(&v[0], &v[1]))));
        let b = self.bdu.as_mut().expect("BETAMAX(dU/dt)");
        let prev = b.prev.as_ref().filter(|(t, _)| *t < t0).map(|(t, v)| (t.secs() as f64, sp(v)));
        let secs = |t: Time| t.secs() as f64;
        if tn <= t0 {
            b.r0 = crate::sources::dudt_record(prev.as_ref().map(|(t, v)| (*t, &v[..])), (secs(t0), &s0), None);
            b.r1 = b.r0.clone();
            return;
        }
        b.r0 = crate::sources::dudt_record(prev.as_ref().map(|(t, v)| (*t, &v[..])), (secs(t0), &s0), Some((secs(tn), &sn)));
        b.r1 = crate::sources::dudt_record(Some((secs(t0), &s0)), (secs(tn), &sn), ahead.as_ref().map(|(t, v)| (secs(*t), &v[..])));
    }

    /// `W3UWND`: the wind of the step, relative to the current of the step.
    fn update_wind(&mut self) {
        let np = self.np;
        let rd = match (self.tw0, self.twn) {
            (Some(a), Some(b)) => (self.time.secs() - a.secs()) as f32 / ((b.secs() - a.secs()) as f32).max(1e-7),
            _ => return,
        };
        // WCOR (off: no speed reaches an infinite WCOR1)
        let wcor = self.cfg.wcor.unwrap_or((f32::INFINITY, 0.0));
        let (c, d) = self.dims(np);
        unsafe {
            crate::srce::wind_interp::launch_unchecked::<F>(
                &self.client,
                c,
                d,
                bf(&self.d_ua0, np),
                bf(&self.d_uai, np),
                bf(&self.d_ud0, np),
                bf(&self.d_udi, np),
                bf(&self.d_cx, np),
                bf(&self.d_cy, np),
                bf(&self.d_u10, np),
                bf(&self.d_u10d, np),
                rd,
                self.cfg.rwindc,
                self.cur.is_some() as u32,
                wcor.0,
                wcor.1,
                np,
            );
        }
        if let Some(tl) = self.tl.as_ref().filter(|t| t.wind) {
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
                    bf(&tl.d_du10, np),
                    bf(&tl.d_du10d, np),
                    rd,
                    self.cfg.rwindc,
                    self.cur.is_some() as u32,
                    wcor.0,
                    wcor.1,
                    np,
                );
            }
            if let Some(w) = self.wind_mask.as_ref() {
                let du: Vec<f64> = self.download_f64(&tl.d_du10).iter().zip(w).map(|(a, b)| a * b).collect();
                let dd: Vec<f64> = self.download_f64(&tl.d_du10d).iter().zip(w).map(|(a, b)| a * b).collect();
                let (hu, hd) = (self.upd(&du), self.upd(&dd));
                let tl = self.tl.as_mut().expect("the tangent");
                tl.d_du10 = hu;
                tl.d_du10d = hd;
            }
        }
        if self.bdu.is_some() {
            self.update_lnb(rd as f64);
        }
    }

    /// `BETAMAX(dU/dt)` in the step: the trend of the wind speed at the
    /// nodes, interpolated between `TW0` and `TWN` with the factor `rd` of
    /// the wind speed, the extra `ln BETAMAX` of the node and, in a tangent
    /// run, its tangent: along `BETADU<k>` the hat function `k` of the trend;
    /// along `WIND` the derivative of the curve times the change of the
    /// trend, which a relative change of the forcing wind constant in time
    /// (weighted by [`Model::set_wind_mask`]) makes the trend times that
    /// change.
    fn update_lnb(&mut self, rd: f64) {
        let bd = self.cfg.betadu.as_ref().expect("BETAMAX(dU/dt)");
        let b = self.bdu.as_mut().expect("BETAMAX(dU/dt)");
        let (r0, r1) = (&b.r0, &b.r1);
        b.udot.par_iter_mut().enumerate().for_each(|(i, u)| *u = (1.0 - rd) * r0[i] + rd * r1[i]);
        let udot = &b.udot;
        let lnb: Vec<f64> = udot.par_iter().map(|&r| bd.ln(r)).collect();
        let dlnb: Option<Vec<f64>> = self.tl.as_ref().map(|tl| {
            let (wind, mask, dc) = (tl.wind, self.wind_mask.as_deref(), &b.dcoef);
            udot.par_iter()
                .enumerate()
                .map(|(i, &r)| {
                    let mut v: f64 = dc.iter().enumerate().map(|(k, d)| d * crate::sources::hat_phi(&bd.knots, r, k)).sum();
                    if wind {
                        v += bd.dln(r) * r * mask.map_or(1.0, |m| m[i]);
                    }
                    v
                })
                .collect()
        });
        self.d_lnb = self.upd(&lnb);
        if let Some(d) = dlnb {
            let h = self.upd(&d);
            self.tl.as_mut().expect("the tangent").d_dlnb = h;
        }
        self.bdu.as_mut().expect("BETAMAX(dU/dt)").stepped = true;
    }

    /// `W3SRCE` at every node with `MAPSTA = 1` (call after the propagation).
    pub fn sources(&mut self) {
        #[cfg(all(feature = "cubecl", feature = "cuda-c"))]
        if self.cfg.srce_cuda && self.tl.is_none() && self.src.is_some() && std::mem::size_of::<F>() == 8 {
            self.sources_cuda();
            return;
        }
        let Some(k) = self.src.as_ref() else { return };
        let mut t = std::time::Instant::now();
        let args = SrceArgs {
            va: &self.d_va,
            wn: &self.d_wn,
            cg: &self.d_cg,
            dw: &self.d_dw,
            u10: &self.d_u10,
            u10d: &self.d_u10d,
            ice: &self.d_ice,
            d50: &self.d_d50,
            psic: &self.d_psic,
            lnb: &self.d_lnb,
            nflag: &self.d_nflag,
            ust: &self.d_ust,
            dtdyn: &self.d_dtdyn,
        };
        match self.tl.as_ref() {
            Some(tl) => {
                let targs =
                    TangentArgs { vad: &tl.d_vad, du10: &tl.d_du10, du10d: &tl.d_du10d, dlnb: &tl.d_dlnb, dpar: &tl.d_dpar, dtauhf: &tl.d_dtauhf };
                k.launch_tl(&self.client, &args, &targs, self.cfg.dtg, self.np, self.nk, self.nth);
                // the ice and reflection step and its tangent (the value
                // is the value kernel's to the bit)
                if let Some(ir) = self.iceref.as_ref() {
                    ir.launch_tl(&self.client, &self.d_va, &tl.d_vad, &self.d_wn, &self.d_cg, &self.d_nflag, &self.d_dw, &self.d_ice, self.np, self.nk, self.nth, self.cfg.dtg)
                        .expect("ice and reflection step and its tangent");
                }
                self.ref1_ug_step();
            }
            None => k.launch(&self.client, &args, self.cfg.dtg, false, self.np, self.nk, self.nth),
        }
        if self.profile && self.tl.is_none() {
            self.tick(5, &mut t);
            self.substep_stats();
            t = std::time::Instant::now();
            if let Some(ir) = self.iceref.as_ref() {
                ir.launch(&self.client, &self.d_va, &self.d_wn, &self.d_cg, &self.d_nflag, &self.d_dw, &self.d_ice, self.np, self.nk, self.nth, self.cfg.dtg)
                    .expect("ice and reflection step");
            }
            self.ref1_ug_step();
            self.tick(6, &mut t);
            return;
        }
        if let (Some(ir), None) = (self.iceref.as_ref(), self.tl.as_ref()) {
            ir.launch(&self.client, &self.d_va, &self.d_wn, &self.d_cg, &self.d_nflag, &self.d_dw, &self.d_ice, self.np, self.nk, self.nth, self.cfg.dtg)
                .expect("ice and reflection step");
        }
        if self.tl.is_none() {
            self.ref1_ug_step();
        }
        self.tick(5, &mut t);
    }

    /// The shoreline reflection of an unstructured grid (`Config::ref1_ug`)
    /// at the coastal nodes, after the source terms; with the tangent state,
    /// also its tangent.
    fn ref1_ug_step(&self) {
        let Some(r) = self.rug.as_ref() else { return };
        if r.nc == 0 {
            return;
        }
        let (np, nk, nth) = (self.np, self.nk, self.nth);
        let n = nk * np * nth;
        let (vad, tang) = match self.tl.as_ref() {
            Some(tl) => (&tl.d_vad, 1u32),
            None => (&self.d_va, 0u32),
        };
        let (c, d) = self.dims(r.nc);
        unsafe {
            crate::ref1_ug::ref1_ug_mean::launch_unchecked::<F>(
                &self.client,
                c,
                d,
                address(n),
                bfl(&self.d_va, n),
                bfl(vad, n),
                bf(&self.d_cg, (nk + 2) * np),
                bf(&self.d_sig, nk + 2),
                bf(&self.d_dden, nk),
                bf(&r.d_cnode, r.nc),
                bf(&r.d_em, 4 * r.nc),
                np,
                r.nc,
                tang,
                nk,
                nth,
            );
        }
        let (c, d) = self.dims(r.nc * nk);
        unsafe {
            crate::ref1_ug::ref1_ug_band::launch_unchecked::<F>(
                &self.client,
                c,
                d,
                address(n),
                bfl(&self.d_va, n),
                bfl(vad, n),
                bf(&self.d_ecos, nth),
                bf(&self.d_sig, nk + 2),
                bf(&r.d_cnode, r.nc),
                bf(&r.d_crd, 2 * r.nc),
                bf(&r.d_cmlo, r.nc),
                bf(&r.d_cmhi, r.nc),
                bf(&self.d_nflag, np),
                bf(&r.d_em, 4 * r.nc),
                bf(&r.d_p, crate::ref1_ug::NP),
                np,
                r.nc,
                tang,
                nk,
                nth,
            );
        }
    }

    /// The shoreline reflection of an unstructured grid on the GPU against
    /// [`crate::ref1::sref_ug`] (call after [`Model::prepare`]): the coastal
    /// nodes it acts on, the largest |gpu - cpu| over the largest |cpu| at
    /// those nodes, and the largest change at the other nodes (zero).
    pub fn check_ref1_ug(&mut self) -> Result<(usize, f64, f64)> {
        let rp = self.cfg.ref1_ug.clone().ok_or_else(|| anyhow!("check-ref1: no --ref1-ug"))?;
        let (np, nk, nth) = (self.np, self.nk, self.nth);
        let va = self.download_f64(&self.d_va);
        let flag = self.download_u32(&self.d_nflag);
        let mut cpu = va.clone();
        let mut coast = vec![false; np];
        for i in 0..np {
            if self.iobp[i] != 0 || self.dw[i] < self.dmin + 1e-5 || flag[i] & prop::FLAG_SEA == 0 {
                continue;
            }
            coast[i] = true;
            let mut a: Vec<f64> = (0..nk * nth).map(|j| va[((j / nth) * np + i) * nth + j % nth]).collect();
            let cg: Vec<f64> = (0..nk).map(|k| self.cg[(k + 1) * np + i] as f64).collect();
            let refld = crate::ref1::ug_shoreline(&rp, self.iobpd[i]);
            crate::ref1::sref_ug(&rp, &mut a, &cg, &[rp.refpars[0], 0.0, rp.refpars[6], 0.0], refld, self.iobpd[i]);
            for j in 0..nk * nth {
                cpu[((j / nth) * np + i) * nth + j % nth] = a[j];
            }
        }
        self.ref1_ug_step();
        let gpu = self.download_f64(&self.d_va);
        let (mut dmax, mut vmax, mut other) = (0f64, 0f64, 0f64);
        for i in 0..np {
            for k in 0..nk {
                for th in 0..nth {
                    let j = (k * np + i) * nth + th;
                    if coast[i] {
                        dmax = dmax.max((gpu[j] - cpu[j]).abs());
                        vmax = vmax.max(cpu[j].abs());
                    } else {
                        other = other.max((gpu[j] - va[j]).abs());
                    }
                }
            }
        }
        Ok((coast.iter().filter(|&&c| c).count(), dmax / vmax.max(1e-300), other))
    }

    /// Whether the source terms are on.
    pub fn has_sources(&self) -> bool {
        self.src.is_some()
    }

    /// `W3IOBC` / `W3UBPT`: boundary spectra around `TIME`, interpolated to the points.
    fn update_boundary(&mut self) -> Result<()> {
        let nspec = self.nk * self.nth;
        let Some(nest) = self.nest.as_mut() else { return Ok(()) };
        let mut changed = false;
        if self.tbpin.is_none() {
            let (t, sp) = nest.next()?.ok_or_else(|| anyhow!("empty nest file"))?;
            self.abpin = sp;
            self.tbpi0 = Some(t);
            self.tbpin = Some(t);
            self.bbpin = interp_boundary(&self.abpin, &self.ipbpi, &self.rdbpi, self.nbnd, nspec, self.nth, &self.sp.sig);
            self.bbpi0 = self.bbpin.clone();
            changed = true;
        }
        while self.time > self.tbpin.unwrap() {
            match nest.next()? {
                Some((t, sp)) => {
                    self.tbpi0 = self.tbpin;
                    self.tbpin = Some(t);
                    self.abpin = sp;
                    self.bbpi0 = std::mem::take(&mut self.bbpin);
                    self.bbpin = interp_boundary(&self.abpin, &self.ipbpi, &self.rdbpi, self.nbnd, nspec, self.nth, &self.sp.sig);
                    changed = true;
                }
                None => bail!("nest file ends before {}", self.time),
            }
        }
        if changed {
            self.d_bb0 = self.upf(&self.bbpi0);
            self.d_bbn = self.upf(&self.bbpin);
        }
        Ok(())
    }

    /// `RD10 = DSEC21(TBPI0, TIME)`, `RD20 = DSEC21(TBPI0, TBPIN)`.
    fn boundary_rd(&self) -> (f32, f32) {
        match (self.tbpi0, self.tbpin) {
            (Some(a), Some(b)) => ((self.time.secs() - a.secs()) as f32, (b.secs() - a.secs()) as f32),
            _ => (1.0, 0.0),
        }
    }

    fn apply_boundary(&self) {
        // (on the structured grids, W3XYP3 sets the boundary points)
        if self.nbnd == 0 || self.uq.is_some() {
            return;
        }
        let (rd10, rd20) = self.boundary_rd();
        let (rd1, rd2) = if rd20 > 0.001 {
            let r2 = (rd10 / rd20).clamp(0.0, 1.0);
            (1.0 - r2, r2)
        } else {
            (0.0, 1.0)
        };
        let (np, nk, nth) = (self.np, self.nk, self.nth);
        let n = self.nbnd * nk * nth;
        let (c, d) = self.dims(n);
        unsafe {
            prop::apply_boundary::launch_unchecked::<F>(
                &self.client,
                c,
                d,
                address(nk * np * nth),
                bfl(&self.d_va, nk * np * nth),
                bf(&self.d_bnode, self.nbnd),
                bf(&self.d_bb0, n),
                bf(&self.d_bbn, n),
                bf(&self.d_cg, (nk + 2) * np),
                rd1,
                rd2,
                np,
                self.nbnd,
                nk,
                nth,
            );
        }
        if let Some(tl) = self.tl.as_ref() {
            // the boundary spectra do not depend on the parameters
            self.zero_list(&tl.d_vad, &self.d_bnode, self.nbnd);
        }
    }

    /// `W3UICE` when the next ice field is within half an interval, or at
    /// once when no ice field was read yet (`TICE(1) < 0`, after a cold or
    /// calm start).
    fn update_ice(&mut self) -> Result<()> {
        let Some(f) = self.ice.as_ref() else { return Ok(()) };
        let Some((tin, flds)) = f.next.as_ref() else { return Ok(()) };
        if self.tice.0 >= 0 {
            let dti0 = (tin.secs() - self.tice.secs()) as f64;
            if dti0 == 0.0 {
                return Ok(());
            }
            if ((tin.secs() - self.time.secs()) as f64) > 0.5 * dti0 {
                return Ok(());
            }
        }
        let (tin, ice) = (*tin, flds[0].clone());
        self.tice = tin;
        self.d_ice = self.upf(&ice);
        if self.uq.is_some() {
            // the IRI build of the structured grids: W3UICE masks no point
            // without the IC0 switch (the ice enters the IC2 and IS2 terms
            // only), and the transparencies of W3UTRN ignore it
            self.ice_c = ice;
            return Ok(());
        }
        let ficen = 0.5f32;
        let mut zero = vec![];
        for i in 0..self.np {
            let was = self.mapst2[i] & 1 == 1;
            if ice[i] >= ficen && !was {
                self.mapsta[i] = -self.mapsta[i].abs();
                self.mapst2[i] |= 1;
                zero.push(i as u32);
            } else if ice[i] < ficen && was {
                self.mapst2[i] &= !1;
                if self.mapst2[i] == 0 {
                    self.mapsta[i] = self.mapsta[i].abs();
                    zero.push(i as u32);
                }
            }
        }
        self.ice_c = ice;
        eprintln!("{}: ice update from {tin}, {} nodes reset", self.time, zero.len());
        self.zero_nodes(&zero);
        self.upload_flags();
        Ok(())
    }

    fn zero_nodes(&self, nodes: &[u32]) {
        if nodes.is_empty() {
            return;
        }
        let d_nodes = self.client.create_from_slice(u32::as_bytes(nodes));
        self.zero_list(&self.d_va, &d_nodes, nodes.len());
        if let Some(tl) = self.tl.as_ref() {
            self.zero_list(&tl.d_vad, &d_nodes, nodes.len());
        }
    }

    /// Zero the spectra `va` of the `nl` nodes listed in `d_nodes`.
    fn zero_list(&self, va: &Handle, d_nodes: &Handle, nl: usize) {
        if nl == 0 {
            return;
        }
        let (np, nk, nth) = (self.np, self.nk, self.nth);
        let (c, d) = self.dims(nl * nk * nth);
        unsafe {
            prop::zero_nodes::launch_unchecked::<F>(&self.client, c, d, address(nk * np * nth), bfl(va, nk * np * nth), bf(d_nodes, nl), np, nl, nk, nth);
        }
    }

    /// `W3ULEV` when the next level field is within half an interval, or at
    /// once when no level field was read yet (`TLEV(1) < 0`, after a cold or
    /// calm start). Returns whether the depth changed.
    fn update_level(&mut self) -> Result<bool> {
        let Some(f) = self.lev.as_ref() else { return Ok(false) };
        let Some((tln, flds)) = f.next.as_ref() else { return Ok(false) };
        if self.tlev.0 >= 0 {
            let dtl0 = (tln.secs() - self.tlev.secs()) as f64;
            if dtl0 == 0.0 || ((tln.secs() - self.time.secs()) as f64) > 0.5 * dtl0 {
                return Ok(false);
            }
        }
        let (tln, wlev) = (*tln, flds[0].clone());
        self.tlev = tln;
        if !self.cfg.host_level {
            self.update_level_device(tln, &wlev);
            return Ok(true);
        }
        let t_host = std::time::Instant::now();
        let np = self.np;
        // the UQ scheme: WAVNU1 and the deep-water test of W3ULEV on the old
        // and new depths
        let uqw = self.uq.as_ref().map(|_| (crate::pro3::DispTable::new(), self.dw.clone()));
        for i in 0..np {
            self.wlv[i] = wlev[i];
            self.dw[i] = (self.wlv[i] - self.zb[i]).max(0.0);
        }
        // Nodes are independent: split them in contiguous chunks over the
        // available cores and concatenate the per-chunk lists in node order,
        // so the result does not depend on the number of threads.
        let nthr = std::thread::available_parallelism().map_or(1, |n| n.get()).clamp(1, 32);
        let chunk = np.div_ceil(nthr).max(1);
        let nchunk = np.div_ceil(chunk);
        let mut wn_parts: Vec<Vec<&mut [f32]>> = (0..nchunk).map(|_| vec![]).collect();
        let mut cg_parts: Vec<Vec<&mut [f32]>> = (0..nchunk).map(|_| vec![]).collect();
        for row in self.wn.chunks_mut(np) {
            for (t, piece) in row.chunks_mut(chunk).enumerate() {
                wn_parts[t].push(piece);
            }
        }
        for row in self.cg.chunks_mut(np) {
            for (t, piece) in row.chunks_mut(chunk).enumerate() {
                cg_parts[t].push(piece);
            }
        }
        let (sp, dmin) = (&self.sp, self.dmin);
        let uqw = uqw.as_ref().map(|(t, d)| (t, d.as_slice()));
        let (wlv, zb, dw, deep) = (&self.wlv, &self.zb, &self.dw, &self.deep);
        let outs: Vec<LevelChunk> = std::thread::scope(|scope| {
            let handles: Vec<_> = wn_parts
                .into_iter()
                .zip(cg_parts)
                .zip(self.mapsta.chunks_mut(chunk).zip(self.mapst2.chunks_mut(chunk)))
                .enumerate()
                .map(|(t, ((wnp, cgp), (ms, ms2)))| {
                    scope.spawn(move || level_chunk(sp, dmin, t * chunk, wlv, zb, dw, deep, uqw, wnp, cgp, ms, ms2))
                })
                .collect();
            handles.into_iter().map(|h| h.join().expect("level thread")).collect()
        });
        let mut zero = vec![];
        let mut rnodes: Vec<u32> = vec![];
        let (mut own, mut dwn, mut i1v, mut r1v, mut tail) = (vec![], vec![], vec![], vec![], vec![]);
        for o in outs {
            zero.extend(o.zero);
            rnodes.extend(o.rnodes);
            own.extend(o.own);
            dwn.extend(o.dwn);
            i1v.extend(o.i1v);
            r1v.extend(o.r1v);
            tail.extend(o.tail);
        }
        self.timers.level_host += t_host.elapsed().as_secs_f64();
        let nk = self.nk;
        self.zero_nodes(&zero);
        if !rnodes.is_empty() {
            let nl = rnodes.len();
            let d_nodes = self.client.create_from_slice(u32::as_bytes(&rnodes));
            let d_own = self.upf(&own);
            let d_dwn = self.upf(&dwn);
            let d_i1 = self.client.create_from_slice(u32::as_bytes(&i1v));
            let d_r1 = self.upf(&r1v);
            let d_tail = self.client.create_from_slice(u32::as_bytes(&tail));
            let mut targets = vec![&self.d_va];
            if let Some(tl) = self.tl.as_ref() {
                targets.push(&tl.d_vad);
            }
            for va in targets {
                let (c, d) = self.dims(nl * self.nth);
                unsafe {
                    prop::ulev_remap::launch_unchecked::<F>(
                        &self.client,
                        c,
                        d,
                        address(nk * np * self.nth),
                        bfl(va, nk * np * self.nth),
                        bf(&d_nodes, nl),
                        bf(&d_own, nl * nk),
                        bf(&d_dwn, nl * nk),
                        bf(&d_i1, nl * nk),
                        bf(&d_r1, nl * nk),
                        bf(&d_tail, nl),
                        self.sp.fachfa,
                        np,
                        nl,
                        nk,
                        self.nth,
                    );
                }
            }
        }
        if self.profile {
            eprintln!("{}: level from {tln}, {} nodes remapped, {} reset", self.time, rnodes.len(), zero.len());
        }
        self.upload_flags();
        self.update_depth_dependent();
        Ok(true)
    }

    /// `W3ULEV` with the wavenumbers, group speeds and remapping on the
    /// device (kernel `ulev_node`); the host keeps the depths and the
    /// drying and wetting of `MAPSTA` / `MAPST2`, and its copies of `wn`
    /// and `cg` stay those of the restart.
    fn update_level_device(&mut self, tln: Time, wlev: &[f32]) {
        let t_host = std::time::Instant::now();
        let (np, nk, nth) = (self.np, self.nk, self.nth);
        let mut mode = vec![0u32; np];
        let mut zero = vec![];
        for i in 0..np {
            self.wlv[i] = wlev[i];
            self.dw[i] = (self.wlv[i] - self.zb[i]).max(0.0);
            if self.deep[i] {
                continue;
            }
            let dry = self.mapst2[i] & 2 == 2;
            if self.wlv[i] - self.zb[i] <= 0.0 {
                mode[i] = 1;
                if !dry {
                    zero.push(i as u32);
                    self.mapst2[i] |= 2;
                    self.mapsta[i] = -self.mapsta[i].abs();
                }
                continue;
            }
            if dry {
                mode[i] = 1;
                self.mapst2[i] &= !2;
                zero.push(i as u32);
                if self.mapst2[i] == 0 {
                    self.mapsta[i] = self.mapsta[i].abs();
                }
                continue;
            }
            mode[i] = if self.mapsta[i] < 0 { 1 } else { 2 };
        }
        self.timers.level_host += t_host.elapsed().as_secs_f64();
        self.zero_nodes(&zero);
        self.d_dw = self.upf(&self.dw);
        let d_mode = self.client.create_from_slice(u32::as_bytes(&mode));
        let (c, d) = self.dims(np);
        if let Some(tl) = self.tl.as_ref() {
            unsafe {
                prop_tl::ulev_node_tl::launch_unchecked::<F>(
                    &self.client,
                    c.clone(),
                    d,
                    address(nk * np * nth),
                    bfl(&self.d_va, nk * np * nth),
                    bfl(&tl.d_vad, nk * np * nth),
                    bf(&self.d_wn, (nk + 2) * np),
                    bf(&self.d_cg, (nk + 2) * np),
                    bf(&self.d_dw, np),
                    bf(&d_mode, np),
                    bf(&self.d_sig, nk + 2),
                    bf(&self.d_dsip, nk + 2),
                    self.dmin,
                    self.sp.fachfa,
                    np,
                    nk,
                    nth,
                );
            }
        } else {
            unsafe {
                prop::ulev_node::launch_unchecked::<F>(
                    &self.client,
                    c,
                    d,
                    address(nk * np * nth),
                    bfl(&self.d_va, nk * np * nth),
                    bf(&self.d_wn, (nk + 2) * np),
                    bf(&self.d_cg, (nk + 2) * np),
                    bf(&self.d_dw, np),
                    bf(&d_mode, np),
                    bf(&self.d_sig, nk + 2),
                    bf(&self.d_dsip, nk + 2),
                    self.dmin,
                    self.sp.fachfa,
                    np,
                    nk,
                    nth,
                );
            }
        }
        if self.profile {
            let remapped = self.download_u32(&d_mode).iter().filter(|&&m| m == 3).count();
            eprintln!("{}: level from {tln}, {remapped} nodes remapped, {} reset", self.time, zero.len());
        }
        self.upload_flags();
        self.depth_kernels();
    }

    // -----------------------------------------------------------------------
    // Propagation
    // -----------------------------------------------------------------------

    /// Ring nodes (at least one, the size of the dummy ring buffers).
    fn nrn1(&self) -> usize {
        self.rg.as_ref().map_or(1, |r| r.nrn.max(1))
    }

    /// The ring part of a geographic sub-step of a grid with direction
    /// frames: [`prop::ring_tri_x4`] of `u` into `utr`, then
    /// [`prop::ring_node_x4`] into `st` (read by the node update).
    fn ring_sub(&self, u: &Handle, utr: &Handle, st: &Handle, ik: usize, sub: u32) {
        let Some(r) = self.rg.as_ref() else { return };
        let (np, ne, nk, nth) = (self.np, self.ne, self.nk, self.nth);
        let (nspec, n) = (nk * nth, np * nth);
        let (c, d) = self.dims(3 * r.nr * (nth / 4));
        unsafe {
            prop::ring_tri_x4::launch_unchecked::<F>(
                &self.client,
                c,
                d,
                bf(u, n),
                bf(utr, 3 * r.nr * nth),
                bf(&r.d_rcoef, nk * 3 * r.nr * 12),
                bf(&r.d_rccoef, 18 * r.nr),
                bf(&self.d_ecos, nth),
                bf(&self.d_esin, nth),
                bf(&self.d_iter, nspec),
                bf(&self.d_ine, 3 * ne),
                bf(&r.d_rtri, r.nr),
                bf(&r.d_rratio, 9 * r.nr),
                bf(&r.d_rshift, 9 * r.nr),
                bf(&r.d_rw, 9 * r.nr),
                r.nr,
                ik,
                sub,
                nth,
            );
        }
        let (c, d) = self.dims(r.nrn * (nth / 4));
        unsafe {
            prop::ring_node_x4::launch_unchecked::<F>(
                &self.client,
                c,
                d,
                bf(u, n),
                bf(utr, 3 * r.nr * nth),
                bf(&r.d_rcoef, nk * 3 * r.nr * 12),
                bf(&r.d_rccoef, 18 * r.nr),
                bf(&self.d_ecos, nth),
                bf(&self.d_esin, nth),
                bf(&r.d_rnodes, r.nrn),
                bf(&r.d_rstart, r.nrn + 1),
                bf(&r.d_rslot, 3 * r.nr),
                bf(st, r.nrn * nth),
                r.nrn,
                r.nr,
                ik,
                nth,
            );
        }
    }

    /// `ITER(ik, ith)` of every component (device), and its copy on the host.
    pub fn compute_iter(&mut self) {
        if let Some(u) = self.uq.as_ref() {
            // the sub-steps of W3XYP3 (NTLOC of UqState::set_step)
            self.iter_host = u.ntloc.iter().map(|&n| n as u32).collect();
            return;
        }
        let (np, ne, nk, nth) = (self.np, self.ne, self.nk, self.nth);
        let lanes = self.cfg.lanes;
        let stride = self.pstride;
        let need = if self.cfg.bccfl { prop::FLAG_WET } else { prop::FLAG_INTERIOR | prop::FLAG_WET };
        // frequency by frequency, with the coefficients of each
        for ik in 0..nk {
            self.coef_for(ik);
            let (c, d) = self.dims((nth / 4) * lanes);
            unsafe {
                prop::iter_partial::launch_unchecked::<F>(
                    &self.client,
                    c,
                    d,
                    bf(&self.d_coef, ne * 12),
                    bf(&self.d_ccoef, ne * 6),
                    bf(&self.d_ecos, nth),
                    bf(&self.d_esin, nth),
                    bf(&self.d_si, np),
                    bf(&self.d_nflag, np),
                    bf(&self.d_start, np + 1),
                    bf(&self.d_slot, 3 * ne),
                    bf(&self.d_partial, nk * nth * stride),
                    need,
                    np,
                    ne,
                    1,
                    ik,
                    lanes,
                    stride,
                    nth,
                );
            }
            // the ring nodes with their whole fan, in the lanes after `lanes`
            let Some(r) = self.rg.as_ref() else { continue };
            let (c, d) = self.dims((nth / 4) * r.rlanes);
            unsafe {
                prop::ring_iter::launch_unchecked::<F>(
                    &self.client,
                    c,
                    d,
                    bf(&self.d_coef, ne * 12),
                    bf(&self.d_ccoef, ne * 6),
                    bf(&r.d_rcoef, nk * 3 * r.nr * 12),
                    bf(&r.d_rccoef, 18 * r.nr),
                    bf(&self.d_ecos, nth),
                    bf(&self.d_esin, nth),
                    bf(&self.d_si, np),
                    bf(&self.d_nflag, np),
                    bf(&self.d_start, np + 1),
                    bf(&self.d_slot, 3 * ne),
                    bf(&r.d_rnodes, r.nrn),
                    bf(&r.d_rstart, r.nrn + 1),
                    bf(&r.d_rslot, 3 * r.nr),
                    bf(&self.d_partial, nk * nth * stride),
                    need,
                    r.nrn,
                    ne,
                    r.nr,
                    1,
                    ik,
                    lanes,
                    r.rlanes,
                    stride,
                    nth,
                );
            }
        }
        let (c, d) = self.dims(nk * nth);
        unsafe {
            prop::iter_finish::launch_unchecked::<F>(
                &self.client,
                c,
                d,
                bf(&self.d_partial, nk * nth * stride),
                bf(&self.d_iter, nk * nth),
                bf(&self.d_dtk, nk * nth),
                self.cfg.dtg,
                stride,
                nk * nth,
            );
        }
        self.iter_host = self.download_u32(&self.d_iter);
        if self.rg.is_some() {
            // a ring node reads other directions of its neighbours at the
            // same sub-step: every direction of a frequency takes the largest
            for ik in 0..nk {
                let m = self.max_iter(ik);
                self.iter_host[ik * nth..(ik + 1) * nth].iter_mut().for_each(|it| *it = m);
            }
            // DT / ITER in the precision of the model, as iter_finish
            let dt = sca::<F>(self.cfg.dtg);
            let dtk: Vec<F> = self.iter_host.iter().map(|&it| dt / <F as crate::backend::Scalar>::of_f64(it as f64)).collect();
            self.d_iter = self.client.create_from_slice(u32::as_bytes(&self.iter_host));
            self.d_dtk = upload(&self.client, F::as_bytes(&dtk));
        }
    }

    /// Frequency sweeps of frequency `ik` in the current step: `max_θ ITER`.
    pub fn max_iter(&self, ik: usize) -> u32 {
        *self.iter_host[ik * self.nth..(ik + 1) * self.nth].iter().max().unwrap()
    }

    /// One call of `W3KTP3` on every active node, in the order of `ITSTEP`.
    pub fn ktp3(&mut self, facth: f32, fack: f32) {
        let k_first = self.itstep % 2 == 0;
        if k_first {
            self.ktp3_k(fack);
            self.ktp3_theta_timed(facth);
        } else {
            self.ktp3_theta_timed(facth);
            self.ktp3_k(fack);
        }
    }

    /// [`Model::ktp3_theta`], timed apart from the k part when profiling.
    fn ktp3_theta_timed(&mut self, facth: f32) {
        if !self.profile {
            self.ktp3_theta(facth);
            return;
        }
        self.sync();
        let t = std::time::Instant::now();
        self.ktp3_theta(facth);
        self.sync();
        self.timers.ktp3_theta += t.elapsed().as_secs_f64();
    }

    /// Refraction part of `W3KTP3` (`W3QCK1` in direction, periodic).
    pub fn ktp3_theta(&self, facth: f32) {
        if !self.cfg.flcth {
            return;
        }
        let (np, nk, nth) = (self.np, self.nk, self.nth);
        // rows staged in shared memory: keep block (nth + 1) values within 48 KiB
        let arrays = if self.tl.is_some() { 2 } else { 1 };
        let mut tb = self.cfg.block as usize;
        while tb > 32 && arrays * tb * (nth + 1) * std::mem::size_of::<F>() > 48 * 1024 {
            tb /= 2;
        }
        let c = CubeCount::Static((np * nk).div_ceil(tb) as u32, 1, 1);
        let d = CubeDim::new_1d(tb as u32);
        let flcur = if self.cur.is_some() { 1.0 } else { 0.0 };
        if let Some(tl) = self.tl.as_ref() {
            unsafe {
                prop_tl::ktp3_theta_tl::launch_unchecked::<F>(
                    &self.client,
                    c,
                    d,
                    address(nk * np * nth),
                    bfl(&self.d_va, nk * np * nth),
                    bfl(&tl.d_vad, nk * np * nth),
                    bf(&self.d_wn, (nk + 2) * np),
                    bf(&self.d_cg, (nk + 2) * np),
                    bf(&self.d_sig, nk + 2),
                    bf(&self.d_dw, np),
                    bf(&self.d_dddx, np),
                    bf(&self.d_dddy, np),
                    bf(&self.d_dcxdx, np),
                    bf(&self.d_dcxdy, np),
                    bf(&self.d_dcydx, np),
                    bf(&self.d_dcydy, np),
                    bf(&self.d_cthg0, np),
                    bf(&self.d_nflag, np),
                    bf(&self.d_ecos, nth),
                    bf(&self.d_esin, nth),
                    bf(&self.d_es2, nth),
                    bf(&self.d_ec2, nth),
                    bf(&self.d_esc, nth),
                    facth,
                    self.cfg.ctmax,
                    flcur,
                    self.dmin,
                    np,
                    nk,
                    nth,
                    tb,
                );
            }
            return;
        }
        unsafe {
            prop::ktp3_theta::launch_unchecked::<F>(
                &self.client,
                c,
                d,
                address(nk * np * nth),
                bfl(&self.d_va, nk * np * nth),
                bf(&self.d_wn, (nk + 2) * np),
                bf(&self.d_cg, (nk + 2) * np),
                bf(&self.d_sig, nk + 2),
                bf(&self.d_dw, np),
                bf(&self.d_dddx, np),
                bf(&self.d_dddy, np),
                bf(&self.d_dcxdx, np),
                bf(&self.d_dcxdy, np),
                bf(&self.d_dcydx, np),
                bf(&self.d_dcydy, np),
                bf(&self.d_cthg0, np),
                bf(&self.d_nflag, np),
                bf(&self.d_ecos, nth),
                bf(&self.d_esin, nth),
                bf(&self.d_es2, nth),
                bf(&self.d_ec2, nth),
                bf(&self.d_esc, nth),
                facth,
                self.cfg.ctmax,
                flcur,
                self.dmin,
                np,
                nk,
                nth,
                tb,
            );
        }
    }

    /// Frequency-shift part of `W3KTP3` (`W3QCK2` in wavenumber).
    pub fn ktp3_k(&self, fack: f32) {
        if !self.cfg.flck {
            return;
        }
        let (np, nk, nth) = (self.np, self.nk, self.nth);
        let (c, d) = self.dims(np * nth);
        if let Some(tl) = self.tl.as_ref() {
            unsafe {
                prop_tl::ktp3_k_tl::launch_unchecked::<F>(
                    &self.client,
                    c,
                    d,
                    address(nk * np * nth),
                    bfl(&self.d_va, nk * np * nth),
                    bfl(&tl.d_vad, nk * np * nth),
                    bf(&self.d_wn, (nk + 2) * np),
                    bf(&self.d_cg, (nk + 2) * np),
                    bf(&self.d_sig, nk + 2),
                    bf(&self.d_dsip, nk + 2),
                    bf(&self.d_dw, np),
                    bf(&self.d_dddx, np),
                    bf(&self.d_dddy, np),
                    bf(&self.d_cx, np),
                    bf(&self.d_cy, np),
                    bf(&self.d_dcxdx, np),
                    bf(&self.d_dcxdy, np),
                    bf(&self.d_dcydx, np),
                    bf(&self.d_dcydy, np),
                    bf(&self.d_nflag, np),
                    bf(&self.d_es2, nth),
                    bf(&self.d_ec2, nth),
                    bf(&self.d_esc, nth),
                    fack,
                    self.cfg.ctmax,
                    self.sp.fachfa,
                    self.dmin,
                    np,
                    nk,
                    nth,
                );
            }
            return;
        }
        unsafe {
            prop::ktp3_k::launch_unchecked::<F>(
                &self.client,
                c,
                d,
                address(nk * np * nth),
                bfl(&self.d_va, nk * np * nth),
                bf(&self.d_wn, (nk + 2) * np),
                bf(&self.d_cg, (nk + 2) * np),
                bf(&self.d_sig, nk + 2),
                bf(&self.d_dsip, nk + 2),
                bf(&self.d_dw, np),
                bf(&self.d_dddx, np),
                bf(&self.d_dddy, np),
                bf(&self.d_cx, np),
                bf(&self.d_cy, np),
                bf(&self.d_dcxdx, np),
                bf(&self.d_dcxdy, np),
                bf(&self.d_dcydx, np),
                bf(&self.d_dcydy, np),
                bf(&self.d_nflag, np),
                bf(&self.d_es2, nth),
                bf(&self.d_ec2, nth),
                bf(&self.d_esc, nth),
                fack,
                self.cfg.ctmax,
                self.sp.fachfa,
                self.dmin,
                np,
                nk,
                nth,
            );
        }
    }

    /// `PDLIB_W3XYPUG` for every direction of frequency `ik`.
    pub fn geographic(&mut self, ik: usize) {
        self.coef_for(ik);
        if let Some(u) = self.uq.as_ref() {
            let (dt0, dtn) = self.boundary_rd();
            let bnd = (self.nbnd > 0).then(|| crate::prop_uq::UqBoundary {
                bsea: &self.d_bnode,
                nbnd: self.nbnd,
                bb0: &self.d_bb0,
                bbn: &self.d_bbn,
                dt0,
                dtn,
                dbb: self.tl_bb.as_ref().map(|(a, b)| (a, b)),
            });
            let secs = (self.time.secs() - Time(self.time.0, 0).secs()) as f64;
            let p = &u.pg.params;
            let n = u.geographic(
                &self.client,
                &self.d_va,
                self.tl.as_ref().map(|t| &t.d_vad),
                &self.d_cg,
                &self.d_cx,
                &self.d_cy,
                self.cur.is_some(),
                self.np,
                ik,
                secs,
                self.cfg.dtg as f64,
                self.cfg.flcx && p.flcx,
                self.cfg.flcx && p.flcy,
                bnd.as_ref(),
                self.cfg.block,
            );
            self.timers.sweeps += n as u64;
            return;
        }
        if self.tl.is_some() {
            self.geographic_tl(ik);
            return;
        }
        let (np, ne, nk, nth) = (self.np, self.ne, self.nk, self.nth);
        let nspec = nk * nth;
        let n = np * nth;
        let (c, d) = self.dims(n);
        unsafe {
            prop::va_to_ac::launch_unchecked::<F>(
                &self.client,
                c.clone(),
                d,
                address(nk * n),
                bfl(&self.d_va, nk * n),
                bf(&self.d_ac, n),
                bf(&self.d_cg, (nk + 2) * np),
                bf(&self.d_clats, np),
                np,
                ik,
                nth,
            );
        }
        let (rd10, rd20) = self.boundary_rd();
        let nb1 = self.nbnd.max(1);
        let (ct, dt) = self.dims(ne * (nth / 4));
        let (cn, dn) = self.dims(np * (nth / 4));
        let nsub = self.max_iter(ik);
        for sub in 0..nsub {
            unsafe {
                prop::geo_tri_x4::launch_unchecked::<F>(
                    &self.client,
                    ct.clone(),
                    dt,
                    bf(&self.d_ac, n),
                    bf(&self.d_ut, ne * nth),
                    bf(&self.d_coef, ne * 12),
                    bf(&self.d_ccoef, ne * 6),
                    bf(&self.d_ecos, nth),
                    bf(&self.d_esin, nth),
                    bf(&self.d_iter, nspec),
                    bf(&self.d_ine, 3 * ne),
                    ne,
                    ik,
                    sub,
                    nth,
                );
                if let Some(r) = self.rg.as_ref() {
                    self.ring_sub(&self.d_ac, &r.d_utr, &self.d_strg, ik, sub);
                }
                prop::geo_node_x4::launch_unchecked::<F>(
                    &self.client,
                    cn.clone(),
                    dn,
                    bf(&self.d_ac, n),
                    bf(&self.d_ac2, n),
                    bf(&self.d_ut, ne * nth),
                    bf(&self.d_coef, ne * 12),
                    bf(&self.d_ccoef, ne * 6),
                    bf(&self.d_ecos, nth),
                    bf(&self.d_esin, nth),
                    bf(&self.d_dtk, nspec),
                    bf(&self.d_iter, nspec),
                    bf(&self.d_si_inv, np),
                    bf(&self.d_mlo, np),
                    bf(&self.d_mhi, np),
                    bf(&self.d_start, np + 1),
                    bf(&self.d_slot, 3 * ne),
                    bf(&self.d_ridx, np),
                    bf(&self.d_strg, self.nrn1() * nth),
                    bf(&self.d_bidx, np),
                    bf(&self.d_bb0, nb1 * nspec),
                    bf(&self.d_bbn, nb1 * nspec),
                    bf(&self.d_clats, np),
                    rd10,
                    rd20,
                    self.cfg.dtg,
                    np,
                    ne,
                    nspec,
                    ik,
                    sub,
                    nth,
                );
            }
            std::mem::swap(&mut self.d_ac, &mut self.d_ac2);
            self.timers.sweeps += 1;
        }
        unsafe {
            prop::ac_to_va::launch_unchecked::<F>(
                &self.client,
                c,
                d,
                address(nk * n),
                bf(&self.d_ac, n),
                bfl(&self.d_va, nk * n),
                bf(&self.d_cg, (nk + 2) * np),
                bf(&self.d_clats, np),
                np,
                ik,
                nth,
            );
        }
    }

    /// [`Model::geographic`] with the tangent: the triangle values of the
    /// values and of the tangent, then the node update of both (zero tangent
    /// at the open-boundary nodes).
    fn geographic_tl(&mut self, ik: usize) {
        self.coef_for(ik);
        let (np, ne, nk, nth) = (self.np, self.ne, self.nk, self.nth);
        let nspec = nk * nth;
        let n = np * nth;
        let (c, d) = self.dims(n);
        let (rd10, rd20) = self.boundary_rd();
        let nb1 = self.nbnd.max(1);
        let (ct, dt) = self.dims(ne * (nth / 4));
        let (cn, dn) = self.dims(np * (nth / 4));
        let nsub = self.max_iter(ik);
        let mut tl = self.tl.take().expect("tangent state");
        unsafe {
            prop::va_to_ac::launch_unchecked::<F>(
                &self.client,
                c.clone(),
                d,
                address(nk * n),
                bfl(&self.d_va, nk * n),
                bf(&self.d_ac, n),
                bf(&self.d_cg, (nk + 2) * np),
                bf(&self.d_clats, np),
                np,
                ik,
                nth,
            );
            prop::va_to_ac::launch_unchecked::<F>(
                &self.client,
                c.clone(),
                d,
                address(nk * n),
                bfl(&tl.d_vad, nk * n),
                bf(&tl.d_dac, n),
                bf(&self.d_cg, (nk + 2) * np),
                bf(&self.d_clats, np),
                np,
                ik,
                nth,
            );
        }
        for sub in 0..nsub {
            unsafe {
                for (u, ut) in [(&self.d_ac, &self.d_ut), (&tl.d_dac, &tl.d_dut)] {
                    prop::geo_tri_x4::launch_unchecked::<F>(
                        &self.client,
                        ct.clone(),
                        dt,
                        bf(u, n),
                        bf(ut, ne * nth),
                        bf(&self.d_coef, ne * 12),
                        bf(&self.d_ccoef, ne * 6),
                        bf(&self.d_ecos, nth),
                        bf(&self.d_esin, nth),
                        bf(&self.d_iter, nspec),
                        bf(&self.d_ine, 3 * ne),
                        ne,
                        ik,
                        sub,
                        nth,
                    );
                }
                if let Some(r) = self.rg.as_ref() {
                    self.ring_sub(&self.d_ac, &r.d_utr, &self.d_strg, ik, sub);
                    self.ring_sub(&tl.d_dac, &r.d_dutr, &self.d_dstrg, ik, sub);
                }
                prop_tl::geo_node_x4_tl::launch_unchecked::<F>(
                    &self.client,
                    cn.clone(),
                    dn,
                    bf(&self.d_ac, n),
                    bf(&tl.d_dac, n),
                    bf(&self.d_ac2, n),
                    bf(&tl.d_dac2, n),
                    bf(&self.d_ut, ne * nth),
                    bf(&tl.d_dut, ne * nth),
                    bf(&self.d_coef, ne * 12),
                    bf(&self.d_ccoef, ne * 6),
                    bf(&self.d_ecos, nth),
                    bf(&self.d_esin, nth),
                    bf(&self.d_dtk, nspec),
                    bf(&self.d_iter, nspec),
                    bf(&self.d_si_inv, np),
                    bf(&self.d_mlo, np),
                    bf(&self.d_mhi, np),
                    bf(&self.d_start, np + 1),
                    bf(&self.d_slot, 3 * ne),
                    bf(&self.d_ridx, np),
                    bf(&self.d_strg, self.nrn1() * nth),
                    bf(&self.d_dstrg, self.nrn1() * nth),
                    bf(&self.d_bidx, np),
                    bf(&self.d_bb0, nb1 * nspec),
                    bf(&self.d_bbn, nb1 * nspec),
                    bf(&self.d_clats, np),
                    rd10,
                    rd20,
                    self.cfg.dtg,
                    np,
                    ne,
                    nspec,
                    ik,
                    sub,
                    nth,
                );
            }
            std::mem::swap(&mut self.d_ac, &mut self.d_ac2);
            std::mem::swap(&mut tl.d_dac, &mut tl.d_dac2);
            self.timers.sweeps += 1;
        }
        unsafe {
            prop_tl::ac_to_va_tl::launch_unchecked::<F>(
                &self.client,
                c.clone(),
                d,
                address(nk * n),
                bf(&self.d_ac, n),
                bf(&tl.d_dac, n),
                bfl(&tl.d_vad, nk * n),
                bf(&self.d_cg, (nk + 2) * np),
                bf(&self.d_clats, np),
                np,
                ik,
                nth,
            );
            prop::ac_to_va::launch_unchecked::<F>(
                &self.client,
                c,
                d,
                address(nk * n),
                bf(&self.d_ac, n),
                bfl(&self.d_va, nk * n),
                bf(&self.d_cg, (nk + 2) * np),
                bf(&self.d_clats, np),
                np,
                ik,
                nth,
            );
        }
        self.tl = Some(tl);
    }

    fn tick(&mut self, what: usize, t: &mut std::time::Instant) {
        if self.profile {
            self.sync();
        }
        let e = t.elapsed().as_secs_f64();
        match what {
            0 => self.timers.forcing += e,
            1 => self.timers.iter += e,
            2 => self.timers.ktp3 += e,
            3 => self.timers.geographic += e,
            5 => self.timers.sources += e,
            6 => self.timers.iceref += e,
            _ => self.timers.outputs += e,
        }
        *t = std::time::Instant::now();
    }

    /// Profiling: the numbers of source sub-steps of the step by wind class
    /// ([`Timers::substep_nodes`]), from the mean dynamic step of each node.
    fn substep_stats(&mut self) {
        let dt = self.download_f64(&self.d_dtdyn);
        let u = self.download_f64(&self.d_u10);
        let dtg = self.cfg.dtg as f64;
        for (i, &d) in dt.iter().enumerate() {
            if d <= 0.0 || self.mapsta[i] != 1 {
                continue;
            }
            let n = (dtg / d).round();
            let c = SUBSTEP_U10.iter().rposition(|&b| u[i] >= b).unwrap_or(0);
            self.timers.substep_nodes[c] += 1.0;
            self.timers.substep_sum[c] += n;
            self.timers.substep_max = self.timers.substep_max.max(n);
        }
    }

    /// First part of a global step of `W3WAVE`: time, forcing, boundary,
    /// ice, levels and the sub-cycling count. Returns `(NTLOC, ITLOCH, FACTH, FACK)`.
    pub fn prepare(&mut self) -> Result<(usize, usize, f32, f32)> {
        let h0 = std::time::Instant::now();
        let w0 = self.timers.host_wait;
        let mut t = std::time::Instant::now();
        let t_start = self.time;
        // ww3_shel reads fields at the start of each W3WAVE call; calls start
        // at every field or output time, and at other step starts no record
        // is due, so reading at every step start is equivalent.
        self.read_fields(t_start)?;
        if self.uq.is_some() {
            self.uq_step(t_start);
        } else if self.ug_steps.is_some() {
            let ts = t_start.secs();
            let end = self.call_end(ts);
            self.cfg.dtg = self.ug_steps.as_mut().expect("steps").next(ts, end);
        }
        let dtg = self.cfg.dtg;
        self.time = Time::from_secs(t_start.secs() + dtg as i64);
        self.itstep += 1;
        self.update_currents();
        self.update_wind();
        self.update_boundary()?;
        self.apply_boundary();
        self.update_ice()?;
        self.update_level()?;
        if self.uq.is_some() {
            self.uq_substeps();
        }
        self.tick(0, &mut t);
        self.compute_iter();
        self.tick(1, &mut t);
        let ntloc = 1 + ((dtg / self.cfg.dtkth - 0.001) as i64).max(0) as usize;
        let facth = dtg / (self.sp.dth * ntloc as f32);
        let fack = dtg / ntloc as f32;
        let day0 = Time(self.time.0, 0).secs();
        let istep = ((self.time.secs() - day0) as f64 / dtg as f64).round() as i64;
        let itloch = ((ntloc as i64 + 1 - istep.rem_euclid(2)) / 2) as usize;
        self.timers.host_prepare += h0.elapsed().as_secs_f64() - (self.timers.host_wait - w0);
        Ok((ntloc, itloch, facth, fack))
    }

    /// Second part: spectral, geographic, spectral propagation.
    pub fn propagate(&mut self, ntloc: usize, itloch: usize, facth: f32, fack: f32) {
        let mut t = std::time::Instant::now();
        for _ in 0..itloch {
            self.ktp3(facth, fack);
        }
        self.tick(2, &mut t);
        if self.cfg.flcx {
            for ik in 0..self.nk {
                self.geographic(ik);
            }
        }
        self.tick(3, &mut t);
        for _ in itloch..ntloc {
            self.ktp3(facth, fack);
        }
        self.tick(2, &mut t);
    }

    /// The UQ scheme of the run, if any ([`Model::new_uq`]).
    pub fn uq(&self) -> Option<&crate::prop_uq::UqState<F>> {
        self.uq.as_ref()
    }

    /// For the checks of the UQ scheme: boundary spectra `BBPI / CG` at every
    /// point of `MAPSTA = 2` (`b0`, `bn`, `[b nspec + isp]`, the points in
    /// the order of the nodes) at the times `t0`, `tn`, in place of those of
    /// a nest file. Returns the boundary nodes.
    pub fn set_test_boundary(&mut self, b0: &[f32], bn: &[f32], t0: Time, tn: Time) -> Result<Vec<u32>> {
        let nspec = self.nk * self.nth;
        let bnode: Vec<u32> = (0..self.np).filter(|&i| self.iobp[i] == 2).map(|i| i as u32).collect();
        anyhow::ensure!(!bnode.is_empty() && b0.len() == bnode.len() * nspec && bn.len() == b0.len(), "boundary spectra of {} values for {} points", b0.len(), bnode.len());
        let mut bidx = vec![u32::MAX; self.np];
        for (b, &i) in bnode.iter().enumerate() {
            bidx[i as usize] = b as u32;
        }
        self.nbnd = bnode.len();
        self.d_bnode = self.client.create_from_slice(u32::as_bytes(&bnode));
        self.d_bidx = self.client.create_from_slice(u32::as_bytes(&bidx));
        self.bbpi0 = b0.to_vec();
        self.bbpin = bn.to_vec();
        self.d_bb0 = self.upf(b0);
        self.d_bbn = self.upf(bn);
        self.tbpi0 = Some(t0);
        self.tbpin = Some(tn);
        self.bnode = bnode.clone();
        Ok(bnode)
    }

    /// The group velocities `CG[ik][node]` on the device (`ik = 0 .. NK+1`).
    pub fn cg_handle(&self) -> &Handle {
        &self.d_cg
    }

    /// The boundary points of a grid fed by another one (`ww3_multi`): the
    /// points of `MAPSTA = 2` (in the order of the nodes, WW3's order of
    /// the boundary points), with no data yet. Returns their number.
    pub fn uq_boundary_init(&mut self) -> usize {
        let nspec = self.nk * self.nth;
        let bnode: Vec<u32> = (0..self.np).filter(|&i| self.iobp[i] == 2).map(|i| i as u32).collect();
        let mut bidx = vec![u32::MAX; self.np];
        for (b, &i) in bnode.iter().enumerate() {
            bidx[i as usize] = b as u32;
        }
        let nb = bnode.len();
        self.nbnd = nb;
        if nb > 0 {
            self.d_bnode = self.client.create_from_slice(u32::as_bytes(&bnode));
            self.d_bidx = self.client.create_from_slice(u32::as_bytes(&bidx));
            let z = vec![0.0; nb * nspec];
            self.d_bb0 = self.upd(&z);
            self.d_bbn = self.upd(&z);
            if self.tl.is_some() {
                self.tl_bb = Some((self.upd(&z), self.upd(&z)));
            }
        }
        self.bnode = bnode;
        self.tbpi0 = None;
        self.tbpin = None;
        nb
    }

    /// New boundary data of a grid fed by another one at time `t`
    /// (`WMIOBG` then `W3UBPT`): `BBPI0` takes the previous `BBPIN`, which
    /// becomes `bbn` (`BBPI / CG`, `[b nspec + isp]`), and likewise their
    /// tangents with `dbbn`; `TBPI0 = TBPIN`, `TBPIN = t` (both `t` the first
    /// time).
    pub fn uq_push_boundary(&mut self, bbn: Handle, dbbn: Option<Handle>, t: Time) {
        self.d_bb0 = std::mem::replace(&mut self.d_bbn, bbn);
        if let (Some((b0, bn)), Some(d)) = (self.tl_bb.as_mut(), dbbn) {
            *b0 = std::mem::replace(bn, d);
        }
        self.tbpi0 = Some(self.tbpin.unwrap_or(t));
        self.tbpin = Some(t);
    }

    /// Mask the nodes `nodes` for good (`MAPST2 + bit`, `MAPSTA < 0`), as
    /// the inferred land of `ww3_multi` (`bit` 4), then update the flags and
    /// the maps.
    pub fn mask_points(&mut self, nodes: &[u32], bit: i32) {
        for &i in nodes {
            let i = i as usize;
            self.mapst2[i] |= bit;
            self.mapsta[i] = -self.mapsta[i].abs();
        }
        self.upload_flags();
    }

    /// The device buffer of the tangent of the spectra in a tangent run
    /// (layout of [`Model::d_va`]), for the checks.
    pub fn tangent_handle(&self) -> Option<&Handle> {
        self.tl.as_ref().map(|tl| &tl.d_vad)
    }

    /// The global step of `W3WAVE` from `t` (section 2) into
    /// [`Config::dtg`]: a call ends at the next hour (the outputs) or at the
    /// next time of a forcing field, whichever comes first.
    fn uq_step(&mut self, t: Time) {
        let ts = t.secs();
        let end = self.call_end(ts);
        let u = self.uq.as_mut().expect("UQ scheme");
        self.cfg.dtg = u.steps.next(ts, end);
    }

    /// The end (s) of a call of `W3WAVE` starting at `ts` (s): the next
    /// hour (the outputs), field time or [`Model::step_end`].
    fn call_end(&self, ts: i64) -> i64 {
        let mut end = (ts.div_euclid(3600) + 1) * 3600;
        let lev = self.lev.as_ref().and_then(|f| f.tnext());
        let ice = self.ice.as_ref().and_then(|f| f.tnext());
        for tn in [self.tcn, self.twn, lev, ice].into_iter().flatten() {
            if tn.secs() > ts {
                end = end.min(tn.secs());
            }
        }
        if let Some(c) = self.step_end {
            end = end.min(c.secs());
        }
        end
    }

    /// The sub-steps of `W3XYP3` for the step (`NTLOC` from the deep-water
    /// group velocities and the extreme currents of the step).
    fn uq_substeps(&mut self) {
        let tw = std::time::Instant::now();
        let cur = if self.cur.is_some() { Some((self.download_f64(&self.d_cx), self.download_f64(&self.d_cy))) } else { None };
        self.timers.host_wait += tw.elapsed().as_secs_f64();
        let dtg = self.cfg.dtg as f64;
        let u = self.uq.as_mut().expect("UQ scheme");
        u.set_step(&self.client, dtg, cur.as_ref().map(|(x, y)| (x.as_slice(), y.as_slice())));
    }

    /// One global step of `W3WAVE`.
    pub fn step(&mut self) -> Result<()> {
        let (ntloc, itloch, facth, fack) = self.prepare()?;
        self.propagate(ntloc, itloch, facth, fack);
        self.nonfinite_report("propagate");
        self.sources();
        self.nonfinite_report("srce");
        Ok(())
    }

    /// The spectra of the nodes `nodes` (`[(j nk + ik) nth + ith]`, in
    /// double precision) and, in a tangent run, their tangents.
    pub fn probe(&self, nodes: &[u32]) -> (Vec<f64>, Option<Vec<f64>>) {
        let (np, nk, nth) = (self.np, self.nk, self.nth);
        let nn = nodes.len();
        let n = nn * nk * nth;
        let d_nodes = self.client.create_from_slice(u32::as_bytes(nodes));
        let gather = |src: &Handle| -> Vec<f64> {
            let out = self.client.empty(n * std::mem::size_of::<F>());
            let (c, d) = self.dims(n);
            unsafe {
                prop::gather_nodes::launch_unchecked::<F>(&self.client, c, d, address(nk * np * nth), bfl(src, nk * np * nth), bf(&d_nodes, nn), bf(&out, n), nn, np, nk, nth);
            }
            self.download_f64(&out)
        };
        let va = gather(&self.d_va);
        let vad = self.tl.as_ref().map(|tl| gather(&tl.d_vad));
        (va, vad)
    }

    /// One global step as [`Model::step`], with the probes of
    /// [`Model::probe`] after each part: the forcing, ice and level updates
    /// (`prepare`), the `W3KTP3` calls before the geographic step
    /// (`ktp3a`), the geographic step (`geo`), the `W3KTP3` calls after it
    /// (`ktp3b`) and `W3SRCE` (`srce`).
    pub fn step_probed(&mut self, nodes: &[u32], check: Option<f64>) -> Result<StepProbe> {
        let mut out = vec![];
        let (ntloc, itloch, facth, fack) = self.prepare()?;
        let (v, d) = self.probe(nodes);
        out.push(("prepare", v, d));
        self.nonfinite_report("prepare");
        for _ in 0..itloch {
            self.ktp3(facth, fack);
        }
        let (v, d) = self.probe(nodes);
        out.push(("ktp3a", v, d));
        self.nonfinite_report("ktp3a");
        if self.cfg.flcx {
            for ik in 0..self.nk {
                self.geographic(ik);
            }
        }
        let (v, d) = self.probe(nodes);
        out.push(("geo", v, d));
        self.nonfinite_report("geo");
        for _ in itloch..ntloc {
            self.ktp3(facth, fack);
        }
        let (v, d) = self.probe(nodes);
        out.push(("ktp3b", v, d));
        self.nonfinite_report("ktp3b");
        let checks = check.and_then(|h| self.check_srce_step(nodes, h));
        self.sources();
        let (v, d) = self.probe(nodes);
        out.push(("srce", v, d));
        self.nonfinite_report("srce");
        Ok((out, checks))
    }

    /// Diagnostic of [`Model::step_probed`] with the environment variable
    /// `HWW3_NANCOUNT` set (to `srce`: after the source terms only): the
    /// number of nodes whose spectrum or tangent spectrum holds a value that
    /// is not finite after the part `phase`, with the first of them and the
    /// frequency of its first such value, on the standard error (the whole
    /// spectra are downloaded).
    fn nonfinite_report(&self, phase: &str) {
        match std::env::var("HWW3_NANCOUNT") {
            Err(_) => return,
            Ok(v) if v == "srce" && phase != "srce" => return,
            _ => {}
        }
        let (np, nk, nth) = (self.np, self.nk, self.nth);
        // ring nodes of a grid with direction frames
        let ridx: Vec<u32> = if self.rg.is_some() { self.download_u32(&self.d_ridx) } else { vec![] };
        let count = |v: &[f64]| -> (usize, usize, Vec<(usize, usize)>) {
            let mut bad = vec![usize::MAX; np];
            for ik in 0..nk {
                for i in 0..np {
                    if bad[i] == usize::MAX && v[(ik * np + i) * nth..(ik * np + i + 1) * nth].iter().any(|x| !x.is_finite()) {
                        bad[i] = ik;
                    }
                }
            }
            let first: Vec<(usize, usize)> = bad.iter().enumerate().filter(|(_, &k)| k != usize::MAX).map(|(i, &k)| (i, k)).take(8).collect();
            let ring = (0..np).filter(|&i| bad[i] != usize::MAX && ridx.get(i).is_some_and(|&j| j != u32::MAX)).count();
            (bad.iter().filter(|&&k| k != usize::MAX).count(), ring, first)
        };
        let (nv, rv, fv) = count(&self.download_f64(&self.d_va));
        let (nd, rd, fd) = match self.tl.as_ref() {
            Some(tl) => count(&self.download_f64(&tl.d_vad)),
            None => (0, 0, vec![]),
        };
        eprintln!(
            "nonfinite {} {phase}: spectrum {nv} nodes ({rv} ring nodes) {fv:?}, tangent {nd} nodes ({rd} ring nodes) (node, frequency) {fd:?}",
            self.time
        );
    }

    /// One-step check of the tangent of `W3SRCE` at the nodes `nodes`, on the
    /// state before the source call (after the propagation): the source
    /// kernels on the inputs of these nodes alone, the tangent of the step
    /// for the incoming tangent spectrum (the parameters and the wind fixed:
    /// the homogeneous part of the tangent), and the central differences of
    /// the value kernel along that spectrum with steps of `h` and `h / 10`
    /// relative to the norm of the spectrum. Per node, in the layout of
    /// [`Model::probe`]: the spectrum, its tangent, the tangent after the
    /// step, the two differences, and the growth factor of the tangent over
    /// the step with each diagnostic mask of `P_TLFREEZE` (1, 2, 4, 8, 16, 32,
    /// 64, 128, 2 | 32, 4 | 8) and with the unstable interactions left out at
    /// `P_TLNLCUT` 8, 4, 2, 1, 0.5, -2, -1 and 0.25, then per node
    /// (`P_TLNLNODE`) at 1, 0.5 and 0.25. `None` without the source terms or
    /// the tangent.
    pub fn check_srce_step(&self, nodes: &[u32], h: f64) -> Option<Vec<[Vec<f64>; 6]>> {
        let k = self.src.as_ref()?;
        self.tl.as_ref()?;
        let (np, nk, nth) = (self.np, self.nk, self.nth);
        let nspec = nk * nth;
        let n = nodes.len();
        let (va, vad) = self.probe(nodes);
        let vad = vad?;
        // the node layout of the probes [(j nk + ik) nth + th] and that of the kernels [(ik n + j) nth + th]
        let to_k = |v: &[f64]| -> Vec<f64> {
            let mut o = vec![0.0; nspec * n];
            for j in 0..n {
                for ik in 0..nk {
                    for th in 0..nth {
                        o[(ik * n + j) * nth + th] = v[(j * nk + ik) * nth + th];
                    }
                }
            }
            o
        };
        let to_n = |v: &[f64]| -> Vec<f64> {
            let mut o = vec![0.0; nspec * n];
            for j in 0..n {
                for ik in 0..nk {
                    for th in 0..nth {
                        o[(j * nk + ik) * nth + th] = v[(ik * n + j) * nth + th];
                    }
                }
            }
            o
        };
        let idx: Vec<usize> = nodes.iter().map(|&x| x as usize).collect();
        let sel = |hd: &Handle| -> Vec<f64> {
            let v = self.download_f64(hd);
            idx.iter().map(|&i| v[i]).collect()
        };
        let sel_k = |hd: &Handle| -> Vec<f64> {
            // [(ik) np + i] for ik = 0 .. NK + 1
            let v = self.download_f64(hd);
            let mut o = vec![0.0; (nk + 2) * n];
            for ik in 0..nk + 2 {
                for (j, &i) in idx.iter().enumerate() {
                    o[ik * n + j] = v[ik * np + i];
                }
            }
            o
        };
        let nflag_all = u32::from_bytes(&self.client.read_one(self.d_nflag.clone()).expect("device read")).to_vec();
        let nflag: Vec<u32> = idx.iter().map(|&i| nflag_all[i]).collect();
        let (wn, cg) = (sel_k(&self.d_wn), sel_k(&self.d_cg));
        let (dw, u10, u10d, ice) = (sel(&self.d_dw), sel(&self.d_u10), sel(&self.d_u10d), sel(&self.d_ice));
        let (d50, psic, lnb) = (sel(&self.d_d50), sel(&self.d_psic), sel(&self.d_lnb));
        let zeros = vec![0.0; n];
        let (d_wn, d_cg, d_dw, d_u10, d_u10d, d_ice, d_d50, d_psic) =
            (self.upd(&wn), self.upd(&cg), self.upd(&dw), self.upd(&u10), self.upd(&u10d), self.upd(&ice), self.upd(&d50), self.upd(&psic));
        let d_lnb = self.upd(&lnb);
        let d_nflag = self.client.create_from_slice(u32::as_bytes(&nflag));
        let run = |v: &[f64], dv: Option<&[f64]>| -> (Vec<f64>, Option<Vec<f64>>) {
            let (d_va, d_ust, d_dt) = (self.upd(&to_k(v)), self.upd(&zeros), self.upd(&zeros));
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
            match dv {
                None => {
                    k.launch(&self.client, &args, self.cfg.dtg, false, n, nk, nth);
                    (to_n(&self.download_f64(&d_va)), None)
                }
                Some(dv) => {
                    let d_vad = self.upd(&to_k(dv));
                    let (d_du, d_dud) = (self.upd(&zeros), self.upd(&zeros));
                    let d_dpar = self.upd(&vec![0.0; crate::sources::NPAR]);
                    let d_dtab = self.upd(&vec![0.0; self.src_ntab]);
                    let targs = TangentArgs { vad: &d_vad, du10: &d_du, du10d: &d_dud, dlnb: &d_du, dpar: &d_dpar, dtauhf: &d_dtab };
                    k.launch_tl(&self.client, &args, &targs, self.cfg.dtg, n, nk, nth);
                    (to_n(&self.download_f64(&d_va)), Some(to_n(&self.download_f64(&d_vad))))
                }
            }
        };
        let (_, tlo) = run(&va, Some(&vad));
        let tlo = tlo?;
        // the growth of the tangent with the contributions of P_TLFREEZE left out, one mask at a time
        let masks: [(u32, f64, f64); 21] = [
            (1, 0.0, 0.0),
            (2, 0.0, 0.0),
            (4, 0.0, 0.0),
            (8, 0.0, 0.0),
            (16, 0.0, 0.0),
            (32, 0.0, 0.0),
            (64, 0.0, 0.0),
            (128, 0.0, 0.0),
            (2 | 32, 0.0, 0.0),
            (4 | 8, 0.0, 0.0),
            (0, 8.0, 0.0),
            (0, 4.0, 0.0),
            (0, 2.0, 0.0),
            (0, 1.0, 0.0),
            (0, 0.5, 0.0),
            (0, -2.0, 0.0),
            (0, -1.0, 0.0),
            (0, 0.25, 0.0),
            (0, 1.0, 1.0),
            (0, 0.5, 1.0),
            (0, 0.25, 1.0),
        ];
        let mut amps = vec![vec![0.0; masks.len()]; n];
        if let Some(tb) = &self.src_tables {
            for (q, &(mk, cut, node)) in masks.iter().enumerate() {
                let mut t2 = tb.clone();
                t2.par[crate::sources::P_TLFREEZE] = mk as f64;
                t2.par[crate::sources::P_TLNLCUT] = cut;
                t2.par[crate::sources::P_TLNLNODE] = node;
                let mut k2 = SourceKernel::<F>::new(&self.client, &t2, self.cfg.units);
                k2.parred = self.cfg.par_red;
                k2.unit_dn = self.cfg.dia_unit_dn;
                k2.gqm_alg = self.cfg.gqm_alg;
                let (d_va, d_ust, d_dt) = (self.upd(&to_k(&va)), self.upd(&zeros), self.upd(&zeros));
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
                let d_vad = self.upd(&to_k(&vad));
                let (d_du, d_dud) = (self.upd(&zeros), self.upd(&zeros));
                let d_dpar = self.upd(&vec![0.0; crate::sources::NPAR]);
                let d_dtab = self.upd(&vec![0.0; self.src_ntab]);
                let targs = TangentArgs { vad: &d_vad, du10: &d_du, du10d: &d_dud, dlnb: &d_du, dpar: &d_dpar, dtauhf: &d_dtab };
                k2.launch_tl(&self.client, &args, &targs, self.cfg.dtg, n, nk, nth);
                let o = to_n(&self.download_f64(&d_vad));
                for (j, amp) in amps.iter_mut().enumerate() {
                    let num: f64 = o[j * nspec..(j + 1) * nspec].iter().map(|x| x * x).sum::<f64>().sqrt();
                    let den: f64 = vad[j * nspec..(j + 1) * nspec].iter().map(|x| x * x).sum::<f64>().sqrt();
                    amp[q] = num / den.max(1e-300);
                }
            }
        }
        let norm = |v: &[f64], j: usize| -> f64 { v[j * nspec..(j + 1) * nspec].iter().map(|x| x * x).sum::<f64>().sqrt() };
        let eps: Vec<f64> = (0..n).map(|j| norm(&va, j) / norm(&vad, j).max(1e-300)).collect();
        let fd = |hh: f64| -> Vec<f64> {
            let shift = |sgn: f64| -> Vec<f64> {
                let mut v = va.clone();
                for j in 0..n {
                    for q in 0..nspec {
                        v[j * nspec + q] += sgn * hh * eps[j] * vad[j * nspec + q];
                    }
                }
                run(&v, None).0
            };
            let (p, m) = (shift(1.0), shift(-1.0));
            let mut o = vec![0.0; nspec * n];
            for j in 0..n {
                for q in 0..nspec {
                    o[j * nspec + q] = (p[j * nspec + q] - m[j * nspec + q]) / (2.0 * hh * eps[j]);
                }
            }
            o
        };
        let (f1, f2) = (fd(h), fd(h / 10.0));
        Some(
            (0..n)
                .map(|j| {
                    let s = |v: &[f64]| v[j * nspec..(j + 1) * nspec].to_vec();
                    [s(&va), s(&vad), s(&tlo), s(&f1), s(&f2), amps[j].clone()]
                })
                .collect(),
        )
    }

    /// Per node of `nodes`: water depth, wind speed and direction, u* and
    /// mean dynamic step of the last source call, ice concentration and
    /// `MAPSTA`.
    pub fn node_scalars(&self, nodes: &[u32]) -> Vec<[f64; 7]> {
        let dw = self.download_f64(&self.d_dw);
        let u = self.download_f64(&self.d_u10);
        let ud = self.download_f64(&self.d_u10d);
        let ust = self.download_f64(&self.d_ust);
        let dt = self.download_f64(&self.d_dtdyn);
        let ice = self.download_f64(&self.d_ice);
        nodes
            .iter()
            .map(|&n| {
                let i = n as usize;
                [dw[i], u[i], ud[i], ust[i], dt[i], ice.get(i).copied().unwrap_or(0.0), self.mapsta[i] as f64]
            })
            .collect()
    }

    /// Milestone M4 prototype (`hww3-prop adj-geo`): one geographic
    /// sub-step of frequency `ik` (the first, `sub = 0`) on the state after
    /// [`Model::prepare`], its value ([`prop::geo_tri_x4()`] then
    /// [`prop::geo_node_x4()`]), its tangent along a random `du`
    /// ([`prop_tl::geo_node_x4_tl()`]) and its hand-written adjoint of a random
    /// `ybar` ([`crate::adjoint`]: the triangle values recomputed, then
    /// [`crate::adjoint::geo_adj_node1()`], [`crate::adjoint::geo_adj_tri()`],
    /// [`crate::adjoint::geo_adj_node2()`]), with the dot-product test and the
    /// mean times of `reps` launches; then, unless `only` is `cubecl`, the
    /// same sub-step as Burn tensor operations
    /// ([`crate::burn_m4::geo_burn`]).
    pub fn adj_geo_check(&mut self, ik: usize, reps: usize, only: &str) -> Result<serde_json::Value> {
        use crate::adjoint::{dot, geo_adj_node1, geo_adj_node2, geo_adj_tri, Lcg};
        if self.rg.is_some() {
            anyhow::bail!("adj-geo: the CubeCL adjoint prototype has no ring triangles (grid with direction frames)");
        }
        self.coef_for(ik);
        use cubecl::prelude::CubeElement;
        let (np, ne, nk, nth) = (self.np, self.ne, self.nk, self.nth);
        let nspec = nk * nth;
        let n = np * nth;
        let sub = 0u32;
        let (c, d) = self.dims(n);
        unsafe {
            prop::va_to_ac::launch_unchecked::<F>(
                &self.client,
                c,
                d,
                address(nk * n),
                bfl(&self.d_va, nk * n),
                bf(&self.d_ac, n),
                bf(&self.d_cg, (nk + 2) * np),
                bf(&self.d_clats, np),
                np,
                ik,
                nth,
            );
        }
        let u = self.download_f64(&self.d_ac);
        let mut rng = Lcg(424123);
        let du: Vec<f64> = rng.vec(n, -1.0, 1.0).iter().zip(&u).map(|(r, x)| r * x).collect();
        let ybar = rng.vec(n, -1.0, 1.0);
        let (d_du, d_ybar) = (self.upd(&du), self.upd(&ybar));
        let fb = std::mem::size_of::<F>();
        let e = |k: usize| self.client.empty(k * fb);
        let (d_out, d_out2, d_dout, d_dut, d_ub, d_stb, d_utb, d_ab) = (e(n), e(n), e(n), e(ne * nth), e(n), e(n), e(ne * nth), e(n));
        let (rd10, rd20) = self.boundary_rd();
        let nb1 = self.nbnd.max(1);
        let (ct, dt) = self.dims(ne * (nth / 4));
        let (cn, dn) = self.dims(np * (nth / 4));
        let tri = |uin: &Handle, ut: &Handle| unsafe {
            prop::geo_tri_x4::launch_unchecked::<F>(
                &self.client,
                ct.clone(),
                dt,
                bf(uin, n),
                bf(ut, ne * nth),
                bf(&self.d_coef, ne * 12),
                bf(&self.d_ccoef, ne * 6),
                bf(&self.d_ecos, nth),
                bf(&self.d_esin, nth),
                bf(&self.d_iter, nspec),
                bf(&self.d_ine, 3 * ne),
                ne,
                ik,
                sub,
                nth,
            );
        };
        let value = || {
            tri(&self.d_ac, &self.d_ut);
            unsafe {
                prop::geo_node_x4::launch_unchecked::<F>(
                    &self.client,
                    cn.clone(),
                    dn,
                    bf(&self.d_ac, n),
                    bf(&d_out, n),
                    bf(&self.d_ut, ne * nth),
                    bf(&self.d_coef, ne * 12),
                    bf(&self.d_ccoef, ne * 6),
                    bf(&self.d_ecos, nth),
                    bf(&self.d_esin, nth),
                    bf(&self.d_dtk, nspec),
                    bf(&self.d_iter, nspec),
                    bf(&self.d_si_inv, np),
                    bf(&self.d_mlo, np),
                    bf(&self.d_mhi, np),
                    bf(&self.d_start, np + 1),
                    bf(&self.d_slot, 3 * ne),
                    bf(&self.d_ridx, np),
                    bf(&self.d_strg, self.nrn1() * nth),
                    bf(&self.d_bidx, np),
                    bf(&self.d_bb0, nb1 * nspec),
                    bf(&self.d_bbn, nb1 * nspec),
                    bf(&self.d_clats, np),
                    rd10,
                    rd20,
                    self.cfg.dtg,
                    np,
                    ne,
                    nspec,
                    ik,
                    sub,
                    nth,
                );
            }
        };
        let tangent = || {
            tri(&self.d_ac, &self.d_ut);
            tri(&d_du, &d_dut);
            unsafe {
                prop_tl::geo_node_x4_tl::launch_unchecked::<F>(
                    &self.client,
                    cn.clone(),
                    dn,
                    bf(&self.d_ac, n),
                    bf(&d_du, n),
                    bf(&d_out2, n),
                    bf(&d_dout, n),
                    bf(&self.d_ut, ne * nth),
                    bf(&d_dut, ne * nth),
                    bf(&self.d_coef, ne * 12),
                    bf(&self.d_ccoef, ne * 6),
                    bf(&self.d_ecos, nth),
                    bf(&self.d_esin, nth),
                    bf(&self.d_dtk, nspec),
                    bf(&self.d_iter, nspec),
                    bf(&self.d_si_inv, np),
                    bf(&self.d_mlo, np),
                    bf(&self.d_mhi, np),
                    bf(&self.d_start, np + 1),
                    bf(&self.d_slot, 3 * ne),
                    bf(&self.d_ridx, np),
                    bf(&self.d_strg, self.nrn1() * nth),
                    bf(&self.d_dstrg, self.nrn1() * nth),
                    bf(&self.d_bidx, np),
                    bf(&self.d_bb0, nb1 * nspec),
                    bf(&self.d_bbn, nb1 * nspec),
                    bf(&self.d_clats, np),
                    rd10,
                    rd20,
                    self.cfg.dtg,
                    np,
                    ne,
                    nspec,
                    ik,
                    sub,
                    nth,
                );
            }
        };
        let adjoint = || {
            tri(&self.d_ac, &self.d_ut);
            unsafe {
                geo_adj_node1::launch_unchecked::<F>(
                    &self.client,
                    cn.clone(),
                    dn,
                    bf(&self.d_ac, n),
                    bf(&self.d_ut, ne * nth),
                    bf(&d_ybar, n),
                    bf(&d_ub, n),
                    bf(&d_stb, n),
                    bf(&self.d_coef, ne * 12),
                    bf(&self.d_ccoef, ne * 6),
                    bf(&self.d_ecos, nth),
                    bf(&self.d_esin, nth),
                    bf(&self.d_dtk, nspec),
                    bf(&self.d_iter, nspec),
                    bf(&self.d_si_inv, np),
                    bf(&self.d_mlo, np),
                    bf(&self.d_mhi, np),
                    bf(&self.d_start, np + 1),
                    bf(&self.d_slot, 3 * ne),
                    bf(&self.d_bidx, np),
                    np,
                    ne,
                    ik,
                    sub,
                    nth,
                );
                geo_adj_tri::launch_unchecked::<F>(
                    &self.client,
                    ct.clone(),
                    dt,
                    bf(&d_stb, n),
                    bf(&d_utb, ne * nth),
                    bf(&self.d_coef, ne * 12),
                    bf(&self.d_ccoef, ne * 6),
                    bf(&self.d_ecos, nth),
                    bf(&self.d_esin, nth),
                    bf(&self.d_ine, 3 * ne),
                    ne,
                    ik,
                    nth,
                );
                geo_adj_node2::launch_unchecked::<F>(
                    &self.client,
                    cn.clone(),
                    dn,
                    bf(&d_ub, n),
                    bf(&d_utb, ne * nth),
                    bf(&d_ab, n),
                    bf(&self.d_coef, ne * 12),
                    bf(&self.d_ccoef, ne * 6),
                    bf(&self.d_ecos, nth),
                    bf(&self.d_esin, nth),
                    bf(&self.d_start, np + 1),
                    bf(&self.d_slot, 3 * ne),
                    np,
                    ne,
                    ik,
                    nth,
                );
            }
        };
        let time = |f: &dyn Fn()| -> f64 {
            f();
            self.sync();
            let t0 = std::time::Instant::now();
            for _ in 0..reps {
                f();
            }
            self.sync();
            t0.elapsed().as_secs_f64() / reps as f64
        };
        let tv = time(&value);
        let tt = time(&tangent);
        let ta = time(&adjoint);
        let out = self.download_f64(&d_out);
        let out2 = self.download_f64(&d_out2);
        let dout = self.download_f64(&d_dout);
        let ab = self.download_f64(&d_ab);
        let lhs = dot(&dout, &ybar);
        let rhs = dot(&du, &ab);
        let same = out.iter().zip(&out2).all(|(a, b)| a == b);
        println!(
            "one geographic sub-step of frequency {ik} ({} nodes, {} triangles, {} directions, {}), ITER max {}:",
            np,
            ne,
            nth,
            <F as crate::backend::Scalar>::NAME,
            self.max_iter(ik)
        );
        println!(
            "  time per sub-step (mean of {reps}): value {:.3} ms, tangent {:.3} ms, hand-written adjoint {:.3} ms (adjoint / value {:.2}, tangent / value {:.2})",
            tv * 1e3,
            tt * 1e3,
            ta * 1e3,
            ta / tv,
            tt / tv
        );
        println!("  value of the tangent kernel identical to the bit to the value kernel: {same}");
        println!(
            "  dot-product test: <L x, y> = {lhs:.15e}, <x, Lt y> = {rhs:.15e}, relative difference {:.3e}",
            (lhs - rhs).abs() / lhs.abs().max(1e-300)
        );
        let mut rep = serde_json::json!({
            "ik": ik, "np": np, "ne": ne, "reps": reps,
            "ms": {"value": tv * 1e3, "tangent": tt * 1e3, "adjoint": ta * 1e3},
            "dot": {"lhs": lhs, "rhs": rhs, "rel": (lhs - rhs).abs() / lhs.abs().max(1e-300)},
            "global_scratch_bytes_adjoint": (3 * n + ne * nth) * fb,
        });
        {
            let rdu = |h: &Handle| -> Vec<u32> { u32::from_bytes(&self.client.read_one(h.clone()).expect("device read")).to_vec() };
            let host = crate::burn_m4::GeoHost {
                np,
                ne,
                nth,
                u: u.clone(),
                coef: self.download_f64(&self.d_coef),
                ccoef: self.download_f64(&self.d_ccoef),
                ecos: self.download_f64(&self.d_ecos),
                esin: self.download_f64(&self.d_esin),
                dtk: self.download_f64(&self.d_dtk)[ik * nth..(ik + 1) * nth].to_vec(),
                iter: rdu(&self.d_iter)[ik * nth..(ik + 1) * nth].to_vec(),
                si_inv: self.download_f64(&self.d_si_inv),
                mlo: rdu(&self.d_mlo),
                mhi: rdu(&self.d_mhi),
                start: rdu(&self.d_start),
                slot: rdu(&self.d_slot),
                ine: rdu(&self.d_ine),
                bidx: rdu(&self.d_bidx),
                out: out.clone(),
            };
            #[cfg(feature = "cuda-c")]
            {
                let (abc, tc, regs) = crate::cuda_m4::geo_adjoint_cuda(&host, &ybar, reps)?;
                let mx = ab.iter().fold(0f64, |m, x| m.max(x.abs())).max(1e-300);
                let rl = abc.iter().zip(&ab).fold(0f64, |m, (x, y)| m.max((x - y).abs())) / mx;
                let rc = dot(&du, &abc);
                println!(
                    "  CUDA C adjoint (registers {regs:?}): {:.3} ms per sub-step (adjoint / CubeCL value {:.2}); against the CubeCL adjoint {rl:.3e}; dot-product test {:.3e}",
                    tc * 1e3,
                    tc / tv,
                    (lhs - rc).abs() / lhs.abs().max(1e-300)
                );
                rep["cuda_c"] = serde_json::json!({"ms": tc * 1e3, "regs": regs, "rel_vs_cubecl": rl, "dot_rel": (lhs - rc).abs() / lhs.abs().max(1e-300)});
            }
            if only != "cubecl" {
                rep["burn"] = crate::burn_m4::geo_burn(&host, &ybar, &du, &dout, &ab, reps)?;
            }
        }
        Ok(rep)
    }

    /// Geographic step of frequency `ik` on the GPU against the CPU
    /// transcription of `PDLIB_W3XYPUG` (call after [`Model::prepare`]).
    /// Returns (max |gpu - cpu| / max |cpu|, rms ratio, directions whose ITER differs).
    pub fn check_geo(&mut self, geo: &Geometry, ik: usize) -> (f64, f64, usize) {
        let (np, nk, nth) = (self.np, self.nk, self.nth);
        let nspec = nk * nth;
        let all = self.download(&self.d_va);
        let mut va: Vec<f32> = all[ik * np * nth..(ik + 1) * np * nth].to_vec();
        drop(all);
        let cx = self.download(&self.d_cx);
        let cy = self.download(&self.d_cy);
        let clats: Vec<f32> = self.lat.iter().map(|&y| (DERA * y).cos()).collect();
        let iobdp: Vec<u8> = self.dw.iter().map(|&d| (d >= self.dmin + 1e-5) as u8).collect();
        let mut bb0 = vec![0f32; self.nbnd * nth];
        let mut bbn = vec![0f32; self.nbnd * nth];
        for b in 0..self.nbnd {
            for th in 0..nth {
                bb0[b * nth + th] = self.bbpi0[b * nspec + ik * nth + th];
                bbn[b * nth + th] = self.bbpin[b * nspec + ik * nth + th];
            }
        }
        let (rd10, rd20) = self.boundary_rd();
        let cg = self.cg[(ik + 1) * np..(ik + 2) * np].to_vec();
        if geo.ring.is_some() {
            // a grid with direction frames: against cpu::geo_step_frames
            // (no currents, no open boundary), with the ITER of the GPU
            let mut ac: Vec<f64> = (0..np * nth).map(|j| va[j] as f64 * clats[j / nth] as f64 / cg[j / nth] as f64).collect();
            crate::cpu::geo_step_frames(geo, ik, &mut ac, self.cfg.dtg as f64, self.max_iter(ik));
            let cpu: Vec<f64> = (0..np * nth).map(|j| (ac[j] * cg[j / nth] as f64 / clats[j / nth] as f64).max(0.0)).collect();
            self.geographic(ik);
            let all = self.download_f64(&self.d_va);
            let gpu = &all[ik * np * nth..(ik + 1) * np * nth];
            let vmax = cpu.iter().cloned().fold(0f64, f64::max).max(1e-300);
            let (mut dmax, mut d2, mut v2) = (0f64, 0f64, 0f64);
            for j in 0..np * nth {
                let d = gpu[j] - cpu[j];
                dmax = dmax.max(d.abs());
                d2 += d * d;
                v2 += cpu[j] * cpu[j];
            }
            return (dmax / vmax, (d2 / v2.max(1e-300)).sqrt(), 0);
        }
        let g = crate::cpu::GeoFreq {
            ine: &geo.ine,
            ien: &geo.ien,
            si: &geo.si,
            iobp: &self.iobp,
            iobpa: &self.iobpa,
            iobpd: &self.iobpd,
            iobdp: &iobdp,
            cg: &cg,
            clats: &clats,
            cx: &cx,
            cy: &cy,
            ecos: &self.sp.ecos,
            esin: &self.sp.esin,
            facx: 1.0 / (DERA * RADIUS),
            dt: self.cfg.dtg,
            bnode: &self.bnode,
            bb0: &bb0,
            bbn: &bbn,
            rd10,
            rd20,
            bccfl: self.cfg.bccfl,
        };
        let iters = crate::cpu::geo_freq(&g, &mut va, nth);
        self.geographic(ik);
        let all = self.download(&self.d_va);
        let gpu = &all[ik * np * nth..(ik + 1) * np * nth];
        let vmax = va.iter().cloned().fold(0f32, f32::max).max(1e-30) as f64;
        let (mut dmax, mut d2, mut v2) = (0f64, 0f64, 0f64);
        for j in 0..np * nth {
            let d = (gpu[j] - va[j]) as f64;
            dmax = dmax.max(d.abs());
            d2 += d * d;
            v2 += (va[j] as f64).powi(2);
        }
        let bad = (0..nth).filter(|&th| iters[th] != self.iter_host[ik * nth + th]).count();
        (dmax / vmax, (d2 / v2.max(1e-300)).sqrt(), bad)
    }

    /// H_s and T_m02 of every node (`UNDEF` where `MAPSTA <= 0`).
    /// `W3OUTG` on the device: H_s, T_m02 and the energy of every node.
    fn launch_outputs(&self) {
        let (np, nk, nth) = (self.np, self.nk, self.nth);
        let (c, d) = self.dims(np);
        unsafe {
            prop::outputs::launch_unchecked::<F>(
                &self.client,
                c,
                d,
                address(nk * np * nth),
                bfl(&self.d_va, nk * np * nth),
                bf(&self.d_cg, (nk + 2) * np),
                bf(&self.d_sig, nk + 2),
                bf(&self.d_dden, nk),
                bf(&self.d_nflag, np),
                bf(&self.d_hs, np),
                bf(&self.d_t02, np),
                bf(&self.d_en, np),
                self.sp.fte,
                self.sp.dth,
                UNDEF,
                np,
                nk,
                nth,
            );
        }
    }

    /// The mean wave direction of every node as `ww3_ounf` writes `DIR`
    /// (degrees, nautical: where the waves come from; `UNDEF` where
    /// `MAPSTA <= 0`), from the moments of `W3OUTG` ([`prop::outputs_dir()`]).
    pub fn outputs_dir(&mut self) -> Vec<f64> {
        let mut t = std::time::Instant::now();
        let (np, nk, nth) = (self.np, self.nk, self.nth);
        let (c, d) = self.dims(np);
        let dir = self.client.empty(np * std::mem::size_of::<F>());
        unsafe {
            prop::outputs_dir::launch_unchecked::<F>(
                &self.client,
                c,
                d,
                address(nk * np * nth),
                bfl(&self.d_va, nk * np * nth),
                bf(&self.d_cg, (nk + 2) * np),
                bf(&self.d_dden, nk),
                bf(&self.d_ecos, nth),
                bf(&self.d_esin, nth),
                bf(&self.d_nflag, np),
                bf(&dir, np),
                self.sp.fte,
                UNDEF,
                np,
                nk,
                nth,
            );
        }
        let v = self.download_f64(&dir);
        self.tick(4, &mut t);
        v
    }

    /// H_s and T_m02 of every node (`UNDEF` where `MAPSTA <= 0`).
    pub fn outputs(&mut self) -> (Vec<f32>, Vec<f32>) {
        let (hs, t02) = self.outputs_f64();
        (hs.iter().map(|&x| x as f32).collect(), t02.iter().map(|&x| x as f32).collect())
    }

    /// [`Model::outputs`] in double precision (with `F = f64`, for finite
    /// differences).
    pub fn outputs_f64(&mut self) -> (Vec<f64>, Vec<f64>) {
        let mut t = std::time::Instant::now();
        self.launch_outputs();
        let hs = self.download_f64(&self.d_hs);
        let t02 = self.download_f64(&self.d_t02);
        self.tick(4, &mut t);
        (hs, t02)
    }

    /// Total energy `sum_i sum_k DDEN(k) / CG(k, i) sum_th VA(k, th, i)` over
    /// the nodes with `MAPSTA > 0` (per-node sums on the device, total in double).
    pub fn total_energy(&self) -> f64 {
        self.launch_outputs();
        self.download_f64(&self.d_en).iter().sum()
    }

    /// In a tangent run, the tangent of H_s per node (`UNDEF` where
    /// `MAPSTA <= 0`) and of the total energy of [`Model::total_energy`].
    pub fn tangent_outputs(&self) -> Option<(Vec<f32>, f64)> {
        let (dhs, _, de) = self.tangent_outputs_f64()?;
        Some((dhs.iter().map(|&x| x as f32).collect(), de))
    }

    /// With `BETAMAX(dU/dt)` ([`Config::betadu`]), the trend of the speed of
    /// the forcing wind at the nodes in the last step (m/s per hour); `None`
    /// before the first step of the run (from a restart or a state), which
    /// has not computed it yet.
    pub fn wind_trend(&self) -> Option<&[f64]> {
        self.bdu.as_ref().filter(|b| b.stepped).map(|b| &b.udot[..])
    }

    /// [`Model::tangent_outputs`] in double precision, with the tangent of
    /// T_m02: `(dhs, dt02, denergy)`.
    pub fn tangent_outputs_f64(&self) -> Option<(Vec<f64>, Vec<f64>, f64)> {
        let tl = self.tl.as_ref()?;
        let (np, nk, nth) = (self.np, self.nk, self.nth);
        let (c, d) = self.dims(np);
        unsafe {
            prop_tl::outputs_tl::launch_unchecked::<F>(
                &self.client,
                c,
                d,
                address(nk * np * nth),
                bfl(&self.d_va, nk * np * nth),
                bfl(&tl.d_vad, nk * np * nth),
                bf(&self.d_cg, (nk + 2) * np),
                bf(&self.d_sig, nk + 2),
                bf(&self.d_dden, nk),
                bf(&self.d_nflag, np),
                bf(&tl.d_dhs, np),
                bf(&tl.d_dt02, np),
                bf(&tl.d_den, np),
                self.sp.fte,
                self.sp.dth,
                UNDEF,
                np,
                nk,
                nth,
            );
        }
        let dhs = self.download_f64(&tl.d_dhs);
        let dt02 = self.download_f64(&tl.d_dt02);
        let de = self.download_f64(&tl.d_den).iter().sum();
        Some((dhs, dt02, de))
    }
}

/// Lists produced by [`level_chunk`] for the nodes of one chunk.
struct LevelChunk {
    zero: Vec<u32>,
    rnodes: Vec<u32>,
    own: Vec<f32>,
    dwn: Vec<f32>,
    i1v: Vec<u32>,
    r1v: Vec<f32>,
    tail: Vec<u32>,
}

/// `W3ULEV` for the nodes `lo .. lo + mapsta.len()`: new wavenumbers and group
/// speeds (`wn[ik][i - lo]`, `cg[ik][i - lo]`, updated in place), drying and
/// wetting (`MAPSTA`, `MAPST2` in place, nodes to zero) and the weights of
/// the spectral remapping of the nodes whose wavenumbers moved by 5 % of a bin.
/// With `uqw` (the UQ scheme of the structured grids: the table of `WAVNU1`
/// and the depths before the update), the wavenumbers of `WAVNU1` and the
/// nodes skipped where `KDCHCK = WN(1) min(DW_old, DW) >= 4`, as `W3ULEV`
/// without `PDLIB`; otherwise `WAVNU3` and the nodes of `deep` skipped.
#[allow(clippy::too_many_arguments)]
fn level_chunk(
    sp: &Spec,
    dmin: f32,
    lo: usize,
    wlv: &[f32],
    zb: &[f32],
    dw: &[f32],
    deep: &[bool],
    uqw: Option<(&crate::pro3::DispTable, &[f32])>,
    mut wn: Vec<&mut [f32]>,
    mut cg: Vec<&mut [f32]>,
    mapsta: &mut [i32],
    mapst2: &mut [i32],
) -> LevelChunk {
    let nk = sp.nk;
    let mut o = LevelChunk { zero: vec![], rnodes: vec![], own: vec![], dwn: vec![], i1v: vec![], r1v: vec![], tail: vec![] };
    let mut wno = vec![0f32; nk + 2];
    let mut cgo = vec![0f32; nk + 2];
    let mut wnn = vec![0f32; nk + 2];
    let mut cgn = vec![0f32; nk + 2];
    for j in 0..mapsta.len() {
        let i = lo + j;
        match uqw {
            // KDCHCK of W3ULEV
            Some((_, dwo)) if wn[1][j] * dwo[i].min(dw[i]) >= 4.0 => continue,
            None if deep[i] => continue,
            _ => {}
        }
        for ik in 0..nk + 2 {
            wno[ik] = wn[ik][j];
            cgo[ik] = cg[ik][j];
        }
        let depth = dmin.max(dw[i]);
        for ik in 0..nk + 2 {
            let (k, c) = match uqw {
                Some((tab, _)) => tab.wavnu1(sp.sig[ik], depth),
                None => crate::spec::wavnu3(sp.sig[ik], depth),
            };
            wnn[ik] = k;
            cgn[ik] = c;
            wn[ik][j] = k;
            cg[ik][j] = c;
        }
        let dry = mapst2[j] & 2 == 2;
        if wlv[i] - zb[i] <= 0.0 {
            if !dry {
                o.zero.push(i as u32);
                mapst2[j] |= 2;
                mapsta[j] = -mapsta[j].abs();
            }
            continue;
        }
        if dry {
            mapst2[j] &= !2;
            o.zero.push(i as u32);
            if mapst2[j] == 0 {
                mapsta[j] = mapsta[j].abs();
            }
            continue;
        }
        // DSIP(1..NK) / CG at index ik (1-based ik -> array index ik)
        let dwn1 = sp.dsip[1] / cgn[1];
        let rdk = (wno[1] - wnn[1]).abs() / dwn1;
        if rdk < 0.05 || mapsta[j] < 0 {
            continue;
        }
        // remapping weights (W3ULEV), 1-based bins
        let mut wi1 = vec![nk as u32 + 1; nk];
        let mut wr1 = vec![0f32; nk];
        let (mut ik0, mut ii1, mut ii2): (usize, usize, usize);
        let mut cond = true;
        if wno[1] < wnn[1] {
            ik0 = 1;
            ii1 = 0;
            ii2 = 1;
            loop {
                ik0 += 1;
                if ik0 > nk + 1 {
                    cond = false;
                    break;
                }
                if wno[ik0] >= wnn[1] {
                    ik0 -= 1;
                    break;
                }
            }
        } else {
            ik0 = 1;
            ii1 = 1;
            ii2 = 2;
        }
        let mut rd2 = 1.0f32;
        if cond {
            for ik in ik0..=nk {
                while wno[ik] > wnn[ii2] {
                    ii1 += 1;
                    if ii1 > nk {
                        break;
                    }
                    ii2 = ii1 + 1;
                }
                if ii1 > nk {
                    continue;
                }
                let rd1 = if ii1 == 0 { (wnn[1] - wno[ik]) / dwn1 } else { (wnn[ii2] - wno[ik]) / (wnn[ii2] - wnn[ii1]) };
                rd2 = 1.0 - rd1;
                wi1[ik - 1] = ii1 as u32;
                wr1[ik - 1] = rd1;
            }
        } else {
            ii2 = nk + 1;
        }
        let t0 = if ii2 <= nk && rd2 <= 0.95 { ii2.max(2) as u32 } else { nk as u32 + 1 };
        o.rnodes.push(i as u32);
        for ik in 1..=nk {
            o.own.push(sp.dsip[ik] / cgo[ik]);
            o.dwn.push(sp.dsip[ik] / cgn[ik]);
        }
        o.i1v.extend_from_slice(&wi1);
        o.r1v.extend_from_slice(&wr1);
        o.tail.push(t0);
    }
    o
}

/// `W3UBPT`: `BBPI(isp, ibi) = Σ_j RDBPI(ibi, j) ABPI(isp, IPBPI(ibi, j)) / SIG2(isp)`.
fn interp_boundary(abpi: &[Vec<f32>], ip: &[i32], rd: &[f32], nbnd: usize, nspec: usize, nth: usize, sig: &[f32]) -> Vec<f32> {
    let mut out = vec![0f32; nbnd.max(1) * nspec];
    for b in 0..nbnd {
        for isp in 0..nspec {
            let mut v = 0f32;
            for j in 0..4 {
                let p = ip[4 * b + j];
                if p >= 1 {
                    v += rd[4 * b + j] * abpi[(p - 1) as usize][isp];
                }
            }
            out[b * nspec + isp] = v / sig[1 + isp / nth];
        }
    }
    out
}

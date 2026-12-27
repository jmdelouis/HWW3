# GPU wave model (`hww3-wave`)

`hww3-wave` is a Rust crate that rewrites, for one GPU, the parts of
WAVEWATCH III that the HWW3 explicit configuration runs. Its purpose is a
**differentiable WW3**: a model that sits inside a learning chain and
returns the gradient of a misfit to altimeters and buoys with respect to
the forcing fields and the model parameters. The design, the cost and the
milestones are in [Differentiable WW3](differentiable.md).

WW3 itself is unchanged: the Fortran runs of the previous pages are the
reference that every part of the GPU model is checked against.

**Status (22 November 2026).**

- **Milestone M0 (done, go).** The explicit N-scheme sweep of the
  geographic propagation and its transpose run on one A100: 0.93 ms per
  frequency on grid v4. The dot-product tests pass to round-off, and a
  sub-step is an operation of Burn's autodiff tape.
- **Milestone M1 (targets met).** The propagation-only model `hww3-prop`
  runs 48 h of grid v5 $K=4$ in 65 s on one A100, against 813 s for WW3 on
  32 cores. It stays within 1.5 µm of WW3 in $H_s$ at the median node and
  0.71 mm at the worst node, once the sub-cycling count includes the coast
  nodes as WW3 does.
- **Milestone M2a (targets met)**, the simplified ST4 source terms: over
  48 h and over 1–8 January the GPU model stays within 2.5 µm of WW3 in
  $H_s$ at the median node and 0.11 mm at the 99th percentile, and its
  altimeter and buoy scores are WW3's, at 146 s per model day on one A100.
- **Milestone M2b (targets met)**, the calibrated full ST4 (stress tables,
  cumulative breaking term): against the explicit runs of grids v5 $K=4$
  and v4, 2.2 and 3.6 µm at the median node, the same altimeter and buoy
  scores, at 124 and 220 s per model day on one A100 (target 430 s on grid
  v4).

Details and numbers are in [GPU model results](wave_results.md), the
schemes in [Numerics of the GPU model](wave_numerics.md).

## What is implemented

| Component | WW3 routine | Module | Milestone |
|---|---|---|---|
| Geometry, boundary flags, sub-cycling count | `PDLIB_INIT`, `SET_UG_IOBP_PDLIB_INIT`, `PDLIB_W3XYPFSN2` (`LCALC`) | `geom`, `prop` | M0, M1 |
| Explicit N scheme, geographic propagation | `PDLIB_W3XYPFSN2`, `PDLIB_W3XYPUG` | `kernels`, `prop` | M0, M1 |
| Transpose of the geographic sub-step | (none in WW3) | `kernels`, `cuda_c`, `burn_ext` | M0 |
| Refraction and frequency shift | `W3KTP3`, `W3QCK1`, `W3QCK2` | `prop` | M1 |
| Currents: time interpolation and gradients | `W3UCUR`, `UG_GRADIENTS` | `prop`, `model` | M1 |
| Water levels: depth, wavenumbers, spectrum remapping | `W3ULEV`, `WAVNU3` | `prop`, `spec`, `model` | M1 |
| Ice as an obstruction (IC0) | `W3UICE` | `model` | M1 |
| Open-boundary spectra | `W3IOBC`, `W3UBPT`, `APPLY_BOUNDARY_CONDITION_VA` | `ww3io`, `prop`, `model` | M1 |
| Outputs $H_s$, $T_{m02}$ | `W3OUTG` | `prop` | M1 |
| Restart, forcing and boundary files | `W3IORS`, `W3FLDG`, `W3IOBC` | `ww3io` | M1 |
| Mean parameters, u* (`SINTABLE = 0`: Newton iterations) | `W3SPR4`, `CALC_USTAR` | `sources` (CPU, checked), `srce` | M2a |
| Wind input, swell damping, tail stress in line | `W3SIN4` | `sources` (CPU, checked), `srce` | M2a |
| Wind forcing: time interpolation (`WNT2`), wind relative to the current (`RWND`) | `W3UWND` | `srce`, `model` | M2a |
| Whitecapping without the cumulative term (`SDSCUM = 0`) | `W3SDS4` | `sources` (CPU, checked), `srce` | M2a |
| Nonlinear interactions (DIA), linear input, depth breaking, bottom friction | `W3SNL1`, `W3SLN1`, `W3SDB1`, `W3SBT4` | `sources` (CPU, checked), `srce` | M2a |
| Integration: dynamic step, limiter, tail, `FHMAX`, ice scaling | `W3SRCE` | `sources` (CPU, checked), `srce` | M2a |
| Source terms in the time loop, after the propagation | `W3WAVE` | `model` | M2a |
| Stress tables (`SINTABLE = 1`): u* from `TAUT`, tail stress from `TAUHFT2` | `INSIN4`, `CALC_USTAR`, `W3SIN4` | `sources` (CPU, checked), `srce` | M2b |
| Directional cumulative breaking term (`SDSCUM < 0`, `CUMULW`), turbulent and viscous terms | `W3SDS4`, `INSIN4` | `sources` (CPU, checked), `srce` | M2b |
| Unit harness of the source terms | (Fortran program on `libww3.a`) | `harness/src_harness.F90`, `harness` | M2a |
| Stress tables for any `BETAMAX`, without `ww3_grid`: `TAUT`, `TAUHFT`, `TAUHFT2` and the derivative of the last two | `TABU_STRESS`, `TABU_TAUHF`, `TABU_TAUHF2` (`INSIN4`) | `sources` (`tabu_stress`, `tabu_tauhf2`, `rebuild_stress_tables`), `hww3-src params`, `hww3-prop --betamax` | calibration |
| Tangent of the model (forward mode) for the wind, a source parameter or the initial spectra | (none in WW3) | `srce_tl`, `prop_tl`, `model` | M3 |

## Crate layout

| Module | GPU | Role |
|---|---|---|
| `grid` | no | read an HWW3 grid (`raw/*`, `ww3_grid.nml`); cut a lon/lat box |
| `geom` | no | what WW3 builds for the PDLIB scheme: normals, `PDLIB_SI`, `IOBP`, `IOBPA`, `IOBDP`, `IOBPD`, velocities, `ITER` |
| `spec` | no | spectral grid of `W3GRID`; `WAVNU3` |
| `ww3io` | no | big-endian WW3 files: restart, forcing fields and boundary spectra (read and write) |
| `reference` | no | `PDLIB_W3XYPFSN2` on the CPU in double precision, as WW3 writes it |
| `cpu` | no | CPU transcriptions of `W3KTP3` and `PDLIB_W3XYPUG` |
| `harness` | no | reader of the WW3 source-term harness: inputs, outputs and parameters of the source terms |
| `sources` | no | CPU transcriptions in double precision of the source terms (`W3SPR4`, `CALC_USTAR`, `W3SIN4`, `W3SLN1`, `W3SNL1`, `W3SDS4`, `W3SDB1`, `W3SBT4`) and of the `W3SRCE` integration |
| `backend` | no | the `Sweeper` trait shared by the GPU backends |
| `kernels` | CubeCL | N-scheme sub-step and its transpose, three variants |
| `device` | CubeCL | the grid on the device; `Sweeper` for CubeCL |
| `burn_ext` | CubeCL | a sub-step as an operation of Burn's autodiff tape |
| `prop` | CubeCL | the kernels of the propagation-only model |
| `srce` | CubeCL | the source kernel: the whole `W3SRCE` integration of a global step, one cube per node with the spectrum in shared memory; the wind interpolation of `W3UWND` |
| `srce_tl` | CubeCL | the source kernel with its tangent (forward mode) |
| `prop_tl` | CubeCL | the tangents of `W3KTP3`, of the geographic node update, of the level remap, of the wind and of the outputs |
| `ww3grid` | no | the source-term part of `ww3_grid`: the parameter file of the source terms from the namelists and the grid |
| `prnc` | no | the interpolation of `ww3_prnc`: weights, `INTERP` and the rescaling of vector fields (`WNT2`, `CRT1`) |
| `bounc` | no | `ww3_bounc`: the two nearest stations of each open-boundary node, their weights and the decoded station spectra |
| `structgrid` | no | WW3 structured grids (`RECT`, `CURV`) read as `ww3_grid` does and triangulated for the N scheme, with a rotated pole for polar grids ([structured grids](structured_grids.md)) |
| `model` | CubeCL | the time loop of `W3WAVE`, propagation only or with the source terms |
| `cuda_c` | CUDA C | the M0 kernels in CUDA C, through `cudarc` and NVRTC |

Two programs come with the crate: `hww3-wave` (milestone M0: geometry,
timings, dot-product tests) and `hww3-prop` (milestone M1: the
propagation-only model). The full API is in the
<a href="rust-wave/hww3_wave/index.html">Rust API reference of hww3-wave</a>.

## Backends and platforms

| Backend | Cargo feature | Kernels | Runs on |
|---|---|---|---|
| CubeCL with Burn | `cubecl` (default) | written in Rust (`#[cube]`), compiled at first launch by the NVRTC of the CUDA toolkit | Ifremer hpc cluster: A100-SXM4-80GB, CUDA 13.0, RHEL 9.4 |
| CUDA C | `cuda-c` | CUDA C strings compiled by NVRTC, launched through `cudarc` | Datarmor A100 nodes (driver limited to CUDA 11.4) |

CubeCL 0.11 depends on `cubecl-llvm`, whose build script downloads an LLVM
bundle that needs glibc 2.34 or later: it does not build on Datarmor
(glibc 2.19). The CUDA C backend covers M0 only; M1 needs CubeCL.

## Build

On the Ifremer hpc cluster, with the default feature:

```bash
module load cuda/13.0.0
cd hww3-wave
CARGO_TARGET_DIR=/scratch/jmdeloui/HWW3/target_wave cargo build --release
```

On Datarmor, CUDA C backend, with the NVRTC of CUDA 11.4 that the driver of
the GPU nodes accepts:

```bash
CUDARC_CUDA_VERSION=11040 CARGO_TARGET_DIR=/home1/scratch/jmdeloui/HWW3/target_wave_c \
    cargo build --release --no-default-features --features cuda-c
```

The modules without a GPU build and test anywhere:

```bash
cargo test --no-default-features      # unit tests, no GPU needed
```

The CI also type-checks and documents the GPU backends on a machine
without CUDA or LLVM; see [Tests and continuous integration](development.md).

## Running

### `hww3-wave` (milestone M0)

```text
hww3-wave info  <grid dir> [--box lon0 lon1 lat0 lat1]
hww3-wave bench <grid dir> [--box lon0 lon1 lat0 lat1] [--backend cubecl|cuda-c]
                [--reps N] [--block B] [--f64] [--reference] [--burn] [--out results.json]
```

`info` prints the geometry and the sub-cycling of a grid without a GPU.
`bench` times the three kernel variants, runs the dot-product tests of the
transpose (`--reference` adds the check against the CPU loop of WW3,
`--burn` the test through Burn's `backward()`) and writes a JSON summary.
The job scripts are `scripts/wave_m0_hpc.slurm` (CubeCL, hpc) and
`scripts/wave_m0.pbs` (CUDA C, Datarmor).

### `hww3-prop` (milestones M1 and M2a)

```text
hww3-prop run <grid dir> --restart FILE|calm [--current FILE] [--level FILE] [--ice FILE]
          [--nest FILE] [--wind FILE --sources PARAMS] [--start YYYYMMDDHHMMSS]
          --hours H|--stop YYYYMMDDHHMMSS --out DIR [--restart-out FILE]
          [--f64] [--block B] [--units U] [--itstep0 N]
          [--no-cx] [--no-cth] [--no-ck]
          [--host-level] [--no-bccfl] [--profile] [--par-red] [--dia-unit-dn] [--uq-weights] [--gqm-alg 0|1|2]
          [--betamax B] [--scale-par NAME:F+...] [--betau KNOTS:COEFS [--betau-grid B0:DB:N]]
          [--tangent NAME [--out64] [--tl-nlcut C [--tl-nlnode]]] [--probe N1,N2,... [--probe-check H]]
          [--ice-ref NAMELISTS [--ref1-ug]] [--icef-in FILE] [--wcor W1:W2|off]
          [--betadu KNOTS:COEFS] [--out-from T] [--out-every H] [--out-dir] [--wind-out]
          [--state-out DIR [--state-every H]] [--state-in DIR] [--wind-mask FILE]
hww3-prop restart-hs <grid dir> --restart FILE --out FILE.f32
hww3-prop restart-copy RESTART --out FILE
hww3-prop check-ktp3 <grid dir> --restart FILE [forcing as for run]
hww3-prop check-geo  <grid dir> --restart FILE [forcing as for run]
hww3-prop check-steps <grid dir> --restart FILE [forcing as for run]
          --ref RESTART1,RESTART2,... [--nodes N1,N2,...] [--no-cth] [--no-ck]
          [--no-bccfl] [--dump DIR]
```

| Option | Meaning |
|---|---|
| `--restart` | WW3 restart: `FULL` (from `ww3_shel` or `--restart-out`) or `COLD` (from `ww3_strt`, then `--start` is needed); `calm`: zero spectra at `--start`, as WW3 starts without a restart file |
| `--stop` | stop time instead of `--hours` |
| `--restart-out` | write the state at the end as a `FULL` WW3 restart; continue with `--itstep0` set to the `ITSTEP` printed |
| `--current`, `--level`, `--ice` | forcing files of `ww3_prnc` (`current.ww3`, `level.ww3`, `ice.ww3`) |
| `--nest` | open-boundary spectra of `ww3_bounc` (`nest.ww3`) |
| `--wind`, `--sources` | wind of `ww3_prnc` (`wind.ww3`) and the parameter file of the source-term harness (`*.params`, from the `mod_def.ww3` of the run): the source terms of the simplified ST4 run after the propagation (milestone M2a) |
| `--units` | units per cube of the source kernel (default 128) |
| `--no-cx`, `--no-cth`, `--no-ck` | switch off the geographic propagation, refraction or the frequency shift (`RUN%FLCX`, `RUN%FLCTH`, `RUN%FLCK`) |
| `--f64` | double precision |
| `--host-level` | water-level update on the host instead of the device |
| `--no-bccfl` | count the interior nodes only in `ITER` (`FSBCCFL = F`); by default every wet node counts, as WW3 does with `UGBCCFL = T` |
| `--profile` | synchronise after each part of a step and report the time of each part |
| `--par-red` | in the value source kernel, the sums of `W3SIN4` over the directions and of `W3SPR4` over the frequencies, and the minimum of the dynamic step, as reductions over the warps: another order of the additions, so results that differ at round-off; off by default (the tangent kernel keeps the order of WW3) |
| `--dia-unit-dn` | in the value source kernel, the diagonal of the DIA kept by each unit instead of in shared memory (`W3SDS4` then takes the extended spectrum as its scratch): less shared memory per cube, so more cubes per multiprocessor, with the same operations, but the compiled code rounds otherwise (round-off differences with 32 frequencies); off by default ([structured grids](structured_grids.md), speed of the coupled run) |
| `--gqm-alg 0\|1\|2` | the loop of the GQM in the value source kernel: 2 (the default, the fastest) has every bin compute its own interactions, 0 and 1 exchange them through shared memory; the sums are made in another order, so results that differ at round-off; not used with the DIA ([times](wave_results.md)) |
| `--uq-weights` | with the UQ scheme of a structured grid, the weights of the averaging of `W3XYP3` found once per frequency and step instead of at each point, neighbour and sub-step (the same results to the bit); off by default |
| `--scale-par NAME:F+...`, `--wind-factor F`, `--init-factor F` | multiply `SDSC2`, `NLPROP` or `BJGAM`, the wind speed of the forcing or the restart spectra by a factor (in double precision) |
| `--betamax B` | `BETAMAX` with the stress tables `TAUT`, `TAUHFT`, `TAUHFT2` computed for it by the Rust port instead of those of the parameter file |
| `--tangent NAME` | the tangent of the model for a relative change of `WIND`, `BETAMAX`, `SDSC2`, `NLPROP`, `BJGAM` or `INIT` (the restart spectra): `dhs_` and `dt02_` files and the tangent of the total energy (milestone M3) |
| `--out64` | also write $H_s$, $T_{m02}$ and their tangents in double precision (`.f64`) |
| `--betau KNOTS:COEFS`, `--betau-grid B0:DB:N` | `BETAMAX`$(U)$: $\ln\beta = \ln$ `BETAMAX` $+ \sum_k c_k\phi_k(U)$ with hat functions on the knots (m/s, separated by commas) and the coefficients $c_k$ (empty: all 0), the tail-stress tables computed at `N` values of `BETAMAX` from `B0` in steps of `DB` (default `0.75:0.25:13`) and interpolated; tangents `BETAU<k>` and `BETAU` ([differentiable route](differentiable.md), section 9.7) |
| `--ice-ref NAMELISTS` | the ice step (`IC2`, `IS2`) and the reflection settings of these namelists, after the source terms |
| `--ref1-ug` | with `--ice-ref`, the shoreline reflection `REF1` at the coastal nodes of an unstructured grid (`&REF1` of the namelists) |
| `--icef-in FILE` | the floe diameters of `IS2` at the start (`RST.icef.f64`, written beside the restart by `--restart-out`; not in WW3's restarts), so that a run cut into parts gives the run of one job |
| `--wcor W1:W2`, `--wcor off` | the wind correction of `W3UWND`, $U + (U - W_1)\,W_2$ where $U \ge W_1$ (21:0.5 in the IRI runs); off by default on unstructured grids, read from the namelists of a UQ grid directory |
| `--betadu KNOTS:COEFS` | `BETAMAX` depending also on the trend $dU/dt$ of the forcing wind speed (knots in m/s per hour): $\ln\beta$ gains $\sum_k d_k\psi_k(dU/dt)$, hat functions constant beyond the end knots, with the tables of `--betau-grid`; tangents `BETADU<k>` and `BETADU`; the trend goes to `udot_YYYYMMDDHH.f32` with the outputs after the first step |
| `--out-from T`, `--out-every H` | no hourly outputs before `T`, and outputs only every `H` hours from 00 h (default every hour) |
| `--out-dir`, `--wind-out` | also write the mean wave direction (`dir_`, degrees, nautical) or the wind (`uwnd_`, `vwnd_`) with the outputs |
| `--state-out DIR`, `--state-in DIR`, `--state-every H` | the state of an `--f64` run (spectra, tangent, forcing positions) in double precision after its last step, and its continuation in another job without `--restart`, bit for bit as one run; with `--state-every`, the states of every `H` hours (the starts of the parts of `adj-grad`); feature `cuda-c` |
| `--wind-mask FILE` | weights of the tangent `WIND` per node (`.f64`, 1 in a region, 0 elsewhere): the tangent of a regional change of the wind |
| `--tl-nlcut C` | in the tangent, leave out the derivative of the DIA with respect to the spectrum in the bins where the global step times the DIA's own diagonal exceeds `C` (with `C < 0`, its absolute value exceeds `-C`), keeping its derivative with respect to `NLPROP`: the unstable interactions of young wind seas ([differentiable route](differentiable.md), section 9.5); 0 (default) keeps the whole tangent |
| `--tl-nlnode` | with `--tl-nlcut`, where one bin of a node meets the criterion, leave out the DIA's derivative with respect to the spectrum in every bin of that node |
| `--probe N1,N2,...` | with a tangent, after each part of every step (`prepare`, `ktp3a`, `geo`, `ktp3b`, `srce`) the sum and largest value of the spectrum and of its tangent at these nodes, with the node's depth, wind, $u_*$, dynamic step, ice and `MAPSTA` (`probe.csv`), and the spectra (`probe_spec.f64`); `scripts/tl_probe.py` splits the growth of the tangent by part of the step |
| `--probe-check H` | with `--probe`, the source step at these nodes: its tangent along the incoming tangent spectrum against central differences of steps `H` and `H/10` relative to the spectrum, and the growth of the tangent with each term of the tangent left out and at several values of `--tl-nlcut`, per bin and per node (`probe_check.csv`) |

`run` writes hourly $H_s$ and $T_{m02}$ to `DIR/hs_YYYYMMDDHH.f32` and
`DIR/t02_YYYYMMDDHH.f32` (little-endian `f32`, one value per node, −999.9
where `MAPSTA <= 0`) and a `DIR/summary.json`. `restart-hs` gives $H_s$
and $T_{m02}$ of the restart spectra, to check the reader, and
`restart-copy` reads a restart and writes it back, to check the writer.
`check-ktp3`
and `check-geo` compare one `W3KTP3` call and one geographic step on the
GPU with the CPU transcriptions. `check-steps` steps from the restart and
compares the full spectra with WW3 restarts written at the end of some
steps: $H_s$ differences by node class and by distance to the coast, the
worst nodes, and for the nodes of `--nodes` the frequencies and directions
that differ, with `IOBPD`, `ITER` and the local CFL number; `--dump`
writes the depth and currents of those steps. The job scripts are
`scripts/m1_prop_hpc.slurm` (GPU) and `scripts/m1_ww3_prop_hpc.slurm`
(Fortran reference); see [Reproducing](reproducing.md).

### `hww3-src` (milestone M2a)

```text
hww3-src check HARNESS        (reads HARNESS and HARNESS.params)
hww3-src check-gpu HARNESS [--f64] [--units N] [--replicate R] [--par-red] [--dia-unit-dn] [--gqm-alg 0|1|2]
hww3-src check-tl HARNESS [--units N] [--h H] [--tl-nlcut C [--tl-nlnode]] [--dia-unit-dn]
hww3-src adj-src HARNESS [--replicate R] [--betau KNOTS:COEFS [--betau-grid B0:DB:N]] [--masks M1,M2,...]
hww3-src adj-dia HARNESS [--units N] [--replicate R] [--burn-replicate RB] [--reps K] [--only cubecl] [--dia-unit-dn]
hww3-src adj-ice HARNESS2 --params ST4.params --nml NAMELISTS.nml --grid-nml WW3_GRID.nml --data DIR [--units N]
hww3-src tables BASE.params [OTHER.params ...]
hww3-src params BASE.params OUT.params [--betamax B] [--scale-par NAME:F+...]
hww3-src build-params GRID_DIR NAMELISTS.nml OUT.params [--grid-nml WW3_GRID.nml] [--check BASE.params]
```

Runs the CPU transcriptions of the source terms (`sources`) on the inputs of
the WW3 source-term harness (`harness/src_harness.F90`, built and run by
`scripts/m2_src_harness_hpc.slurm`) and prints, for every output, the
largest difference over the nodes. Each routine gets the inputs WW3 had;
then the whole `W3SRCE` integration over the global step runs from the same
state. It also counts the nodes where the wind-sea flags, the
depth-breaking flag or the limiter decision differ from WW3. It needs no
GPU. `check-gpu` runs the GPU source kernel (`srce`) on the same nodes
and compares the spectra after the step with WW3 and with the CPU
transcription; `--replicate R` repeats every node `R` times for the
timing (`scripts/m2_src_gpu_hpc.slurm`), and `--par-red` and
`--dia-unit-dn` (also for `check-tl` and `adj-dia`) are the options of
`hww3-prop run`. `check-tl` compares the tangent
kernel `srce_tl` with central differences of `srce` (milestone M3);
`--tl-nlcut` as for `hww3-prop run`. `adj-dia` (milestone M4) runs the
DIA alone on the harness spectra repeated `R` times: its value, tangent
and hand-written adjoint with the dot-product test and the times (and the
CUDA C adjoint when built with the feature `cuda-c`), then the same DIA as
Burn tensor operations on `RB` copies, its gradient through Burn's tape
against the adjoint; `hww3-prop adj-geo GRID --restart FILE [forcing]
[--f64] [--ik K] [--reps N] [--only cubecl]` does the same for one
geographic sub-step of frequency `K`.

`adj-src` (milestone M4, built with the features `cubecl` and `cuda-c`)
runs the CUDA C source terms (`cuda_adj`) on the harness nodes repeated
`R` times (default 1) in double precision: the value kernel against the
CubeCL kernel, then the dot-product tests of the adjoint kernel against
the tangent kernel `srce_tl`, for each freeze mask of `--masks` (the bits
of `P_TLFREEZE`: 1 `W3SLN1`, 2 `W3SIN4`, 4 the DIA, 8 `W3SDS4`, 16
`W3SBT4`, 32 u* and z0 after `W3SPR4`, 64 the denominators of the update,
128 `W3SDB1`; default `0,158,157,155,151,143,31,159,32,64`, all the terms
then each term alone) and each class of directions: the spectrum, the
wind speed and direction, `BETAMAX`, `SDSC2`, `NLPROP`, `BJGAM` and, with
`--betau`, the coefficients of `BETAMAX`$(U)$. It prints
`<adjoint(y), x>` and `<y, tangent(x)>` over all the nodes and the
distribution of their relative difference node by node. `check-tl` and
`adj-src` take the parameters of another file with `--params P` (on the
spectral grid of the harness), `ptx-src PARAMS...` compiles the CUDA C
kernels for parameter files without a GPU, and `check-gqm-tl HARNESS
--params P` checks the tangent and the adjoint of the GQM on the CPU.
`adj-ice` does
the same for the CUDA C adjoint of the ice step and the reflection
(`cuda_ice`) on the second harness (`HARNESS2`, the inputs of
`check-ice-gpu`), against the CubeCL tangent `srce_ice::ice_ref_tl`: for
the kernels with both parts, the ice step alone and the reflection alone,
along the spectrum, the floe diameter `ICEF` and both.
`hww3-prop adj-prop GRID --restart FILE [forcing] [--only PARTS]`
(feature `cuda-c`) does the same for the CUDA C adjoint of the
propagation (`cuda_prop`) after the first step's forcing: the
refraction, the frequency shift, the geographic propagation of three
frequencies and the whole propagation of the step. `--only` keeps some of
them (`theta`, `k`, `geo`, `propagate`, separated by commas). On a grid
directory of the UQ scheme (`structgrid` with `PR3`), `adj-prop` and
`adj-step` test the CUDA C adjoint of `W3XYP3` (`cuda_uq`) instead. The
model is then built with the tangent buffers of the scheme. `hww3-prop adj-step GRID --restart FILE [forcing] [--steps N]
[--k1 K]` does it for `N` whole steps (default 6) through the driver with
two levels of checkpoints in host memory (every `K` steps, default 3), for
the spectra at the start, `BETAMAX`, `SDSC2`, `NLPROP` and `BJGAM`. With
`--ice-ref NAMELISTS` the steps include the ice step and the reflection,
and the test adds a change of `ICEF` at the start. `--only` keeps some of
these directions (`spectrum,BETAMAX,SDSC2,NLPROP,BJGAM,ICEF`); with the
GQM the test also prints the regimes, the sub-steps and the nodes with the
largest tangent, and `--y-rat-pos` sets `y = 0` where the weight of the GQM
is negative, a diagnostic only.
`hww3-prop adj-grad GRID --restart FILE [forcing and parameters as for
run] --hours H --seeds DIR [--k1 K]` computes the gradient of a cost of
the hourly $H_s$ and $T_{m02}$ over `H` hours by the adjoint. It reads the
derivatives of the cost with respect to those fields from `DIR`
(`hsb_`, `t02b_YYYYMMDDHH.f64`, written by `scripts/cal_obs.py seed`), and
prints $dJ/d\ln p$ for `BETAMAX`, `SDSC2`, `NLPROP` and `BJGAM` and
$dJ/dc_k$ for the coefficients of `BETAMAX`$(U)$. The checkpoints are taken
every `K` steps, by default the square root of the number of steps; for
156 h, 62 checkpoints of 4.2 GB are held in host memory.

`tables` computes the stress tables of `INSIN4` for the `BETAMAX` of each
parameter file and compares them with those WW3 wrote there: `TAUT`
(`TABU_STRESS`, iterated in single precision as WW3 does) and `TAUHFT`,
`TAUHFT2` (`TABU_TAUHF`, `TABU_TAUHF2`, in double precision, with their
derivative with respect to `BETAMAX`). `params` writes the parameter file
of other values of `BETAMAX` (its tables computed here), `SDSC2`, `NLPROP`
and `BJGAM`, copying everything else from `BASE`: no other entry of the
file depends on these four parameters (the saturation weights,
`CUMULW` and the DIA coefficients do not), so a new value needs neither
`ww3_grid` nor the harness. `hww3-prop --betamax` builds the same tables in
memory. `build-params` builds the whole parameter file from the namelists
of the run and the grid (`ww3grid`, the source-term part of `ww3_grid`),
and with `--check` compares it record by record with a harness file.

#### Namelist keys

`build-params` refuses any key of the run namelists that `hww3-wave` would
otherwise ignore (`ww3grid::check_namelists`): a group it does not read
(another source package, such as `&SIN2` or `&SNL2`), an unknown key in a
group it reads (`&SIN4`, `&SDS4`, `&SNL1`, `&SLN1`, `&SDB1`, `&SBT4`,
`&MISC`, `&PRO3`, `&REF1`, `&SIC2`, `&SIS2`). It names the keys it leaves out because they only change
what WW3 writes: the group `&OUTS`, `&MISC NOSW` and the settings
`&UNST` of WW3's implicit unstructured scheme. A multi-grid run reads the
namelists in three places: `build-params` (source terms),
`hww3-prop run --ice-ref NAMELISTS` (`&SIC2`, `&SIS2`, `&REF1`) and the
copy `uq_params.nml` that `hww3-pre` writes into each grid directory of
the UQ scheme (`&PRO3`, `&MISC FLAGTR CICE0 CICEN LICE FACBERG WCOR1
WCOR2`). A new namelist must reach all three.

Support of the keys of a GQM namelist (the one a colleague runs on the IRI
configuration, derived from WW3's regression test `ww3_ts1`
`namelists_ST4_T707.nml`):

| Keys | Status |
|---|---|
| `&SNL1 IQTYPE <= 0` with `GQMNF1 GQMNT1 GQMNQ_OM2 TAILNL GQMTHRSAT GQMTHRCOU GQAMP1..4` | the GQM in place of the DIA, in `W3SRCE` on the CPU (`sources::srce`, from the transcription `gqm` checked against WW3, below) and in the GPU source kernel (`srce`), with its tangent (`srce_tl`) and its CUDA C adjoint (`cuda_adj`, below); `--dia-unit-dn` refuses it |
| `&SNL1 GQMDIA GQMDIA_HS_THR GQMDIA_WND_THR` | the keys of the GQMDIA branch of Ifremer's WW3 (not in NOAA's, whose `ww3_grid` stops on them), honoured as there but for the weight of the GQM with `GQMDIA = 1`, bounded to [0, 1] by default (`GQMDIA_BOUND`, next row): `GQMDIA` overrides `IQTYPE`; 0 the DIA, 2 the GQM (the same as `IQTYPE <= 0`), 1 the DIA, the GQM or both at each node and sub-step by `H_s` and `U10` (below); CPU and GPU, with the tangent and the adjoint |
| `&SNL1 GQMDIA_BOUND` | a key of `hww3-wave` only (a `ww3_grid` stops on it), used with `GQMDIA = 1`: 1, the default, bounds the weight of the GQM to [0, 1]; 0 gives the formula of the branch back, needed for any comparison with it |
| `&SIN4 BETAMAX TAUWSHELTER SINTABLE` | honoured (`SINTABLE = 0`: u* by Newton iterations, tail stress in line); the CUDA C kernels, so the adjoint, need `SINTABLE = 1` |
| `&SIN4 TAUWBUG = 0` | honoured on the CPU and in the GPU source kernel, with the tangent and the adjoint |
| `&SDS4 SDSBCHOICE = 3` with `SDSCUM > 0`, `SDSC2 SDSBR CUMSIGP SDSSTRAIN SDSSTRAIN2 FXFM3 SDSFACMTF SDSMWD SDSNUW SDSC5 SDSBRF1` | honoured |
| `&PRO3`, `&REF1` (`REFMAP = 0`), `&SIC2`, `&SIS2`, `&MISC ICEHINIT ICEHMIN CICE0 CICEN LICE FLAGTR FACBERG WCOR1 WCOR2` | honoured |
| `&OUTS P2SF E3D I1P2SF I2P2SF`, `&MISC NOSW` | WW3 outputs only, left out |

`hww3-src check-gqm FILE` compares the GQM of `gqm` (`INSNLGQM`,
`W3SNLGQM`) with the output of `harness/gqm_harness.F90`, which compiles
WW3's own GQM routines, copied unchanged from `w3snl1md.F90` by
`scripts/gqm_ref_hpc.sh`. On the IRI spectral grid (`NK = NTH = 36`,
`FR1 = 0.0339`, `XFR = 1.1`), 24 analytic spectra and five sets of
parameters (`GQMNF1` 11, 14, 20, 26), the integer tables are identical,
the real tables agree to 1.2e-15 and the source and diagonal to 1.2e-7 and
0 (single precision, relative to the largest value). With the colleague's
parameters (`GQMNF1 = 11`, `GQMNT1 = GQMNQ_OM2 = 6`, `GQMTHRCOU = 0.05`)
202 of the 396 configurations are kept. `GQMNF1 = 40` is refused: WW3
builds its tables with NaN there.

On the CPU the GQM and the DIA run in vector loops (`snl_cpu`, AVX-512 or
AVX2 when the processor has them) that give the bits of the loops in WW3's
order, kept as `GqmTables::snl_ww3` and `sources::snl1_ww3`; `cargo run
--release --example snl_time -- --check HARNESS REPS PARAMS` compares them
on the nodes of a harness (times in *Wave model results*).

`build-params` writes the GQM into the parameter file as the records
`IQTPE` (at most 0), `GQNF1`, `GQNT1`, `GQNQ_OM2`, `GQTHRSAT`, `GQTHRCOU`,
`GQAMP` and `NLTAIL`; a file without them, or with `IQTPE > 0`, keeps the
DIA. `hww3-src params BASE OUT --gqm NAMELISTS --tauwbug T` puts the GQM
of a namelist file and a value of `TAUWBUG` into an existing parameter
file. In the GPU kernel the GQM runs one configuration and one side
(`+Delta1`, `-Delta1`) at a time: each unit computes the interactions of
its bins, adds the one that falls on the bin itself and leaves the five
others in shared memory, from which every bin then gathers the ones it
receives (one source per target, a shift in frequency and a rotation in
direction), so there are no atomic additions; the sums are WW3's in
another order. `hww3-src check-gpu HARNESS --params P --nodes N` compares
the kernel with the CPU `W3SRCE` on the parameters `P`, and
`scripts/gqm_gpu_check_hpc.slurm` runs these checks, the default IRI run
against its reference and the IRI run with a GQM namelist.

With `GQMDIA = 1` the `W3SNL1` of the GQMDIA branch (`sources::snl_gqmdia`)
weights the DIA and the GQM by `H_s = 4 sqrt(EMEAN)` and `U10` of the
sub-step, with the thresholds `GQMDIA_HS_THR` (default 6 m) and
`GQMDIA_WND_THR` (default 15 m/s) and `F = FACTHR2 = 1.33333`: the DIA
alone if `H_s` and `U10` are both below their thresholds, the GQM alone if
either is above `F` times its threshold, and otherwise `(1 - RAT) S_DIA +
RAT S_GQM` (and the same for the diagonal) with `RAT = (H_s - HS_THR) /
(HS_THR (F - 1)) (U10 - WND_THR) / (WND_THR (F - 1))`. In the branch
`RAT` is not bounded: where only one of `H_s` and `U10` is above its
threshold it is negative (`H_s = 7` m and `U10 = 10` m/s give `RAT =
-0.5`, the source `1.5 S_DIA - 0.5 S_GQM`), which may be a bug of the
branch (its last commit is a debugging one).

**`hww3-wave` departs from the branch here by default**: `RAT` is bounded
to [0, 1] (`sources::snl_gqmdia_weights`, the constant
`sources::GQMDIA_BOUND`), so that the DIA runs alone where the branch has
a negative weight; `RAT` never exceeds 1 in the blend. The results of
`GQMDIA = 1` therefore differ from those of the branch, those of `GQMDIA`
= 0 and 2 do not change. `&SNL1 GQMDIA_BOUND = 0` in the namelist of
`build-params`, or `hww3-src params BASE OUT --gqmdia-bound 0` on a
parameter file, gives the formula of the branch back, for comparisons with
it. The choice is the record `GQMDIA_BOUND` of the parameter file; a file
without it, written before the bound, gets the bound. The bound removes
the negative weights, not the jumps: under 15 m/s the source goes from the
DIA alone to the GQM alone where `H_s` crosses `F HS_THR` (8 m).

In the GPU kernel the weights are those of the node, the
same for the whole cube, and the GQM and the DIA run one after the other
on the same scratch arrays, each skipped when its weight is zero.
`scripts/gqmdia_gpu_check_hpc.slurm` checks it. The results of this
paragraph were made before the bound, with the weights of the branch
(`GQMDIA_BOUND = 0` now). Jobs 9063502 (steps 1
and 3) and 9114474 (step 2) of this script on an A100: the default IRI
run (2 h from the 06h restarts) is identical byte for byte to its
reference in single and double precision, with the `--uq-weights`,
`--dia-unit-dn` and `--units 64` variants as before; on the 1,869 nodes
of the source-term harness, given the `&SNL1` records of each namelist by
`hww3-src params --gqm`, the GPU kernel agrees with the CPU `W3SRCE` to
4.6e-8 (f64) and 3.3e-6 (f32) with the colleague's `GQMDIA = 1` and
`TAUWBUG = 0` (DIA 1,850 nodes, blend 19, 16 of them with `RAT < 0`), to
2.3e-7 and 3.3e-6 with the thresholds lowered to 1.5 m and 8 m/s (DIA
940, blend 427, 313 with `RAT < 0`, GQM 502) and to 4.6e-8 and 2.5e-6
with the T707 namelist and `GQMDIA = 2`; the 1 h IRI run with
`GQMDIA = 1` takes 7,599 s per model day (the DIA 641 s, the GQM alone
14,218 s), its `H_s` finite and within 0.9 to 2.4 mm of the default in the
mean (rms 8 to 59 mm, at most 2.2 m where the sea is high).

The IRI run with the colleague's namelist (`GQMDIA = 2`, `TAUWBUG = 0`,
`BETAMAX = 1.3`, `WCOR2 = 0.60` by `--wcor 21:0.6`) from 1 to 3 January
2019 is made by `scripts/gqm_iri_parts.sh 2019010100 2019010300
runs/irilong/rst_20190101`, eight parts of 6 h of
`scripts/gqm_iri_part_gpu_hpc.slurm` in the GPU queue, each from the
restarts and floe diameters of the one before, from those of the long
chain and with its forcing, H_s and T_m02 every 3 h as the long chain.
Jobs 9279037 to 9344027 (A100): about 1,190 s a part, 4,540 s per model
day; H_s finite everywhere, against the long chain (DIA, the default
namelist) a mean lower by 2.5 cm on ARC-15KM and ANTARC-15KM and higher by
1.4 cm on IRIGLOB-7M on 3 January 00h, rms differences 9 to 16 cm and
storm maxima lower by 0.4 to 1.1 m (IRIGLOB-7M 9.05 against 9.85 m).

Job 8713115 of this script (A100, main d3ecd02 with these changes): the
default IRI run (DIA, 2 h from the 06h restarts) is identical byte for
byte to its reference in single and double precision; on 400 nodes of the
source-term harness the GPU kernel agrees with the CPU `W3SRCE` to 4.4e-8
in double precision and 2.3e-6 in single precision (largest difference of
a spectrum after the step, relative to its maximum) with `TAUWBUG = 0`,
with the GQM and with both, as without them; the coupled IRI run with the
colleague's namelist (`IQTYPE = -2`, `TAUWBUG = 0`) runs at 14,218 s per
model day in single precision, 22 times the 638 s of the default run, and
after one hour its mean H_s differs from the default run by -0.6 mm
(IRIGLOB-7M), -0.2 mm (ARC-15KM) and +1.4 mm (ANTARC-15KM).

**Tangent and adjoint of the GQM, `GQMDIA` and `TAUWBUG = 0`.** They are
hand-written derivatives of the code as it runs, no finite differences:
on the CPU `gqm::GqmTables::snl_tl` and `snl_adj`, on the GPU the tangent
in `srce_tl` and the adjoint in the CUDA C kernels of `cuda_adj` (macros
`GQM`, `GQMDIA`, `TAUWBUG0`; without them the kernels are those of the
DIA). The adjoint of the GQM gathers, like the value kernel, without
atomic additions. The diagonal is differentiated as the code computes it,
WW3's `AUX03` included. The points where the source terms are not smooth
are treated as follows:

- `GQMTHRSAT`: the frequencies kept are those of the value run, the mask
  is not differentiated; `GQMTHRCOU` selects configurations when the
  tables are built and does not depend on the spectrum;
- `GQAMP`: the derivative of the active branch of the minimum and the
  maximum, at the first frequency that reaches the maximum;
- `GQMDIA = 1`: the regime of a node is that of the value run, and in the
  blend `RAT` is differentiated in `EMEAN` and `U10`. Where the bound holds
  `RAT` at 0 its derivative is zero, that of the DIA alone; this adds a
  kink at `RAT = 0` (`H_s = HS_THR` above `WND_THR`, `U10 = WND_THR` above
  `HS_THR`), where the derivative is that of the side the value run is on.
  The weights are continuous at `H_s = HS_THR` and `U10 =
  WND_THR` (only their slope changes), but they jump at `F` times a
  threshold, and a gradient does not see a node cross this jump;
- the limiter and the number of sub-steps: as with the DIA.

**Limit: `SINTABLE = 1` only.** The CUDA C kernels take u* and the tail
stress from the stress tables; with `SINTABLE = 0`, which the colleague's
namelist asks for, they stop with an error (`cuda_adj::srce_ptx`; the
CubeCL value and tangent kernels have both). The adjoint of that namelist
can therefore be run only with `SINTABLE = 1` in its place, which is what
the checks below do.

**With the bound, the default, the whole-step check of `GQMDIA = 1`
passes**, unmasked, on ARC-15KM (356,729 source nodes), with `SINTABLE =
1` and `TAUWBUG = 0`:

| | 6 m and 15 m/s, two steps (job 9657632) | 1.5 m and 8 m/s, one step (job 9716740) |
|---|---|---|
| dot products: spectrum | 5.48e-9 | 4.69e-13 |
| `BETAMAX` | 4.43e-9 | 2.33e-12 |
| `SDSC2` | 3.77e-9 | 3.16e-12 |
| `NLPROP` | 2.98e-9 | 1.00e-12 |
| largest tangent of the spectra after the steps | 852 | 1,270 |
| nodes: DIA, blend, GQM | 349,946, 4,089, 2,694 | 114,275, 7,442, 235,012 |
| nodes of the DIA by the bound (`RAT < 0`) | 16,291 | 36,642 |
| nodes within 1 % and 5 % of a kink (`RAT = 0`) | 996 and 4,289 | 1,060 and 4,911 |
| nodes within 1 % and 5 % of a jump | 462 and 2,235 | 3,394 and 17,236 |
| sub-steps per node, mean (most): DIA | 1.7 (104) | 1.7 (106) |
| blend | 1.9 (28) | 3.9 (98) |
| `RAT < 0`, bounded to 0 | 2.4 (80) | 3.5 (95) |
| GQM | 2.5 (17) | 4.9 (122) |

The two steps pass the criterion of 1e-8 by a factor of 2 only, where the
default run (DIA) of the same job gives at most 1.98e-11 in its six
directions. One step with the same thresholds (job 9759973) gives 1.01e-10,
1.95e-9, 3.04e-9 and 2.64e-9 in the same order: the loss is already in the
first step. Its cause is not known.

**With the weights of the branch (`GQMDIA_BOUND = 0`) the whole-step check
of `GQMDIA = 1` fails.** With the colleague's thresholds (6 m, 15 m/s) the
unmasked dot product over two steps of ARC-15KM (job 9615505) FAILS: along
the spectrum `<adj(y), x>` is 4.16e58 and `<y, tl(x)>` 1.18e60. After one step (job 9643852) the tangent
of the spectra already reaches 1.19e30, and only at nodes where the weight
of the GQM is negative (`RAT < 0`): of these 16,967 nodes 248 have a
tangent above 1e4 and 57 above 1e16, while the largest of the 339,762
others is 1.27e3. The ten worst have `H_s` between 4.1 and 4.7 m, `U10`
between 18.5 and 19.8 m/s, a weight between -0.58 and -0.86 and 2,834 to
3,515 sub-steps. With `y = 0` at the nodes with `RAT < 0` (`--y-rat-pos`)
the two products agree to 1.54e-10: this is a diagnostic of the other
nodes, not a pass of the check. A hypothesis, not verified, is that a
negative weight reverses the sign of the transfers of the GQM, so that
small perturbations grow over thousands of sub-steps.

`scripts/gqm_adj_check_hpc.slurm` makes the checks, in double precision on
an A100. What they cover:

- the default (IRI namelist, DIA): the outputs of `check-tl`, `adj-src` and
  `adj-step` are identical to those of the commit before, apart from the
  times (jobs 9556868, 9614590 and 9643852; with the bound, jobs 9657162
  and 9657632);
- the 1,869 nodes of the source-term harness, all the directions (job
  9556868): the CUDA C value kernel within 4.9e-15 of CubeCL, and the dot
  products node by node within 6.1e-12 (`TAUWBUG = 0` alone, and with the
  colleague's `GQMDIA = 1`: 16 nodes with `RAT < 0`), 3.2e-11 (thresholds of
  1.5 m and 8 m/s: 313 nodes with `RAT < 0`) and 7.2e-12 (T707, `GQMDIA =
  2`). On the CPU (`check-gqm-tl`) the dot products agree to 2.6e-12 and
  the tangent with central differences, a diagnostic only, to 1.9e-9 on
  the 1,736 nodes where the source is smooth;
- the same nodes with the bound (job 9657162): the dot products within
  6.1e-12 (6 m and 15 m/s: DIA 1,866 nodes, blend 3) and 3.2e-11 (1.5 m and
  8 m/s: DIA 1,253, blend 114, GQM 502), the CubeCL kernel within 4.6e-8 of
  the CPU `W3SRCE` for both (`check-gpu`, double precision; single precision
  was not compared again). With `GQMDIA_BOUND = 0` the outputs of `check-tl`
  and `adj-src` are identical to those of job 9556868, apart from the
  times, and `check-gpu` gives 4.6e-8 and 2.3e-7 as before the bound;
- one step of ARC-15KM with `GQMDIA = 2` (356,729 source nodes): 3.60e-12
  along the spectrum (job 9622453), 9.73e-11 for `BETAMAX` and 1.05e-10
  for `SDSC2` (job 9648979). `NLPROP`, the constant of the DIA, has no
  effect there and tests nothing;
- not checked over whole steps: with the GQM, the parameters not named
  above, which rest on the harness nodes alone.

Sub-steps per node on ARC-15KM: 3.9 in the mean and at most 124 with
`GQMDIA = 2`; with `GQMDIA = 1` and the bound, in the table above; with the
weights of the branch, in the second step of job 9615505, 1.7 at the nodes of the DIA, 1.9 in the blend with `RAT >= 0`, 7.5 at the nodes of
the GQM alone and 288 (at most 3,600) in the blend with `RAT < 0`, whose
16,272 nodes, 4.6 % of the grid, take 89 % of the sub-steps, in the
value run too.

Cost in seconds per model day, ARC-15KM alone in double precision on an
A100, scaled by 34.3 steps per day from two steps (DIA, `GQMDIA = 1` at 6 m
and 15 m/s) or one (1.5 m and 8 m/s, `GQMDIA = 2`); the second row is what a
gradient pays, with a checkpoint at every step, and the figures with the
weights of the branch are those of the run that fails:

| | DIA | `GQMDIA = 1`, 6 m and 15 m/s | the same, weights of the branch | `GQMDIA = 1`, 1.5 m and 8 m/s | `GQMDIA = 2` |
|---|---|---|---|---|---|
| value run | 172 | 396 | 1,990 | 2,400 | 2,840 |
| value run, recomputation and adjoint | 974 | 2,120 | 15,500 | 14,800 | 17,100 |
| tangent, one direction | 241 | 1,440 | 17,900 | 15,900 | 18,400 |

With the colleague's thresholds the bound divides the cost of the value run
by 5.0 and that of a gradient by 7.3; these are times of ARC-15KM alone and
of its sea state on 1 January 2019, not of the coupled IRI run. The first step
after the restart costs more than the second (value run 15.5 s for one step and
23.1 s for two at 6 m and 15 m/s), so the columns scaled from one step are too
high compared with those scaled from two.

These are the times of the first loops, in the CubeCL value kernel and in the
CUDA C kernels. The value runs now take loop 2 by default, and the CUDA C
kernels compute the GQM (`w3srce_gqm.cuh`) and its adjoint
(`w3srce_gqm_adj.cuh`) by gathering, when their arrays fit in the shared memory
(`cuda_adj::gqm_gathers`); `HWW3_ADJ_GQM=0` brings the first CUDA C loop back.
Measured again (jobs 9974794 and 9979779), in the same units:

| | DIA (one step) | `GQMDIA = 1`, 6 m and 15 m/s (two steps) | `GQMDIA = 2` (one step) |
|---|---|---|---|
| value run | 216 | 298 | 1,210 |
| value run, recomputation and adjoint | 1,040 | 1,640 | 6,130 |
| the same with the first loops | - | 2,120 | 17,100 |
| tangent, one direction | 270 | 540 | 2,570 |
| the same with the first loop | - | 1,320 | 17,600 |

A gradient with `GQMDIA = 2` is 2.8 times faster and costs 5.9 times that of
the DIA over the same step; with `GQMDIA = 1` at 6 m and 15 m/s it is 1.3 times
faster. The tangent (`srce_gqm::snl_gqm_pull_tl`) also gathers, with the loop of
the value kernel; `HWW3_TL_GQM=0` brings its first loop back. One of its
directions is 6.8 times faster with `GQMDIA = 2` and 2.4 times with `GQMDIA = 1`,
and costs 9.5 and 2 times that of the DIA (jobs 10017663 and 10016939; the time
with `GQMDIA = 1` leaves out the first direction, which compiles the kernel).
With the new tangent the dot products agree to 4.8e-13 (spectrum), 2.2e-11
(`BETAMAX`) and 2.5e-11 (`SDSC2`) with `GQMDIA = 2`, and to 5.48e-9 at worst with
`GQMDIA = 1`, and the default run keeps its outputs. With the first loop of the
tangent, the dot products agree to 3.1e-13
(spectrum) and 4.5e-11 (`BETAMAX`) with `GQMDIA = 2`, and to 5.48e-9, 4.43e-9,
3.77e-9 and 2.98e-9 with `GQMDIA = 1`, in the order of the table of the checks,
as with the first loops; the outputs of the default run are identical to those
of the build before, apart from the times and the local memory of the kernel.
On the 1,869 harness nodes all the checks pass too (job 9961941).

### `hww3-pre` (preprocessing)

```text
python scripts/prnc_nc.py FILE.nc VAR[+VAR2] DIR [--start T] [--stop T]
hww3-pre prnc <grid dir> --field wind|current|level|ice --input DIR --out FILE.ww3
          [--msh FILE.msh] [--start T] [--stop T]
hww3-pre cmp-fields A.ww3 B.ww3
python scripts/bounc_nc.py spec.list DIR
hww3-pre bounc <grid dir> --input DIR --out nest.ww3 [--msh FILE.msh] [--interp 2]
hww3-pre cmp-nest A.ww3 B.ww3
hww3-pre struct WW3_GRID.nml --data DIR --out GRID_DIR [--rotate auto|none|north|south]
hww3-pre ideal-wind <grid dir> --out wind.ww3 --start T --hours H [--speed U]
```

`prnc` writes the forcing file of `ww3_prnc` from the netCDF fields that
`scripts/prnc_nc.py` wrote to `DIR` (`prnc`, see above); `--msh` takes the
node coordinates from the gmsh file as WW3 does. `cmp-fields` compares two
forcing files time by time (values that differ, largest difference).
`bounc` writes the boundary file of `ww3_bounc` from the station spectra
that `scripts/bounc_nc.py` wrote to `DIR` (`bounc`, see above), and
`cmp-nest` compares two boundary files. `struct` triangulates a WW3
structured grid into a grid directory and `ideal-wind` writes an idealised
wind for it ([structured grids](structured_grids.md)). None needs a GPU.

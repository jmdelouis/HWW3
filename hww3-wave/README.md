# hww3-wave: the GPU wave model of HWW3

`hww3-wave` rewrites in Rust, for one GPU, the parts of WAVEWATCH III that
the HWW3 explicit configuration runs on the HEALPix unstructured grids.
It is the first stage of a differentiable WW3, meant to return the
gradients of the misfit to altimeters and buoys with respect to the
forcing fields and the model parameters.

- **M0, M1.** The PDLIB explicit N scheme of the geographic propagation
  and its transpose as GPU kernels, then `hww3-prop`, the propagation
  model (spectral propagation, currents, water levels, ice, boundary
  spectra, WW3 restarts).
- **M2.** The full ST4 source terms, the ice step (IC2, IS2), the coastal
  reflection and the coupled grids of `ww3_multi`: the IRI configuration
  of WW3 (IRIGLOB-7M, ARC-15KM, ANTARC-15KM) runs on one A100 in 356 s per
  model day, against 985 s for WW3 on 252 cores, within 0.6 mm RMS in H_s
  of WW3 over January and February 2019.
- **M3.** The tangent of the whole model along the wind, the spectra and
  the ST4 parameters, which drives the calibration of `BETAMAX`, `SDSC2`,
  `NLPROP` and `BJGAM` against the altimeters.
- **M4.** The adjoint (CUDA C kernels, checkpoints): the gradient of a cost
  with respect to every parameter in one backward run, equal to the
  tangents to 1e-10 relative on a 36 h window of the global HEALPix grid.

The same program runs WW3's structured grids and the HWW3 HEALPix grids,
which cover the whole sphere with rotated direction frames at the poles.

## A global HEALPix run in five commands

From the configuration `configs/glob_hpx1024_datarmor.json` (HEALPix nside
512 offshore to 1024 at the coasts, 3.0 million nodes, 36 × 36 spectrum):

```bash
hww3-grid configs/glob_hpx1024_datarmor.json > grids/glob_hpx1024_summary.json
hww3-pre frames grids/glob_hpx1024 --split 45
hww3-src build-params grids/glob_hpx1024 namelists_IRIGLOB-7M.nml grids/glob_hpx1024/iri.params
hww3-pre prnc grids/glob_hpx1024 --field wind --input pre/wind_raw --out forcing/wind.ww3   # and current, ice
hww3-prop run grids/glob_hpx1024 --restart calm --start 20181212000000 --hours 96 \
    --wind forcing/wind.ww3 --current forcing/current.ww3 --ice forcing/ice.ww3 \
    --sources grids/glob_hpx1024/iri.params --ice-ref namelists_IRIGLOB-7M.nml --ref1-ug \
    --wcor 21:0.5 --out out --out-every 3 --restart-out rst_20181216.ww3
```

`out/hs_YYYYMMDDHH.f32` holds one H_s per node, and each node is a NESTED
HEALPix pixel (`raw/uniq.u64` of the grid): the output is a HEALPix map
without interpolation. One A100 runs a model day in 340 s in single
precision. The tutorial
https://jmdelouis.github.io/HWW3/tutorials/run_healpix.html explains each
step, the keys of the configuration and how to plot the maps.

## Documentation

- GPU wave model: https://jmdelouis.github.io/HWW3/wave_model.html
- Numerics: https://jmdelouis.github.io/HWW3/wave_numerics.html
- Results of M0 and M1: https://jmdelouis.github.io/HWW3/wave_results.html
- Design and cost: https://jmdelouis.github.io/HWW3/differentiable.html
- Tutorial, global HEALPix run: https://jmdelouis.github.io/HWW3/tutorials/run_healpix.html
- Rust API: https://jmdelouis.github.io/HWW3/rust-wave/hww3_wave/
  (or `cargo doc --no-deps --open`)

## Build

```bash
cargo test --no-default-features       # unit tests, no GPU needed

# CubeCL and Burn (default feature), Ifremer hpc cluster (glibc >= 2.34)
module load cuda/13.0.0
cargo build --release

# CUDA C fallback through cudarc, Datarmor (driver limited to CUDA 11.4)
CUDARC_CUDA_VERSION=11040 cargo build --release --no-default-features --features cuda-c
```

## Programs

- `hww3-prop run|multi|adj-grad|adj-step|check-* ...`: the wave model
  (one grid, or the coupled grids of `ww3_multi`), its tangent and its
  adjoint, and the checks against WW3.
- `hww3-src build-params|params|check* ...`: the parameter file of the
  source terms, and the checks of the source terms against WW3.
- `hww3-pre prnc|bounc|remap|frames|struct|restart-* ...`: the inputs of a
  run (forcing, boundary spectra, direction frames, grids and restarts)
  without the WW3 tools.
- `hww3-wave info|bench <grid dir> ...`: geometry, sub-cycling and timings
  of the propagation kernels (milestone M0).

Every option is in https://jmdelouis.github.io/HWW3/wave_model.html. The
job scripts are in `../scripts` (`hpx_long_gpu_hpc.slurm` for the global
HEALPix chain, `hpx_window_hpc.slurm` and `hpx_adjwin_hpc.slurm` for the
calibration windows).

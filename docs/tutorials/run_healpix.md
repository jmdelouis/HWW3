# Tutorial: run the GPU model on a global HEALPix grid

This tutorial goes from a JSON configuration to a GPU run of the whole
globe on a multi-resolution HEALPix grid, with the full ST4 physics, the
ice and the coastal reflection, as in the runs of the notes `tex/p0` and
`tex/hww3`. The example is `glob_hpx1024`: 3,000,671 nodes, HEALPix nside
512 (about 12.7 km) over the deep ocean and nside 1024 (about 6.4 km) in
shallow water and over steep slopes, the poles included, with a spectrum of
36 frequencies and 36 directions.

| Step | Program | Machine | Time |
|---|---|---|---|
| 1. Configuration | a JSON file | – | – |
| 2. Grid | `hww3-grid` | CPU node, 28 cores, 120 GB | within the 8 h of `scripts/hpx_grid.pbs` |
| 3. Direction frames | `hww3-pre frames` | CPU | minutes |
| 4. Source-term parameters | `hww3-src build-params` | CPU | seconds |
| 5. Forcing | `hww3-pre prnc` or `hww3-pre remap` | CPU | about 20 min for 79 days |
| 6. Run | `hww3-prop run` | one A100 80 GB | about 340 s per model day in single precision |
| 7. Outputs | Python, numpy | any | – |

None of these steps needs a WW3 program.

## 1. The configuration

`configs/glob_hpx1024_datarmor.json`, with what each block does:

```json
{
  "name": "glob_hpx1024",
  "domain": { "lon_min": -180.0, "lon_max": 180.0, "lat_min": -90.0, "lat_max": 90.0 },
  "ellipsoid": "wgs84",
  "nside_min": 512,
  "nside_max": 1024,
  "max_level_span": 1,
  "refine_bathy": {
    "wl": 100.0, "slp": 10.0, "fl": -1.0, "grade": 0.2,
    "slope_max_depth_m": 300.0, "min_depth_m": 1.0,
    "cfl_substeps": 4.0, "cfl_efficiency": 0.8, "cfl_passes": 10
  },
  "min_depth_m": 5.0,
  "wet_fraction": 0.5,
  "keep_largest_component": true,
  "keep_components_at": [[18.0, 35.0], [34.0, 43.0], [36.5, 46.0], [28.0, 40.75], [19.0, 57.0]],
  "bathy": "../data/gebco/global/meta.json",
  "output_dir": "../grids/glob_hpx1024",
  "quality": {
    "min_angle_deg": 20.0, "max_angle_deg": 130.0, "flips": true, "max_level_jump": 1,
    "alternate": true, "alternate_max_ratio": 1.2, "cfl_flips": true, "cfl_threshold": 0.8,
    "trim_boundary": true, "enforce": true
  },
  "ww3": {
    "nth": 36, "nk": 36, "freq1": 0.0339, "xfr": 1.1, "dir_offset": 0.0,
    "dtmax": 2520.0, "dtxy": 600.0, "dtkth": 210.0, "dtmin": 10.0,
    "zlim": -0.1, "dmin": 2.5
  }
}
```

- **`domain`**: the whole sphere. A global grid has no open boundary, so it
  needs no boundary spectra.
- **`nside_min`, `nside_max`, `max_level_span`**: every wet cell is a
  NESTED HEALPix pixel of nside 512 or 1024. The node of a cell is its
  centre, so the model output is a HEALPix map without interpolation.
- **`refine_bathy`**: the size functions of OceanMesh2D. A cell is split
  where 100 cells per shallow-water M2 wavelength (`wl`) or 10 cells per
  topographic length scale (`slp`, shallower than 300 m) ask for it, with
  a growth of at most 20 % per cell (`grade`). `cfl_substeps` caps the
  explicit sub-steps of the lowest frequency at 4 per `dtxy`: a cell whose
  explicit step would need more is not split.
- **`keep_components_at`**: seas joined to the ocean by straits narrower
  than a cell (the Mediterranean, the Black Sea, the Red Sea, the Baltic),
  kept with the main ocean.
- **`ww3`**: the spectrum and time steps. These are those of the IRI
  configuration of WW3 (36 frequencies from 0.0339 Hz, global step 2,520 s,
  spectral step 210 s), except `dtxy`, which suits nside 1024.

Every key is described in [Configuration](../configuration.md). For a
first try at lower cost, `"nside_max": 512` gives a uniform grid of about
2 million nodes; for finer coasts, `configs/glob_hpx_datarmor.json` goes
from nside 512 to 4096.

## 2. Build the grid

The bathymetry is GEBCO 2024 at 15″, cut once over the whole sphere
(15 GB of `float32`):

```bash
python scripts/prep_gebco.py GEBCO_2024.nc data/gebco/global -180 180 -90 90 --margin 0
cargo build --release --manifest-path hww3-grid/Cargo.toml
target/release/hww3-grid configs/glob_hpx1024_datarmor.json > grids/glob_hpx1024_summary.json
target/release/hww3-grid cells grids/glob_hpx1024      # cell corners, for plots
```

On Datarmor, `scripts/hpx_grid.pbs` does the three steps on one node of 28
cores (`qsub -v CFG=configs/glob_hpx1024_datarmor.json,GRID=grids/glob_hpx1024`).

**Expected:** the summary gives 3,000,671 nodes (1,959,415 at nside 512 and
1,041,256 at nside 1024), 5,930,079 triangles and no open-boundary node.
The grid directory holds the mesh `glob_hpx1024.msh`, `ww3_grid.nml` and
the arrays of `raw/` (HEALPix index, level, position and depth of each
node, triangles), described in [Outputs](../outputs.md).

## 3. Direction frames

At the poles the geographic directions are not defined. `hww3-pre frames`
gives the nodes beyond 45° of latitude a rotated frame of their hemisphere,
in which the pole is on the equator:

```bash
cargo build --release --manifest-path hww3-wave/Cargo.toml --bin hww3-pre --bin hww3-src
target/release/hww3-pre frames grids/glob_hpx1024 --split 45
```

**Expected:** 2,161,749 nodes in the geographic frame, 413,121 in the north
frame and 425,801 in the south frame. It writes `raw/frame.u8` and
`raw/angle.f64`, keeps the geographic positions in `raw/lon_geo.f64` and
`raw/lat_geo.f64`, and writes the positions in the frames to
`raw/lon.f64`, `raw/lat.f64`. The programs that follow read the frames:
forcing vectors are turned into the frame of each node, and the
propagation works in it. The CPU build (`--no-default-features`) is
enough for steps 3 to 5.

## 4. Source-term parameters

The ST4 physics reads one parameter file, built from the namelists of a
WW3 configuration and the grid (the source-term part of `ww3_grid`):

```bash
target/release/hww3-src build-params grids/glob_hpx1024 namelists_IRIGLOB-7M.nml grids/glob_hpx1024/iri.params
```

Here the namelists are those of the IRI run of WW3 (ST4, `BETAMAX` 1.57,
ice IC2/IS2, `REF1`, `WCOR`). The run reads these namelists again with
`--ice-ref`, for the ice step and the reflection. Other values of the
calibrated parameters need no new file: the run takes them as options
(section 6).

## 5. Forcing

A forcing file holds the fields of every time on the nodes, in the format
of `ww3_prnc`. Two routes:

- **From netCDF fields** (ERA5 wind and sea ice, Copernicus Marine
  currents), as for the North Atlantic grids
  ([Reproducing](../reproducing.md), section 8):

  ```bash
  python scripts/prnc_nc.py era5_wind.nc u10+v10 pre/wind_raw --start 20181212 --stop 20190301
  target/release/hww3-pre prnc grids/glob_hpx1024 --field wind --input pre/wind_raw --out forcing/wind.ww3
  ```

  and the same with `--field current` and `--field ice`. With frames,
  `prnc` interpolates at the geographic positions and turns the vectors
  into the frame of each node. This route was checked against `ww3_prnc`
  on the North Atlantic grids; the global runs of the notes took the
  second one.
- **From the forcing of another WW3 run** on structured grids:
  `hww3-pre remap` takes each node's field from the grid that owns its
  place, bilinear in that grid. This is how the runs of the notes take the
  forcing of the IRI run of WW3 (IRIGLOB-7M, ARC-15KM, ANTARC-15KM), so
  that the two runs see the same wind; `scripts/hpx_forcing_hpc.slurm` runs
  steps 3 to 5 this way on the CPU partition of the hpc cluster in 17 min.

**Expected:** `forcing/wind.ww3`, `current.ww3` and `ice.ww3`. For
3,000,671 nodes and 79 days of hourly wind, the wind file is about 45 GB.

## 6. Run on one A100

Build the GPU program (hpc cluster, CUDA 13):

```bash
module load cuda/13.0.0
export CUDA_PATH=$(dirname $(dirname $(which nvcc)))
CARGO_TARGET_DIR=target_hpx cargo build --release --manifest-path hww3-wave/Cargo.toml --bin hww3-prop
```

Then, in a job with one A100 (`#SBATCH --gres=gpu:a100:1`, 64 GB of host
memory), four days from calm conditions:

```bash
G=grids/glob_hpx1024
F=$G/forcing
N=namelists_IRIGLOB-7M.nml
target_hpx/release/hww3-prop run $G \
    --restart calm --start 20181212000000 --stop 20181216000000 \
    --wind $F/wind.ww3 --current $F/current.ww3 --ice $F/ice.ww3 \
    --sources $G/iri.params --ice-ref $N --ref1-ug --wcor 21:0.5 \
    --out runs/hpx/part_20181212 --out-every 3 \
    --restart-out runs/hpx/rst_20181216.ww3
```

| Option | Role |
|---|---|
| `--restart calm --start T` | start from zero spectra at `T`, as WW3 starts without a restart file (a spin-up of about 3 weeks follows) |
| `--stop T` or `--hours H` | end of the run |
| `--wind`, `--current`, `--ice` | the forcing files of step 5 |
| `--sources` | the parameter file of step 4: the ST4 source terms run after the propagation |
| `--ice-ref NAMELISTS` | the ice step (IC2/IS2) and the reflection settings of those namelists |
| `--ref1-ug` | the coastal reflection `REF1` at the coastal nodes |
| `--wcor 21:0.5` | the wind correction of the IRI run: $U + 0.5\,(U - 21)$ where $U \ge 21$ m/s |
| `--out DIR`, `--out-every 3`, `--out-from T` | $H_s$ and $T_{m02}$ every 3 h, none before `T` |
| `--restart-out FILE` | a WW3 `FULL` restart at the end (15.6 GB), with the floe diameters of IS2 beside it (`.icef.f64`) |

The next part starts from that restart:

```bash
    --restart runs/hpx/rst_20181216.ww3 --itstep0 <ITSTEP> --icef-in runs/hpx/rst_20181216.icef.f64
```

where `ITSTEP` is printed at the end of the previous part
(`continue with --itstep0 N`): the parts then give the run of one job to
the bit. `scripts/hpx_long_gpu_hpc.slurm` runs one part of 4 days this
way, and `scripts/hpx_long_chain.sh` prints the whole chain from
12 December 2018 to 1 March 2019.

**Expected:** about 37 GB of GPU memory in single precision, and 340 s
per model day on an A100 (332 to 351 s over the 15 parts from 1 January to
1 March 2019, 5.6 h for the two months, against 985 s per model day for
WW3 on 252 cores on the IRI grids).

### Other parameters, precision and derivatives

| To do | Add to `run` |
|---|---|
| Other ST4 parameters | `--betamax 1.144 --scale-par SDSC2:0.7915+NLPROP:0.9903+BJGAM:1.0906` (the values of the calibration step it2alt3) |
| `BETAMAX` depending on the wind speed $U$ or its trend $dU/dt$ | `--betau KNOTS:COEFS`, `--betadu KNOTS:COEFS` (hat functions in $\ln$ `BETAMAX`) |
| Double precision | `--f64` (with `--out64` for `.f64` outputs) |
| The tangent along one parameter | `--tangent BETAMAX` (or `WIND`, `SDSC2`, `NLPROP`, `BJGAM`, `BETADU<k>`, `INIT`): `dhs_` and `dt02_` files beside the values, 75 GB of GPU memory in double precision |
| The gradient of a cost with respect to all the parameters at once | `hww3-prop adj-grad` with the seeds of the cost (`scripts/hpx_adjwin_hpc.slurm`, a window of 36 h in six jobs) |
| A run longer than one job | `--state-out DIR` then `--state-in DIR` (double precision: the run continues bit for bit) |

Every option is in [GPU wave model](../wave_model.md), section *Running*,
and the calibration windows in `scripts/hpx_window_hpc.slurm`.

## 7. Read the outputs

`run` writes `hs_YYYYMMDDHH.f32` and `t02_YYYYMMDDHH.f32`: little-endian
`float32`, one value per node in the order of the grid (NESTED, Morton),
−999.9 where the model has no value. Each node is one HEALPix pixel, so a
map at the finest nside is the value of each node repeated over its
children:

```python
import numpy as np
import healpy as hp

g = "grids/glob_hpx1024/raw/"
uniq = np.fromfile(g + "uniq.u64", "<u8")
level = np.fromfile(g + "level.u8", "u1").astype(np.uint64)
ipix = uniq - 16 * 4 ** level                       # NESTED pixel at nside 2**level
hs = np.fromfile("runs/hpx/part_20181212/hs_2018121600.f32", "<f4")

nside = 1024
m = np.full(hp.nside2npix(nside), hp.UNSEEN)
for d in np.unique(level):                          # spread each node over its nside-1024 children
    k = level == d
    r = 4 ** (10 - int(d))
    child = (ipix[k][:, None] * r + np.arange(r, dtype=np.uint64)).ravel()
    m[child] = np.repeat(np.where(hs[k] > -900, hs[k], hp.UNSEEN), r)
hp.mollview(m, nest=True, title="H_s (m)", unit="m")
```

The positions of the nodes on the globe are `raw/lon_geo.f64` and
`raw/lat_geo.f64` when the grid has frames (`raw/lon.f64`, `raw/lat.f64`
are then in the frame of each node). `scripts/p0_compare.py` compares such
a run with WW3 and with the altimeters; for gridlook, the outputs are
written as a HEALPix Zarr pyramid ([Outputs](../outputs.md), *Model output
as a HEALPix pyramid*).

## What the runs gave

Over January and February 2019, against the IRI run of WW3 on the same
forcing (note `tex/p0`):

- the GPU model on the IRI grids reproduces WW3 to 0.6 mm RMS in $H_s$;
- on `glob_hpx1024`, the RMS difference with WW3 is 0.11 m, the effect of
  the grid (resolution, polar caps, coasts) rather than of the model;
- against the altimeters, the RMSE in $H_s$ is 0.376 m for WW3 and 0.385 m
  for the HEALPix run, before calibration;
- after the calibration step it2alt3 of `BETAMAX`, `SDSC2` and `NLPROP`
  on the altimeters, the cost of the four February windows falls by 26 %
  and the altimeter RMSE to 0.30 to 0.33 m;
- the full chain with these parameters, from calm on 12 December 2018,
  reaches an altimeter RMSE of 0.335 m over January and February (0.385 m
  before, 0.376 m for WW3), with a bias of -0.10 m that is largest north of
  20°N and in winds above 15 m/s.

# WW3 structured grids on the GPU model

`hww3-prop` runs the explicit N scheme of WW3's unstructured grids
(`PDLIB_W3XYPFSN2`) on triangle meshes. The module `structgrid` of
`hww3-wave` and the command `hww3-pre struct` turn a WW3 structured grid,
regular (`RECT`) or curvilinear (`CURV`), into such a mesh, so that the
GPU model runs the grids of an existing WW3 configuration and its speed
can be compared with WW3 on the same grids. The scheme stays the
first-order N scheme: results are not those of WW3's structured schemes
(third-order `UQ` with the garden-sprinkler correction in the IRI
configuration), only close to them.

## Reading the grid

`StructGrid::read` reads `ww3_grid.nml` (namelist version) and the files
it names, as `ww3_grid` does:

| Item | Rule |
|---|---|
| `RECT` coordinates | `X0 + ix SX`, `Y0 + iy SY` (degrees); `SX`, `SY` divided by `RECT%SF`, `X0`, `Y0` by `RECT%SF0` |
| `CURV` coordinates | `CURV%XCOORD%FILENAME`, `CURV%YCOORD%FILENAME`, times `SF`, plus `OFF` |
| bottom level | `DEPTH%FILENAME` times `DEPTH%SF` (negative at sea) |
| status map | `MASK%FILENAME`: 0 land, 1 sea, 2 active boundary, 3 excluded; without a mask, sea where `ZB <= ZLIM` |
| grid edges | sea points of the first and last rows excluded, and of the first and last columns unless `CLOS = 'SMPL'` |
| file layout | free format (`IDFM = 1`) or Fortran unformatted records (`IDFM = 3`, either byte order); rows from the south (`IDLA` 1, 2) or the north (`IDLA` 3, 4) |

The counts match `ww3_grid` on the three grids of the IRI configuration
(`ww3_grid.<name>.out`):

| Grid | Type | Points | Sea | Active boundary | Excluded | Land |
|---|---|---|---|---|---|---|
| IRIGLOB-7M | `RECT` 2880 × 562, 0.125°, `SMPL` | 1,618,560 | 1,189,867 | 0 | 4,304 | 424,389 |
| ARC-15KM | `CURV` 958 × 958 | 917,764 | 358,184 | 1,455 | 209,657 | 349,923 |
| ANTARC-15KM | `CURV` 888 × 888 | 788,544 | 529,414 | 2,172 | 181,612 | 77,518 |

The 4,304 excluded points of IRIGLOB-7M are the sea points of its two edge
rows (2,658 + 1,646), excluded by `ww3_grid` although the mask file marks
them as sea.

## Triangulation

The sea points (`MAPSTA` 1 or 2) become the nodes, in WW3's order (`ISEA`:
`ix` fastest, then `iy`). Each cell whose four corners are sea gives two
triangles cut along its shorter diagonal (on the sphere); a cell with
three sea corners gives one triangle, which follows the coast more closely
than the staircase of the structured grid. With `CLOS = 'SMPL'` the last
column is joined to the first: the geometry (`geom`) takes longitude
differences across the date line when shorter (`wrap_lon`). Sea points in
no triangle (single points between land, connected to the sea only by a
corner) are dropped: 33 on IRIGLOB-7M, 84 on ARC-15KM, 10 on ANTARC-15KM.
The active-boundary points become the open boundary of the mesh (`IOBP =
2`): they keep their spectra unless a boundary file feeds them.

A grid around a pole cannot be meshed in longitude and latitude. With
`--rotate auto` (the default) a grid with a sea point within 10° of a
pole is meshed in rotated coordinates in which that pole lies on the
equator at the rotated origin, the rotated north pole at (0° N, 180° E)
for the north (`north`) and at (0° N, 0° E) for the south (`south`). The
sphere is unchanged, so the scheme, the great-circle turning and the
sub-cycling are exact in the rotated frame; only the spectral directions
are measured from the rotated north, as on WW3's rotated-pole grids. The
angle from the rotated to the geographic east at each node is written
with the mesh (`raw/angle.f64`): vector forcing (wind, currents) must be
turned by it before it reaches the model (`structgrid::rotate_vector`;
`hww3-pre ideal-wind` does it), and directional outputs turned back.
ARC-15KM is meshed this way (rotated latitudes −58.5° to 59.8°);
ANTARC-15KM has no sea point south of 78.4° S and stays geographic.

## Files

`hww3-pre struct` writes an HWW3 grid directory that `hww3-prop` reads
unchanged: `raw/{lon,lat,depth}.f64`, `raw/tri.u32`, `raw/obc.u32` and the
namelist as `ww3_grid.nml` (spectral grid and `DMIN`), plus
`raw/ij.u32` (index `iy NX + ix` of each node in the structured grid, to
put the outputs back on it), `raw/lon_geo.f64`, `raw/lat_geo.f64` and
`raw/angle.f64`.

```text
hww3-pre struct WW3_GRID.nml --data DIR --out GRID_DIR [--rotate auto|none|north|south]
hww3-pre ideal-wind GRID_DIR --out wind.ww3 --start YYYYMMDDHHMMSS --hours H [--speed U]
hww3-src build-params GRID_DIR NAMELISTS.nml OUT.params
hww3-prop run GRID_DIR --restart calm --start T --wind wind.ww3 --sources OUT.params --hours H --out DIR
```

`scripts/struct_run_hpc.slurm` runs these on one A100 of the hpc cluster; the whole recipe, from the copy of the inputs to the comparison with WW3, is in [Run a WW3 structured-grid configuration](tutorials/run_structured_grid.md).

## Physics of the IRI configuration left out

The IRI configuration (`IRIGLOB-7M`, `ARC-15KM`, `ANTARC-15KM` under
`ww3_multi`, 140 days from 12 December 2018) uses terms and options that
`hww3-wave` does not have. The GPU runs leave them out:

| WW3 | IRI setting | GPU model |
|---|---|---|
| propagation | `PR3` (`UQ`, third order, with GSE correction `WDTHCG = WDTHTH = 1.5`) | first-order N scheme on triangles (`PDLIB_W3XYPFSN2`) |
| whitecapping | `SDSBCHOICE = 3` with the isotropic cumulative term `SDSCUM = 0.3` | ported since (see below); the runs above used `SDSBCHOICE = 1`, `SDSCUM = 0` (the HWW3 variant of ST4), the rest of `&SDS4` and `&SIN4` kept (`BETAMAX 1.57`, `SDSC2 -3.8`, ...) |
| ice | `IC2` (under-ice boundary layer) and `IS2` (ice scattering and break-up), ice from ERA5 | not ported: ice only as WW3 masks it without these terms |
| reflection | `REF1` (coast and iceberg reflection) | not ported |
| obstructions | `OBST%FILENAME` (sub-grid blocking) | not used by the triangle scheme |
| grid coupling | three grids exchanging spectra in `ww3_multi` | each grid alone; the active-boundary points of the polar grids keep their spectra |
| time steps | `DTMAX 2520`, `DTXY 420`, `DTKTH 210` | global step 600 s, `DTKTH 300`, geographic sub-steps from the CFL of each component (`ITER`) |

The spectral grid is the configuration's (`NK = 36`, `NTH = 36`, `FREQ1 =
0.0339`, `XFR = 1.1`), with the source parameters of its namelists. The
option `--par-red` of the source kernel needs `NK <= 32` and is off; the
options `--uq-weights` and `--dia-unit-dn` (below) are off by default.

## Results on IRIGLOB-7M (one A100, single precision)

Runs of `scripts/struct_run_hpc.slurm` and `scripts/struct_probe_hpc.slurm`
on an A100-SXM4-80GB of hpc, with the wind and currents that WW3 used on
the grid (`FIELD_NC/WW3-IRIGLOB-7M_201901.nc`, 1-8 January 2019, written
on the nodes by `scripts/struct_fieldnc.py`), from calm conditions on
1 January 00 h:

| Run | Job | Hours | s per model day |
|---|---|---|---|
| idealised wind, from calm | 4509420 | 24 | 4,153 |
| FIELD_NC wind and currents, from calm | 4514626 | 72 | 3,500 |

The cost of the 72 h run stays at 840-900 s per 6 h while the mean H_s
grows from 0.97 to 2.16 m: it does not come from the calm start. More than
99 % of it is the source kernel. The source integration of `W3SRCE` takes
dynamic sub-steps limited by the largest allowed change of the spectrum,
with at least `DTMIN = 10` s: probes of 1 h from the restart of 4 January
00 h (mean raw step `dtdyn` of the source kernel at every 1000th node;
sub-steps per 600 s step `min(60, 600 / max(dtdyn, DTMIN))`) give

| Grid, namelist | Job | Sub-steps per step (mean, median, p90) | s per model day (1 h) |
|---|---|---|---|
| IRIGLOB-7M, IRI namelist (`FXFM3 20`, `SDSBR 0.005`) | 4530985 | 36.6, 60, 60 (51 % of the nodes at `DTMIN`) | 3,492 |
| IRIGLOB-7M, `SDSBR 0.0009` | 4533686 | 25.7, 18.1, 60 | 2,342 |
| IRIGLOB-7M, `FXFM3 2.5` | 4532957 | 15.3, 11.8, 36.9 | 1,561 |
| IRIGLOB-7M, `FXFM3 2.5` and `SDSBR 0.0009` | 4533687 | 10.6, 10.9, 17.8 | 1,196 |
| IRIGLOB-7M, HWW3 namelist (`BETAMAX 1.75`, `SINTABLE 0`, ST4 defaults) | 4532958 | 1.5, 1.0, 2.9 | 343 |
| v5 K=4 (NK 32), HWW3 namelist | 4530985 | 1.7, 1.0, 2.4 | 263 (101.5 over 48 h) |

So the cost is set by the source parameters of the configuration, not
by the grid or by `NK = 36`: the prognostic range up to 20 times the mean
frequency (`FXFM3 = 20`) with frequencies up to 0.96 Hz, and the
saturation threshold `SDSBR = 0.005`, make the limiter take 20 times more
sub-steps than in the HWW3 runs. WW3 integrates the sources with the same
limiter. Per node and sub-step the kernel costs about 0.56 µs on
IRIGLOB-7M (NK 36) and 0.7 µs on v5 K=4 (NK 32); with the HWW3 namelist
the cost per node is about 1.2 times that of v5 K=4 (36 frequencies
instead of 32, 3 nodes per SM instead of 4 in the source kernel). The
replacement of `SDSBCHOICE = 3` and `SDSCUM = 0.3` changes the
dissipation and so possibly the number of sub-steps WW3 takes.

## The polar grids

ARC-15KM (meshed in rotated coordinates) and ANTARC-15KM run 12 h from
calm on 1 January 2019 with the ERA5 wind and ice and the CMEMS currents of
the same week (interpolated by `hww3-pre prnc`, the vectors of ARC-15KM
turned into the rotated frame), with the IRI namelist as on IRIGLOB-7M.
Their active-boundary points keep calm spectra (no coupling between the
grids):

| Grid | Nodes | Job | s per model day | ms per node and model day |
|---|---|---|---|---|
| IRIGLOB-7M | 1,189,834 | 4514626 | 3,500 | 2.94 |
| ARC-15KM | 358,100 | 4537364 | 1,127 | 3.15 |
| ANTARC-15KM | 529,404 | 4537365 | 1,805 | 3.41 |

The three grids one after the other take 6,432 s per model day on one
A100 with the IRI source parameters, against 985 s per model day for
WW3 on 252 processes (about 69 core-hours per model day, the A100 1.8
hours); with the source parameters of the HWW3 runs IRIGLOB-7M alone takes
343 s per model day.

At NK 36 the source kernel holds about 43,150 B per node in single
precision (3 nodes per SM, against 4 at NK 32) and about 85,000 B in
double precision (1 node per SM, against 2).

H_s against `FIELD_NC` (`scripts/struct_compare.py`; WW3 started 20 days
earlier, so the GPU run lacks the swell at first):

| Time | Mean H_s GPU / WW3 (m) | Bias (m) | RMSE (m) | Correlation |
|---|---|---|---|---|
| 1 Jan 12 h | 1.30 / 2.12 | -0.82 | 1.06 | 0.70 |
| 2 Jan 12 h | 1.81 / 2.12 | -0.31 | 0.67 | 0.82 |
| 3 Jan 12 h | 2.09 / 2.13 | -0.05 | 0.49 | 0.88 |
| 4 Jan 00 h | 2.16 / 2.13 | +0.03 | 0.48 | 0.89 |

The WW3 reference took 137,953 s of wall time on 252 MPI processes of
Datarmor for the 140 days (`log.mww3`), 985 s per model day for the three
grids together (2,077,465 sea points).

## Romero's whitecapping (`SDSBCHOICE = 3`)

`W3SDS4` with `SDSBCHOICE = 3` (Romero 2019) and the isotropic cumulative
term (`SDSCUM > 0`), as the IRI configuration sets them, is ported to the
CPU reference (`sources::sds4`), the value kernel (`sds4_romero` in
`srce`) and the tangent kernel (`sds4_romero_tl` in `srce_tl`): the
breaking-crest density from the directional saturation, modulated by the
cumulative mean square slope in the direction of the long waves
(`SDSFACMTF`, `SDSNMTF`, `SPMSS`, with `DLWMEAN` of `W3SPR4`), the
breaking strength from `SDSBT`, the pseudo-diagonal, and the isotropic
cumulative rate summed over the longer waves (`DIKCUMUL = NINT(SDSBRF1 /
(XFR - 1))`, set by `W3SDS4` itself). The kernels choose the branch at
compile time from the parameters (`SourceKernel::romero`), so the kernels
of `SDSBCHOICE = 1` are generated as before.

Checks (`scripts/st4_romero_ref_hpc.slurm`, `scripts/st4_romero_gpu_hpc.slurm`):
a `mod_def.ww3` of grid v5 K=4 with the `&SIN4`, `&SDS4` and `&SNL1` of the
IRI namelists, and the source-term harness of M2 on 1,864 nodes of the
restart of 8 January 2026.

| Check | Result |
|---|---|
| CPU against WW3, `W3SDS4` | S max 8.6e-6, RMS 3.9e-7 (relative, per node) |
| CPU against WW3, whole `W3SRCE` | spectrum max 4.7e-6; same dynamic sub-steps (1 to 60, mean 3.72), `LLWS`, `LBREAK`, `SHAVE` identical |
| GPU against CPU and WW3, f32 and f64 | spectrum max 7.5e-5 at one node (ISEA 9401), mean 3.3e-7; H_s within 8.8e-5 m |
| tangent against central differences (M3 check, h 1e-4) | no smooth node above 1e-4 in any direction (largest 9.9e-6) |
| the default path (`SDSBCHOICE = 1`) | 2 h of v5 K=4 identical to the bit to main in f32 and f64; the M3 check prints the same numbers |

The largest GPU difference is at a node where the source integration takes
the `DTMIN` floor: with the same `&SIN4` and `SDSBCHOICE = 1`, the
established kernel differs there by 1.6e-3 from the CPU, and the CPU by
2.8e-3 from WW3. The tangent is not defined where the breaking strength
vanishes (`BTOVER = 0`, where Lambda jumps to zero, so that the cumulative
rate of the shorter waves jumps too) and at the floor of the saturation
(`1e-14`); it takes the one-sided derivative there.

## The `ww3_multi` reference

The coupled run of the three grids is checked against `ww3_multi` from the
IRI build, run on Datarmor with `scripts/iri_multi_prep.pbs` and
`scripts/iri_multi_ref.pbs`:

- the mod_defs come from the IRI `ww3_grid` namelists;
- the forcing covers 1 to 3 January 2019, made with the IRI `ww3_prnc`
  namelists;
- the SCRIP conservative weights of the feedback are computed by
  `ww3_multi` itself;
- the run starts from calm at 1 January 00h for one hour, then 01h to 07h
  is run from those restarts in chained jobs, each under 100 core-hours,
  with hourly H_s per grid.

The current forcing, `cur_l4_rep`, is taken from
`L4_GLO_PHY_REP/NC4/cur_2019.nc` (daily `ugos`, `vgos` at 0.125°). This is
assumed, not confirmed, to be the `cur.nc` that the IRI toolbox links, so
the currents of this reference may differ from those of the IRI run.

Costs:

- With 28 ranks per node `ww3_multi` runs out of memory, at about 4.3 GB
  per rank. With 14 ranks per node, the hour from calm costs about 50
  core-hours.
- Most of that hour is the second global step of 1080 s, which suggests
  the source-term step stays near its minimum while the young seas grow.
- The 6 h from 01h to 07h ran on 6 nodes with 20 ranks per node, in four
  chained jobs (01-02h, 02-04h, 04-06h, 06-07h). They took 16.4, 17.8,
  11.7 and 7.4 min, 149 core-hours in all.
- Each job spends about 3.4 min starting up (initialisation and reading
  the restarts). The cost per model hour fell as the seas matured, from
  about 13 min for the first hour to about 3.5 min for the last.

### Comparison with the coupled GPU run

`scripts/multi_iri_gpu_hpc.slurm` runs the three grids coupled in UQ mode
on one A100. It uses WW3's own forcing picked at the sea points, the
source terms, the ice and reflection settings and the SCRIP weights of the
reference. `scripts/multi_cmp_hpc.sh` then compares the hourly H_s with
`scripts/multi_compare.py`.

The exchange tables built from the reference's SCRIP files give:

- 1,455 boundary points on ARC-15KM and 2,172 on ANTARC-15KM, fed by
  3,185 and 4,872 IRIGLOB-7M points;
- 61,536 and 20,982 receivers of the feedback;
- 8,057 bilinear corners that are never overwritten;
- 51 points of inferred land, the same 51 points that WW3 leaves without
  H_s.

Two causes explained the first differences:

- **Wind correction.** The IRI build has the WCOR switch, with
  `WCOR1 = 21 m/s` and `WCOR2 = 0.5` in `&MISC` on all three grids.
  `W3UWND` applies `UA + (UA - WCOR1) WCOR2` where `UA >= WCOR1`, after the
  WNT2 time interpolation and before the current is removed. Without it,
  the GPU run fell short in strong winds, by up to 0.34 m of H_s at 01h in
  the northern North Sea on ARC-15KM.
  - `UqSetup` now reads `WCOR1` and `WCOR2` and passes them through
    `Config::wcor`. The tangent wind kernel takes the factor `1 + WCOR2`
    above `WCOR1`.
  - An infinite `WCOR1`, which is the default, leaves the default path
    untouched.
- **Floe diameter in the restarts.** The reference is a chain of
  `ww3_multi` runs. `W3IORS` writes and reads the IS2 floe diameter
  `ICEF` only when the `ICEF` coupling output is set, so each restart in
  the chain starts the floes again. A continuous GPU run keeps them, which
  leaves differences of up to 0.075 m on ARC-15KM and 0.10 m on
  ANTARC-15KM at the ice points.
  - `scripts/multi_chain_gpu_hpc.slurm` runs the GPU as the same chain
    (00-01h, 01-02h, 02-04h, 04-06h, 06-07h), each part starting from the
    restarts of the previous one in WW3's layout.

With both, the per-point RMS of the H_s difference in time over 01h to
07h is:

| grid        | median RMS (m) | largest RMS (m) |
|-------------|----------------|-----------------|
| IRIGLOB-7M  | 1.2e-7         | 7.8e-3          |
| ARC-15KM    | 1.7e-7         | 1.1e-3          |
| ANTARC-15KM | 2.1e-7         | 1.3e-3          |

The exchange points stay as close: at most 6e-5 m at the polar boundary
points, 4.6e-4 m at the feedback receivers and 1.6e-4 m at the bilinear
corners.

The forcing at the sea points matches the reference. The curvilinear
grids take geographic east and north components, as in `W3UWND`, so there
is no rotation to apply. The time interpolation of wind and currents in
`ww3_multi` is the one the GPU run uses.

A reference that a continuous run could be compared with at the ice
points would need the `ICEF` coupling output in the `ww3_multi` chain.

The 7 h from calm cost 446 s on one A100 with the full physics, about
1,530 s per model day. The `ww3_multi` chain takes about 58 min on 84 to
168 cores.

### Speed of the coupled run

Over the 2 h from the restarts of 1 January 06 h
(`scripts/iri_profile_gpu_hpc.slurm`, job 5273209), the coupled run took
785 s per model day in single precision and 1,831 s in double precision,
against 985 s for WW3 on 252 processes. With `--profile`, the time went:

| part | single | double |
|---|---|---|
| source kernel | 37 % | 68 % |
| UQ geographic step | 38 % | 19 % |
| forcing on the host | 19 % | 8 % |
| `ktp3` | 5 % | 4 % |

Three changes followed:

- **Extremes of the currents (default).** The sub-step counts of
  `W3XYP3` (`uqgrid::ptab`) take the extremes of the currents once per
  step instead of once per spectral component. The counts are the same to
  the bit.
- **`--uq-weights` (off by default).** The weights of the averaging of the
  UQ scheme are found once per frequency and step (kernel `uq_weights`,
  9 `NTH NSEA` values, 1.54 GB for IRIGLOB-7M in single precision) instead
  of at every point, neighbour and sub-step.
- **`--dia-unit-dn` (off by default).** The value source kernel keeps the
  diagonal of the DIA with each unit instead of in shared memory, and
  `W3SDS4` takes the extended spectrum as its scratch. A cube with the
  IRI DIA then needs 74.6 KB of shared memory in double precision instead
  of 85.0 KB (two cubes per A100 multiprocessor instead of one), and
  38.0 KB in single precision instead of 43.2 KB (four instead of three).
  The operations are the same, but the compiled code rounds otherwise:
  - the 2 h of grid v5 K=4 (`NK 32`) differ from the default by at most
    1.7e-15 m in H_s in double precision and 5.9e-4 m in single
    precision (job 5353446);
  - the IRI grids (`NK 36`) were identical to the bit in double
    precision.

  Hence an option.

`scripts/iri_speed_gpu_hpc.slurm` (job 5447132, commit 1c2b3a7) gave, in
s per model day:

| run | single | double |
|---|---|---|
| default | 642 | 1,684 |
| `--uq-weights` | 538 | 1,572 |
| `--dia-unit-dn` | 737 | 1,159 |
| `--dia-unit-dn --uq-weights` | 637 | 1,049 |
| `--units 64` | 712 | 2,050 |

- **Bit identity.**
  - Each default run is identical to the bit with the reference job
    5273209.
  - So are `--uq-weights` and `--units 64`.
  - `--dia-unit-dn` changes H_s by at most 1.0e-3 m in single precision
    (median 0) and not at all in double precision.
- **Which options to use.** In single precision the per-unit diagonal is
  slower, so the fastest run is `--uq-weights` alone, against 985 s for
  WW3. In double precision the fastest run is `--dia-unit-dn
  --uq-weights`.
- **Default path.** On grid v5 K=4 the default path is identical to the bit
  with main (job 5447131).
- **Tangent.** The coupled tangent (`scripts/multi_tl_gpu_hpc.slurm`,
  `H=1e-6`) gave the same statistics with and without `--uq-weights`
  (jobs 5353447 and 5353448).

Without `--profile`, `hww3-prop multi` no longer synchronises the device
after each grid, so the host prepares the forcing of a grid while the
kernels of the previous one run. The host part of the forcing is now
0.1 to 0.4 s per grid over the 2 h, against waits for the device of 9 to
29 s, and the run is 1 % faster (job 5447393, the same results to the
bit). The forcing no longer limits the coupled run.

A run cut into parts by `--restart-out` and continued with `--icef-in`
gives the same H_s and T_m02 to the bit as one run (06h to 08h, job
5447393). Without `--icef-in`, the floe diameters of IS2 start again
from 1000 m and H_s differs by up to 0.14 m on the polar grids.

### The long comparison with WW3: January and February 2019

The GPU chain of `scripts/iri_long_gpu_hpc.slurm` ran from calm on 12
December 2018 to 1 March 2019 (single precision, H_s every 3 h from
1 January), with the forcing of the IRI run made by
`scripts/iri_long_prep.pbs`. Its H_s was compared with the hourly H_s of
the IRI run of WW3 (`FIELD_NC`, extracted by the `hs` stage) by
`scripts/iri_long_compare.py`, at 472 times from 1 January 00h to 28
February 21h.

| grid | bias (m) | RMS difference (m) | correlation | mean H_s of WW3 (m) |
|---|---|---|---|---|
| IRIGLOB-7M | +0.000 | 0.001 | 1.0000 | 2.00 to 2.03 |
| ARC-15KM | +0.000 | 0.001 | 1.0000 | 2.76 to 2.80 |
| ANTARC-15KM | +0.000 | 0.001 | 1.0000 | 3.10 to 3.14 |

The values are the same in January and February. The H_s of `FIELD_NC`
is stored in steps of 0.002 m (16-bit integers), so the 99th percentile
of the difference, 0.001 m, is the rounding of the reference. On 10
January 12h (ARC-15KM) and 20 February 12h (IRIGLOB-7M):

- 0.009 % and 0.001 % of the sea points differ by more than 1 cm;
- none differs by more than 10 cm;
- the largest differences are 7 and 4 cm.

The coupled GPU run, from the same calm start with the same forcing,
reproduces the WW3 run to the precision of its outputs after 20 to 80
days.

### The long comparison with WW3: preparation

The IRI run of WW3 (`IRI_15KM_L4SAT_11/111901` on Datarmor, by Mickael
Accensi) ran `ww3_multi` from calm on 12 December 2018 00h to 1 May
2019 00h: 20 days of spin-up, then hourly fields of H_s, wind, ice and
currents in monthly `FIELD_NC` files for January to April 2019. The GPU
run is made to repeat it:

1. **Forcing, on Datarmor.** `scripts/iri_long_prep.pbs`:
   - stage `prnc` runs `ww3_prnc` over the whole run with the run's own
     namelists and the mod_defs of the `ww3_multi` reference, and checks
     that each field reads the same file, variables and input grid as the
     run's `ww3_prnc` logs;
   - stage `pick` keeps the sea points of the UQ grids (`hww3-pre
     field-struct`);
   - stage `hs` extracts H_s from `FIELD_NC`.
2. **GPU run, on hpc.** `scripts/iri_long_gpu_hpc.slurm` runs one part of
   five days on one A100, from calm or from the restarts and the IS2 floe
   diameters (`--icef-in`, not in WW3's restarts) of the previous part.
   H_s and T_m02 are written every three hours from 1 January
   (`--out-from`, `--out-every`). `scripts/iri_long_chain.sh` prints the
   28 chained `sbatch` commands.
3. **Comparison.** `scripts/iri_long_compare.py` gives, per grid and
   month: bias, RMS difference, scatter index and correlation of H_s,
   maps of the mean and RMS difference over the period, and the daily
   mean H_s of both runs.

Estimates:

| item | size or cost |
|---|---|
| GPU time, single precision (about 800 s per model day) | 140 model days, about 31 A100-hours |
| forcing on the full grids (Datarmor scratch) | about 110 GB, 2 h of `ww3_prnc` |
| forcing at the sea points (to copy to hpc) | about 70 GB |
| GPU outputs, every 3 h from 1 January | about 26 GB |
| WW3 H_s extracts (to copy to hpc) | about 10 GB |

The current file is assumed, not yet confirmed, to be
`FORCING/L4_GLO_PHY_REP/NC4/cur_2019.nc`:

- the run's `wavesetup.env` sets `cur = 'cur_l4_rep'`;
- the toolbox's `process_forcing.sh` takes `cur_<year>.nc` from the
  directory of that key;
- that file holds daily `ugos`, `vgos` on 2880 x 1440 points from 1
  December 2018, as the run's `ww3_prnc` log reads (`cur.nc`, from 12
  December 2018).

ERA5 `wind_2019.nc` and `ice_2019.nc` also start on 1 December 2018.

The GPU run keeps the differences with WW3 described in this page (the
physics left out, the exchanges of `ww3_multi`).

### The tangent through the coupling

`scripts/multi_tl_gpu_hpc.slurm` checks the tangent of one coupled sync
interval in double precision, 06h00 to 06h42 on 1 January 2019. The set-up
is that of the comparison above, started from the 06h restarts of the GPU
chain:

- WW3's own forcing, with WCOR active on the polar grids;
- the source terms;
- the ice and reflection step;
- the SCRIP feedback.

The tangent runs along a relative change of the spectra of all three grids
(`--tangent INIT`). It is compared with central differences of step
`h = 1e-4`.

On one A100 (job 5230613, 7 min in all) the tangent and the central
difference agree to 1e-4 at 98.5 % of the points of IRIGLOB-7M, 95.9 % of
ARC-15KM and 97.4 % of ANTARC-15KM, with a median relative difference of
2.5e-9.

At most of the remaining points, one one-sided difference matches the
tangent, with a median relative difference of 4e-5, while the other jumps
by up to about 1e-2 m of H_s. These are discrete switches of the value
run, which a tangent cannot follow. They gather where the winds are
strong: more than half of the points where U10 reaches 21 m/s are among
them, against 1.5 to 4 % overall.

Neither side matches at 848, 911 and 662 points (0.07 %, 0.25 % and
0.13 %), where both perturbed runs jumped. On the polar grids these are
seas of about 4 m with winds near 18 m/s.

The boundary points of the polar grids and the receivers of IRIGLOB-7M
show the same split, so the exchanges carry the tangent as the value.

The `INIT` direction does not pass through the derivative of the WCOR
correction, since the wind is fixed. That derivative is the factor
`1 + WCOR2` above `WCOR1`.

### The tangent of the WCOR correction

`scripts/wcor_tl_gpu_hpc.slurm` checks the wind tangent of ARC-15KM alone
(`hww3-prop run --tangent WIND`) over one hour, with WCOR on and then off.
It starts from the restarts of the GPU chain in WW3's layout
(`--restart-struct`). It uses WW3's own forcing, the source terms and the
ice and reflection step, in double precision. It compares the tangent with
central differences of `--wind-factor`, and `--wcor off` removes the
correction. Both options are off by default.

From 06h with `h = 1e-6` (job 5268988, 3.3 min), the median relative
difference between the tangent and the central difference is:

| U10 (m/s)           | WCOR on | WCOR off |
|---------------------|---------|----------|
| below 5             | 1.5e-10 | 1.5e-10  |
| 5 to 10             | 1.7e-10 | 1.7e-10  |
| 10 to 15            | 3.0e-10 | 3.0e-10  |
| 15 to 21            | 6.6e-10 | 6.6e-10  |
| 21 and above        | 2.2e-8  | 6.9e-10  |

Above `WCOR1`, the tangent with WCOR is 1.33 times the tangent without it
(median), and the finite differences agree.

Most of the rest of the points match one one-sided difference within
1e-3. Neither side matches at 136 points, all below 21 m/s.

With `h = 1e-4` the same runs agree only to 5e-3 to 3e-2 above 15 m/s,
with WCOR on or off (job 5268970). There both perturbed runs often jump,
through a switch of the number of dynamic source steps, which strong winds
make frequent. One hour after a start from calm (job 5268963), the
switches reach the moderate winds too.

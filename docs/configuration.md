# Configuration

A grid is described by one JSON file, passed to the program:

```bash
hww3-grid configs/natl_v3_datarmor.json > grids/natl_v3_summary.json
```

Relative paths are resolved against the directory of the configuration
file. The program prints a JSON summary on stdout and fails if the mesh is
invalid or, when `quality.enforce` is true, if a triangle angle is outside
the accepted range.

To build a grid for another region or a finer grid, see
[A grid for another region](new_region.md).

## Example: North Atlantic

```json
{
  "name": "natl",
  "domain": { "lon_min": -100.0, "lon_max": 45.0, "lat_min": 0.0, "lat_max": 80.0 },
  "ellipsoid": "wgs84",
  "nside_min": 128,
  "nside_max": 2048,
  "max_level_span": 4,
  "refine_bathy": { "wl": 100.0, "slp": 10.0, "fl": -1.0, "grade": 0.2,
                    "slope_max_depth_m": 300.0, "min_depth_m": 1.0 },
  "min_depth_m": 5.0,
  "wet_fraction": 0.5,
  "keep_largest_component": true,
  "bathy": "../data/gebco/natl/meta.json",
  "output_dir": "../grids/natl_v3",
  "quality": { "min_angle_deg": 20.0, "max_angle_deg": 130.0, "flips": true,
               "max_level_jump": 1, "trim_boundary": true, "enforce": true },
  "ww3": { "nth": 36, "nk": 32, "freq1": 0.0373, "xfr": 1.1, "dir_offset": 0.0,
           "dtmax": 600.0, "dtxy": 600.0, "dtkth": 300.0, "dtmin": 10.0,
           "zlim": -0.1, "dmin": 2.0 }
}
```

## Keys

| Key | Default | Meaning |
|---|---|---|
| `name` | required | grid name; output files `<name>.msh`, `<name>.obc`, `namelists_<name>.nml` |
| `domain` | required | box `lon_min, lon_max, lat_min, lat_max` (geodetic degrees, lon in (-180, 180]). Cells whose centre is outside are not wet; wet cells touching them are open-boundary nodes, or coastal nodes with `"edge": "coast"` (default `"open"`), as for a global grid cut at a polar cap |
| `ellipsoid` | `"wgs84"` | `"wgs84"`: latitudes converted to authalic latitudes for HEALPix; `"sphere"`: no conversion |
| `nside_min` | required | coarsest nside (power of two) |
| `nside_max` | required | finest nside (power of two) |
| `max_level_span` | 4 | maximum number of levels between `nside_min` and `nside_max` |
| `refine_bathy` | none | depth and slope criteria, see below |
| `refine` | `[]` | optional distance rules `{max_dist_km, nside}`: a cell closer than `max_dist_km` to the coast gets at least `nside` (grids v1 and v2) |
| `min_depth_m` | 5 | cells whose mean wet depth is below this are dry |
| `wet_fraction` | 0.5 | minimum fraction of wet bathymetry samples for a wet cell |
| `keep_largest_component` | true | keep only the largest connected wet region |
| `keep_components_at` | none | with `keep_largest_component`, also keep the regions holding the wet node nearest to each `[lon, lat]`: seas joined to the ocean by straits narrower than the cells (the Black Sea through the Bosporus), while the depressions below sea level of GEBCO (Caspian, Qattara) stay out |
| `bathy` | required | `meta.json` of the bathymetry (from `scripts/prep_gebco.py`) |
| `coast` | `{"source": "bathy"}` | coastline of the distance rules (read only if `refine` is not empty): `{"source": "shapefile", "path": ...}`, `{"source": "gshhg", "path": ..., "levels": [1]}` or `{"source": "bathy"}` |
| `output_dir` | required | output directory |
| `quality` | see below | triangle-quality control |
| `ww3` | see below | parameters of `ww3_grid.nml` |

### `refine_bathy`

Mesh-size functions of OceanMesh2D (same names and meaning), see
[Algorithm](algorithm.md): required size
$\min(T_{M2}\sqrt{gh}/\alpha_{wl},\, 2\pi h/(\alpha_{slp}|\nabla\tilde h|))$, then
the grade limit.

| Key | Default | Meaning |
|---|---|---|
| `wl` | 0 | cells per shallow-water M2 wavelength (OceanMesh2D `wl`, 25–100 there) |
| `wave_time_s` | 0 | $T_{M2}/\alpha_{wl}$ in seconds, overrides `wl` when > 0; one of the two is required |
| `slp` | 0 | cells per topographic length scale $2\pi h/\lvert\nabla h\rvert$ (OceanMesh2D `slp`, 10–30 there; alias `slope_points`); 0 disables it |
| `fl` | 0 | low pass before the gradient: 0 none, > 0 cut-off wavelength in km, < 0 Rossby radius divided by \|`fl`\| |
| `grade` | 0 | maximum growth of the size per unit distance (OceanMesh2D `g`, default 0.2 there); 0 disables it |
| `slope_max_depth_m` | 0 | the slope criterion applies only shallower than this; 0 = all depths |
| `min_depth_m` | 1 | floor of $h$ in the size functions; land samples count as this depth |
| `smooth_km` | 0 | block size for averaging the bathymetry; 0 = half the finest cell size |
| `cfl_substeps` | 0 | cap on the explicit sub-steps of the lowest frequency per `ww3.dtxy` (see [Algorithm](algorithm.md), section 10); 0 disables it |
| `cfl_efficiency` | 0.8 | CFL length, in cell sizes, assumed by the cap during the refinement |
| `cfl_passes` | 3 | largest number of builds used to remove the nodes still above `cfl_substeps` |
| `cfl_boundary` | false | count the coastal and open-boundary nodes in the cap, as WW3 does with `UGBCCFL = T` (its default): coastal blocks are capped at the depth of their wet samples with `cfl_boundary_efficiency`, and the passes merge the cells of the boundary nodes above `cfl_substeps` too. Experimental: on the North Atlantic it closes the Danish straits (see [Algorithm](algorithm.md), section 10) |
| `cfl_boundary_efficiency` | 0.45 | CFL length, in cell sizes, assumed for the coastal blocks with `cfl_boundary` (median of the coastal nodes of grids v3 to v5: 0.46–0.47, against 0.76–0.83 inside) |

### `quality`

| Key | Default | Meaning |
|---|---|---|
| `min_angle_deg` | 20 | smallest accepted triangle angle |
| `max_angle_deg` | 130 | largest accepted triangle angle |
| `flips` | true | Delaunay edge flips (max-min angle) inside the mesh |
| `max_level_jump` | 1 | largest level difference allowed across a flipped edge |
| `alternate` | true | alternate the diagonals of nearly square 2×2 blocks of equal pixels from one row of blocks to the next, so that the triangles do not all share one orientation |
| `alternate_max_ratio` | 1.2 | largest ratio of the two diagonals of an alternated block |
| `cfl_flips` | true | edge flips that lengthen the explicit WW3 time step where it is short |
| `cfl_threshold` | 0.8 | CFL length, in cell sizes, below which a node is improved by `cfl_flips` |
| `trim_boundary` | true | remove boundary triangles outside the angle range |
| `enforce` | true | fail if an angle is still outside the range |

### `ww3`

| Key | Default | WW3 namelist |
|---|---|---|
| `nth` | 36 | `SPECTRUM%NTH` (directions) |
| `nk` | 32 | `SPECTRUM%NK` (frequencies) |
| `freq1` | 0.0373 | `SPECTRUM%FREQ1` (Hz) |
| `xfr` | 1.1 | `SPECTRUM%XFR` |
| `dir_offset` | 0 | `SPECTRUM%THOFF` |
| `dtmax`, `dtxy`, `dtkth`, `dtmin` | 600, 600, 300, 10 | `TIMESTEPS%*` (s) |
| `zlim` | -0.1 | `GRID%ZLIM` (m) |
| `dmin` | 2 | `GRID%DMIN` (m), also the floor of the depths written to the mesh |

## Bathymetry input

`scripts/prep_gebco.py` cuts GEBCO 2024 to the domain plus a margin and
writes `elev.f32` (little-endian float32, elevation in m, positive up,
row-major with longitude fastest and latitude increasing) and `meta.json`:

```text
{"nlon": <int>, "nlat": <int>, "lon0": <deg>, "lat0": <deg>,
 "dlon": 0.004166666666662877, "dlat": 0.004166666666662877,
 "file": "elev.f32", "source": "GEBCO_2024.nc", "stride": 1}
```

`lon0`, `lat0` are the centre of the first sample; the GEBCO step is 15
arc-seconds.

```bash
python scripts/prep_gebco.py data/gebco/GEBCO_2024.nc data/gebco/natl -100 45 0 80 --margin 3
```

When the samples cover all longitudes (`nlon · dlon` = 360°, the whole
GEBCO cut with `-180 180 -90 90 --margin 0`, 15 GB), the columns are
periodic: the low pass, the slope and the grade limit of `refine_bathy`
cross the date line. `configs/glob_hpx_datarmor.json` (nside 512 offshore
to 4096 at the coasts) and `configs/glob_hpx1024_datarmor.json` (nside 512
to 1024) are the global grids over the whole sphere, poles included, with
the rules of grid v5 $K=4$ and the spectrum and time steps of the IRI
grids, built on Datarmor by `scripts/hpx_grid.pbs`.

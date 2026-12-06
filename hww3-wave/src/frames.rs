//! Per-node direction frames for the grids that contain a pole (the global
//! HEALPix grids).
//!
//! The explicit N scheme of WW3 works in longitude and latitude: the
//! advection velocity `(FACX cg cos θ / CLATS, FACY cg sin θ)` and the
//! great-circle turning `-tan φ / R` are singular at a pole. Each node
//! therefore carries its spectrum, its coordinates and its directions in one
//! of three spherical frames:
//! - the geographic frame where `|lat| < split` (45° by default);
//! - the rotated frame of [`Rotation::North`] (the north pole moved to the
//!   rotated point (0°, 0°)) where `lat >= split`;
//! - the rotated frame of [`Rotation::South`] where `lat <= -split`.
//!
//! Every node then lies within `90° - split` of the equator of its frame
//! (`|tan φ| <= 1` for 45°), and each polar cap spans rotated longitudes
//! within ±45° of 0, away from the seam of its frame.
//!
//! A grid directory with frames holds, besides the usual `raw/` arrays:
//! `raw/frame.u8` (0 geographic, 1 north, 2 south), `raw/lon_geo.f64` and
//! `raw/lat_geo.f64` (geographic coordinates) and `raw/angle.f64` (the angle
//! `a` from the east of the node's frame to the geographic east, degrees,
//! as [`Rotation::point`]: a direction at `φ` from the geographic east lies
//! at `φ + a` from the east of the frame); `raw/lon.f64` and `raw/lat.f64`
//! hold the coordinates of each node in its own frame. The quantities of one
//! node (`CLATS`, the great-circle turning, the velocities) and the geometry
//! of the triangles whose three nodes share a frame are then those of an
//! ordinary grid. The triangles whose nodes lie in different frames (a ring
//! around `|lat| = split`) are handled by [`crate::geom::Ring`].

use crate::structgrid::Rotation;
use anyhow::{bail, Context, Result};
use std::path::Path;

/// Default latitude (degrees) beyond which a node takes a rotated frame.
pub const SPLIT_DEG: f64 = 45.0;

/// Frame code: geographic.
pub const GEO: u8 = 0;
/// Frame code: [`Rotation::North`].
pub const NORTH: u8 = 1;
/// Frame code: [`Rotation::South`].
pub const SOUTH: u8 = 2;

/// The rotation of a frame code.
pub fn rotation(f: u8) -> Rotation {
    match f {
        NORTH => Rotation::North,
        SOUTH => Rotation::South,
        _ => Rotation::None,
    }
}

/// The direction frame of every node of a grid.
#[derive(Clone, Debug)]
pub struct Frames {
    /// Frame code of each node ([`GEO`], [`NORTH`], [`SOUTH`]).
    pub frame: Vec<u8>,
    /// Geographic longitude of each node (degrees).
    pub lon_geo: Vec<f64>,
    /// Geographic latitude of each node (degrees).
    pub lat_geo: Vec<f64>,
    /// Angle from the east of the node's frame to the geographic east
    /// (degrees, [`Rotation::point`]); 0 in the geographic frame.
    pub angle: Vec<f64>,
}

impl Frames {
    /// Frames of the nodes of geographic coordinates `lon`, `lat` with the
    /// split latitude `split` (degrees), and the coordinates of every node
    /// in its own frame.
    pub fn make(lon: &[f64], lat: &[f64], split: f64) -> (Frames, Vec<f64>, Vec<f64>) {
        let n = lon.len();
        let mut fr = Frames { frame: vec![GEO; n], lon_geo: lon.to_vec(), lat_geo: lat.to_vec(), angle: vec![0.0; n] };
        let (mut x, mut y) = (lon.to_vec(), lat.to_vec());
        for i in 0..n {
            let f = if lat[i] >= split {
                NORTH
            } else if lat[i] <= -split {
                SOUTH
            } else {
                GEO
            };
            if f != GEO {
                let (lo, la, a) = rotation(f).point(lon[i], lat[i]);
                x[i] = lo;
                y[i] = la;
                fr.angle[i] = a;
            }
            fr.frame[i] = f;
        }
        (fr, x, y)
    }

    /// Read the frames of a grid directory, `None` when it has no
    /// `raw/frame.u8`.
    pub fn read(dir: &Path) -> Result<Option<Frames>> {
        let raw = dir.join("raw");
        if !raw.join("frame.u8").exists() {
            return Ok(None);
        }
        let rd = |n: &str| -> Result<Vec<f64>> {
            let b = std::fs::read(raw.join(n)).with_context(|| n.to_string())?;
            Ok(b.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect())
        };
        let frame = std::fs::read(raw.join("frame.u8")).context("frame.u8")?;
        let fr = Frames { lon_geo: rd("lon_geo.f64")?, lat_geo: rd("lat_geo.f64")?, angle: rd("angle.f64")?, frame };
        let n = fr.frame.len();
        if fr.lon_geo.len() != n || fr.lat_geo.len() != n || fr.angle.len() != n {
            bail!("frame files of different lengths in {}", raw.display());
        }
        if fr.frame.iter().any(|&f| f > SOUTH) {
            bail!("unknown frame code in {}", raw.join("frame.u8").display());
        }
        Ok(Some(fr))
    }

    /// Write `raw/frame.u8`, `raw/lon_geo.f64`, `raw/lat_geo.f64`,
    /// `raw/angle.f64`, and the coordinates in the frames `lon`, `lat` as
    /// `raw/lon.f64`, `raw/lat.f64`.
    pub fn write(&self, dir: &Path, lon: &[f64], lat: &[f64]) -> Result<()> {
        let raw = dir.join("raw");
        let f64s = |n: &str, v: &[f64]| -> Result<()> {
            std::fs::write(raw.join(n), v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())
                .with_context(|| n.to_string())
        };
        std::fs::write(raw.join("frame.u8"), &self.frame).context("frame.u8")?;
        f64s("lon_geo.f64", &self.lon_geo)?;
        f64s("lat_geo.f64", &self.lat_geo)?;
        f64s("angle.f64", &self.angle)?;
        f64s("lon.f64", lon)?;
        f64s("lat.f64", lat)?;
        Ok(())
    }

    /// Coordinates (degrees) of node `i` in frame `f`.
    pub fn coords(&self, i: usize, f: u8) -> (f64, f64) {
        let (lo, la, _) = rotation(f).point(self.lon_geo[i], self.lat_geo[i]);
        (lo, la)
    }

    /// Angle `γ` (radians) at node `q` from the east of the frame of `q` to
    /// the east of frame `f`: a direction at `θ` in frame `f` lies at
    /// `θ + γ` in the frame of `q`. Zero when `q` is in frame `f`.
    pub fn gamma(&self, q: usize, f: u8) -> f64 {
        let fq = self.frame[q];
        if fq == f {
            return 0.0;
        }
        let a = |g: u8| rotation(g).point(self.lon_geo[q], self.lat_geo[q]).2;
        (a(fq) - a(f)).to_radians()
    }

    /// Number of nodes in each frame (geographic, north, south).
    pub fn counts(&self) -> [usize; 3] {
        let mut c = [0usize; 3];
        for &f in &self.frame {
            c[f as usize] += 1;
        }
        c
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nodes_take_the_frame_of_their_latitude() {
        let lon = vec![10.0, 10.0, 10.0, -120.0, 170.0];
        let lat = vec![0.0, 50.0, -60.0, 89.99, 44.9];
        let (fr, x, y) = Frames::make(&lon, &lat, SPLIT_DEG);
        assert_eq!(fr.frame, vec![GEO, NORTH, SOUTH, NORTH, GEO]);
        assert_eq!(fr.counts(), [2, 2, 1]);
        // geographic nodes keep their coordinates
        assert_eq!((x[0], y[0], x[4], y[4]), (10.0, 0.0, 170.0, 44.9));
        // every node within 45° of the equator of its frame, the caps away
        // from the seam of their frame
        for i in 0..lon.len() {
            assert!(y[i].abs() <= 45.0 + 1e-9, "node {i}: {}", y[i]);
            if fr.frame[i] != GEO {
                assert!(x[i].abs() <= 45.0 + 1e-9, "node {i}: {}", x[i]);
            }
        }
        // the north pole sits at the rotated point (0, 0)
        let (lo, la) = fr.coords(3, NORTH);
        let (lp, ap) = (Rotation::North.point(0.0, 90.0).0, Rotation::North.point(0.0, 90.0).1);
        assert!(lp.abs() < 1e-9 && ap.abs() < 1e-9);
        assert!(lo.abs() < 0.02 && la.abs() < 0.02);
    }

    #[test]
    fn gamma_turns_directions_between_frames() {
        // a node near the split: the geographic direction of a rotated
        // direction, turned back, is the same physical direction
        let (fr, _, _) = Frames::make(&[30.0, 30.0], &[46.0, 44.0], SPLIT_DEG);
        assert_eq!(fr.frame, vec![NORTH, GEO]);
        let g01 = fr.gamma(0, GEO);
        let g10 = fr.gamma(1, NORTH);
        assert_eq!(fr.gamma(0, NORTH), 0.0);
        // gamma at node 0 from its north frame to the geographic frame is
        // the angle a of the rotation there
        assert!((g01 - fr.angle[0].to_radians()).abs() < 1e-12);
        // at node 1, from geographic to north: minus the angle of the
        // rotation at that point
        let a1 = Rotation::North.point(30.0, 44.0).2.to_radians();
        assert!((g10 + a1).abs() < 1e-12);
        // check against vectors: the geographic east at node 1 seen in the
        // north frame lies at a1 from the rotated east
        let (ue, un) = (1.0f64, 0.0f64);
        let (re, rn) = (ue * a1.cos() - un * a1.sin(), ue * a1.sin() + un * a1.cos());
        assert!((rn.atan2(re) - a1).abs() < 1e-12);
    }

    #[test]
    fn write_then_read() {
        let dir = std::env::temp_dir().join("hww3_frames_rw");
        std::fs::create_dir_all(dir.join("raw")).unwrap();
        let (fr, x, y) = Frames::make(&[0.0, 90.0, -45.0], &[80.0, 10.0, -50.0], SPLIT_DEG);
        fr.write(&dir, &x, &y).unwrap();
        let back = Frames::read(&dir).unwrap().unwrap();
        assert_eq!(back.frame, fr.frame);
        assert_eq!(back.angle, fr.angle);
        assert_eq!(back.lat_geo, fr.lat_geo);
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(Frames::read(&std::env::temp_dir().join("hww3_frames_none")).unwrap().is_none());
    }
}

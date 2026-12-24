//! Measured directivity balloons (#148): a per-band radiation pattern tabulated on an
//! azimuth / elevation grid.
//!
//! A [`Balloon`] replaces the analytic patterns of [`crate::emitter_pattern`] for one emitter
//! ([`crate::emitter_pattern::EmitterPattern::Balloon`]): the direct path, every early-reflection
//! tap (each leaves the emitter in its own direction) and the reverb send (the diffuse-field
//! mean-square of the table) all read it.
//!
//! # Coordinates
//!
//! The balloon lives in the emitter's frame: `forward` is the on-axis direction, `up` fixes the
//! roll (default +Y), `right = forward x up`. A direction leaving the emitter has
//! `azimuth = atan2(d . right, d . forward)` (0 = on axis, +90 = to the right, 180 = behind,
//! range `[0, 360)` in the table) and `elevation = asin(d . up)` (`-90 ..= +90`).
//!
//! # Table semantics
//!
//! * The data are per-band gains in dB (8 octave bands, 62.5 Hz .. 8 kHz). The balloon is
//!   NORMALISED to its own on-axis response: the gain at azimuth 0, elevation 0 is exactly 0 dB in
//!   every band, so the table describes attenuation relative to the axis (the source level is the
//!   source's business). Gains are limited to `+12 dB` and `-60 dB` after normalisation.
//! * Interpolation is bilinear in LINEAR AMPLITUDE between the four surrounding grid points.
//!   Azimuth wraps (the cell between the last azimuth and `first + 360` is interpolated); at the
//!   poles every azimuth is the same direction, so the pole rows are collapsed to their azimuth
//!   mean (a missing pole row is added the same way), which makes the pattern continuous across
//!   the poles. A single azimuth column gives an axis-symmetric pattern about the vertical.
//! * The diffuse-field power per band is the mean-square of the interpolated surface over the
//!   sphere (`integral g^2 cos(el) d az d el / 4 pi`, 4x4 Gauss-Legendre per grid cell), computed
//!   once at construction. The engine's reverb send uses its band mean like for the analytic
//!   patterns.
//!
//! # Text format ([`Balloon::parse`])
//!
//! One measurement per line: `azimuth_deg, elevation_deg, g0, g1, ..., g7` (10 numbers, gains in
//! dB). Separators: comma, semicolon, tab or spaces. Empty lines, `#` comments (full line or
//! trailing) and one header line (a first data line whose first field is not a number) are
//! ignored. Azimuths may be given in `-180 .. 360` (normalised into `[0, 360)`). The points must
//! form a complete grid: every azimuth of the file combined with every elevation exactly once, in
//! any order. SOFA, GLL and other binary or XML formats are not supported.

use crate::bands::Band8;
use crate::source_directivity::MIN_DIRECTIVITY_GAIN;

/// Largest linear gain of a normalised balloon (+12 dB).
pub const MAX_BALLOON_GAIN: f32 = 3.981_072;
/// Most azimuth / elevation grid lines accepted.
pub const MAX_BALLOON_AZIMUTHS: usize = 720;
pub const MAX_BALLOON_ELEVATIONS: usize = 361;

/// Why a balloon could not be built or parsed.
#[derive(Clone, Debug, PartialEq)]
pub enum BalloonError {
    /// Text line (1-based) that could not be read, with the reason.
    Parse { line: usize, reason: String },
    /// The points do not form a complete azimuth x elevation grid.
    IncompleteGrid { expected: usize, found: usize },
    /// A grid point appears twice (azimuth, elevation in degrees).
    DuplicatePoint { azimuth: f32, elevation: f32 },
    /// An elevation outside `-90 ..= 90`, or a non-finite number.
    OutOfRange(&'static str),
    /// The table has too few points, or too many (see [`MAX_BALLOON_AZIMUTHS`]).
    BadSize,
    /// The on-axis response is silent or not finite in some band: nothing to normalise to.
    SilentOnAxis,
}

impl std::fmt::Display for BalloonError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BalloonError::Parse { line, reason } => write!(f, "balloon line {line}: {reason}"),
            BalloonError::IncompleteGrid { expected, found } => {
                write!(f, "balloon is not a complete azimuth x elevation grid ({found} points, {expected} expected)")
            }
            BalloonError::DuplicatePoint { azimuth, elevation } => {
                write!(f, "balloon point ({azimuth}, {elevation}) given twice")
            }
            BalloonError::OutOfRange(what) => write!(f, "balloon value out of range: {what}"),
            BalloonError::BadSize => write!(f, "balloon grid has too few or too many points"),
            BalloonError::SilentOnAxis => write!(f, "balloon on-axis response is silent"),
        }
    }
}

impl std::error::Error for BalloonError {}

/// A tabulated per-band radiation pattern. See the module docs.
#[derive(Clone, Debug, PartialEq)]
pub struct Balloon {
    /// Azimuth grid in degrees, ascending, in `[0, 360)`.
    az: Vec<f32>,
    /// Elevation grid in degrees, ascending, from -90 to +90 inclusive (poles added if missing).
    el: Vec<f32>,
    /// Linear amplitude gains, `gains[j * az.len() + i]` for elevation `j`, azimuth `i`.
    gains: Vec<[f32; 8]>,
    /// Roll reference of the emitter frame.
    up: [f32; 3],
    /// Cached per-band mean-square over the sphere.
    diffuse: [f32; 8],
}

impl Balloon {
    /// Build from a grid. `gains_db[j * azimuths.len() + i]` is the per-band response at
    /// `azimuths_deg[i]`, `elevations_deg[j]` (any order; the grid is sorted internally).
    pub fn new(
        azimuths_deg: &[f32],
        elevations_deg: &[f32],
        gains_db: &[[f32; 8]],
    ) -> Result<Self, BalloonError> {
        let (na, ne) = (azimuths_deg.len(), elevations_deg.len());
        if na == 0 || ne == 0 || na > MAX_BALLOON_AZIMUTHS || ne > MAX_BALLOON_ELEVATIONS {
            return Err(BalloonError::BadSize);
        }
        if gains_db.len() != na * ne {
            return Err(BalloonError::IncompleteGrid {
                expected: na * ne,
                found: gains_db.len(),
            });
        }
        let mut az_idx: Vec<(f32, usize)> = Vec::with_capacity(na);
        for (i, &a) in azimuths_deg.iter().enumerate() {
            if !a.is_finite() {
                return Err(BalloonError::OutOfRange("azimuth"));
            }
            az_idx.push((a.rem_euclid(360.0), i));
        }
        let mut el_idx: Vec<(f32, usize)> = Vec::with_capacity(ne);
        for (j, &e) in elevations_deg.iter().enumerate() {
            if !e.is_finite() || !(-90.0..=90.0).contains(&e) {
                return Err(BalloonError::OutOfRange("elevation"));
            }
            el_idx.push((e, j));
        }
        az_idx.sort_by(|a, b| a.0.total_cmp(&b.0));
        el_idx.sort_by(|a, b| a.0.total_cmp(&b.0));
        for w in az_idx.windows(2) {
            if w[0].0 == w[1].0 {
                return Err(BalloonError::DuplicatePoint {
                    azimuth: w[0].0,
                    elevation: elevations_deg[0],
                });
            }
        }
        for w in el_idx.windows(2) {
            if w[0].0 == w[1].0 {
                return Err(BalloonError::DuplicatePoint {
                    azimuth: azimuths_deg[0],
                    elevation: w[0].0,
                });
            }
        }
        for g in gains_db {
            if g.iter().any(|v| !v.is_finite()) {
                return Err(BalloonError::OutOfRange("gain"));
            }
        }
        let az: Vec<f32> = az_idx.iter().map(|p| p.0).collect();
        let mut el: Vec<f32> = el_idx.iter().map(|p| p.0).collect();
        let mut rows: Vec<Vec<[f32; 8]>> = el_idx
            .iter()
            .map(|&(_, j)| {
                az_idx
                    .iter()
                    .map(|&(_, i)| {
                        let db = gains_db[j * na + i];
                        let mut lin = [0.0_f32; 8];
                        for b in 0..8 {
                            lin[b] = 10.0_f32.powf(db[b] / 20.0);
                        }
                        lin
                    })
                    .collect()
            })
            .collect();
        // Poles: collapse to the azimuth mean; add a missing pole row from its neighbour.
        let mean_row = |row: &[[f32; 8]]| -> [f32; 8] {
            let mut m = [0.0_f32; 8];
            for g in row {
                for b in 0..8 {
                    m[b] += g[b];
                }
            }
            for v in m.iter_mut() {
                *v /= row.len() as f32;
            }
            m
        };
        if el[0] > -90.0 + 1e-4 {
            let m = mean_row(&rows[0]);
            el.insert(0, -90.0);
            rows.insert(0, vec![m; na]);
        } else {
            let m = mean_row(&rows[0]);
            rows[0] = vec![m; na];
            el[0] = -90.0;
        }
        let last = el.len() - 1;
        if el[last] < 90.0 - 1e-4 {
            let m = mean_row(&rows[last]);
            el.push(90.0);
            rows.push(vec![m; na]);
        } else {
            let m = mean_row(&rows[last]);
            rows[last] = vec![m; na];
            el[last] = 90.0;
        }
        if el.len() < 2 {
            return Err(BalloonError::BadSize);
        }
        let gains: Vec<[f32; 8]> = rows.into_iter().flatten().collect();
        let mut b = Self {
            az,
            el,
            gains,
            up: [0.0, 1.0, 0.0],
            diffuse: [1.0; 8],
        };
        // Normalise to the on-axis response.
        let on = b.eval(0.0, 0.0);
        if on.iter().any(|v| !(v.is_finite() && *v > 1e-6)) {
            return Err(BalloonError::SilentOnAxis);
        }
        for g in b.gains.iter_mut() {
            for k in 0..8 {
                g[k] = (g[k] / on[k]).clamp(MIN_DIRECTIVITY_GAIN, MAX_BALLOON_GAIN);
            }
        }
        b.diffuse = b.integrate_mean_square();
        Ok(b)
    }

    /// Sample an analytic function `f(azimuth_deg, elevation_deg) -> [dB; 8]` on a regular grid
    /// (`az_step` / `el_step` degrees; the elevation grid includes both poles).
    pub fn from_fn(
        az_step_deg: f32,
        el_step_deg: f32,
        f: impl Fn(f32, f32) -> [f32; 8],
    ) -> Result<Self, BalloonError> {
        if !(az_step_deg > 0.0 && el_step_deg > 0.0) {
            return Err(BalloonError::BadSize);
        }
        let na = (360.0 / az_step_deg).round() as usize;
        let ne = (180.0 / el_step_deg).round() as usize + 1;
        let az: Vec<f32> = (0..na).map(|i| i as f32 * az_step_deg).collect();
        let el: Vec<f32> = (0..ne)
            .map(|j| (-90.0 + j as f32 * el_step_deg).min(90.0))
            .collect();
        let mut g = Vec::with_capacity(na * ne);
        for &e in &el {
            for &a in &az {
                g.push(f(a, e));
            }
        }
        Self::new(&az, &el, &g)
    }

    /// Parse the text format described in the module docs.
    pub fn parse(text: &str) -> Result<Self, BalloonError> {
        let mut points: Vec<(f32, f32, [f32; 8])> = Vec::new();
        let mut header_allowed = true;
        for (n, raw) in text.lines().enumerate() {
            let line = n + 1;
            let content = raw.split('#').next().unwrap_or("").trim();
            if content.is_empty() {
                continue;
            }
            let fields: Vec<&str> = content
                .split(|c: char| c == ',' || c == ';' || c == '\t' || c == ' ')
                .filter(|s| !s.is_empty())
                .collect();
            if header_allowed && fields[0].parse::<f32>().is_err() {
                header_allowed = false;
                continue;
            }
            header_allowed = false;
            if fields.len() != 10 {
                return Err(BalloonError::Parse {
                    line,
                    reason: format!(
                        "expected 10 numbers (azimuth, elevation, 8 band gains), found {}",
                        fields.len()
                    ),
                });
            }
            let mut v = [0.0_f32; 10];
            for (k, f) in fields.iter().enumerate() {
                v[k] = f.parse::<f32>().map_err(|_| BalloonError::Parse {
                    line,
                    reason: format!("`{f}` is not a number"),
                })?;
                if !v[k].is_finite() {
                    return Err(BalloonError::Parse {
                        line,
                        reason: "non-finite number".into(),
                    });
                }
            }
            if !(-90.0..=90.0).contains(&v[1]) {
                return Err(BalloonError::Parse {
                    line,
                    reason: format!("elevation {} outside -90..90", v[1]),
                });
            }
            if !(-180.0..=360.0).contains(&v[0]) {
                return Err(BalloonError::Parse {
                    line,
                    reason: format!("azimuth {} outside -180..360", v[0]),
                });
            }
            let mut g = [0.0_f32; 8];
            g.copy_from_slice(&v[2..10]);
            points.push((v[0].rem_euclid(360.0), v[1], g));
        }
        if points.is_empty() {
            return Err(BalloonError::BadSize);
        }
        let mut azs: Vec<f32> = points.iter().map(|p| p.0).collect();
        azs.sort_by(|a, b| a.total_cmp(b));
        azs.dedup();
        let mut els: Vec<f32> = points.iter().map(|p| p.1).collect();
        els.sort_by(|a, b| a.total_cmp(b));
        els.dedup();
        if azs.len() * els.len() != points.len() {
            return Err(BalloonError::IncompleteGrid {
                expected: azs.len() * els.len(),
                found: points.len(),
            });
        }
        let mut grid: Vec<Option<[f32; 8]>> = vec![None; points.len()];
        for (a, e, g) in &points {
            let i = azs.iter().position(|x| x == a).unwrap_or(0);
            let j = els.iter().position(|x| x == e).unwrap_or(0);
            if grid[j * azs.len() + i].is_some() {
                return Err(BalloonError::DuplicatePoint {
                    azimuth: *a,
                    elevation: *e,
                });
            }
            grid[j * azs.len() + i] = Some(*g);
        }
        let flat: Vec<[f32; 8]> = grid.into_iter().map(|g| g.unwrap_or([0.0; 8])).collect();
        Self::new(&azs, &els, &flat)
    }

    /// Set the roll reference (`up`, any vector not parallel to the forward axis; default +Y).
    pub fn with_up(mut self, up: [f32; 3]) -> Self {
        if normalize(up).is_some() {
            self.up = up;
        }
        self
    }

    /// Gain per band (linear amplitude, on-axis = 1) at `azimuth_deg` / `elevation_deg` in the
    /// emitter frame: bilinear interpolation of the table.
    pub fn gains_at(&self, azimuth_deg: f32, elevation_deg: f32) -> Band8 {
        Band8::new(self.eval(azimuth_deg, elevation_deg))
    }

    fn eval(&self, azimuth_deg: f32, elevation_deg: f32) -> [f32; 8] {
        let el = if elevation_deg.is_finite() {
            elevation_deg.clamp(-90.0, 90.0)
        } else {
            0.0
        };
        let az = if azimuth_deg.is_finite() {
            azimuth_deg.rem_euclid(360.0)
        } else {
            0.0
        };
        let na = self.az.len();
        // Elevation cell.
        let j1 = self
            .el
            .partition_point(|&e| e <= el)
            .clamp(1, self.el.len() - 1);
        let j0 = j1 - 1;
        let tv = ((el - self.el[j0]) / (self.el[j1] - self.el[j0])).clamp(0.0, 1.0);
        // Azimuth cell (wrapping).
        let (i0, i1, tu) = if na == 1 {
            (0, 0, 0.0)
        } else {
            let k = self.az.partition_point(|&a| a <= az);
            let (i0, i1) = if k == 0 {
                (na - 1, 0)
            } else if k == na {
                (na - 1, 0)
            } else {
                (k - 1, k)
            };
            let a0 = if k == 0 {
                self.az[na - 1] - 360.0
            } else {
                self.az[i0]
            };
            let a1 = if k == na {
                self.az[0] + 360.0
            } else {
                self.az[i1]
            };
            (i0, i1, ((az - a0) / (a1 - a0)).clamp(0.0, 1.0))
        };
        let g = |j: usize, i: usize| &self.gains[j * na + i];
        let (g00, g10, g01, g11) = (g(j0, i0), g(j0, i1), g(j1, i0), g(j1, i1));
        let mut out = [0.0_f32; 8];
        for b in 0..8 {
            let lo = g00[b] + (g10[b] - g00[b]) * tu;
            let hi = g01[b] + (g11[b] - g01[b]) * tu;
            out[b] = lo + (hi - lo) * tv;
        }
        out
    }

    /// Per-band gain for a sound leaving along `dir` from an emitter whose forward axis is
    /// `forward` (`up_override` replaces the balloon's roll reference). Degenerate input (zero
    /// vectors) reads as on-axis (all ones).
    pub fn band_gains(
        &self,
        forward: [f32; 3],
        up_override: Option<[f32; 3]>,
        dir: [f32; 3],
    ) -> Band8 {
        let (Some(f), Some(d)) = (normalize(forward), normalize(dir)) else {
            return Band8::splat(1.0);
        };
        let up = up_override.unwrap_or(self.up);
        let Some((r, u)) = frame(f, up) else {
            return Band8::splat(1.0);
        };
        let x = dot(d, r);
        let z = dot(d, f);
        let y = dot(d, u).clamp(-1.0, 1.0);
        let az = x.atan2(z).to_degrees();
        let el = y.asin().to_degrees();
        let g = self.gains_at(az, el);
        Band8::new(std::array::from_fn(|b| g.0[b].min(MAX_BALLOON_GAIN)))
    }

    /// Per-band mean-square over the sphere, relative to an omnidirectional emitter with the
    /// balloon's on-axis level.
    pub fn diffuse_field_power(&self) -> Band8 {
        Band8::new(self.diffuse)
    }

    /// Scalar reverb-send gain: `sqrt` of the band mean of [`Self::diffuse_field_power`].
    pub fn diffuse_send_gain(&self) -> f32 {
        (self.diffuse.iter().sum::<f32>() / 8.0).sqrt()
    }

    /// Azimuth grid (degrees).
    pub fn azimuths_deg(&self) -> &[f32] {
        &self.az
    }

    /// Elevation grid (degrees, poles included).
    pub fn elevations_deg(&self) -> &[f32] {
        &self.el
    }

    fn integrate_mean_square(&self) -> [f32; 8] {
        const X: [f64; 2] = [0.339_981_043_584_856_3, 0.861_136_311_594_052_6];
        const W: [f64; 2] = [0.652_145_154_862_546_1, 0.347_854_845_137_453_8];
        let nodes: [(f64, f64); 4] = [
            (0.5 - 0.5 * X[1], 0.5 * W[1]),
            (0.5 - 0.5 * X[0], 0.5 * W[0]),
            (0.5 + 0.5 * X[0], 0.5 * W[0]),
            (0.5 + 0.5 * X[1], 0.5 * W[1]),
        ];
        let na = self.az.len();
        let mut acc = [0.0_f64; 8];
        for j in 0..self.el.len() - 1 {
            let (e0, e1) = (self.el[j] as f64, self.el[j + 1] as f64);
            for i in 0..na {
                let (i0, i1) = (i, (i + 1) % na);
                let width = if na == 1 {
                    360.0
                } else if i + 1 < na {
                    (self.az[i + 1] - self.az[i]) as f64
                } else {
                    (self.az[0] + 360.0 - self.az[na - 1]) as f64
                };
                let (g00, g10) = (&self.gains[j * na + i0], &self.gains[j * na + i1]);
                let (g01, g11) = (
                    &self.gains[(j + 1) * na + i0],
                    &self.gains[(j + 1) * na + i1],
                );
                for &(v, wv) in &nodes {
                    let el = (e0 + (e1 - e0) * v).to_radians();
                    let wcos = el.cos() * wv * (e1 - e0).to_radians();
                    for &(u, wu) in &nodes {
                        let w = wcos * wu * width.to_radians();
                        for b in 0..8 {
                            let lo = g00[b] as f64 + (g10[b] as f64 - g00[b] as f64) * u;
                            let hi = g01[b] as f64 + (g11[b] as f64 - g01[b] as f64) * u;
                            let g = lo + (hi - lo) * v;
                            acc[b] += g * g * w;
                        }
                    }
                }
            }
        }
        let mut out = [0.0_f32; 8];
        for b in 0..8 {
            out[b] = (acc[b] / (4.0 * std::f64::consts::PI)) as f32;
        }
        out
    }
}

/// Orthonormal (right, up) of the emitter frame for a unit `forward`.
fn frame(f: [f32; 3], up: [f32; 3]) -> Option<([f32; 3], [f32; 3])> {
    let mut u0 = normalize(up).unwrap_or([0.0, 1.0, 0.0]);
    let mut r = cross(f, u0);
    if dot(r, r) < 1e-8 {
        u0 = if f[0].abs() < 0.9 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        r = cross(f, u0);
    }
    let r = normalize(r)?;
    let u = normalize(cross(r, f))?;
    Some((r, u))
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn normalize(v: [f32; 3]) -> Option<[f32; 3]> {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if l > 1e-6 && l.is_finite() {
        Some([v[0] / l, v[1] / l, v[2] / l])
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Per-band cardioid-like pattern in dB, narrowing with the band: `p = ((1 + cos t)/2)^n`.
    fn analytic_db(az: f32, el: f32, exps: &[f32; 8]) -> [f32; 8] {
        let cos_t = az.to_radians().cos() * el.to_radians().cos();
        let base = ((1.0 + cos_t) * 0.5).max(1e-6);
        std::array::from_fn(|b| 20.0 * base.powf(exps[b]).log10())
    }

    const EXPS: [f32; 8] = [0.2, 0.3, 0.45, 0.6, 0.8, 1.0, 1.3, 1.6];

    fn synthetic() -> Balloon {
        Balloon::from_fn(10.0, 10.0, |a, e| analytic_db(a, e, &EXPS)).unwrap()
    }

    fn db(x: f32) -> f32 {
        20.0 * x.log10()
    }

    #[test]
    fn reproduces_on_axis_90_and_180_per_band_within_half_a_db() {
        let b = synthetic();
        for (name, az, el) in [
            ("on-axis", 0.0, 0.0),
            ("90 deg right", 90.0, 0.0),
            ("90 deg left", 270.0, 0.0),
            ("90 deg up", 0.0, 90.0),
            ("180", 180.0, 0.0),
        ] {
            let want = analytic_db(az, el, &EXPS);
            let got = b.gains_at(az, el);
            for k in 0..8 {
                let w = want[k].max(-60.0);
                assert!(
                    (db(got.0[k]) - w).abs() < 0.5,
                    "{name} band {k}: table {} dB vs analytic {w} dB",
                    db(got.0[k])
                );
            }
        }
        // Between nodes, bilinear interpolation of a 10 degree grid stays within 0.5 dB away from the
        // pattern null (a null is a -50 dB spike that no 10 degree grid resolves; a 175 deg probe
        // would read +6 dB there, which is the nature of any tabulated deep null).
        let mut worst = 0.0f32;
        for (az, el) in [
            (5.0, 0.0),
            (45.0, 20.0),
            (95.0, -35.0),
            (135.0, 5.0),
            (225.0, 15.0),
        ] {
            let want = analytic_db(az, el, &EXPS);
            let got = b.gains_at(az, el);
            for k in 0..8 {
                worst = worst.max((db(got.0[k]) - want[k].max(-60.0)).abs());
            }
        }
        eprintln!("worst interpolation error at off-grid points (10 deg grid): {worst:.3} dB");
        assert!(worst < 0.5);
    }

    #[test]
    fn on_axis_is_exactly_0_db_even_if_the_table_has_a_gain_offset() {
        let b = Balloon::from_fn(30.0, 30.0, |a, e| {
            let mut g = analytic_db(a, e, &EXPS);
            for v in g.iter_mut() {
                *v += 7.5; // measured balloons carry the absolute level
            }
            g
        })
        .unwrap();
        for k in 0..8 {
            assert!(b.gains_at(0.0, 0.0).0[k] - 1.0 < 1e-5);
        }
    }

    #[test]
    fn poles_and_the_azimuth_seam_are_continuous() {
        // A pattern with azimuthal structure everywhere except at the poles.
        let b = Balloon::from_fn(15.0, 15.0, |a, e| {
            let v = 6.0 * (a.to_radians().cos()) * (e.to_radians().cos()) - 3.0 * e.abs() / 90.0;
            [v; 8]
        })
        .unwrap();
        let top: Vec<f32> = (0..360)
            .step_by(7)
            .map(|a| b.gains_at(a as f32, 89.9).0[3])
            .collect();
        let (lo, hi) = top
            .iter()
            .fold((f32::MAX, f32::MIN), |(l, h), &v| (l.min(v), h.max(v)));
        assert!(
            hi - lo < 2e-3,
            "values around the pole differ by {}",
            hi - lo
        );
        let bottom: Vec<f32> = (0..360)
            .step_by(7)
            .map(|a| b.gains_at(a as f32, -89.9).0[3])
            .collect();
        let (lo, hi) = bottom
            .iter()
            .fold((f32::MAX, f32::MIN), |(l, h), &v| (l.min(v), h.max(v)));
        assert!(hi - lo < 2e-3);
        // Seam: 359.99 vs 0.01 degrees.
        for el in [-60.0, 0.0, 33.0] {
            let (a, c) = (b.gains_at(359.99, el).0[3], b.gains_at(0.01, el).0[3]);
            assert!((a - c).abs() < 1e-3, "seam at el {el}: {a} vs {c}");
        }
        // Direction-level: straight up reads the same whatever the roll.
        let g1 = b.band_gains([0.0, 0.0, 1.0], Some([0.0, 1.0, 0.0]), [0.0, 1.0, 0.0]);
        let g2 = b.band_gains([0.0, 0.0, 1.0], Some([1.0, 1.0, 0.0]), [0.0, 1.0, 0.0]);
        assert!((g1.0[3] - g2.0[3]).abs() < 0.2, "{} {}", g1.0[3], g2.0[3]);
    }

    fn brute_force_mean_square(b: &Balloon, band: usize) -> f64 {
        let (na, ne) = (720usize, 360usize);
        let (mut acc, mut wsum) = (0.0_f64, 0.0_f64);
        for j in 0..ne {
            let el = -90.0 + (j as f32 + 0.5) * 180.0 / ne as f32;
            let w = (el as f64).to_radians().cos();
            for i in 0..na {
                let az = (i as f32 + 0.5) * 360.0 / na as f32;
                let g = b.gains_at(az, el).0[band] as f64;
                acc += g * g * w;
                wsum += w;
            }
        }
        acc / wsum
    }

    #[test]
    fn diffuse_power_is_the_mean_square_of_the_table() {
        let b = synthetic();
        let p = b.diffuse_field_power();
        for k in 0..8 {
            let bf = brute_force_mean_square(&b, k);
            assert!(
                ((p.0[k] as f64) / bf - 1.0).abs() < 2e-3,
                "band {k}: quadrature {} vs brute force {bf}",
                p.0[k]
            );
        }
        // Analytic cross-check: ((1+cos t)/2)^2 averages to 1/3 over the sphere (exponent 1.0, band 5).
        assert!((p.0[5] - 1.0 / 3.0).abs() < 0.005, "{}", p.0[5]);
        // A constant balloon is omnidirectional: power exactly 1, send gain 1.
        let flat = Balloon::from_fn(30.0, 30.0, |_, _| [-3.0; 8]).unwrap();
        for k in 0..8 {
            assert!((flat.diffuse_field_power().0[k] - 1.0).abs() < 1e-5);
        }
        assert!((flat.diffuse_send_gain() - 1.0).abs() < 1e-5);
        assert!(b.diffuse_send_gain() < 1.0);
    }

    #[test]
    fn parser_reads_csv_with_header_comments_and_negative_azimuths() {
        let mut text = String::from("# speaker X, 4 azimuths x 3 elevations\nazimuth_deg, elevation_deg, 62, 125, 250, 500, 1k, 2k, 4k, 8k\n");
        for &el in &[-90.0, 0.0, 90.0] {
            for &az in &[0.0, 90.0, -180.0, -90.0] {
                let a: f32 = az;
                let g =
                    -6.0 * (1.0 - (a.to_radians().cos() * (el as f32).to_radians().cos())) / 2.0;
                text.push_str(&format!(
                    "{az}, {el}, {g}, {g}, {g}, {g}, {g}, {g}, {g}, {g} # row\n"
                ));
            }
        }
        let b = Balloon::parse(&text).unwrap();
        assert_eq!(b.azimuths_deg(), &[0.0, 90.0, 180.0, 270.0]);
        assert!((db(b.gains_at(180.0, 0.0).0[0]) + 6.0).abs() < 0.01);
        assert!((db(b.gains_at(90.0, 0.0).0[0]) + 3.0).abs() < 0.01);
        // Tabs / semicolons / missing header work too.
        let tsv = text
            .lines()
            .filter(|l| !l.starts_with("azimuth_deg"))
            .map(|l| l.replace(", ", "\t"))
            .collect::<Vec<_>>()
            .join("\n");
        assert_eq!(Balloon::parse(&tsv).unwrap(), b);
    }

    #[test]
    fn parser_and_constructor_reject_bad_tables() {
        assert!(matches!(
            Balloon::parse("0, 0, 1, 2, 3"),
            Err(BalloonError::Parse { line: 1, .. })
        ));
        assert!(matches!(
            Balloon::parse("0, 95, 0,0,0,0,0,0,0,0"),
            Err(BalloonError::Parse { .. })
        ));
        assert!(matches!(
            Balloon::parse("0, 0, x,0,0,0,0,0,0,0\n1, 0, 0,0,0,0,0,0,0,0\n"),
            Err(BalloonError::Parse { line: 1, .. }) | Err(BalloonError::Parse { line: 2, .. })
        ));
        // Missing grid cell: 2 azimuths x 2 elevations with only 3 points.
        let t = "0,0,0,0,0,0,0,0,0,0\n90,0,0,0,0,0,0,0,0,0\n0,45,0,0,0,0,0,0,0,0\n";
        assert!(matches!(
            Balloon::parse(t),
            Err(BalloonError::IncompleteGrid { .. })
        ));
        // Duplicate point.
        let d = "0,0,0,0,0,0,0,0,0,0\n0,0,1,0,0,0,0,0,0,0\n";
        assert!(Balloon::parse(d).is_err());
        assert_eq!(Balloon::parse("# nothing\n"), Err(BalloonError::BadSize));
        assert!(matches!(
            Balloon::new(&[0.0], &[0.0], &[[f32::NAN; 8]]),
            Err(BalloonError::OutOfRange(_))
        ));
        // A silent axis cannot be normalised.
        assert_eq!(
            Balloon::new(&[0.0, 90.0], &[0.0], &[[-300.0; 8], [0.0; 8]]),
            Err(BalloonError::SilentOnAxis)
        );
    }

    #[test]
    fn band_gains_follow_the_frame() {
        let b = synthetic();
        let f = [0.0, 0.0, -1.0];
        // On axis, behind, to the right (right = forward x up = +X for forward -Z, up +Y).
        assert!((b.band_gains(f, None, [0.0, 0.0, -1.0]).0[5] - 1.0).abs() < 1e-3);
        let behind = b.band_gains(f, None, [0.0, 0.0, 1.0]).0[5];
        assert!(behind < 0.01, "{behind}");
        let right = b.band_gains(f, None, [1.0, 0.0, 0.0]).0[5];
        let left = b.band_gains(f, None, [-1.0, 0.0, 0.0]).0[5];
        assert!(
            (right - 0.5).abs() < 0.02 && (left - 0.5).abs() < 0.02,
            "{right} {left}"
        );
        // Degenerate vectors read as on-axis.
        assert_eq!(
            b.band_gains([0.0; 3], None, [1.0, 0.0, 0.0]),
            Band8::splat(1.0)
        );
    }
}

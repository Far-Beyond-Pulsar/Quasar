//! Distance-based amplitude panning (DBAP, Lossius, Baltazar & de la Hogue 2009) for irregular
//! speaker arrays (#87).
//!
//! VBAP ([`crate::vbap`]) places a source between the speakers that surround its DIRECTION; it
//! needs a sensible convex layout. DBAP only uses distances: every speaker `i` at `s_i` gets
//!
//! ```text
//! d_i = sqrt(|p - s_i|^2 + blur^2)          p = virtual source position
//! v_i = w_i / d_i^a                          a = rolloff_db / 20 log10(2)   (6 dB -> a = 1)
//! g_i = v_i / sqrt(sum_j v_j^2)              constant power: sum g_i^2 = 1
//! ```
//!
//! so it works for any arrangement (no triangulation, speakers anywhere, sources inside the
//! array) at the price of a vaguer image than VBAP on a regular layout.
//!
//! * **Rolloff** `rolloff_db` (default 6 dB per doubling of distance): larger values concentrate
//!   the energy on the nearest speakers (sharper image, more level change as the source moves),
//!   smaller values spread it.
//! * **Blur** `blur` (the spatial-blur radius, in layout units): `d_i` never falls below it, so a
//!   source on a speaker still excites the others a little and the gains vary smoothly instead of
//!   collapsing to one speaker. With `blur = 0` a source exactly at a speaker gives that speaker
//!   gain 1 (limit of the formula, distances are floored at `1e-4`) and the gains are continuous
//!   there.
//! * **Weights** `w_i >= 0` (default 1) scale a speaker's share (a quieter or less important
//!   speaker); a weight 0 mutes it. The normalisation includes them, so power stays constant.
//! * **LFE** slots never receive signal (gain exactly 0) and do not take part in the
//!   normalisation.
//!
//! # Virtual source and listener
//!
//! The panner is driven like [`crate::vbap::VbapPanner`]: by a listener-space direction
//! (azimuth, elevation). The virtual source sits at `listener_offset + source_radius * direction`
//! where the speaker positions are in the same (listener-centred, sweet-spot) frame:
//!
//! * `source_radius` defaults to the mean distance of the active speakers from the origin, i.e.
//!   the source image lies on the array;
//! * `listener_offset` (default 0) is where the real listener sits in the speaker frame: it
//!   shifts the virtual source with the listener so the speakers' distances (and therefore the
//!   gains) account for an off-centre position. The tests measure the angular error of the image
//!   (energy vector) seen from the off-centre listener.
//!
//! The engine ramps per sample between successive block targets exactly as for VBAP
//! (`vbap::ramp_add`, `normalized_lerp_gain`), so DBAP changes are click free.
//!
//! Memory is allocated in [`DbapPanner::new`]; [`DbapPanner::gains`] never allocates, locks or
//! panics.

use crate::vbap::SpeakerPanner;

/// Default rolloff: 6 dB per doubling of distance (the free-field amplitude law, `a = 1`).
pub const DEFAULT_ROLLOFF_DB: f32 = 6.0;
/// Distance floor (layout units) when `blur = 0`.
const MIN_DISTANCE: f32 = 1e-4;
const DB_PER_DOUBLING: f32 = 6.020_6;

/// DBAP parameters.
#[derive(Clone, Debug, PartialEq)]
pub struct DbapConfig {
    /// Rolloff in dB per doubling of distance (`0.5 ..= 24`).
    pub rolloff_db: f32,
    /// Spatial blur radius in layout units (`>= 0`).
    pub blur: f32,
    /// Per-output weights (`>= 0`, length = number of outputs) or empty for all 1.
    pub weights: Vec<f32>,
    /// Distance of the virtual source from the listener; `None` = mean speaker distance.
    pub source_radius: Option<f32>,
    /// Listener position in the speaker frame (default: the origin).
    pub listener_offset: [f32; 3],
}

impl Default for DbapConfig {
    fn default() -> Self {
        Self {
            rolloff_db: DEFAULT_ROLLOFF_DB,
            blur: 0.0,
            weights: Vec::new(),
            source_radius: None,
            listener_offset: [0.0; 3],
        }
    }
}

/// Why a DBAP panner could not be built.
#[derive(Clone, Debug, PartialEq)]
pub enum DbapError {
    /// No usable (non-LFE) speaker.
    NoSpeakers,
    /// `weights.len()` differs from the number of outputs (given, expected).
    BadWeights { given: usize, expected: usize },
    /// A parameter is out of range or not finite.
    BadParameter(&'static str),
}

impl std::fmt::Display for DbapError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DbapError::NoSpeakers => write!(f, "the layout has no non-LFE speaker for DBAP"),
            DbapError::BadWeights { given, expected } => write!(
                f,
                "{given} DBAP weights given, layout has {expected} outputs"
            ),
            DbapError::BadParameter(p) => write!(f, "DBAP parameter `{p}` is out of range"),
        }
    }
}

impl std::error::Error for DbapError {}

/// A DBAP panner for a fixed speaker layout. See the module docs.
#[derive(Clone, Debug)]
pub struct DbapPanner {
    num_outputs: usize,
    /// Output slot and position of every active speaker.
    slots: Vec<usize>,
    pos: Vec<[f32; 3]>,
    /// `w_i^2`: the squared weights (the formula only needs them squared).
    w2: Vec<f32>,
    /// `a / 2`: the exponent applied to the squared distance.
    half_a: f32,
    blur2: f32,
    radius: f32,
    offset: [f32; 3],
}

impl DbapPanner {
    /// Build for speakers at `positions` (`lfe` slots excluded). API thread only (allocates).
    pub fn new(positions: &[[f32; 3]], lfe: &[usize], cfg: &DbapConfig) -> Result<Self, DbapError> {
        if !(cfg.rolloff_db.is_finite() && (0.5..=24.0).contains(&cfg.rolloff_db)) {
            return Err(DbapError::BadParameter("rolloff_db"));
        }
        if !(cfg.blur.is_finite() && cfg.blur >= 0.0) {
            return Err(DbapError::BadParameter("blur"));
        }
        if cfg.listener_offset.iter().any(|v| !v.is_finite()) {
            return Err(DbapError::BadParameter("listener_offset"));
        }
        if !cfg.weights.is_empty() {
            if cfg.weights.len() != positions.len() {
                return Err(DbapError::BadWeights {
                    given: cfg.weights.len(),
                    expected: positions.len(),
                });
            }
            if cfg.weights.iter().any(|w| !(w.is_finite() && *w >= 0.0)) {
                return Err(DbapError::BadParameter("weights"));
            }
        }
        let mut slots = Vec::new();
        let mut pos = Vec::new();
        let mut w2 = Vec::new();
        for (i, p) in positions.iter().enumerate() {
            if lfe.contains(&i) || p.iter().any(|v| !v.is_finite()) {
                continue;
            }
            let w = cfg.weights.get(i).copied().unwrap_or(1.0);
            slots.push(i);
            pos.push(*p);
            w2.push(w * w);
        }
        if slots.is_empty() || w2.iter().all(|&w| w == 0.0) {
            return Err(DbapError::NoSpeakers);
        }
        let mean_r = pos
            .iter()
            .map(|p| (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt())
            .sum::<f32>()
            / pos.len() as f32;
        let radius = match cfg.source_radius {
            Some(r) if r.is_finite() && r >= 0.0 => r,
            Some(_) => return Err(DbapError::BadParameter("source_radius")),
            None => mean_r,
        };
        Ok(Self {
            num_outputs: positions.len(),
            slots,
            pos,
            w2,
            half_a: cfg.rolloff_db / DB_PER_DOUBLING * 0.5,
            blur2: cfg.blur * cfg.blur,
            radius,
            offset: cfg.listener_offset,
        })
    }

    /// Number of output slots.
    pub fn num_outputs(&self) -> usize {
        self.num_outputs
    }

    /// Distance of the virtual source from the listener.
    pub fn source_radius(&self) -> f32 {
        self.radius
    }

    /// Gains for a virtual source at `p` (speaker frame). Slots beyond `out.len()` are skipped;
    /// all other slots (LFE included, as 0) are overwritten. Zero-allocation.
    pub fn gains_at(&self, p: [f32; 3], out: &mut [f32]) {
        let n = self.num_outputs.min(out.len());
        for g in out.iter_mut().take(n) {
            *g = 0.0;
        }
        let mut sum = 0.0_f32;
        // First pass: v_i^2 = w_i^2 / (d_i^2)^a'  with a' = a; stored temporarily in `out`
        // (the square root comes after normalisation, `v_i / sqrt(sum v^2)`).
        for k in 0..self.slots.len() {
            let s = self.pos[k];
            let d2 = ((p[0] - s[0]).powi(2)
                + (p[1] - s[1]).powi(2)
                + (p[2] - s[2]).powi(2)
                + self.blur2)
                .max(MIN_DISTANCE * MIN_DISTANCE);
            // v_i = w_i / d^a  ->  v_i^2 = w_i^2 / (d^2)^a ; and v_i = sqrt of that.
            let v2 = self.w2[k] / d2.powf(2.0 * self.half_a);
            sum += v2;
            let slot = self.slots[k];
            if slot < n {
                out[slot] = v2;
            }
        }
        if !(sum > 0.0) || !sum.is_finite() {
            for g in out.iter_mut().take(n) {
                *g = 0.0;
            }
            return;
        }
        let inv = 1.0 / sum;
        for k in 0..self.slots.len() {
            let slot = self.slots[k];
            if slot < n {
                out[slot] = (out[slot] * inv).sqrt();
            }
        }
    }

    /// Gains for a source in listener-space direction (`az`, `el`) radians (the convention of
    /// [`crate::vbap::VbapPanner::gains`]: forward = -Z, +az to the right, +el up).
    pub fn gains(&self, az: f32, el: f32, out: &mut [f32]) {
        let az = if az.is_finite() { az } else { 0.0 };
        let el = if el.is_finite() { el } else { 0.0 };
        let (sa, ca) = az.sin_cos();
        let (se, ce) = el.sin_cos();
        let dir = [sa * ce, se, -ca * ce];
        let p = [
            self.offset[0] + self.radius * dir[0],
            self.offset[1] + self.radius * dir[1],
            self.offset[2] + self.radius * dir[2],
        ];
        self.gains_at(p, out);
    }
}

impl SpeakerPanner for DbapPanner {
    fn num_outputs(&self) -> usize {
        DbapPanner::num_outputs(self)
    }
    fn gains(&self, az: f32, el: f32, out: &mut [f32]) {
        DbapPanner::gains(self, az, el, out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vbap::VbapPanner;

    /// 8 speakers on a ring of radius 2 m in the horizontal plane (azimuth 0 = front).
    fn ring(n: usize, r: f32) -> Vec<[f32; 3]> {
        (0..n)
            .map(|i| {
                let a = i as f32 * std::f32::consts::TAU / n as f32;
                [r * a.sin(), 0.0, -r * a.cos()]
            })
            .collect()
    }

    fn power(g: &[f32]) -> f32 {
        g.iter().map(|v| v * v).sum()
    }

    #[test]
    fn power_is_constant_for_any_source_rolloff_blur_and_weights() {
        let layout = ring(7, 2.0);
        let mut seed = 12345u32;
        let mut rnd = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / 16_777_216.0
        };
        for (rolloff, blur, weights) in [
            (6.0, 0.0, vec![]),
            (3.0, 0.2, vec![]),
            (12.0, 0.5, vec![1.0, 0.5, 2.0, 1.0, 0.25, 1.0, 1.0]),
            (6.0, 0.05, vec![0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
        ] {
            let p = DbapPanner::new(
                &layout,
                &[],
                &DbapConfig {
                    rolloff_db: rolloff,
                    blur,
                    weights,
                    ..DbapConfig::default()
                },
            )
            .unwrap();
            let mut g = [0.0f32; 7];
            for _ in 0..2000 {
                let src = [rnd() * 8.0 - 4.0, rnd() * 4.0 - 2.0, rnd() * 8.0 - 4.0];
                p.gains_at(src, &mut g);
                assert!(
                    (power(&g) - 1.0).abs() < 1e-5,
                    "power {} at {src:?}",
                    power(&g)
                );
                assert!(g.iter().all(|v| *v >= 0.0 && v.is_finite()));
            }
        }
    }

    #[test]
    fn gains_are_continuous_including_through_a_speaker_position() {
        let layout = ring(5, 2.0);
        for blur in [0.0, 0.3] {
            let p = DbapPanner::new(
                &layout,
                &[],
                &DbapConfig {
                    blur,
                    ..DbapConfig::default()
                },
            )
            .unwrap();
            let (mut prev, mut cur) = ([0.0f32; 5], [0.0f32; 5]);
            // Walk a line right through speaker 0 at (0, 0, -2) and out the other side.
            let steps = 4000;
            let mut worst = 0.0f32;
            for k in 0..=steps {
                let z = -4.0 + 4.0 * k as f32 / steps as f32 * 1.0; // -4 .. 0, crossing z = -2
                p.gains_at([0.0, 0.0, z], &mut cur);
                if k > 0 {
                    for i in 0..5 {
                        worst = worst.max((cur[i] - prev[i]).abs());
                    }
                }
                prev = cur;
            }
            eprintln!("blur {blur}: largest gain step along a 4 m path through a speaker (1 mm steps): {worst:.4}");
            assert!(worst < 0.06, "discontinuity {worst} (blur {blur})");
            // Exactly on the speaker: that speaker dominates (blur 0: gain 1).
            p.gains_at(layout[0], &mut cur);
            if blur == 0.0 {
                assert!((cur[0] - 1.0).abs() < 1e-3, "{cur:?}");
            } else {
                assert!(cur[0] > 0.8 && cur[0] < 1.0);
            }
        }
    }

    #[test]
    fn symmetric_layouts_give_symmetric_gains() {
        let layout = ring(8, 2.0);
        let p = DbapPanner::new(
            &layout,
            &[],
            &DbapConfig {
                blur: 0.1,
                ..DbapConfig::default()
            },
        )
        .unwrap();
        // Source in the centre: all equal 1/sqrt(8).
        let mut g = [0.0f32; 8];
        p.gains_at([0.0, 0.0, 0.0], &mut g);
        for v in g {
            assert!((v - (1.0f32 / 8.0).sqrt()).abs() < 1e-5);
        }
        // Mirror: speaker i <-> 8 - i (left-right) for a source mirrored in x.
        let (mut a, mut b) = ([0.0f32; 8], [0.0f32; 8]);
        p.gains_at([0.7, 0.3, -1.1], &mut a);
        p.gains_at([-0.7, 0.3, -1.1], &mut b);
        for i in 0..8 {
            assert!(
                (a[i] - b[(8 - i) % 8]).abs() < 1e-5,
                "{i}: {} vs {}",
                a[i],
                b[(8 - i) % 8]
            );
        }
        // Direction interface: azimuth +30 deg and -30 deg mirror too.
        p.gains(0.5, 0.0, &mut a);
        p.gains(-0.5, 0.0, &mut b);
        for i in 0..8 {
            assert!((a[i] - b[(8 - i) % 8]).abs() < 1e-5);
        }
    }

    #[test]
    fn lfe_is_excluded_and_does_not_disturb_the_normalisation() {
        // 5.1-like ring + a "sub" in slot 3.
        let mut layout = ring(6, 2.0);
        layout[3] = [0.1, 0.0, -0.1]; // a sub very close to the origin: would dominate if it counted
        let p = DbapPanner::new(&layout, &[3], &DbapConfig::default()).unwrap();
        let mut g = [9.0f32; 6];
        p.gains(0.3, 0.1, &mut g);
        assert_eq!(g[3], 0.0);
        assert!((power(&g) - 1.0).abs() < 1e-5);
        // Same gains as a layout without the LFE speaker.
        let mut five = layout.clone();
        five.remove(3);
        let q = DbapPanner::new(&five, &[], &DbapConfig::default()).unwrap();
        let mut h = [0.0f32; 5];
        q.gains(0.3, 0.1, &mut h);
        let kept: Vec<f32> = g
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != 3)
            .map(|(_, v)| *v)
            .collect();
        for (a, b) in kept.iter().zip(&h) {
            assert!((a - b).abs() < 1e-5);
        }
    }

    #[test]
    fn weights_scale_shares_and_zero_mutes() {
        let layout = ring(4, 2.0);
        let w = DbapConfig {
            weights: vec![2.0, 1.0, 1.0, 0.0],
            ..DbapConfig::default()
        };
        let p = DbapPanner::new(&layout, &[], &w).unwrap();
        let mut g = [0.0f32; 4];
        p.gains_at([0.0, 0.0, 0.0], &mut g);
        assert_eq!(g[3], 0.0);
        assert!((g[0] / g[1] - 2.0).abs() < 1e-4, "{g:?}");
        assert!((power(&g) - 1.0).abs() < 1e-5);
    }

    #[test]
    fn rolloff_concentrates_energy_on_the_nearest_speaker() {
        let layout = ring(6, 2.0);
        let near = [0.0, 0.0, -1.5];
        let share = |rolloff: f32| {
            let p = DbapPanner::new(
                &layout,
                &[],
                &DbapConfig {
                    rolloff_db: rolloff,
                    blur: 0.1,
                    ..DbapConfig::default()
                },
            )
            .unwrap();
            let mut g = [0.0f32; 6];
            p.gains_at(near, &mut g);
            g[0] * g[0]
        };
        assert!(share(3.0) < share(6.0) && share(6.0) < share(12.0) && share(12.0) < share(24.0));
    }

    #[test]
    fn bad_configurations_are_errors() {
        let layout = ring(4, 2.0);
        let mk = |c: DbapConfig| DbapPanner::new(&layout, &[], &c);
        assert!(matches!(
            mk(DbapConfig {
                weights: vec![1.0; 3],
                ..Default::default()
            }),
            Err(DbapError::BadWeights { .. })
        ));
        assert!(mk(DbapConfig {
            weights: vec![1.0, -1.0, 1.0, 1.0],
            ..Default::default()
        })
        .is_err());
        assert!(mk(DbapConfig {
            rolloff_db: 0.0,
            ..Default::default()
        })
        .is_err());
        assert!(mk(DbapConfig {
            blur: f32::NAN,
            ..Default::default()
        })
        .is_err());
        assert_eq!(
            DbapPanner::new(&layout, &[0, 1, 2, 3], &DbapConfig::default()).err(),
            Some(DbapError::NoSpeakers)
        );
        assert!(DbapPanner::new(&[], &[], &DbapConfig::default()).is_err());
    }

    /// Angle (degrees) between the intended direction `(az, 0)` and the energy-vector direction
    /// seen from a listener at `listener` for speaker gains `g`.
    fn image_error_deg(layout: &[[f32; 3]], g: &[f32], listener: [f32; 3], az: f32) -> f32 {
        let mut e = [0.0f32; 3];
        for (s, &gi) in layout.iter().zip(g) {
            let d = [s[0] - listener[0], s[1] - listener[1], s[2] - listener[2]];
            let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-6);
            for k in 0..3 {
                e[k] += gi * gi * d[k] / l;
            }
        }
        let el = (e[0] * e[0] + e[1] * e[1] + e[2] * e[2]).sqrt().max(1e-9);
        let want = [az.sin(), 0.0, -az.cos()];
        let c = ((e[0] * want[0] + e[1] * want[1] + e[2] * want[2]) / el).clamp(-1.0, 1.0);
        c.acos().to_degrees()
    }

    #[test]
    fn off_centre_listener_image_error_is_bounded_and_smaller_than_direction_only_vbap() {
        // Irregular 6-speaker array (real coordinates, metres), listener 1.0 m right of the
        // sweet spot. The ideal image is the source direction seen from the LISTENER.
        let layout: Vec<[f32; 3]> = vec![
            [-2.0, 0.0, -2.5],
            [2.2, 0.0, -2.4],
            [-3.0, 0.0, 0.2],
            [3.1, 0.0, 0.4],
            [-1.8, 0.0, 2.6],
            [2.0, 0.0, 2.5],
        ];
        let listener = [1.0, 0.0, 0.0];
        let dbap = DbapPanner::new(
            &layout,
            &[],
            &DbapConfig {
                rolloff_db: 6.0,
                blur: 0.2,
                listener_offset: listener,
                ..DbapConfig::default()
            },
        )
        .unwrap();
        let vbap = VbapPanner::new(&layout, &[]);
        let (mut g, mut v) = ([0.0f32; 6], [0.0f32; 6]);
        let (mut worst_dbap, mut worst_vbap, mut sum_dbap, mut sum_vbap, mut n) =
            (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0);
        for k in 0..72 {
            let az = (k as f32 * 5.0 - 180.0).to_radians();
            dbap.gains(az, 0.0, &mut g);
            vbap.gains(az, 0.0, &mut v);
            let (ed, ev) = (
                image_error_deg(&layout, &g, listener, az),
                image_error_deg(&layout, &v, listener, az),
            );
            worst_dbap = worst_dbap.max(ed);
            worst_vbap = worst_vbap.max(ev);
            sum_dbap += ed;
            sum_vbap += ev;
            n += 1;
        }
        eprintln!(
            "off-centre (1 m) irregular array, 72 directions: DBAP image error mean {:.1} deg / worst {:.1} deg; direction-only VBAP mean {:.1} / worst {:.1}",
            sum_dbap / n as f32, worst_dbap, sum_vbap / n as f32, worst_vbap
        );
        // Documented bound for this setup (measured values are printed above).
        assert!(worst_dbap < 25.0, "worst DBAP image error {worst_dbap}");
        assert!(
            sum_dbap < sum_vbap,
            "DBAP (listener-aware) must beat direction-only VBAP off-centre"
        );
        assert!(
            sum_dbap / (n as f32) < 10.0,
            "mean DBAP image error {}",
            sum_dbap / n as f32
        );
    }
}

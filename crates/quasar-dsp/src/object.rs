//! Object audio: a sound with its own position, size, spread, divergence and
//! the parts of the room it may play from, rendered to speakers.
//!
//! [`ObjectMetadata`] is what travels with such a sound, and has a fixed byte
//! form ([`ObjectMetadata::to_bytes`]). [`ObjectRenderer`] turns it into one
//! gain per speaker, with a power of `gain^2` whatever the other fields are.
//!
//! * Spread is multiple-direction panning: the sound is panned from many
//!   directions of a cap around its own, and their powers are averaged. 0 is a
//!   point, 1 is all around.
//! * Size is a radius in the units of the position: a near or large object
//!   covers more of the listener's view and is spread by at least that much.
//! * Divergence splits the sound into itself and two images to its sides, as
//!   broadcast object formats do, in the power domain.
//!
//! Making a renderer allocates; using it does not.

use std::f32::consts::{PI, TAU};

use crate::vbap::{SpeakerPanner, VbapPanner};

/// The most speakers spread can be applied over.
pub const MAX_OUTPUTS: usize = 64;

/// Rings of the cap a spread sound is panned from, and directions in each.
const RINGS: usize = 4;
const AROUND: usize = 12;

/// Gains of a sound from the unit direction `to`, widened by `spread` (0 a
/// point, 1 the whole sphere), into `out`. A spread of 0 is exactly what
/// `panner` says. `out` gets the panner's outputs, at most [`MAX_OUTPUTS`]; the
/// sum of their squares is that of the panner's own gains.
pub fn spread_gains(panner: &impl SpeakerPanner, to: [f32; 3], spread: f32, out: &mut [f32]) {
    let count = panner.num_outputs().min(out.len()).min(MAX_OUTPUTS);
    let out = &mut out[..count];
    let pan = |to: [f32; 3], out: &mut [f32]| {
        let up = to[1].clamp(-1.0, 1.0).asin();
        panner.gains(to[0].atan2(-to[2]), up, out);
    };
    if spread.is_nan() || spread <= 0.0 {
        pan(to, out);
        return;
    }
    let cap = spread.min(1.0) * PI;
    // Two directions across the sound's.
    let pole = if to[1].abs() < 0.999 {
        [0.0, 1.0, 0.0]
    } else {
        [0.0, 0.0, -1.0]
    };
    let across = unit(cross(to, pole)).unwrap_or([1.0, 0.0, 0.0]);
    let other = cross(across, to);
    let mut power = [0.0; MAX_OUTPUTS];
    let mut gains = [0.0; MAX_OUTPUTS];
    for ring in 0..RINGS {
        // Rings of equal area.
        let cos = 1.0 - (1.0 - cap.cos()) * (ring as f32 + 0.5) / RINGS as f32;
        let sin = (1.0 - cos * cos).max(0.0).sqrt();
        for step in 0..AROUND {
            // Every other ring half a step on; both are the same from the left
            // as from the right.
            let turn = TAU * (step as f32 + 0.5 * (ring % 2) as f32) / AROUND as f32;
            let (s, c) = turn.sin_cos();
            let from: [f32; 3] =
                std::array::from_fn(|i| to[i] * cos + (other[i] * c + across[i] * s) * sin);
            pan(from, &mut gains[..count]);
            for (power, gain) in power.iter_mut().zip(&gains[..count]) {
                *power += gain * gain;
            }
        }
    }
    for (out, power) in out.iter_mut().zip(power) {
        *out = (power / (RINGS * AROUND) as f32).sqrt();
    }
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn unit(v: [f32; 3]) -> Option<[f32; 3]> {
    let long = v.iter().map(|side| side * side).sum::<f32>().sqrt();
    (long.is_finite() && long > 1e-6).then(|| v.map(|side| side / long))
}

/// Parts of the room an object may play from, as bits of
/// [`ObjectMetadata::zones`].
pub mod zones {
    /// Within 50 degrees of straight ahead.
    pub const FRONT: u32 = 1;
    /// Between the front and the back.
    pub const SIDE: u32 = 2;
    /// Within 50 degrees of straight behind.
    pub const BACK: u32 = 4;
    /// Speakers higher than about 17 degrees.
    pub const ABOVE: u32 = 8;
    /// Speakers lower than about 17 degrees.
    pub const BELOW: u32 = 16;
    pub const ALL: u32 = FRONT | SIDE | BACK | ABOVE | BELOW;

    /// The one zone a speaker at `position` is in.
    pub fn of(position: [f32; 3]) -> u32 {
        let [x, y, z] = super::unit(position).unwrap_or([0.0, 0.0, -1.0]);
        if y > 0.3 {
            return ABOVE;
        }
        if y < -0.3 {
            return BELOW;
        }
        let around = x.abs().atan2(-z).to_degrees();
        if around <= 50.0 {
            FRONT
        } else if around < 130.0 {
            SIDE
        } else {
            BACK
        }
    }
}

/// What travels with an object's sound.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ObjectMetadata {
    /// Right, up and back of the listener.
    pub position: [f32; 3],
    /// Linear amplitude.
    pub gain: f32,
    /// 0 a point, 1 all around.
    pub spread: f32,
    /// Radius, in the units of `position`.
    pub size: f32,
    /// 0 none, 1 only the two side images.
    pub divergence: f32,
    /// Radians around from the sound to each side image.
    pub divergence_angle: f32,
    /// The [`zones`] it may play from. Where a layout has no speaker in any of
    /// them, and at 0, it plays from all.
    pub zones: u32,
}

impl Default for ObjectMetadata {
    fn default() -> Self {
        Self {
            position: [0.0, 0.0, -1.0],
            gain: 1.0,
            spread: 0.0,
            size: 0.0,
            divergence: 0.0,
            divergence_angle: PI / 4.0,
            zones: zones::ALL,
        }
    }
}

impl ObjectMetadata {
    /// Bytes of the byte form.
    pub const BYTES: usize = 40;
    /// The version of the byte form.
    pub const VERSION: u8 = 1;

    /// Version, three zero bytes, then little-endian: position (3 floats),
    /// gain, spread, size, divergence, divergence angle, zones (unsigned).
    pub fn to_bytes(&self) -> [u8; Self::BYTES] {
        let mut bytes = [0; Self::BYTES];
        bytes[0] = Self::VERSION;
        let [x, y, z] = self.position;
        let numbers = [
            x,
            y,
            z,
            self.gain,
            self.spread,
            self.size,
            self.divergence,
            self.divergence_angle,
        ];
        let words = numbers.map(f32::to_bits).into_iter().chain([self.zones]);
        for (to, word) in bytes[4..].as_chunks_mut::<4>().0.iter_mut().zip(words) {
            to.copy_from_slice(&word.to_le_bytes());
        }
        bytes
    }

    /// `None` for another length or version.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != Self::BYTES || bytes[..4] != [Self::VERSION, 0, 0, 0] {
            return None;
        }
        let word = |at: usize| {
            let start = 4 + 4 * at;
            u32::from_le_bytes(std::array::from_fn(|i| bytes[start + i]))
        };
        let number = |at: usize| f32::from_bits(word(at));
        Some(Self {
            position: [number(0), number(1), number(2)],
            gain: number(3),
            spread: number(4),
            size: number(5),
            divergence: number(6),
            divergence_angle: number(7),
            zones: word(8),
        })
    }

    /// The spread it is rendered with: its own, or what its size covers.
    pub fn effective_spread(&self) -> f32 {
        let spread = if self.spread > 0.0 { self.spread } else { 0.0 };
        let far = self.position.iter().map(|v| v * v).sum::<f32>().sqrt();
        let covers = if self.size.is_nan() || self.size <= 0.0 {
            0.0
        } else if far > self.size {
            (self.size / far).asin()
        } else {
            // From half the view at its surface to all of it at its middle.
            PI / 2.0 * (2.0 - far / self.size)
        };
        spread.max(covers / PI).min(1.0)
    }
}

/// Renders objects to the speakers of one layout.
pub struct ObjectRenderer {
    outputs: usize,
    /// For every mask of zones, which of `panners` it uses.
    by_zones: [u8; zones::ALL as usize + 1],
    panners: Vec<VbapPanner>,
}

impl ObjectRenderer {
    /// Speakers at `positions` (directions from the listener), with the slots
    /// in `lfe` left silent. Allocates.
    pub fn new(positions: &[[f32; 3]], lfe: &[usize]) -> Self {
        let mut by_zones = [0; zones::ALL as usize + 1];
        // Zones that leave the same speakers share a panner.
        let mut silent: Vec<Vec<usize>> = vec![lfe.to_vec()];
        let mut panners = vec![VbapPanner::new(positions, lfe)];
        for (mask, panner) in by_zones.iter_mut().enumerate() {
            let out: Vec<usize> = (0..positions.len())
                .filter(|at| lfe.contains(at) || zones::of(positions[*at]) & mask as u32 == 0)
                .collect();
            if out.len() == positions.len() {
                continue;
            }
            let known = silent.iter().position(|known| {
                (0..positions.len()).all(|at| known.contains(&at) == out.contains(&at))
            });
            *panner = known.unwrap_or_else(|| {
                panners.push(VbapPanner::new(positions, &out));
                silent.push(out);
                panners.len() - 1
            }) as u8;
        }
        Self {
            outputs: positions.len(),
            by_zones,
            panners,
        }
    }

    pub fn num_outputs(&self) -> usize {
        self.outputs
    }

    /// The gain of each speaker for `object`, into `out`: at most
    /// [`MAX_OUTPUTS`] of them. An object at the listener is all around.
    pub fn gains(&self, object: &ObjectMetadata, out: &mut [f32]) {
        let count = self.outputs.min(out.len()).min(MAX_OUTPUTS);
        let out = &mut out[..count];
        let panner =
            &self.panners[usize::from(self.by_zones[(object.zones & zones::ALL) as usize])];
        let (to, spread) = match unit(object.position) {
            Some(to) => (to, object.effective_spread()),
            None => ([0.0, 0.0, -1.0], 1.0),
        };
        let divergence = if object.divergence > 0.0 {
            object.divergence.min(1.0)
        } else {
            0.0
        };
        let gain = if object.gain.is_finite() {
            object.gain
        } else {
            0.0
        };
        if divergence == 0.0 {
            spread_gains(panner, to, spread, out);
            out.iter_mut().for_each(|out| *out *= gain);
            return;
        }
        let side = divergence / (1.0 + divergence);
        let images = [
            ((1.0 - divergence) / (1.0 + divergence), 0.0),
            (side, object.divergence_angle),
            (side, -object.divergence_angle),
        ];
        let mut power = [0.0; MAX_OUTPUTS];
        for (weight, turn) in images {
            // Around the upright axis, positive to the right.
            let (s, c) = turn.sin_cos();
            let from = [to[0] * c - to[2] * s, to[1], to[2] * c + to[0] * s];
            spread_gains(panner, from, spread, out);
            for (power, gain) in power.iter_mut().zip(out.iter()) {
                *power += weight * gain * gain;
            }
        }
        for (out, power) in out.iter_mut().zip(power) {
            *out = gain * power.sqrt();
        }
    }
}

//! Higher-order ambisonics: ACN channel order, SN3D normalisation (AmbiX),
//! an encoder, a rotator and an AllRAD decoder for any speaker layout.
//!
//! Directions are Quasar's: `[right, up, back]`, azimuth 0 straight ahead and
//! positive to the right (see [`crate::vbap`]). The signals are AmbiX, whose
//! axes are front, left and up; the conversion is done here.
//!
//! * [`encode`] gives the channel gains of a sound from one direction.
//! * [`AmbisonicRotator`] turns a whole sound field, for head tracking.
//! * [`AmbisonicDecoder`] is Zotter and Frank's All-Round Ambisonic Decoding
//!   with max-rE weights: the field is sampled at many virtual directions and
//!   each of those is panned over the real speakers by [`VbapPanner`]. Built
//!   from the positions of virtual speakers around a head, its outputs are what
//!   a binaural renderer filters.
//!
//! Making a rotator or a decoder allocates; using one does not.

use crate::vbap::{ramp_add, VbapPanner};

/// The highest order.
pub const MAX_ORDER: usize = 7;
/// Channels of the highest order.
pub const MAX_CHANNELS: usize = channels(MAX_ORDER);
/// Entries of the rotation matrices of all orders up to [`MAX_ORDER`].
const MATRICES: usize = block_start(MAX_ORDER + 1);

/// Channels of an order: `(order + 1)^2`.
pub const fn channels(order: usize) -> usize {
    (order + 1) * (order + 1)
}

/// Where the matrix of order `l` starts: the sizes `(2k + 1)^2` before it.
const fn block_start(l: usize) -> usize {
    let mut start = 0;
    let mut k = 0;
    while k < l {
        start += (2 * k + 1) * (2 * k + 1);
        k += 1;
    }
    start
}

/// The channel gains of a sound from the direction `to` (`[right, up, back]`,
/// of any length): `out[acn]` for every channel of `order`. A direction of no
/// length reaches the first channel only. `out` needs [`channels`]`(order)`
/// places; more are left as they are.
pub fn encode_direction(order: usize, to: [f32; 3], out: &mut [f32]) {
    let order = order.min(MAX_ORDER);
    let count = channels(order).min(out.len());
    let far = to.iter().map(|side| side * side).sum::<f32>().sqrt();
    if !far.is_finite() || far < 1e-6 {
        out[..count].fill(0.0);
        if let Some(first) = out.first_mut() {
            *first = 1.0;
        }
        return;
    }
    let mut all = [0.0; MAX_CHANNELS];
    harmonics(order, to.map(|side| side / far), &mut all);
    out[..count].copy_from_slice(&all[..count]);
}

/// [`encode_direction`] by azimuth and elevation in radians.
pub fn encode(order: usize, az: f32, el: f32, out: &mut [f32]) {
    let (sa, ca) = az.sin_cos();
    let (se, ce) = el.sin_cos();
    encode_direction(order, [sa * ce, se, -ca * ce], out);
}

/// Add a mono block to the channels of a sound field, each going from the gain
/// `from` had to the gain `to` has.
pub fn encode_add(src: &[f32], from: &[f32], to: &[f32], field: &mut [&mut [f32]]) {
    for ((channel, from), to) in field.iter_mut().zip(from).zip(to) {
        ramp_add(channel, src, *from, *to);
    }
}

/// Real spherical harmonics of the unit direction `to`, SN3D, by ACN.
fn harmonics(order: usize, to: [f32; 3], out: &mut [f32; MAX_CHANNELS]) {
    // Front, left, up.
    let (x, y, z) = (-to[2], -to[0], to[1]);
    // cos^m(elevation) times the cosine and sine of m times the azimuth.
    let (mut c, mut s) = (1.0_f32, 0.0_f32);
    // (2m - 1)!!
    let mut first = 1.0_f32;
    for m in 0..=order {
        if m > 0 {
            first *= (2 * m - 1) as f32;
        }
        // The Legendre function without its cos^m, by rising degree.
        let (mut two_below, mut below) = (0.0_f32, 0.0_f32);
        for l in m..=order {
            let q = if l == m {
                first
            } else {
                ((2 * l - 1) as f32 * z * below - (l + m - 1) as f32 * two_below) / (l - m) as f32
            };
            (two_below, below) = (below, q);
            // (l - m)! / (l + m)!
            let ratio: f32 = (l - m + 1..=l + m).map(|k| 1.0 / k as f32).product();
            let norm = (if m == 0 { 1.0 } else { 2.0 } * ratio).sqrt();
            out[l * l + l + m] = norm * q * c;
            if m > 0 {
                out[l * l + l - m] = norm * q * s;
            }
        }
        (c, s) = (c * x - s * y, s * x + c * y);
    }
}

/// The Legendre polynomial of degree `n` at `x`, and its derivative.
fn legendre(n: usize, x: f64) -> (f64, f64) {
    let (mut below, mut p) = (1.0, x);
    if n == 0 {
        return (1.0, 0.0);
    }
    for k in 2..=n {
        (below, p) = (
            p,
            ((2 * k - 1) as f64 * x * p - (k - 1) as f64 * below) / k as f64,
        );
    }
    (p, n as f64 * (x * p - below) / (x * x - 1.0))
}

/// Directions over the sphere with weights that sum to 1: Gauss-Legendre in
/// height, evenly around. Exact for polynomials of degree `below 2 * high` when
/// `around` is above that degree. Allocates.
fn sphere(high: usize, around: usize) -> Vec<([f32; 3], f32)> {
    let mut points = Vec::with_capacity(high * around);
    for i in 0..high {
        let mut z = (std::f64::consts::PI * (i as f64 + 0.75) / (high as f64 + 0.5)).cos();
        for _ in 0..50 {
            let (p, slope) = legendre(high, z);
            z -= p / slope;
        }
        let slope = legendre(high, z).1;
        let weight = 2.0 / ((1.0 - z * z) * slope * slope) / 2.0 / around as f64;
        let flat = (1.0 - z * z).sqrt();
        for j in 0..around {
            let turn = std::f64::consts::TAU * (j as f64 + 0.5) / around as f64;
            let to = [flat * turn.sin(), z, -flat * turn.cos()];
            points.push((to.map(|v| v as f32), weight as f32));
        }
    }
    points
}

/// Turns a sound field. The matrix it is given moves every direction of the
/// field; for a listener's head pass the inverse (transpose) of its
/// orientation.
pub struct AmbisonicRotator {
    order: usize,
    /// Directions, weights and their harmonics: enough for exact projection.
    points: Vec<([f32; 3], f32, [f32; MAX_CHANNELS])>,
    /// The matrices of every order, row by row.
    wanted: [f32; MATRICES],
    now: [f32; MATRICES],
}

impl AmbisonicRotator {
    /// A rotator that does not turn anything yet. Allocates.
    pub fn new(order: usize) -> Self {
        let order = order.min(MAX_ORDER);
        let points = sphere(order + 1, 2 * order + 1)
            .into_iter()
            .map(|(to, weight)| {
                let mut y = [0.0; MAX_CHANNELS];
                harmonics(order, to, &mut y);
                (to, weight, y)
            })
            .collect();
        let mut rotator = Self {
            order,
            points,
            wanted: [0.0; MATRICES],
            now: [0.0; MATRICES],
        };
        rotator.set_rotation([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
        rotator.now = rotator.wanted;
        rotator
    }

    pub fn order(&self) -> usize {
        self.order
    }

    /// Turn the field by `matrix` (rows; a rotation of `[right, up, back]`)
    /// from the next block on. The next [`process`](Self::process) goes there
    /// evenly. Does not allocate.
    pub fn set_rotation(&mut self, matrix: [[f32; 3]; 3]) {
        self.wanted = [0.0; MATRICES];
        for (to, weight, y) in &self.points {
            let turned = matrix.map(|row| row[0] * to[0] + row[1] * to[1] + row[2] * to[2]);
            let mut moved = [0.0; MAX_CHANNELS];
            harmonics(self.order, turned, &mut moved);
            for l in 0..=self.order {
                let (first, size) = (l * l, 2 * l + 1);
                let block = &mut self.wanted[block_start(l)..][..size * size];
                for (row, out) in block.chunks_exact_mut(size).enumerate() {
                    let by = size as f32 * weight * moved[first + row];
                    for (out, y) in out.iter_mut().zip(&y[first..first + size]) {
                        *out += by * y;
                    }
                }
            }
        }
    }

    /// Turn one set of coefficients at once by the rotation that was set.
    pub fn rotate(&self, coefficients: &mut [f32]) {
        for l in 0..=self.order {
            let (first, size) = (l * l, 2 * l + 1);
            if coefficients.len() < first + size {
                break;
            }
            let mut before = [0.0; 2 * MAX_ORDER + 1];
            before[..size].copy_from_slice(&coefficients[first..first + size]);
            let block = &self.wanted[block_start(l)..][..size * size];
            for (row, out) in block.chunks_exact(size).zip(&mut coefficients[first..]) {
                *out = row.iter().zip(&before).map(|(m, v)| m * v).sum();
            }
        }
    }

    /// Turn a block of a sound field in place, `field[acn][frame]`, going
    /// evenly from the rotation of the last block to the one that was set.
    pub fn process(&mut self, field: &mut [&mut [f32]]) {
        let frames = field.iter().map(|channel| channel.len()).min().unwrap_or(0);
        for l in 0..=self.order {
            let (first, size) = (l * l, 2 * l + 1);
            if field.len() < first + size {
                break;
            }
            let start = block_start(l);
            for frame in 0..frames {
                let share = (frame + 1) as f32 / frames as f32;
                let mut before = [0.0; 2 * MAX_ORDER + 1];
                for (value, channel) in before.iter_mut().zip(&field[first..first + size]) {
                    *value = channel[frame];
                }
                for row in 0..size {
                    let at = start + row * size;
                    let mut sum = 0.0;
                    for (column, value) in before[..size].iter().enumerate() {
                        let was = self.now[at + column];
                        sum += (was + (self.wanted[at + column] - was) * share) * value;
                    }
                    field[first + row][frame] = sum;
                }
            }
        }
        self.now = self.wanted;
    }
}

/// Virtual directions the decoder samples the field at, high and around.
const VIRTUAL: (usize, usize) = (16, 32);

/// An AllRAD decoder from a sound field to speakers. See the module.
pub struct AmbisonicDecoder {
    order: usize,
    speakers: usize,
    /// `matrix[speaker * channels(order) + acn]`.
    matrix: Vec<f32>,
}

impl AmbisonicDecoder {
    /// A decoder for speakers at `positions` (directions from the listener, as
    /// [`VbapPanner::new`] takes them), with the slots in `lfe` left silent.
    /// A sound comes out with a power of 1 on average over all directions.
    /// Allocates.
    pub fn new(order: usize, positions: &[[f32; 3]], lfe: &[usize]) -> Self {
        let order = order.min(MAX_ORDER);
        let (count, speakers) = (channels(order), positions.len());
        let panner = VbapPanner::new(positions, lfe);
        let points = sphere(VIRTUAL.0, VIRTUAL.1);
        // max-rE: Zotter and Frank's approximation.
        let widest = (137.9_f64 / (order as f64 + 1.51)).to_radians().cos();
        let taper: Vec<f32> = (0..=order).map(|l| legendre(l, widest).0 as f32).collect();
        let mut matrix = vec![0.0; speakers * count];
        let mut gains = vec![0.0; speakers];
        let mut y = [0.0; MAX_CHANNELS];
        for &(to, weight) in &points {
            let up = to[1].clamp(-1.0, 1.0).asin();
            panner.gains(to[0].atan2(-to[2]), up, &mut gains);
            harmonics(order, to, &mut y);
            for (row, gain) in matrix.chunks_exact_mut(count.max(1)).zip(&gains) {
                for (l, taper) in taper.iter().enumerate() {
                    let by = weight * gain * taper * (2 * l + 1) as f32;
                    for acn in l * l..channels(l) {
                        row[acn] += by * y[acn];
                    }
                }
            }
        }
        let mut decoder = Self {
            order,
            speakers,
            matrix,
        };
        let mut power = 0.0;
        let mut out = vec![0.0; speakers];
        for &(to, weight) in &points {
            harmonics(order, to, &mut y);
            decoder.gains(&y[..count], &mut out);
            power += weight * out.iter().map(|g| g * g).sum::<f32>();
        }
        if power > 1e-12 {
            let scale = power.sqrt().recip();
            decoder.matrix.iter_mut().for_each(|value| *value *= scale);
        }
        decoder
    }

    pub fn order(&self) -> usize {
        self.order
    }

    pub fn num_outputs(&self) -> usize {
        self.speakers
    }

    /// What each speaker gets of one set of coefficients.
    pub fn gains(&self, coefficients: &[f32], out: &mut [f32]) {
        for (row, out) in self.matrix.chunks_exact(channels(self.order)).zip(out) {
            *out = row.iter().zip(coefficients).map(|(m, c)| m * c).sum();
        }
    }

    /// Decode a block, `field[acn][frame]`, over what `out[speaker][frame]`
    /// holds. A field of a lower order than the decoder's is decoded as far as
    /// it goes.
    pub fn decode(&self, field: &[&[f32]], out: &mut [&mut [f32]]) {
        for (row, out) in self.matrix.chunks_exact(channels(self.order)).zip(out) {
            out.fill(0.0);
            for (gain, channel) in row.iter().zip(field) {
                ramp_add(out, channel, *gain, *gain);
            }
        }
    }
}

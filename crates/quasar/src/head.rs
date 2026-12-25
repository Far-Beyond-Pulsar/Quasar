//! The head that headphones are heard through: a sound that comes from
//! somewhere reaches the two ears at two times, and coloured by the head.
//!
//! Each ear has its own row of [`SPEAKERS`] around the head, and a sound adds
//! itself, delayed as that ear gets it, to the up to three that are closest to
//! where it comes from. So a sound costs a few additions, and the filters
//! after them the same for one sound or for a thousand.
//!
//! The head is a measured one, made into this by `examples/fit_head.rs`; see
//! `mixer/head/README.md`.

use crate::BLOCK;
use crate::wave::Wave;

/// Virtual speakers around the head.
pub const SPEAKERS: usize = 26;
/// Samples of a speaker's filter.
pub const TAPS: usize = 64;
/// Degrees between two delays in the table.
pub const STEP: usize = 10;
/// Delays from below to above, and around.
pub const HIGH: usize = 180 / STEP + 1;
pub const AROUND: usize = 360 / STEP;
pub const DELAYS: usize = HIGH * AROUND;

/// The directions of the speakers: closest together at the height of the
/// ears, where people tell directions best. Right, up and back are positive.
pub fn speakers() -> [[f32; 3]; SPEAKERS] {
    std::array::from_fn(|at| {
        let (around, up) = match at {
            0..12 => (30.0 * at as f32, 0.0),
            12..18 => (60.0 * (at - 12) as f32, 45.0),
            18..24 => (60.0 * (at - 18) as f32, -45.0),
            24 => (0.0, 90.0),
            _ => (0.0, -90.0),
        };
        let (around, up) = (f32::to_radians(around), f32::to_radians(up));
        [around.sin() * up.cos(), up.sin(), -around.cos() * up.cos()]
    })
}

/// Samples after which the left ear gets a sound from the direction `to`, by
/// a table of [`DELAYS`]: from below to above, and in each height from ahead
/// around by the right.
pub fn delay(table: &[f32; DELAYS], to: [f32; 3]) -> f32 {
    let around = to[0].atan2(-to[2]).to_degrees().rem_euclid(360.0) / STEP as f32;
    let up = (to[1].clamp(-1.0, 1.0).asin().to_degrees() + 90.0) / STEP as f32;
    let (column, row) = (around as usize % AROUND, (up as usize).min(HIGH - 2));
    let (right, above) = (around.fract(), up - row as f32);
    let at = |row: usize| {
        let row = &table[row * AROUND..][..AROUND];
        row[column] + (row[(column + 1) % AROUND] - row[column]) * right
    };
    at(row) + (at(row + 1) - at(row)) * above
}

/// Every speaker's filter for the left ear, then the left ear's delays.
static MEASURED: &[u8; 4 * (SPEAKERS * TAPS + DELAYS)] = include_bytes!("../head/head.bin");

/// Signals the head plays: each ear's speakers.
const SIGNALS: usize = 2 * SPEAKERS;

/// The head at work.
pub(crate) struct Head {
    /// For the speakers of the left ear, and then for those of the right.
    filters: Box<[[f32; TAPS]; SIGNALS]>,
    delays: Box<[f32; DELAYS]>,
    /// The end of what each speaker played last.
    past: Box<[[f32; TAPS]; SIGNALS]>,
    /// The speakers that played something in the last block.
    rings: u64,
}

impl Head {
    pub fn new() -> Self {
        let (numbers, _) = MEASURED.as_chunks::<4>();
        let number = |at: usize| f32::from_le_bytes(numbers[at]);
        let speakers = speakers();
        // The head is the same on both sides.
        let mirrored = |speaker: usize| {
            let [right, up, back] = speakers[speaker];
            let near = |other: &[f32; 3]| other[0] * -right + other[1] * up + other[2] * back;
            let all = 0..SPEAKERS;
            all.max_by(|a, b| near(&speakers[*a]).total_cmp(&near(&speakers[*b])))
                .unwrap_or(speaker)
        };
        let filters: Box<[[f32; TAPS]; SIGNALS]> = Box::new(std::array::from_fn(|at| {
            let speaker = if at < SPEAKERS {
                at
            } else {
                mirrored(at - SPEAKERS)
            };
            std::array::from_fn(|tap| number(speaker * TAPS + tap))
        }));
        Self {
            filters,
            delays: Box::new(std::array::from_fn(|at| number(SPEAKERS * TAPS + at))),
            past: Box::new([[0.0; TAPS]; SIGNALS]),
            rings: 0,
        }
    }

    /// How loud the speaker of the signal `at` is in its ear, all pitches
    /// alike.
    pub fn loudness(&self, at: usize) -> f32 {
        let power: f32 = self.filters[at].iter().map(|tap| tap * tap).sum();
        power.sqrt()
    }

    /// Samples after which the left and the right ear get a sound from `to`.
    pub fn delays(&self, to: [f32; 3]) -> [f32; 2] {
        let [right, up, back] = to;
        [[right, up, back], [-right, up, back]].map(|to| delay(&self.delays, to))
    }

    /// Add what the ears hear of the speakers of `wave` to its `ears`.
    pub fn play(&mut self, wave: &mut Wave) {
        let plays = wave.around_fed();
        for at in 0..SIGNALS {
            let bit = 1 << at;
            if (plays | self.rings) & bit == 0 {
                continue;
            }
            let mut samples = [0.0; TAPS + BLOCK];
            samples[..TAPS].copy_from_slice(&self.past[at]);
            if plays & bit != 0 {
                samples[TAPS..].copy_from_slice(wave.around(at));
            }
            self.past[at].copy_from_slice(&samples[BLOCK..]);
            filter(&samples, &self.filters[at], &mut wave.ears[at / SPEAKERS]);
        }
        self.rings = plays;
    }
}

/// Add `samples` (after the [`TAPS`] before them) through a filter to `out`.
fn filter(samples: &[f32; TAPS + BLOCK], taps: &[f32; TAPS], out: &mut [f32; BLOCK]) {
    // Several taps at a time, so that the sums stay in the processor.
    const AT_ONCE: usize = 8;
    let (groups, _) = taps.as_chunks::<AT_ONCE>();
    for (group, taps) in groups.iter().enumerate() {
        let from: [&[f32]; AT_ONCE] =
            std::array::from_fn(|i| &samples[TAPS - group * AT_ONCE - i..][..BLOCK]);
        for (i, out) in out.iter_mut().enumerate() {
            let mut sum = 0.0;
            for (from, tap) in from.iter().zip(taps) {
                sum += from[i] * tap;
            }
            *out += sum;
        }
    }
}
const _: () = assert!(TAPS.is_multiple_of(8));

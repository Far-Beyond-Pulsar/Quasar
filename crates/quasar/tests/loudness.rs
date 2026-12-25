//! On headphones, a wide sound and an ambisonic one are as loud as a sound at
//! one place, at low pitches and at high ones.

use std::f32::consts::TAU;
use std::sync::Arc;

use quasar_audio::{
    BLOCK, Clip, Mixer, MixerHandle, Placed, RATE, Sound, Stage, Start, Voice, VoiceControl,
};
use quasar_dsp::ambisonics::{channels, encode_direction};

/// Decibels a wide or ambisonic sound may be off a point source.
const CLOSE: f32 = 1.7;

/// Blocks a measurement takes, and the length of what is played: each of
/// [`TONES`] has a whole number of periods in it.
const BLOCKS: usize = 48;
const FRAMES: usize = BLOCKS * BLOCK;
const TONES: [f32; 7] = [250.0, 750.0, 1_000.0, 2_000.0, 4_000.0, 8_000.0, 12_000.0];

#[derive(Clone, Copy, Debug)]
enum Kind {
    /// A sound at a direction, widened by so much.
    Spread(f32),
    /// A plane wave from the direction, as AmbiX of an order.
    Ambisonic(usize),
}

const POINT: Kind = Kind::Spread(0.0);
const WIDE: [Kind; 5] = [
    Kind::Spread(0.5),
    Kind::Spread(1.0),
    Kind::Ambisonic(1),
    Kind::Ambisonic(3),
    Kind::Ambisonic(7),
];

fn noise() -> Vec<f32> {
    let mut dice = 1u32;
    (0..FRAMES)
        .map(|_| {
            dice ^= dice << 13;
            dice ^= dice >> 17;
            dice ^= dice << 5;
            (dice as f32 / u32::MAX as f32 * 2.0 - 1.0) * 0.1
        })
        .collect()
}

/// All of [`TONES`] at once.
fn tones() -> Vec<f32> {
    (0..FRAMES)
        .map(|i| {
            let one = |hertz: &f32| (i as f32 * hertz * TAU / RATE as f32).sin() * 0.05;
            TONES.iter().map(one).sum()
        })
        .collect()
}

/// A mixer for headphones that one sound after another is heard on.
struct Ears {
    mixer: Mixer,
    handle: MixerHandle,
}

impl Ears {
    fn new() -> Self {
        let (mut mixer, handle) = Mixer::new(8);
        handle.set_stage(Stage::Headphones);
        for _ in 0..8 {
            mixer.block();
        }
        Self { mixer, handle }
    }

    /// What the left and the right ear get of `wave`, once it has settled.
    fn hear(&mut self, wave: &[f32], to: [f32; 3], kind: Kind) -> [Vec<f32>; 2] {
        let start = Start {
            looping: true,
            ..Start::default()
        };
        let (control, voice) = match kind {
            Kind::Spread(spread) => {
                let control = VoiceControl::new(Placed { level: 1.0, to }, 1.0, 1.0);
                control.set_spread(spread);
                let sound = Sound::Clip(Arc::new(Clip::new(&[wave])));
                (Arc::clone(&control), Voice::new(control, sound, start))
            }
            Kind::Ambisonic(order) => {
                let mut gains = vec![0.0; channels(order)];
                encode_direction(order, to, &mut gains);
                let signals: Vec<Vec<f32>> = gains
                    .iter()
                    .map(|gain| wave.iter().map(|s| s * gain).collect())
                    .collect();
                let signals: Vec<&[f32]> = signals.iter().map(Vec::as_slice).collect();
                let control = VoiceControl::new(Placed::centred(1.0), 1.0, 1.0);
                let sound = Sound::Clip(Arc::new(Clip::new(&signals)));
                let voice = Voice::ambisonic(Arc::clone(&control), sound, start);
                (control, voice.expect("a whole order"))
            }
        };
        assert!(self.handle.play(voice));
        for _ in 0..8 {
            self.mixer.block();
        }
        let mut heard = [Vec::new(), Vec::new()];
        for _ in 0..BLOCKS {
            for (heard, ear) in heard.iter_mut().zip(self.mixer.block()) {
                heard.extend(ear);
            }
        }
        // Gone before the next one.
        control.stop(0.0);
        for _ in 0..8 {
            self.mixer.block();
        }
        self.handle.sweep();
        heard
    }
}

/// The power of both ears together.
fn power(heard: &[Vec<f32>; 2]) -> f32 {
    heard.iter().flatten().map(|s| s * s).sum()
}

/// The power of both ears together at `hertz`.
fn power_at(heard: &[Vec<f32>; 2], hertz: f32) -> f32 {
    heard
        .iter()
        .map(|ear| {
            let (mut a, mut b) = (0.0, 0.0);
            for (i, sample) in ear.iter().enumerate() {
                let turn = (i as f32 * hertz % RATE as f32) * TAU / RATE as f32;
                a += sample * turn.cos();
                b += sample * turn.sin();
            }
            a * a + b * b
        })
        .sum()
}

fn apart(wide: f32, point: f32) -> f32 {
    10.0 * (wide / point).log10()
}

/// The six ways along the axes and the eight between them. The head colours
/// each direction its own way, by several decibels at high pitches, and a wide
/// sound cannot take after all of them: it is compared with what point sources
/// are on average over these.
fn around() -> Vec<[f32; 3]> {
    let mut to = Vec::new();
    for axis in 0..3 {
        for side in [-1.0, 1.0] {
            let mut one = [0.0; 3];
            one[axis] = side;
            to.push(one);
        }
    }
    let side = 3.0f32.sqrt().recip();
    for corner in 0..8 {
        to.push([0, 1, 2].map(|i| if corner >> i & 1 == 0 { side } else { -side }));
    }
    to
}

#[test]
fn noise_is_as_loud_wide_as_from_one_place() {
    let (mut ears, wave) = (Ears::new(), noise());
    let mut all = |kind| -> f32 {
        around()
            .into_iter()
            .map(|to| power(&ears.hear(&wave, to, kind)))
            .sum()
    };
    let point = all(POINT);
    for kind in WIDE {
        let apart = apart(all(kind), point);
        assert!(apart.abs() < CLOSE, "{kind:?}: {apart} dB");
    }
}

/// Every one of [`TONES`], 4 kHz among them.
#[test]
fn every_pitch_is_as_loud_wide_as_from_one_place() {
    let (mut ears, wave) = (Ears::new(), tones());
    let mut all = |kind| -> [f32; TONES.len()] {
        let mut sums = [0.0; TONES.len()];
        for to in around() {
            let heard = ears.hear(&wave, to, kind);
            for (sum, hertz) in sums.iter_mut().zip(TONES) {
                *sum += power_at(&heard, hertz);
            }
        }
        sums
    };
    let point = all(POINT);
    for kind in WIDE {
        for ((wide, point), hertz) in all(kind).into_iter().zip(point).zip(TONES) {
            let apart = apart(wide, point);
            assert!(apart.abs() < CLOSE, "{kind:?} at {hertz} Hz: {apart} dB");
        }
    }
}

/// From ahead and the sides a 4 kHz tone is close to the point source in that
/// very direction too.
#[test]
fn a_4_khz_tone_ahead_and_at_the_sides_is_close_to_a_point_there() {
    let (mut ears, wave) = (Ears::new(), tones());
    for to in [[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]] {
        let point = power_at(&ears.hear(&wave, to, POINT), 4_000.0);
        for kind in WIDE {
            let apart = apart(power_at(&ears.hear(&wave, to, kind), 4_000.0), point);
            assert!(apart.abs() < CLOSE, "{kind:?} at {to:?}: {apart} dB");
        }
    }
}

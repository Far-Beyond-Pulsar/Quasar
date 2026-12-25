//! Something like a voice, and a network that treats its packets badly.
#![allow(dead_code)]

use quasar_audio::{Live, RATE};
use quasar_voice::{Clean, FRAME, Hearing, Incoming, Opens, Talker, hearing};

pub const MS: usize = RATE as usize / 1000;
/// Of a packet.
pub const FRAME_MS: usize = FRAME / MS;

/// Numbers from 0 to 1 that are the same each time.
pub struct Chance(pub u64);

impl Chance {
    pub fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// A vowel, held for `ms`: pulses of a throat through the resonances of a
/// mouth. Its pitch wanders as a voice's does.
pub fn vowel(ms: usize) -> Vec<f32> {
    let mut out = vec![0.0; ms * MS];
    let mut turn = 0.0f32;
    // Frequency and width in Hz.
    let mouth = [(700.0, 90.0), (1_200.0, 110.0), (2_600.0, 160.0)];
    let mut held = [[0.0f32; 2]; 3];
    for (at, out) in out.iter_mut().enumerate() {
        let time = at as f32 / RATE as f32;
        turn += (125.0 + 12.0 * (time * 9.0).sin()) / RATE as f32;
        let pulse = if turn >= 1.0 { 1.0 } else { 0.0 };
        turn -= pulse;
        for ((frequency, width), [last, before]) in mouth.into_iter().zip(&mut held) {
            let r = (-std::f32::consts::PI * width / RATE as f32).exp();
            let around = (std::f32::consts::TAU * frequency / RATE as f32).cos();
            let now = pulse + 2.0 * r * around * *last - r * r * *before;
            (*before, *last) = (*last, now);
            *out += now * (1.0 - r) * 0.7;
        }
    }
    out
}

/// Vowels of a fifth of a second with short pauses between: speech, to a
/// machine.
pub fn speech(ms: usize) -> Vec<f32> {
    let mut out = vowel(ms);
    for (at, sample) in out.iter_mut().enumerate() {
        let part = (at % (250 * MS)) as f32 / (250 * MS) as f32;
        *sample *= (part * std::f32::consts::PI).sin().powi(2) * 1.5;
    }
    out
}

/// Nothing is done to the sound, so that it can be compared.
pub const AS_IT_IS: Clean = Clean {
    echo: false,
    noise: false,
    loudness: false,
};

/// The packets of `sound`, and the sample each is sent at.
pub fn packets(sound: &[f32], opens: Opens) -> Vec<(usize, Vec<u8>)> {
    let mut talker = Talker::new(RATE);
    talker.set_opens(opens);
    talker.set_clean(AS_IT_IS);
    let mut sent = Vec::new();
    for (at, piece) in sound.chunks(FRAME / 2).enumerate() {
        talker.say(piece, |packet| {
            sent.push(((at + 1) * FRAME / 2, packet.to_vec()));
        });
    }
    sent
}

/// The blocks a mixer asks for.
pub const BLOCK: usize = quasar_audio::BLOCK;

/// Play `packets`, each arriving at its sample, for `ms`; `each` looks at
/// every block with the time it began.
pub fn play(
    mut packets: Vec<(usize, Vec<u8>)>,
    ms: usize,
    mut each: impl FnMut(usize, &Incoming, &[f32]),
) -> Vec<f32> {
    packets.sort_by_key(|(at, _)| *at);
    let (mut incoming, mut heard): (Incoming, Hearing) = hearing();
    let mut packets = packets.into_iter().peekable();
    let mut out = vec![0.0; ms * MS / BLOCK * BLOCK];
    for (at, block) in out.chunks_mut(BLOCK).enumerate() {
        let now = at * BLOCK;
        while let Some((_, packet)) = packets.next_if(|(at, _)| *at <= now) {
            assert!(incoming.push(&packet));
        }
        heard.fill(block);
        each(now, &incoming, block);
    }
    out
}

pub fn loudness(sound: &[f32]) -> f32 {
    let square: f32 = sound.iter().map(|sample| sample * sample).sum();
    (square / sound.len().max(1) as f32).sqrt()
}

/// How loud the quietest 15 ms of a held vowel are, next to all of it.
pub fn deepest_hole(sound: &[f32]) -> f32 {
    let least = sound
        .as_chunks::<{ 15 * MS }>()
        .0
        .iter()
        .map(|piece| loudness(piece));
    least.fold(f32::MAX, f32::min) / loudness(sound)
}

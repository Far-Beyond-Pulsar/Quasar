//! The room the listener is in, as every sound with a place is heard in it:
//! one reverberation for all of them, each sending as much into it as it
//! fills the room.

use std::sync::atomic::{AtomicU32, Ordering};

use quasar_core::bands::Band8;
use quasar_dsp::AudioBuffer;
use quasar_dsp::late_reverb::FdnReverbNode;

use crate::stage::{PAST, Stand};
use crate::voice::{load, store};
use crate::wave::Wave;
use crate::{BLOCK, RATE};

/// Decays shorter and longer than any room's are taken as these, in seconds.
const DECAY: std::ops::RangeInclusive<f32> = 0.1..=12.0;

/// How long sound stays in the room, set by the game.
#[derive(Debug)]
pub(crate) struct RoomControl {
    decay: [AtomicU32; 3],
}

impl Default for RoomControl {
    fn default() -> Self {
        Self {
            decay: [0.6f32, 0.5, 0.3].map(|seconds| AtomicU32::new(seconds.to_bits())),
        }
    }
}

impl RoomControl {
    /// Seconds until a sound has died away by 60 dB, for low, middle and high
    /// pitches.
    pub fn set_decay(&self, seconds: [f32; 3]) {
        for (decay, seconds) in self.decay.iter().zip(seconds) {
            store(decay, seconds);
        }
    }

    fn decay(&self) -> [f32; 3] {
        [0, 1, 2].map(|band| {
            let seconds = load(&self.decay[band]);
            let known = if seconds.is_nan() { 0.5 } else { seconds };
            known.clamp(*DECAY.start(), *DECAY.end())
        })
    }
}

/// The reverberation at work.
pub(crate) struct Room {
    reverb: FdnReverbNode,
    out: AudioBuffer,
    /// The end of each of its signals' last block, for the ears that get it
    /// later.
    past: [[f32; PAST]; Stand::MOST_ECHOES],
    /// What sounds sent into it in this block.
    pub sent: [f32; BLOCK],
    /// Whether any did.
    pub fed: bool,
    decay: [f32; 3],
    /// Blocks it still rings for.
    tail: u32,
}

impl Room {
    pub fn new() -> Self {
        let mut reverb = FdnReverbNode::new(RATE as f32);
        reverb.set_wet(1.0);
        Self {
            reverb,
            out: AudioBuffer::new(Stand::MOST_ECHOES as u16, BLOCK as u16),
            past: [[0.0; PAST]; Stand::MOST_ECHOES],
            sent: [0.0; BLOCK],
            fed: false,
            decay: [0.0; 3],
            tail: 0,
        }
    }

    /// The next block of it, added to `into` from all around, as `stand` has
    /// it. Whether there was any.
    pub fn play(&mut self, control: &RoomControl, stand: &Stand, into: &mut Wave) -> bool {
        let decay = control.decay();
        if std::mem::take(&mut self.fed) {
            // Until it is 80 dB down.
            let longest = decay
                .iter()
                .fold(0.0f32, |most, seconds| most.max(*seconds));
            self.tail = (longest * 1.4 * RATE as f32 / BLOCK as f32) as u32 + 1;
        } else if self.tail > 0 {
            self.tail -= 1;
        } else {
            return false;
        }
        if decay != self.decay {
            self.decay = decay;
            let [low, middle, high] = decay;
            let bands = [low, low, low, middle, middle, middle, high, high];
            self.reverb.set_t60(&Band8::new(bands));
        }
        let signals = stand.echoes();
        self.reverb.process_bus(&self.sent, &mut self.out, signals);
        self.sent = [0.0; BLOCK];
        for (at, past) in self.past.iter_mut().enumerate().take(signals) {
            let mut samples = [0.0; PAST + BLOCK];
            samples[..PAST].copy_from_slice(past);
            samples[PAST..].copy_from_slice(self.out.channel(at as u16));
            past.copy_from_slice(&samples[BLOCK..]);
            stand.add_echo(at, &samples, into);
        }
        true
    }
}

/// What is between a sound and the listener, set by the game.
#[derive(Debug)]
pub(crate) struct AirControl {
    middle: AtomicU32,
    high: AtomicU32,
    room: AtomicU32,
}

impl Default for AirControl {
    fn default() -> Self {
        Self {
            middle: AtomicU32::new(1.0f32.to_bits()),
            high: AtomicU32::new(1.0f32.to_bits()),
            room: AtomicU32::new(0),
        }
    }
}

/// What is between a sound and the listener: how much duller it is, and how
/// much of it fills the room.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Air {
    /// The level around 1 kHz against that around 250 Hz, up to 1.
    pub middle: f32,
    /// The level around 4 kHz against that around 1 kHz, up to 1.
    pub high: f32,
    /// How loud it is in the room's reverberation: linear amplitude.
    pub room: f32,
}

impl Air {
    /// Nothing in between, and no room.
    pub const CLEAR: Self = Self {
        middle: 1.0,
        high: 1.0,
        room: 0.0,
    };
}

impl AirControl {
    pub fn set(&self, air: Air) {
        store(&self.middle, air.middle);
        store(&self.high, air.high);
        store(&self.room, air.room);
    }

    pub fn get(&self) -> Air {
        let known = |bits: &AtomicU32, other: f32| {
            let value = f32::from_bits(bits.load(Ordering::Relaxed));
            if value.is_finite() {
                value.max(0.0)
            } else {
                other
            }
        };
        Air {
            middle: known(&self.middle, 1.0).min(1.0),
            high: known(&self.high, 1.0).min(1.0),
            room: known(&self.room, 0.0),
        }
    }
}

/// Between the middles of the bands [`Air`] speaks of.
const SHELVES: [f32; 2] = [500.0, 2_000.0];

/// Makes a sound duller: two shelves, one above the other.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Muffle {
    low: [f32; 2],
}

impl Muffle {
    /// `samples` as heard through what `from` to `to` say.
    pub fn play(&mut self, samples: &mut [f32; BLOCK], from: Air, to: Air) {
        if [from.middle, from.high, to.middle, to.high] == [1.0; 4] {
            // It follows the sound, to go on from when it is needed.
            self.low = [samples[BLOCK - 1]; 2];
            return;
        }
        // Written so that each sample waits for as little of the one before
        // it as can be: that is all of what this costs.
        let stay = SHELVES.map(|hertz| (-std::f32::consts::TAU * hertz / RATE as f32).exp());
        let follow = stay.map(|stay| 1.0 - stay);
        let step = [to.middle - from.middle, to.high - from.high].map(|all| all / BLOCK as f32);
        let mut keep = [from.middle, from.high];
        let mut low = self.low;
        for sample in samples {
            low[0] = stay[0] * low[0] + follow[0] * *sample;
            let first = low[0] + keep[0] * (*sample - low[0]);
            low[1] = stay[1] * low[1] + follow[1] * first;
            *sample = low[1] + keep[1] * (first - low[1]);
            keep = [keep[0] + step[0], keep[1] + step[1]];
        }
        // Never so small that a processor slows down, and nothing that a broken
        // sample made: that would stay in the filter for good.
        self.low = low.map(|low| {
            if low.is_finite() && low.abs() >= 1e-20 {
                low
            } else {
                0.0
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Stage;

    /// How loud a tone of `hertz` comes through.
    fn through(air: Air, hertz: f32) -> f32 {
        let mut muffle = Muffle::default();
        let tone = |i: usize| (i as f32 * hertz * std::f32::consts::TAU / RATE as f32).sin();
        let mut loudest = 0.0f32;
        for block in 0..40 {
            let mut wave = std::array::from_fn(|i| tone(block * BLOCK + i));
            muffle.play(&mut wave, air, air);
            if block >= 20 {
                loudest = wave.iter().fold(loudest, |most, s| most.max(s.abs()));
            }
        }
        loudest
    }

    #[test]
    fn what_is_in_between_takes_the_treble() {
        let wall = Air {
            middle: 0.3,
            high: 0.3,
            room: 0.0,
        };
        assert!(through(Air::CLEAR, 6_000.0) > 0.99);
        let heard = [100.0, 1_000.0, 6_000.0].map(|hertz| through(wall, hertz));
        assert!(heard[0] > 0.9, "{heard:?}");
        assert!((0.3..0.6).contains(&heard[1]), "{heard:?}");
        assert!((0.08..0.18).contains(&heard[2]), "{heard:?}");
    }

    #[test]
    fn a_broken_sample_does_not_stay_in_the_muffling() {
        let wall = Air {
            middle: 0.3,
            high: 0.3,
            room: 0.0,
        };
        let mut muffle = Muffle::default();
        let mut broken = [0.5; BLOCK];
        broken[10] = f32::NAN;
        muffle.play(&mut broken, wall, wall);
        let mut wave = [0.5; BLOCK];
        muffle.play(&mut wave, wall, wall);
        assert!(wave.iter().all(|s| s.is_finite()), "{}", wave[BLOCK - 1]);
        assert!(wave[BLOCK - 1] > 0.4, "{}", wave[BLOCK - 1]);
    }

    #[test]
    fn a_room_rings_as_long_as_it_is_told_and_then_costs_nothing() {
        let ringing = |seconds: f32| {
            let control = RoomControl::default();
            control.set_decay([seconds; 3]);
            let (mut room, stand) = (Room::new(), Stand::new(Stage::Speakers));
            room.sent[0] = 1.0;
            room.fed = true;
            let mut loud = Vec::new();
            for _ in 0..4_000 {
                let mut wave = Wave::new();
                if !room.play(&control, &stand, &mut wave) {
                    break;
                }
                loud.push(wave.ears[0].iter().map(|s| s * s).sum::<f32>());
            }
            // From its loudest, how long until it is 40 dB down.
            let most = loud.iter().fold(0.0f32, |most, s| most.max(*s));
            let last = loud.iter().rposition(|s| *s > most * 1e-4).unwrap();
            last as f32 * BLOCK as f32 / RATE as f32
        };
        let (bathroom, hall) = (ringing(0.6), ringing(3.0));
        assert!((0.3..0.55).contains(&bathroom), "{bathroom}");
        assert!((1.6..2.4).contains(&hall), "{hall}");
    }
}

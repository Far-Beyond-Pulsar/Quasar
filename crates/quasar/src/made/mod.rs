//! Sounds that are made and not recorded: things that strike each other, and
//! steps.
//!
//! A struck thing rings at the pitches it bends at, which its size, its walls
//! and its stiffness give, and each dies away as fast as its [`Matter`] lets
//! it (van den Doel and Pai, "The sounds of physical shapes", 1998). How long
//! the two touch says how bright it is: harder, lighter and faster is shorter
//! (Hertz). Loose ground is many grains that knock against each other, as many
//! as the weight on it moves (Cook, "Physically informed sonic modeling",
//! 1997).
//!
//! Making one takes some milliseconds and memory, so it is done where files
//! are read. What comes out is a [`Clip`] like that of any file. The same
//! numbers always make the same sound; another `seed` is another hit of the
//! same thing.

mod grit;
mod matter;
mod ring;

pub use matter::{Grit, Matter};

use crate::{Clip, RATE};
use grit::scatter;
use ring::{Knock, Rung};

/// Something that can be struck.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Body {
    pub matter: Matter,
    /// How long, wide and high it is, in any order, metres.
    pub size: [f32; 3],
    /// What it weighs. One that weighs less than its size of its matter is
    /// hollow, with walls as thick as that leaves.
    pub kilograms: f32,
    /// It is part of the ground or a building, which hold it: it rings
    /// shortly.
    pub held: bool,
}

impl Body {
    /// Ground or a wall of `matter`, where something meets it.
    pub fn ground(matter: Matter) -> Self {
        // As much of it as moves together.
        let size = [1.6, 0.9, matter.built];
        Self {
            matter,
            size,
            kilograms: matter.density * size.iter().product::<f32>(),
            held: true,
        }
    }
}

/// Two things that meet.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Strike {
    pub bodies: [Body; 2],
    /// Metres a second at which they came together.
    pub speed: f32,
    pub seed: u64,
}

/// A foot that is put down.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Step {
    pub ground: Matter,
    /// How hard: 0 is a sneaking foot, 0.5 a walking and 1 a running one.
    pub force: f32,
    pub seed: u64,
}

/// What is louder or softer is so by less than it really is, or a tap could
/// not be heard beside a crash.
const LESS: f32 = 0.5;
/// As loud a strike and a step, close by, come out half as loud as a sound
/// can be: 60 pascals are 1.
const LOUD_STRIKE: f32 = 60.0;
const LOUD_STEP: f32 = 6.0;
/// Seconds the longest is.
const LONGEST: f32 = 4.0;

impl Strike {
    /// The sound of it, in one channel.
    pub fn sound(&self) -> Clip {
        let mut random = Random(self.seed);
        let speed = self.speed.clamp(0.0, 60.0);
        let [one, other] = self.bodies;
        let knock = Knock::between(&one, &other, speed);
        // The second and third corner to come down, each softer.
        let mut knocks = vec![(0.0, knock)];
        let free = !(one.held && other.held);
        let mut late = 0.0;
        let mut left = 1.0;
        for _ in 0..if free { 3 } else { 0 } {
            late += random.within(0.008, 0.05) * (1.0 + speed / 6.0);
            left *= random.within(0.2, 0.6);
            knocks.push((late, knock.scaled(left)));
        }
        let mut wave = Vec::new();
        for body in &self.bodies {
            Rung::new(body, &mut random).ring(&knocks, &mut random, &mut wave);
        }
        // Both may be loose: a stone that drops on gravel, a sack of sand.
        let weight = knock.push.min(60.0) / 15.0;
        for body in &self.bodies {
            let press = [(0.0, 0.05 + 0.02 * speed.min(5.0), weight)];
            scatter(&body.matter.grit, &press, &mut random, &mut wave);
        }
        finish(wave, LOUD_STRIKE)
    }
}

impl Step {
    /// The sound of it, in one channel.
    pub fn sound(&self) -> Clip {
        let mut random = Random(self.seed ^ 0x57e9);
        let force = self.force.clamp(0.0, 1.0);
        // Running lands faster and rolls off sooner.
        let roll = 0.16 - 0.07 * force + random.within(-0.01, 0.01);
        let speed = 0.12 + 0.75 * force * random.within(0.85, 1.15);
        let shoe = Body {
            matter: Matter::SOLE,
            size: [0.28, 0.1, 0.02],
            kilograms: 0.6,
            held: true,
        };
        let ground = Body::ground(self.ground);
        let heel = Knock::between(&shoe, &ground, speed);
        let toe = Knock::between(&shoe, &ground, speed * random.within(0.3, 0.6));
        let mut wave = Vec::new();
        let knocks = [(0.0, heel), (roll, toe)];
        for body in [&ground, &shoe] {
            Rung::new(body, &mut random).ring(&knocks, &mut random, &mut wave);
        }
        let hard = 0.15 + 0.85 * force;
        let press = [
            (0.0, 0.09, hard * random.within(0.8, 1.2)),
            // The weight rolls over the foot.
            (0.3 * roll, 1.1 * roll, hard * random.within(0.3, 0.6)),
            (roll, 0.14, hard * random.within(0.4, 0.8)),
        ];
        scatter(&self.ground.grit, &press, &mut random, &mut wave);
        finish(wave, LOUD_STEP)
    }
}

/// `wave` as loud as it is to be against `loud`, ended without a click.
fn finish(mut wave: Vec<f32>, loud: f32) -> Clip {
    let peak = wave.iter().fold(0.0f32, |most, s| most.max(s.abs()));
    let level = (peak / loud).powf(LESS);
    let level = level / (1.0 + level);
    let scale = if peak > 0.0 { level / peak } else { 0.0 };
    let last = wave
        .iter()
        .rposition(|s| s.abs() > peak * 1.0e-3)
        .map_or(0, |last| last + 1);
    let fade = (RATE as usize / 100).min(last);
    wave.truncate(last);
    for (at, sample) in wave.iter_mut().enumerate() {
        let left = (last - at) as f32 / fade.max(1) as f32;
        *sample *= scale * left.min(1.0);
    }
    Clip::new(&[&wave])
}

/// Numbers that look random and are the same each time (SplitMix64).
struct Random(u64);

impl Random {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut bits = self.0;
        bits = (bits ^ (bits >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        bits = (bits ^ (bits >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        bits ^= bits >> 31;
        (bits >> 40) as f32 / (1u64 << 24) as f32
    }

    fn within(&mut self, low: f32, high: f32) -> f32 {
        low + (high - low) * self.next()
    }

    /// As [`within`](Self::within), each octave as likely.
    fn octaves(&mut self, low: f32, high: f32) -> f32 {
        low * (high / low).powf(self.next())
    }
}

//! What rings when something is struck.

use std::f32::consts::{PI, TAU};

use super::{Body, LONGEST, Random};
use crate::RATE;

/// The pitches of one thing, at most.
const MOST: usize = 64;
/// Those are added up so many at a time.
const LANES: usize = 8;
/// What is lower is felt and not heard, and what is higher is gone at once.
const HEARD: [f32; 2] = [45.0, 15_000.0];
/// How round the corner of a thing is, metres.
const CORNER: f32 = 0.006;
/// As much of a thin wall gives way to a knock, metres across.
const DENT: f32 = 0.12;
/// Pascals, or as much of them as 1 is: what loud things are at a few metres.
const PASCALS: f32 = 60.0;
/// Added to what dies away: numbers so small that processors are slow at them
/// are never reached.
const TINY: f32 = 1.0e-20;
/// How loud a knock is against the ringing.
const KNOCK: f32 = 0.2;
/// The air: how heavy it is times how fast sound is in it, and that.
const AIR: f32 = 415.0;
const SOUND: f32 = 343.0;

/// Two things that push each other apart.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Knock {
    /// Newton-seconds.
    pub push: f32,
    /// Seconds they touch.
    pub touch: f32,
}

impl Knock {
    pub fn between(one: &Body, other: &Body, speed: f32) -> Self {
        // What is part of the ground does not give way.
        let light = |body: &Body, other: &Body| {
            if body.held && !other.held {
                0.0
            } else {
                1.0 / body.kilograms.max(0.001)
            }
        };
        let kilograms = 1.0 / (light(one, other) + light(other, one)).max(1.0e-6);
        // Where they touch it is not all of a hollow one that has to stop, and
        // of a whole one it is a corner.
        let there = |body: &Body| match Form::of(body) {
            Form {
                thick,
                is_hollow: true,
                ..
            } => body.matter.density * thick * DENT * DENT,
            Form { kilograms, .. } => 0.3 * kilograms,
        };
        let stopped = 1.0 / (1.0 / there(one) + 1.0 / there(other)).max(1.0e-6);
        // Hertz: a round corner on something flat.
        let give = 1.0 / one.matter.stiffness + 1.0 / other.matter.stiffness;
        let speed = speed.max(0.01);
        let touch = 2.87 * (stopped.powi(2) * give * give / (CORNER * speed)).powf(0.2);
        Self {
            // It comes back a little.
            push: 1.3 * kilograms * speed,
            touch: touch.clamp(4.0e-5, 0.012),
        }
    }

    pub fn scaled(self, by: f32) -> Self {
        Self {
            push: self.push * by,
            touch: self.touch * by.powf(-0.2),
        }
    }
}

/// How a thing is built.
struct Form {
    /// The longest side first.
    size: [f32; 3],
    kilograms: f32,
    /// How thick what bends is.
    thick: f32,
    is_hollow: bool,
}

impl Form {
    fn of(body: &Body) -> Self {
        let mut size = body.size.map(|side| side.abs().clamp(0.005, 50.0));
        size.sort_unstable_by(|a, b| b.total_cmp(a));
        let [long, wide, high] = size;
        let skin = 2.0 * (long * wide + long * high + wide * high);
        let kilograms = body.kilograms.clamp(0.001, 1.0e6);
        let density = body.matter.density;
        let is_hollow = kilograms < 0.5 * density * long * wide * high;
        let walls = (kilograms / (density * skin)).max(0.0004);
        Self {
            size,
            kilograms,
            thick: if is_hollow { walls } else { high },
            is_hollow,
        }
    }
}

#[derive(Clone, Copy)]
struct Pitch {
    hertz: f32,
    /// How often it bends along both sides of its face.
    bends: [f32; 2],
    /// Its share of the loudness.
    level: f32,
    /// How fast it dies away: its natural logarithm per second.
    decay: f32,
}

/// A thing, as it rings.
pub(super) struct Rung {
    pitches: Vec<Pitch>,
    /// How rough it is: that much of a push is noise.
    rough: f32,
    kilograms: f32,
    /// Square metres of it that move the air.
    area: f32,
}

impl Rung {
    pub fn new(body: &Body, random: &mut Random) -> Self {
        let matter = &body.matter;
        let Form {
            size: [long, wide, high],
            kilograms,
            thick,
            is_hollow,
        } = Form::of(body);
        // A box has three pairs of faces, of which two differ enough.
        let faces: &[[f32; 2]] = if is_hollow {
            &[[long, wide], [long, high]]
        } else {
            &[[long, wide]]
        };
        let along = matter.speed();
        // Lower than this its waves are shorter than those in the air, and
        // most of what one part pushes the next one pulls.
        let loud_from = SOUND * SOUND / (1.8 * along * thick);
        let mut pitches = Vec::new();
        for &[long, wide] in faces {
            // Its edges are held by the other faces.
            let edges = if is_hollow {
                0.04 * along / (PI * wide)
            } else {
                0.0
            };
            for (across, bends) in (0..40).flat_map(|m| (0..40).map(move |n| (m, n))) {
                if across + bends == 0 || (across, bends) == (0, 1) && wide * 4.0 < long {
                    continue;
                }
                let turns = |count: i32| if count == 0 { 0.0 } else { count as f32 + 0.5 };
                let wave = (turns(across) / long).powi(2) + (turns(bends) / wide).powi(2);
                let bent = PI / 48.0f32.sqrt() * along * thick * wave;
                // A thick one shears before it bends.
                let sheared = 0.3 * along * wave.sqrt();
                let bent = bent / (1.0 + (bent / sheared).powi(2)).sqrt();
                let hertz = bent.hypot(edges) * random.within(0.985, 1.015);
                if !(HEARD[0]..HEARD[1]).contains(&hertz) {
                    continue;
                }
                // A small one moves little air at a low pitch.
                let round = TAU * hertz / SOUND * (long * wide / PI).sqrt();
                let mut decay = PI * hertz * matter.loss + 3.0;
                if body.held {
                    decay = decay * 1.5 + 25.0;
                }
                // Some push the air while others pull.
                let way = if random.next() < 0.5 { -1.0 } else { 1.0 };
                pitches.push(Pitch {
                    hertz,
                    bends: [across as f32, bends as f32],
                    level: way * round / round.hypot(1.0) * (hertz / loud_from).min(1.0).sqrt(),
                    decay,
                });
            }
        }
        pitches.sort_unstable_by(|a, b| a.hertz.total_cmp(&b.hertz));
        // Of too many, the lowest and some of the others, louder for it.
        let low = MOST / 2;
        if pitches.len() > MOST {
            let rest = pitches.split_off(low);
            let step = rest.len() as f32 / (MOST - low) as f32;
            let louder = step.sqrt();
            pitches.extend((0..MOST - low).map(|n| {
                let at = ((n as f32 + random.next()) * step) as usize;
                let pitch = rest[at.min(rest.len() - 1)];
                Pitch {
                    level: pitch.level * louder,
                    ..pitch
                }
            }));
        }
        Self {
            pitches,
            rough: if matter.loss > 0.008 { 0.35 } else { 0.08 },
            kilograms,
            area: long * wide,
        }
    }

    /// Add how it sounds, struck by `knocks`, each so many seconds from the
    /// start.
    pub fn ring(&self, knocks: &[(f32, Knock)], random: &mut Random, out: &mut Vec<f32>) {
        let rate = RATE as f32;
        // How loud a metre a second of its skin is.
        let loud = AIR / PASCALS * (self.area / TAU).sqrt().min(1.0);
        let end = |pitch: &Pitch| 7.0 / pitch.decay;
        let last = knocks.iter().fold(0.0f32, |last, (at, _)| last.max(*at));
        let rung = self.pitches.iter().map(end).fold(0.05, f32::max);
        let frames = ((last + rung).min(LONGEST) * rate) as usize;
        if out.len() < frames {
            out.resize(frames, 0.0);
        }
        // Each push as samples, with how much each pitch takes of it.
        let pushes: Vec<_> = knocks
            .iter()
            .map(|(at, knock)| {
                let speed = knock.push / self.kilograms * loud;
                let count = ((knock.touch * rate) as usize).max(1);
                let mut push: Vec<f32> = (0..count)
                    .map(|n| {
                        let half = (PI * (n as f32 + 0.5) / count as f32).sin();
                        half * (1.0 + self.rough * random.within(-1.0, 1.0))
                    })
                    .collect();
                let sum: f32 = push.iter().sum();
                push.iter_mut().for_each(|s| *s *= speed / sum);
                // Things land on their edges more than on their faces.
                let edge = |v: f32| v * v * 0.5;
                let place = [edge(random.next()), edge(random.next())];
                let takes = self.pitches.iter().map(|pitch| {
                    let along = |side: usize| (PI * pitch.bends[side] * place[side]).cos();
                    pitch.level * along(0) * along(1)
                });
                ((at * rate) as usize, push, takes.collect::<Vec<f32>>())
            })
            .collect();
        for (at, knock) in knocks {
            let speed = knock.push / self.kilograms * loud;
            let count = ((knock.touch * rate) as usize).max(8);
            self.knock((at * rate) as usize, speed, count, out);
        }
        for (nth, lane) in self.pitches.chunks(LANES).enumerate() {
            let mut turn = [[0.0f32; LANES]; 2];
            let mut quiet = 0.0f32;
            for (n, pitch) in lane.iter().enumerate() {
                let angle = TAU * pitch.hertz / rate;
                let left = (-pitch.decay / rate).exp();
                turn[0][n] = left * angle.cos();
                turn[1][n] = left * angle.sin();
                quiet = quiet.max(end(pitch));
            }
            let mut state = [[0.0f32; LANES]; 2];
            let end = out.len().min(((last + quiet) * rate) as usize);
            for (frame, out) in out[..end].iter_mut().enumerate() {
                let [re, im] = state;
                for n in 0..LANES {
                    state[0][n] = re[n] * turn[0][n] - im[n] * turn[1][n] + TINY;
                    state[1][n] = re[n] * turn[1][n] + im[n] * turn[0][n];
                }
                for (at, push, takes) in &pushes {
                    if let Some(push) = frame.checked_sub(*at).and_then(|n| push.get(n)) {
                        let takes = &takes[nth * LANES..];
                        for (state, take) in state[0].iter_mut().zip(takes) {
                            *state += push * take;
                        }
                    }
                }
                *out += state[1].iter().sum::<f32>();
            }
        }
    }

    /// The knock itself: all of the thing that starts and stops, which is all
    /// that is heard of one that does not ring. `speed` is how much, and it
    /// takes `count` samples.
    fn knock(&self, at: usize, speed: f32, count: usize, out: &mut Vec<f32>) {
        // A small one has no air to push at a pitch as low as this is long.
        let hertz = RATE as f32 / count as f32;
        let round = TAU * hertz / SOUND * (self.area / PI).sqrt();
        let level = KNOCK * speed * round / round.hypot(1.0);
        out.resize(out.len().max(at + count), 0.0);
        for (n, out) in out[at..at + count].iter_mut().enumerate() {
            *out += level * (TAU * n as f32 / count as f32).sin();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::Matter;
    use super::*;

    /// A steel bar lying free: its lowest pitches by Euler and Bernoulli.
    #[test]
    fn a_bar_rings_at_the_pitches_of_a_bar() {
        let size = [1.0, 0.04, 0.01];
        let bar = Body {
            matter: Matter::METAL,
            size,
            kilograms: Matter::METAL.density * size.iter().product::<f32>(),
            held: false,
        };
        let rung = Rung::new(&bar, &mut Random(1));
        let along = (2.0e11f32 / 7800.0).sqrt();
        for (nth, turns) in [4.730f32, 7.853, 10.996, 14.137].into_iter().enumerate() {
            let want = turns.powi(2) / TAU * along * 0.01 / 12.0f32.sqrt();
            let hertz = rung.pitches[nth].hertz;
            assert!((hertz / want - 1.0).abs() < 0.03, "{nth}: {hertz}, {want}");
        }
    }
}

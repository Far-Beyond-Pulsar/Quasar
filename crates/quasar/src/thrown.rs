//! What walls throw back of the sounds that matter most: each a moment after
//! the sound itself, duller, and from its own direction. That is how one hears
//! that a wall is close, and on which side. All the rest a place does to a
//! sound is the [`room`](crate::room)'s.
//!
//! The game says what is thrown back ([`Thrown`]); this keeps what each sound
//! was lately, and plays it again from there.

use std::array;
use std::sync::atomic::AtomicU32;

use crate::desk::Desk;
use crate::room::{Air, Muffle};
use crate::stage::{Aim, Placed, Spot, Stand, Trail};
use crate::voice::{approach, load, per_block, store};
use crate::wave::{Wave, ramp};
use crate::{BLOCK, RATE};

/// The most walls that throw a sound back.
pub const MOST_THROWN: usize = 7;
/// The most sounds whose walls are heard at once. The game chooses them; one
/// more is heard without.
pub const MOST_WITH_WALLS: usize = 16;
/// Seconds after a sound that walls throw it back at most.
pub const LATEST: f32 = 0.12;

/// Samples a sound is remembered for: the latest, and a block.
const BACK: usize = 8192;
const _: () = assert!(LATEST * RATE as f32 + (2 * BLOCK) as f32 <= BACK as f32);

/// Samples the way of what is thrown back gets longer or shorter in a block,
/// as the listener or the sound moves: 16 m a second.
const GLIDE: f32 = 12.0;
/// More than these at once are another wall: the one goes and the other comes.
const LEAP: f32 = 400.0;

/// A sound as a wall throws it back.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Thrown {
    /// How loud, as the sound's own level is, and from where.
    pub placed: Placed,
    /// Seconds after the sound itself.
    pub late: f32,
    /// How much duller. It fills no room of its own.
    pub air: Air,
}

impl Thrown {
    /// No wall.
    pub const NOTHING: Self = Self {
        placed: Placed {
            level: 0.0,
            to: [0.0; 3],
        },
        late: 0.0,
        air: Air::CLEAR,
    };
}

/// What the game says is thrown back of a sound.
#[derive(Debug, Default)]
pub(crate) struct ThrownControl {
    /// Of each: its level, where it comes from, how late and how dull.
    walls: [[AtomicU32; 7]; MOST_THROWN],
}

impl ThrownControl {
    pub fn set(&self, at: usize, thrown: Thrown) {
        let Thrown { placed, late, air } = thrown;
        let [right, up, back] = placed.to;
        let values = [placed.level, right, up, back, late, air.middle, air.high];
        for (bits, value) in self.walls[at].iter().zip(values) {
            store(bits, value);
        }
    }

    pub fn get(&self, at: usize) -> Thrown {
        let known = |i: usize| Some(load(&self.walls[at][i])).filter(|value| value.is_finite());
        let share = |i: usize| known(i).unwrap_or(1.0).clamp(0.0, 1.0);
        Thrown {
            placed: Placed {
                level: known(0).unwrap_or(0.0).max(0.0),
                to: [1, 2, 3].map(|i| known(i).unwrap_or(0.0)),
            },
            late: known(4).unwrap_or(0.0).clamp(0.0, LATEST),
            air: Air {
                middle: share(5),
                high: share(6),
                room: 0.0,
            },
        }
    }

    /// Whether there is any wall.
    pub fn is_any(&self) -> bool {
        self.walls.iter().any(|wall| load(&wall[0]) > 0.0)
    }
}

/// One wall's.
#[derive(Default)]
struct Ray {
    wanted: Option<Thrown>,
    level: f32,
    /// Samples after the sound. A whole number while nothing moves.
    late: f32,
    to: [f32; 3],
    spot: Spot,
    air: Option<Air>,
    muffle: Muffle,
    trail: Trail,
}

/// What one sound was lately, and its walls.
struct Recent {
    /// Whose it is, by its voice and bus. `None` for one that is free.
    of: Option<(usize, u32)>,
    /// The newest block starts at `at`.
    samples: Box<[f32; BACK]>,
    at: usize,
    rays: [Ray; MOST_THROWN],
    /// Its voice played in this block.
    fed: bool,
    /// Blocks since the last that did.
    silent: usize,
}

impl Default for Recent {
    fn default() -> Self {
        Self {
            of: None,
            samples: Box::new([0.0; BACK]),
            at: 0,
            rays: array::from_fn(|_| Ray::default()),
            fed: false,
            silent: 0,
        }
    }
}

/// The walls of all sounds that have any.
pub(crate) struct Walls {
    sounds: [Recent; MOST_WITH_WALLS],
    spare: [[f32; BLOCK]; 3],
}

impl Walls {
    pub fn new() -> Self {
        Self {
            sounds: array::from_fn(|_| Recent::default()),
            spare: [[0.0; BLOCK]; 3],
        }
    }

    /// Take the next `block` of the voice and bus `of`, which goes from one
    /// loudness to another, to be thrown back as `control` says. One that
    /// `begins` was silent before.
    pub fn hear(
        &mut self,
        of: (usize, u32),
        control: &ThrownControl,
        block: &[f32; BLOCK],
        (from, to): (f32, f32),
        begins: bool,
    ) {
        let known = self.sounds.iter().position(|sound| sound.of == Some(of));
        let sound = match known {
            Some(at) => &mut self.sounds[at],
            None if control.is_any() => {
                let Some(free) = self.sounds.iter_mut().find(|sound| sound.of.is_none()) else {
                    return;
                };
                free.take(of);
                free
            }
            None => return,
        };
        // One that is taken up in its middle fades in.
        let from = if known.is_some() || begins { from } else { 0.0 };
        let newest = &mut sound.samples[sound.at..][..BLOCK];
        newest.copy_from_slice(block);
        ramp(newest, from, to);
        for (at, ray) in sound.rays.iter_mut().enumerate() {
            ray.wanted = Some(control.get(at));
        }
        sound.fed = true;
    }

    /// Where all of it is on `stand`, which took another's place.
    pub fn stand_on(&mut self, stand: &Stand) {
        for ray in self.sounds.iter_mut().flat_map(|sound| &mut sound.rays) {
            ray.spot = stand.spot(ray.to, 0.0);
        }
    }

    /// The next block of it, each sound's into its own bus.
    pub fn play(&mut self, desk: &mut Desk, stand: &Stand) {
        for sound in &mut self.sounds {
            let Some((_, bus)) = sound.of else { continue };
            let place = desk.place(bus);
            if desk.goes(place) {
                let spare = &mut self.spare;
                desk.feed(place, |wave| ((), sound.play(wave, stand, spare)));
            }
        }
    }
}

impl Recent {
    fn take(&mut self, of: (usize, u32)) {
        self.of = Some(of);
        self.samples.fill(0.0);
        self.silent = 0;
        for ray in &mut self.rays {
            // Not a new one: that would take memory.
            (ray.wanted, ray.air) = (None, None);
            ray.level = 0.0;
            ray.muffle = Muffle::default();
        }
    }

    /// Whether anything of it was heard.
    fn play(&mut self, wave: &mut Wave, stand: &Stand, spare: &mut [[f32; BLOCK]; 3]) -> bool {
        if std::mem::take(&mut self.fed) {
            self.silent = 0;
        } else {
            self.samples[self.at..][..BLOCK].fill(0.0);
            self.silent += 1;
        }
        let mut heard = false;
        for ray in &mut self.rays {
            heard |= ray.play(&self.samples, self.at, wave, stand, spare);
        }
        self.at = (self.at + BLOCK) % BACK;
        if !heard || self.silent > BACK / BLOCK {
            self.of = None;
        }
        heard
    }
}

impl Ray {
    fn play(
        &mut self,
        samples: &[f32; BACK],
        at: usize,
        wave: &mut Wave,
        stand: &Stand,
        [block, delayed @ ..]: &mut [[f32; BLOCK]; 3],
    ) -> bool {
        let Some(wanted) = self.wanted else {
            return false;
        };
        // One at least: between two samples, the next one counts too.
        let late = (wanted.late * RATE as f32).round().max(1.0);
        if self.level <= 0.0 {
            if wanted.placed.level <= 0.0 {
                return false;
            }
            self.late = late;
            self.to = wanted.placed.to;
            self.spot = stand.spot(self.to, 0.0);
            // What a sound was before it was heard was silent: nothing clicks.
            if self.air.is_none() {
                self.level = wanted.placed.level;
            }
            self.air = Some(wanted.air);
            // What came just before, for all that goes on from it.
            read(samples, (at + BACK - BLOCK) % BACK, (late, late), block);
            self.muffle.play(block, wanted.air, wanted.air);
            self.trail.follow(block);
        }
        let leaps = (late - self.late).abs() > LEAP;
        let (level, from_late, spot) = (self.level, self.late, self.spot);
        let air = self.air.unwrap_or(wanted.air);
        let (mut to_level, mut to_air) = (0.0, air);
        if !leaps {
            to_level = wanted.placed.level;
            self.late = approach(from_late, late, GLIDE);
            let glide = |from: f32, to: f32| approach(from, to, per_block(0.0));
            to_air.middle = glide(air.middle, wanted.air.middle);
            to_air.high = glide(air.high, wanted.air.high);
            if self.to != wanted.placed.to {
                self.to = wanted.placed.to;
                self.spot = stand.spot(self.to, 0.0);
            }
        }
        self.level = approach(level, to_level, per_block(0.0));
        self.air = Some(to_air);
        read(samples, at, (from_late, self.late), block);
        self.muffle.play(block, air, to_air);
        let aims = [
            Aim { spot: &spot, level },
            Aim {
                spot: &self.spot,
                level: self.level,
            },
        ];
        self.trail.play(wave, stand, block, aims, delayed);
        true
    }
}

/// The block that starts at `at` as it was some samples before, going from one
/// number of them to another.
fn read(samples: &[f32; BACK], at: usize, (from, to): (f32, f32), out: &mut [f32; BLOCK]) {
    let start = at + BACK;
    if from == to && from.fract() == 0.0 {
        let start = (start - from as usize) % BACK;
        let first = BLOCK.min(BACK - start);
        out[..first].copy_from_slice(&samples[start..][..first]);
        out[first..].copy_from_slice(&samples[..BLOCK - first]);
        return;
    }
    let step = (to - from) / BLOCK as f32;
    for (i, out) in out.iter_mut().enumerate() {
        let late = from + step * i as f32;
        let whole = late as usize;
        let share = late - whole as f32;
        // A smooth curve through the four around it (Catmull and Rom).
        let [a, b, c, d] = [0, 1, 2, 3].map(|back| samples[(start + i + 1 - whole - back) % BACK]);
        let bend = [
            2.0 * b,
            c - a,
            2.0 * a - 5.0 * b + 4.0 * c - d,
            3.0 * (b - c) + d - a,
        ];
        *out = 0.5 * (bend[0] + share * (bend[1] + share * (bend[2] + share * bend[3])));
    }
}

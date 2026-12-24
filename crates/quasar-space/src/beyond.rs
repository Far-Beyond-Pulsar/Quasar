//! What is heard through an opening that leads to another place: a portal.
//!
//! A search goes out from where the opening leads to, as one does from the
//! listener ([`Search`]). It stays right while the listener walks. A sound's
//! way is then two: from the listener to the opening, and on from the other
//! end of it. What is seen through it is heard from where it is seen.

use crate::loss;
use crate::map::Map;
use crate::search::{Heard, Search, bend};
use crate::shut::Shut;

type Vector = [f64; 3];

/// Metres before an opening that a way to it ends at: free of the wall that
/// the opening is on.
const BEFORE: f64 = 0.15;

fn sub(a: Vector, b: Vector) -> Vector {
    [0, 1, 2].map(|i| a[i] - b[i])
}

fn dot(a: Vector, b: Vector) -> f64 {
    (0..3).map(|i| a[i] * b[i]).sum()
}

fn distance(a: Vector, b: Vector) -> f64 {
    dot(sub(a, b), sub(a, b)).sqrt()
}

/// One side of a passage: a rectangle to go in at.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Opening {
    pub centre: Vector,
    /// As one looks at it, right, up, and out of it towards whoever looks,
    /// each 1 long.
    pub axes: [Vector; 3],
    /// Metres from the centre to its right and upper side.
    pub half: [f64; 2],
}

/// Two openings that are one: what goes in at `entry` comes out of `exit`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Passage {
    pub entry: Opening,
    pub exit: Opening,
}

impl Opening {
    /// `place` along its axes, from its centre.
    fn seen(&self, place: Vector) -> Vector {
        self.axes.map(|axis| dot(sub(place, self.centre), axis))
    }

    fn at(&self, along: Vector) -> Vector {
        [0, 1, 2].map(|i| {
            self.centre[i]
                + (0..3)
                    .map(|axis| self.axes[axis][i] * along[axis])
                    .sum::<f64>()
        })
    }

    /// The part of all that a sound sends out that goes in here, `metres`
    /// away before it.
    fn takes(&self, metres: f64) -> f64 {
        let size = 4.0 * self.half[0] * self.half[1];
        0.5 * size / (size + std::f64::consts::TAU * metres * metres)
    }

    /// The place before it that ways to it lead to.
    pub fn front(&self) -> Vector {
        self.at([0.0, 0.0, BEFORE])
    }

    /// Where the line from `a`, before it, to `b`, behind it, goes through
    /// its plane, moved into the opening, and whether that was in it.
    fn crossed(&self, a: Vector, b: Vector) -> (Vector, bool) {
        let [a, b] = [a, b].map(|place| self.seen(place));
        if a[2] <= 0.0 || b[2] >= 0.0 {
            return (self.centre, false);
        }
        let t = a[2] / (a[2] - b[2]);
        let on = [0, 1].map(|i| a[i] + (b[i] - a[i]) * t);
        let inside = [0, 1].map(|i| on[i].clamp(-self.half[i], self.half[i]));
        (self.at([inside[0], inside[1], 0.0]), inside == on)
    }
}

impl Passage {
    /// Where what goes in at `place`, before the entry or behind it, comes out.
    fn through(&self, place: Vector) -> Vector {
        let [right, up, out] = self.entry.seen(place);
        self.exit.at([-right, up, -out])
    }

    /// Whether who was at `from` and is at `to` now went through it.
    pub fn is_way(&self, from: Vector, to: Vector) -> bool {
        distance(self.through(from), to) < 0.5 * distance(from, to)
    }

    /// What a listener heard who has now gone through it: all of it stays
    /// where it was around them.
    pub fn carried(&self, heard: &Heard) -> Heard {
        Heard {
            from: self.through(heard.from),
            ..*heard
        }
    }

    /// `direction`, as it is after going through.
    pub fn turned(&self, direction: [f32; 3]) -> [f32; 3] {
        let to = sub(
            self.through(direction.map(f64::from)),
            self.through([0.0; 3]),
        );
        to.map(|v| v as f32)
    }

    /// Where something at `place`, before the exit, is seen through the
    /// entry. `None` for what is behind the exit.
    fn seen(&self, place: Vector) -> Option<Vector> {
        let [right, up, out] = self.exit.seen(place);
        (out > 0.0).then(|| self.entry.at([-right, up, -out]))
    }
}

/// What is on the other side of a passage, as far as sound comes from there.
pub struct Beyond {
    passage: Passage,
    search: Search,
}

impl Beyond {
    /// For sounds up to `reach` metres of way from the exit.
    pub fn new(map: &Map, shut: Shut, passage: Passage, reach: f32) -> Self {
        let search = Search::new(map, shut, passage.exit.front(), reach);
        Self { passage, search }
    }

    pub fn passage(&self) -> &Passage {
        &self.passage
    }

    /// What was shut.
    pub fn shut(&self) -> &Shut {
        self.search.shut()
    }

    /// How a sound at `place` comes to `listener` through the passage. `way`
    /// is how one at the entry's [`Opening::front`] would.
    pub fn hear(&self, map: &Map, listener: Vector, way: &Heard, place: Vector) -> Heard {
        let there = self.search.hear(map, place);
        let entry = &self.passage.entry;
        let both = [0, 1, 2].map(|band| way.loss[band] + there.loss[band]);
        let seen = self.passage.seen(there.from);
        // The listener's place echoes what comes in, and the sound's own is
        // heard through the opening.
        let to_it = distance(listener, way.from) + way.before;
        let on = distance(self.passage.exit.centre, there.from) + there.before;
        let echo = (entry.takes(to_it) + self.passage.exit.takes(on)).sqrt() as f32;
        let rest = |at: Vector| {
            let on = match seen {
                Some(seen) => distance(at, seen),
                None => distance(self.passage.exit.centre, there.from),
            };
            on + there.before
        };
        if way.before > 0.0 {
            // To the entry it is a way around corners already.
            return Heard {
                from: way.from,
                before: way.before + rest(entry.front()),
                loss: both,
                echo,
            };
        }
        let (at, is_in) = entry.crossed(listener, seen.unwrap_or(entry.centre));
        if let (Some(seen), true) = (seen, is_in) {
            return Heard {
                from: seen,
                before: there.before,
                loss: both,
                echo,
            };
        }
        // Around the side of the opening.
        let beyond = seen.unwrap_or_else(|| {
            let behind = -distance(self.passage.exit.centre, there.from);
            entry.at([0.0, 0.0, behind])
        });
        let near = |place: Vector| sub(place, at).map(|v| v as f32);
        let (from, to) = (near(listener), near(beyond));
        let long = |v: [f32; 3]| v.iter().map(|v| v * v).sum::<f32>().sqrt();
        let taken = loss::around(bend(from, [0.0; 3], to), long(from), long(to), true);
        Heard {
            from: at,
            before: rest(at),
            loss: [0, 1, 2].map(|band| both[band] + taken[band]),
            echo,
        }
    }
}

//! How a place answers a sound: from how large it is, how much of it is
//! wall and how much is open.
//!
//! This is what builders of concert halls reckon with: sound dies away as
//! fast as walls and openings take it (Sabine 1900, Eyring 1930), and fills a
//! room to where as much is taken as is given.

use std::collections::HashSet;

use crate::map::{Door, Map};
use crate::shut::Shut;
use crate::stuff::Stuff;
use crate::tile::COLUMN;

/// Share the air takes each metre: only of the highest band is it much.
const AIR: [f32; 3] = [0.0003, 0.001, 0.007];
/// Under the sky this much height counts.
const SKY: f32 = 8.0;
/// Boxes of a place that are looked at. The rest of a cave is far away.
const MOST: usize = 256;
/// The share of a box's side that is open for it to be one place with what
/// is behind it. Less is a door or a window.
const ONE_PLACE: f32 = 0.5;

/// A room, a hall, a yard: what is around the listener.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Place {
    /// Cubic metres.
    pub volume: f32,
    /// Square metres of wall, floor and ceiling.
    pub walls: f32,
    /// Square metres of doorway, window and sky.
    pub open: f32,
    /// The share of its floor under the sky.
    pub sky: f32,
    /// Square metres of its walls that take all of a sound for what they take
    /// together ([`Stuff::taken`]), by band.
    pub taken: [f32; 3],
}

/// Metres between the places where a wall is asked what it is made of, and
/// how many there are along one at most.
const ASKED: f32 = 1.0;
const MOST_ASKED: usize = 8;
/// How far into a floor or a ceiling that is, in metres.
const UNDER: f32 = 0.005;
/// The height over the floor at which the walls are asked, in metres, or half
/// way up a low room.
const EARS: f32 = 1.5;

/// What the walls of a box take.
#[derive(Default)]
struct Taken {
    sum: [f32; 3],
    asked: f32,
}

impl Taken {
    fn add(&mut self, stuff: Option<&Stuff>) {
        let taken = stuff.unwrap_or(&Stuff::UNKNOWN).taken;
        self.sum = [0, 1, 2].map(|band| self.sum[band] + taken[band]);
        self.asked += 1.0;
    }

    /// A share of the sound, by band.
    fn mean(&self) -> [f32; 3] {
        if self.asked > 0.0 {
            self.sum.map(|sum| sum / self.asked)
        } else {
            Stuff::UNKNOWN.taken
        }
    }
}

impl Place {
    /// Seconds until a sound has died away by 60 dB, by band.
    pub fn decay(&self) -> [f32; 3] {
        let surface = self.walls + self.open;
        if surface <= 0.0 {
            return [0.1; 3];
        }
        [0, 1, 2].map(|band| {
            let taken = (self.taken[band] + self.open) / surface;
            let walls = -surface * (1.0 - taken.min(0.99)).ln();
            0.161 * self.volume / (walls + 4.0 * AIR[band] * self.volume)
        })
    }

    /// How loud a sound is all through the place, against how loud it is a
    /// metre away in the open: linear amplitude. Under the sky it comes to
    /// nothing.
    pub fn fill(&self) -> f32 {
        let surface = self.walls + self.open;
        if surface <= 0.0 {
            return 0.0;
        }
        let taken = (self.taken[1] + self.open) / surface;
        let room = surface * taken / (1.0 - taken).max(0.01);
        let under_roof = (1.0 - self.sky).powi(2);
        (16.0 * std::f32::consts::PI / room).sqrt() * under_roof
    }
}

impl Map {
    /// The place around a point: `None` where the map has no open space.
    pub fn place(&self, shut: &Shut, at: [f64; 3]) -> Option<Place> {
        let (first, _) = self.room_at(self.local(at))?;
        let mut boxes = vec![first];
        let mut known = HashSet::from([first]);
        let mut place = Place::default();
        let mut sky = 0.0;
        let mut floors = 0.0;
        let mut next = 0;
        while let Some(id) = boxes.get(next).copied() {
            next += 1;
            let room = &self.rooms[id as usize];
            let has_floor = room.low.is_finite();
            // Past the end of a level there is no floor either.
            let bottom = match (has_floor, room.high.is_finite()) {
                (true, _) => room.low,
                (false, true) => room.high - SKY,
                (false, false) => 0.0,
            };
            // Under the sky what is over a wall is sky too.
            let top = |high: f32| {
                if high.is_finite() { high } else { bottom + SKY }
            };
            let height = |low: f32, high: f32| (top(high) - low.max(bottom)).max(0.0);
            let area = |door: &Door| {
                let width = [0, 1].map(|i| door.ends[1][i] - door.ends[0][i]);
                width[0].hypot(width[1]) * height(door.low, door.high.min(top(room.high)))
            };
            let [width, length] = room.size;
            let tall = height(room.low, room.high);
            let mut walls = 2.0 * (width + length) * tall;
            let (from, to) = room.doors;
            for door_id in from..to {
                let door = &self.doors[door_id as usize];
                // What stands in it is wall.
                let open = area(door) * (1.0 - shut.share(door_id));
                walls -= open;
                if known.contains(&door.into) {
                    continue;
                }
                let there = &self.rooms[door.into as usize];
                let along_x = door.ends[0][0] != door.ends[1][0];
                let side = |size: [f32; 2], low: f32, high: f32| {
                    size[usize::from(!along_x)] * height(low, high)
                };
                let behind = side(there.size, there.low, there.high);
                // From inside a doorway both rooms are one place with it.
                let ahead = side(room.size, room.low, room.high);
                let whole = if id == first {
                    behind.min(ahead)
                } else {
                    behind
                };
                if open >= whole * ONE_PLACE && boxes.len() < MOST {
                    known.insert(door.into);
                    boxes.push(door.into);
                } else {
                    place.open += open;
                }
            }
            let floor = width * length;
            floors += floor;
            place.volume += floor * tall;
            let [below, above, around] = self.made_of(id, bottom + (tall * 0.5).min(EARS));
            let mut wall = |area: f32, taken: Taken| {
                let share = taken.mean();
                place.walls += area;
                place.taken = [0, 1, 2].map(|band| place.taken[band] + area * share[band]);
            };
            wall(walls.max(0.0), around);
            if has_floor {
                wall(floor, below);
            }
            if room.high.is_finite() {
                wall(floor, above);
            }
            if !has_floor {
                place.open += floor;
            }
            if !room.high.is_finite() {
                place.open += floor;
                sky += floor;
            }
        }
        place.sky = sky / floors.max(1e-3);
        Some(place)
    }
    /// What a box's floor, its ceiling and its walls at the height `y` take.
    fn made_of(&self, id: u32, y: f32) -> [Taken; 3] {
        let room = &self.rooms[id as usize];
        let mut found = [Taken::default(), Taken::default(), Taken::default()];
        let [below, above, around] = &mut found;
        let first = room.corner;
        let size = room
            .size
            .map(|metres| (metres / COLUMN as f32).round() as i32);
        // Evenly along each side, in columns.
        let asked = |i: usize| {
            let count = ((room.size[i] / ASKED) as usize).clamp(1, MOST_ASKED) as i32;
            (0..count).map(move |n| (2 * n + 1) * size[i] / (2 * count))
        };
        for x in asked(0) {
            for z in asked(1) {
                let column = [first[0] + x, first[1] + z];
                if let Some(span) = self.spans(column).iter().find(|span| {
                    let middle = (room.low.max(-1e6) + room.high.min(1e6)) * 0.5;
                    span.low <= middle && middle <= span.high
                }) {
                    below.add(self.stuff_at(column, span.low - UNDER));
                    above.add(self.stuff_at(column, span.high + UNDER));
                }
            }
        }
        for i in 0..2 {
            for along in asked(i) {
                for across in [-1, size[1 - i]] {
                    let mut column = first;
                    column[i] += along;
                    column[1 - i] += across;
                    let mut spans = self.spans(column).iter();
                    let is_open = spans.any(|span| span.low <= y && y <= span.high);
                    if !is_open {
                        around.add(self.stuff_at(column, y));
                    }
                }
            }
        }
        found
    }
}

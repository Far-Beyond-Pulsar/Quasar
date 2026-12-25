//! What walls, floors and ceilings throw back of one sound, before all of it
//! runs together into the echo of the place.
//!
//! A flat wall is a mirror to sound: what comes back from it seems to come
//! from the sound's image behind it (Allen and Berkley, "Image Method for
//! Efficiently Simulating Small-Room Acoustics", 1979). One bounce is kept of
//! each. The next ones come too close together to tell apart, and are the
//! echo's. So is what a rough wall scatters ([`Stuff::scattered`]): the
//! mirrored part is quieter by it, and a game that takes its bounces out of
//! the echo's loudness leaves that much more in the echo.

use crate::map::Map;
use crate::search::Search;
use crate::stuff::Stuff;
use crate::tile::COLUMN;

/// A sound as one wall throws it back.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bounce {
    /// Where it seems to come from, as far away as its way is long. It stays
    /// there while the listener moves.
    pub from: [f64; 3],
    /// Decibels that the wall takes and scatters, and what is not wall
    /// ([`BANDS`](crate::BANDS)).
    pub loss: [f32; 3],
}

/// The most of one sound: those of a room, and one more.
pub const MOST_BOUNCES: usize = 7;
/// Metres to a sound from which on nothing is looked for.
const FAR: f32 = 30.0;
/// Metres to a wall, from the listener or the sound.
const REACH: f32 = 16.0;
/// Metres before a wall from which on something stands in between.
const BEFORE: f32 = 0.05;
/// Decibels that may be lost on the way.
const CLEAR: f32 = 1.0;
/// A sound needs a piece of wall this large to come back whole: places in a
/// row, and metres between them. That is what a kilohertz takes a few metres
/// away.
const PATCH: usize = 5;
const APART: f32 = 0.25;
/// The part of it that has to be wall.
const LEAST: f32 = 0.25;
/// Metres between images that are the same one: a wall may stand anywhere in
/// a column.
const SAME: f32 = 2.0 * COLUMN as f32;

/// A flat wall as a mirror.
#[derive(Clone, Copy, Debug)]
struct Mirror {
    on: [f32; 3],
    /// One long.
    normal: [f32; 3],
    /// How far from its middle it throws back.
    half: f32,
    /// `None` for one that is as large as it is solid behind it.
    panel: Option<(u32, Stuff)>,
}

/// One that is found.
struct Found {
    image: [f32; 3],
    /// The part of the wall that is there.
    share: f32,
    stuff: Stuff,
    is_panel: bool,
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn between(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [0, 1, 2].map(|i| a[i] + (b[i] - a[i]) * t)
}

impl Search {
    /// How the walls around throw back a sound at `place`, the shortest ways
    /// first. Whether it is heard straight too makes no difference.
    pub fn bounces(&self, map: &Map, place: [f64; 3]) -> Vec<Bounce> {
        let (ear, sound) = (self.listener(), map.local(place));
        let long = |to: [f32; 3]| {
            let way = [0, 1, 2].map(|i| to[i] - ear[i]);
            dot(way, way).sqrt()
        };
        if long(sound) > FAR {
            return Vec::new();
        }
        let mut found: Vec<Found> = Vec::new();
        for mirror in map.mirrors(ear, sound) {
            let off =
                |place: [f32; 3]| dot([0, 1, 2].map(|i| place[i] - mirror.on[i]), mirror.normal);
            let (near, far) = (off(ear), off(sound));
            // Both are before the same side of it.
            if near * far <= 0.0 || near.abs().min(far.abs()) <= mirror.half + BEFORE {
                continue;
            }
            let image = [0, 1, 2].map(|i| sound[i] - 2.0 * far * mirror.normal[i]);
            let known = found
                .iter()
                .position(|other| (0..3).all(|i| (image[i] - other.image[i]).abs() <= SAME));
            let is_panel = mirror.panel.is_some();
            // The columns that a panel stands in are no other wall.
            if known.is_some_and(|known| found[known].is_panel && !is_panel) {
                continue;
            }
            let on = between(ear, image, near / (near + far));
            if mirror.panel.is_some_and(|(panel, _)| !map.is_by(panel, on)) {
                continue;
            }
            let Some((share, stuff)) = map.thrown(&mirror, near.signum(), on) else {
                continue;
            };
            let before =
                |from: [f32; 3], away: f32| between(on, from, (mirror.half + BEFORE) / away.abs());
            let ways = [(ear, before(ear, near)), (sound, before(sound, far))];
            let is_clear = ways.iter().all(|(from, to)| {
                let (walls, doors) = (map.between(*from, *to), self.shut().between(*from, *to));
                let loss = walls.loss();
                (0..3).all(|band| loss[band] + doors[band] < CLEAR)
            });
            if !is_clear {
                continue;
            }
            match known.map(|known| &mut found[known]) {
                // Two triangles are one wall.
                Some(known) if is_panel => known.share += share,
                Some(known) => known.share = known.share.max(share),
                None => found.push(Found {
                    image,
                    share,
                    stuff,
                    is_panel,
                }),
            }
        }
        found.retain(|found| found.share >= LEAST);
        found.sort_by(|a, b| long(a.image).total_cmp(&long(b.image)));
        found.truncate(MOST_BOUNCES);
        let bounce = |found: Found| {
            let part = -20.0 * found.share.min(1.0).log10();
            Bounce {
                from: map.world(found.image),
                loss: found
                    .stuff
                    .mirrored()
                    .map(|share| part - 10.0 * share.max(1e-3).log10()),
            }
        };
        found.into_iter().map(bounce).collect()
    }
}

impl Map {
    /// The walls that may throw something from one place to the other,
    /// panels first.
    fn mirrors(&self, ear: [f32; 3], sound: [f32; 3]) -> Vec<Mirror> {
        let panels = self.panels_near(ear, REACH).filter_map(|(id, panel)| {
            let corners = panel.corners.map(|corner| self.local(corner));
            // It stands upright: the longest line between two corners in plan.
            let lines = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)].map(|(a, b)| {
                let line = [0, 2].map(|i| corners[b][i] - corners[a][i]);
                (line[0].hypot(line[1]), line)
            });
            let (long, line) = lines.into_iter().max_by(|a, b| a.0.total_cmp(&b.0))?;
            (long > 0.1).then(|| Mirror {
                on: corners[0],
                normal: [-line[1] / long, 0.0, line[0] / long],
                half: panel.metres * 0.5,
                panel: Some((id, panel.stuff)),
            })
        });
        let mut mirrors: Vec<Mirror> = panels.collect();
        let mut add = |axis: usize, at: f32| {
            let mut normal = [0.0; 3];
            normal[axis] = 1.0;
            let mut on = ear;
            on[axis] = at;
            let is_known = mirrors
                .iter()
                .any(|m| m.panel.is_none() && m.normal == normal && (m.on[axis] - at).abs() < 0.01);
            if !is_known {
                mirrors.push(Mirror {
                    on,
                    normal,
                    half: 0.0,
                    panel: None,
                });
            }
        };
        for from in [ear, sound] {
            let column = column_of(from);
            let open = |column: [i32; 2]| {
                let mut spans = self.spans(column).iter();
                spans.find(|span| span.low <= from[1] && from[1] <= span.high)
            };
            let Some(span) = open(column) else { continue };
            for level in [span.low, span.high] {
                if (level - from[1]).abs() < REACH {
                    add(1, level);
                }
            }
            for axis in 0..2 {
                for step in [-1, 1] {
                    let mut next = column;
                    let most = (REACH / COLUMN as f32) as usize;
                    for _ in 0..most {
                        next[axis] += step;
                        if open(next).is_none() {
                            let edge = next[axis] + i32::from(step < 0);
                            add(2 * axis, edge as f32 * COLUMN as f32);
                            break;
                        }
                    }
                }
            }
        }
        mirrors
    }

    /// Whether `place` could be on a panel, or next to it.
    fn is_by(&self, panel: u32, place: [f32; 3]) -> bool {
        let corners = self.panel(panel).corners.map(|corner| self.local(corner));
        let reach = PATCH as f32 * 0.5 * APART;
        (0..3).all(|i| {
            corners.iter().any(|corner| corner[i] <= place[i] + reach)
                && corners.iter().any(|corner| corner[i] >= place[i] - reach)
        })
    }

    /// How much of the wall that is needed at the place `on` a mirror is there,
    /// seen from its `side`, and what it is made of. `None` for nothing.
    fn thrown(&self, mirror: &Mirror, side: f32, on: [f32; 3]) -> Option<(f32, Stuff)> {
        let normal = mirror.normal.map(|v| v * side);
        let is_level = normal[1] != 0.0;
        let (across, up) = if is_level {
            ([1.0, 0.0, 0.0], [0.0, 0.0, 1.0])
        } else {
            ([-normal[2], 0.0, normal[0]], [0.0, 1.0, 0.0])
        };
        let is_open = |place: [f32; 3]| {
            let mut spans = self.spans(column_of(place)).iter();
            spans.any(|span| span.low <= place[1] && place[1] <= span.high)
        };
        // A panel shuts the columns that it stands in.
        let shut = mirror.panel.map_or(0.0, |_| 1.5 * COLUMN as f32);
        let middle = (PATCH - 1) as f32 * 0.5;
        let (mut open, mut there, mut stuff) = (0, 0, mirror.panel.map(|(_, stuff)| stuff));
        for index in 0..PATCH * PATCH {
            let [a, b] = [index % PATCH, index / PATCH].map(|i| (i as f32 - middle) * APART);
            let at =
                |off: f32| [0, 1, 2].map(|i| on[i] + across[i] * a + up[i] * b + normal[i] * off);
            // What is beside the room does not count: the next wall throws the
            // rest back.
            if !is_open(at(mirror.half + BEFORE + shut)) {
                continue;
            }
            open += 1;
            let behind = at(-BEFORE);
            there += usize::from(match mirror.panel {
                Some((panel, _)) => self.is_through(panel, at(BEFORE), behind),
                None => !is_open(behind),
            });
            if stuff.is_none() && !is_open(behind) {
                stuff = self.stuff_at(column_of(behind), behind[1]).copied();
            }
        }
        let share = there as f32 / open.max(1) as f32;
        (there > 0).then(|| (share, stuff.unwrap_or(Stuff::UNKNOWN)))
    }
}

/// The column of a place in the map's frame.
fn column_of(place: [f32; 3]) -> [i32; 2] {
    [0, 2].map(|i| (f64::from(place[i]) / COLUMN).floor() as i32)
}

//! Openings that something stands in: a door, a gate, a shutter.
//!
//! The space is not cut again for them. What moves is compared with the
//! openings around it, and one that is covered lets less through, down to
//! what comes through the leaf and the gaps around it. A door that swings or
//! slides is heard to close bit by bit.
//!
//! One that stands in no opening may still shut the box it is in: a door
//! across a corridor, with no frame around it. How much it fills of the space
//! from wall to wall says how far, and what passes it loses that ([`Screen`]).

use std::cmp::Ordering::Equal;
use std::collections::HashMap;

use crate::map::{Door, Map, cells_of};
use crate::stuff::Stuff;
use crate::tile::COLUMN;

/// Metres from one side of a wall to the other for a doorway through it to be
/// one opening and not two.
const DEEP: f32 = 0.8;
/// Metres a leaf may stand off its opening.
const OFF: f32 = 0.15;
/// Metres that are left open beside, over and under a leaf that is shut: the
/// openings are known to a column.
const SIDES: f32 = 0.2;
const ENDS: f32 = 0.15;
/// Metres of an opening's height that count under the sky.
const TALL: f32 = 4.0;
/// Decibels between what comes and what gets through the gaps around a leaf.
const GAPS: [f32; 3] = [26.0, 28.0, 30.0];
/// A share less than this is not worth telling.
const LEAST: f32 = 0.02;
/// Decibels an opening changes by before it is worth searching again.
const STEP: f32 = 0.2;
/// Metres that what stands across a box moves by, before it is.
const MOVED: f32 = 0.1;
/// The share of the space from wall to wall that something fills in vain:
/// sound closes behind what stands alone in a room.
const ALONE: f32 = 0.3;

/// Something solid that moves, as a box.
#[derive(Clone, Copy, Debug)]
pub struct Mover {
    pub centre: [f64; 3],
    /// From the centre to the middle of a face, for each of its directions.
    pub half: [[f32; 3]; 3],
    pub stuff: Stuff,
}

/// A [`Mover`] that can shut something, in the map's own frame.
#[derive(Clone, Debug)]
struct Leaf {
    centre: [f32; 3],
    half: [[f32; 3]; 3],
    corners: [[f32; 3]; 8],
    /// Decibels it takes.
    loss: [f32; 3],
}

#[derive(Clone, Copy, Debug)]
struct Covered {
    /// The share that is.
    share: f32,
    loss: [f32; 3],
}

/// What stands across a box, away from its openings.
#[derive(Clone, Copy, Debug)]
struct Screen {
    /// The direction it is passed in (0: x, 1: z), and where it is in it.
    across: usize,
    at: f32,
    covered: Covered,
}

/// The open space from wall to wall, as an opening.
struct Section {
    door: Door,
    rooms: Vec<u32>,
}

/// What is shut of a [`Map`]'s openings, and of its boxes.
#[derive(Clone, Debug, Default)]
pub struct Shut {
    doors: HashMap<u32, Covered>,
    screens: HashMap<u32, Vec<Screen>>,
    leaves: Vec<Leaf>,
}

fn power(loss: f32) -> f32 {
    10f32.powf(-loss / 10.0)
}

fn size(v: [f32; 3]) -> f32 {
    v.iter().map(|v| v * v).sum::<f32>().sqrt()
}

impl Covered {
    /// A `share` covered by what takes `loss`. `None`: next to nothing.
    fn new(share: f32, loss: [f32; 3]) -> Option<Self> {
        let through = |loss: f32| -10.0 * (1.0 - share + share * power(loss)).log10();
        (share > LEAST).then(|| Self {
            share,
            loss: loss.map(through),
        })
    }
}

impl Leaf {
    /// `None`: it is no leaf but a thing, that sound goes around.
    fn new(map: &Map, mover: &Mover) -> Option<Self> {
        let mut sizes = mover.half.map(size);
        sizes.sort_by(f32::total_cmp);
        let [thin, wide, _] = sizes;
        let tall: f32 = mover.half.iter().map(|v| v[1].abs()).sum();
        if wide < 0.2 || tall < 0.25 || thin > wide * 0.5 {
            return None;
        }
        let centre = map.local(mover.centre);
        let corners = [0, 1, 2, 3, 4, 5, 6, 7].map(|corner: usize| {
            [0, 1, 2].map(|i| {
                let along = |n: usize| {
                    let half = mover.half[n][i];
                    if corner >> n & 1 == 1 { half } else { -half }
                };
                centre[i] + along(0) + along(1) + along(2)
            })
        });
        let leaf = mover.stuff.through(2.0 * thin);
        let through = |i: usize| -10.0 * (power(leaf[i]) + power(GAPS[i])).log10();
        Some(Self {
            centre,
            half: mover.half,
            corners,
            loss: [0, 1, 2].map(through),
        })
    }

    /// Its lowest and highest place in the direction `i`.
    fn ends(&self, i: usize) -> [f32; 2] {
        let mut ends = [f32::INFINITY, f32::NEG_INFINITY];
        for corner in &self.corners {
            ends = [ends[0].min(corner[i]), ends[1].max(corner[i])];
        }
        ends
    }

    /// From where to where it stands along an opening passed in the direction
    /// `across`, as far as it is between `slab`'s two.
    fn along(&self, across: usize, slab: [f32; 2]) -> Option<[f32; 2]> {
        let mut ends = [f32::INFINITY, f32::NEG_INFINITY];
        let mut add = |at: f32| ends = [ends[0].min(at), ends[1].max(at)];
        for (i, a) in self.corners.iter().enumerate() {
            let [u, v] = [a[2 - across], a[across]];
            if (slab[0]..=slab[1]).contains(&v) {
                add(u);
            }
            for b in &self.corners[i + 1..] {
                let to = [b[2 - across], b[across]];
                for side in slab {
                    let t = (side - v) / (to[1] - v);
                    if (0.0..=1.0).contains(&t) {
                        add(u + (to[0] - u) * t);
                    }
                }
            }
        }
        (ends[0] < ends[1]).then_some(ends)
    }

    /// Whether the straight line from `a` to `b` goes through it.
    fn is_between(&self, a: [f32; 3], b: [f32; 3]) -> bool {
        let (mut from, mut to) = (0.0f32, 1.0f32);
        for half in &self.half {
            let far = size(*half).max(1e-6);
            let at = |p: [f32; 3]| -> f32 {
                (0..3)
                    .map(|i| (p[i] - self.centre[i]) * half[i])
                    .sum::<f32>()
                    / far
            };
            let (a, b) = (at(a), at(b));
            if (b - a).abs() < 1e-6 {
                if a.abs() > far {
                    return false;
                }
                continue;
            }
            let (one, other) = ((-far - a) / (b - a), (far - a) / (b - a));
            from = from.max(one.min(other));
            to = to.min(one.max(other));
        }
        from <= to
    }
}

impl Shut {
    pub fn is_empty(&self) -> bool {
        self.doors.is_empty() && self.screens.is_empty()
    }

    /// Openings and boxes that are at least partly shut, to report.
    pub fn len(&self) -> usize {
        self.doors.len() + self.screens.len()
    }

    /// Whether sound would find nothing new after the change from `other`,
    /// of the same map.
    pub fn is_like(&self, other: &Self) -> bool {
        let near = |a: &Self, b: &Self| {
            let mut doors = a.doors.iter();
            doors.all(|(id, door)| (door.loss[1] - b.loss(*id)[1]).abs() < STEP)
        };
        let same = |(a, b): (&Screen, &Screen)| {
            a.across == b.across
                && (a.at - b.at).abs() < MOVED
                && (a.covered.loss[1] - b.covered.loss[1]).abs() < STEP
        };
        let screens = self.screens.len() == other.screens.len()
            && self.screens.iter().all(|(room, screens)| {
                let others = other.screens.get(room);
                others.is_some_and(|others| {
                    screens.len() == others.len() && screens.iter().zip(others).all(same)
                })
            });
        screens && near(self, other) && near(other, self)
    }

    /// Decibels that what stands across `room` takes of what goes straight
    /// through it `from` one place `to` another, in plan.
    pub(crate) fn across(&self, room: u32, from: [f32; 2], to: [f32; 2]) -> [f32; 3] {
        let mut sum = [0.0; 3];
        for screen in self.screens.get(&room).into_iter().flatten() {
            let is_before = |place: [f32; 2]| place[screen.across] < screen.at;
            if is_before(from) != is_before(to) {
                sum = [0, 1, 2].map(|band| sum[band] + screen.covered.loss[band]);
            }
        }
        sum
    }

    /// Whether anything stands across a box.
    pub(crate) fn has_screens(&self) -> bool {
        !self.screens.is_empty()
    }

    /// Decibels an opening takes.
    pub(crate) fn loss(&self, door: u32) -> [f32; 3] {
        self.doors.get(&door).map_or([0.0; 3], |door| door.loss)
    }

    /// The share of an opening that is shut.
    pub(crate) fn share(&self, door: u32) -> f32 {
        self.doors.get(&door).map_or(0.0, |door| door.share)
    }

    /// Decibels that what stands on the straight line between two places
    /// takes.
    pub(crate) fn between(&self, a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
        let mut sum = [0.0; 3];
        for leaf in self.leaves.iter().filter(|leaf| leaf.is_between(a, b)) {
            sum = [0, 1, 2].map(|i| sum[i] + leaf.loss[i]);
        }
        sum
    }
}

impl Map {
    /// Which openings `movers` shut, and how far.
    pub fn shut(&self, movers: impl IntoIterator<Item = Mover>) -> Shut {
        let movers = movers.into_iter();
        let leaves: Vec<Leaf> = movers.filter_map(|m| Leaf::new(self, &m)).collect();
        // Which are in each cell, so that an opening asks those beside it.
        let mut cells: Cells = HashMap::new();
        for (id, leaf) in leaves.iter().enumerate() {
            for cell in cells_of([leaf.ends(0), leaf.ends(2)], 0.0) {
                cells.entry(cell).or_default().push(id);
            }
        }
        let mut shut = Shut::default();
        if cells.is_empty() {
            return shut;
        }
        let mut used = vec![false; leaves.len()];
        for (from, room) in self.rooms.iter().enumerate() {
            for id in room.doors.0..room.doors.1 {
                let door = &self.doors[id as usize];
                let near = beside(&cells, door);
                if near.is_empty() {
                    continue;
                }
                if let Some(slab) = self.slab(from as u32, door)
                    && let Some((share, loss, by)) = cover(door, slab, &leaves, &near)
                {
                    by.into_iter().for_each(|leaf| used[leaf] = true);
                    if let Some(covered) = Covered::new(share, loss) {
                        shut.doors.insert(id, covered);
                    }
                }
            }
        }
        self.screens(&leaves, &cells, &mut used, &mut shut);
        let leaves = leaves.into_iter().zip(used);
        shut.leaves = leaves
            .filter_map(|(leaf, used)| used.then_some(leaf))
            .collect();
        shut
    }

    /// What leaves that are in no opening stand across.
    fn screens(&self, leaves: &[Leaf], cells: &Cells, used: &mut [bool], shut: &mut Shut) {
        // Across its wider side first: one that swings goes from one to the
        // other.
        let ways = (0..leaves.len()).flat_map(|leaf| {
            let wide = |i: usize| leaves[leaf].ends(i)[1] - leaves[leaf].ends(i)[0];
            let across = usize::from(wide(0) > wide(2));
            [(leaf, across), (leaf, 1 - across)]
        });
        for (first, across) in ways {
            if used[first] {
                continue;
            }
            let Some(section) = self.section(&leaves[first], across) else {
                continue;
            };
            let middle = leaves[first].centre[2 * across];
            let (_, _, span) = line(&section.door);
            // The leaves of one door count together.
            let mut near = beside(cells, &section.door);
            near.retain(|id| {
                let leaf = &leaves[*id];
                let [from, to] = leaf.ends(2 - 2 * across);
                !used[*id]
                    && (leaf.centre[2 * across] - middle).abs() < DEEP
                    && from < span[1]
                    && to > span[0]
            });
            let slab = near.iter().fold([middle; 2], |slab, leaf| {
                let ends = leaves[*leaf].ends(2 * across);
                [slab[0].min(ends[0]), slab[1].max(ends[1])]
            });
            let Some((share, loss, by)) = cover(&section.door, slab, leaves, &near) else {
                continue;
            };
            let share = (share - ALONE) / (1.0 - ALONE);
            let Some(covered) = Covered::new(share, loss) else {
                continue;
            };
            by.into_iter().for_each(|leaf| used[leaf] = true);
            for room in section.rooms {
                shut.screens.entry(room).or_default().push(Screen {
                    across,
                    at: middle,
                    covered,
                });
            }
        }
        // The same doors are the same, whatever order they are told in.
        for screens in shut.screens.values_mut() {
            screens.sort_by(|a, b| {
                (a.across, a.at)
                    .partial_cmp(&(b.across, b.at))
                    .unwrap_or(Equal)
            });
        }
    }

    /// The open space from wall to wall where `leaf` stands. `None`: it
    /// stands in none, or alone in a wide one.
    fn section(&self, leaf: &Leaf, across: usize) -> Option<Section> {
        let along = 1 - across;
        let place = [leaf.centre[0], leaf.centre[2]];
        let mut column = place.map(|v| (f64::from(v) / COLUMN).floor() as i32);
        let mut room_at = |at: i32| {
            column[along] = at;
            let (id, off) = self.column_room(column, leaf.centre[1])?;
            let room = &self.rooms[id as usize];
            let first = room.corner[along];
            let size = (room.size[along] / COLUMN as f32).round() as i32;
            // Boxes are rectangles: the next one is past its side.
            (off < SIDES).then_some((id, [first, first + size]))
        };
        let (first, mut ends) = room_at((f64::from(place[along]) / COLUMN).floor() as i32)?;
        let mut rooms = vec![first];
        let [low, high] = leaf.ends(2 * along);
        let most = ((high - low) / ALONE / COLUMN as f32).ceil() as i32;
        for side in 0..2 {
            while ends[1] - ends[0] <= most
                && let Some((room, its)) = room_at(ends[side] - (1 - side as i32))
            {
                ends[side] = its[side];
                rooms.push(room);
            }
        }
        if ends[1] - ends[0] > most {
            return None;
        }
        let ends = ends.map(|column| (f64::from(column) * COLUMN) as f32);
        let end = |v: f32| {
            let mut end = [place[across]; 2];
            end[along] = v;
            end
        };
        let room = &self.rooms[rooms[0] as usize];
        Some(Section {
            door: Door {
                into: rooms[0],
                ends: ends.map(end),
                low: room.low,
                high: room.high,
                corner: [false; 2],
                fold: false,
            },
            rooms,
        })
    }

    /// Between what a leaf shuts `door`, in the direction it is passed.
    /// `None` for the far one of the two openings of a doorway: the leaf
    /// counts once.
    fn slab(&self, from: u32, door: &Door) -> Option<[f32; 2]> {
        let (across, at, span) = line(door);
        let mut slab = [at, at];
        for room in [from, door.into] {
            let room = &self.rooms[room as usize];
            if room.size[across] > DEEP {
                continue;
            }
            for other in &self.doors[room.doors.0 as usize..room.doors.1 as usize] {
                let (its_across, its_at, its_span) = line(other);
                let is_opposite = its_across == across
                    && (its_at - at).abs() > 1e-3
                    && its_span[0] < span[1]
                    && its_span[1] > span[0];
                if is_opposite && its_at < at {
                    return None;
                }
                if is_opposite {
                    slab[1] = slab[1].max(its_at);
                }
            }
        }
        Some([slab[0] - OFF, slab[1] + OFF])
    }
}

/// The direction an opening is passed in (0: x, 1: z), where it is in it, and
/// from where to where it goes in the other.
fn line(door: &Door) -> (usize, f32, [f32; 2]) {
    let [a, b] = door.ends;
    let across = usize::from(a[0] != b[0]);
    let other = 1 - across;
    let span = [a[other].min(b[other]), a[other].max(b[other])];
    (across, a[across], span)
}

/// The leaves in each cell of a level.
type Cells = HashMap<[i32; 2], Vec<usize>>;

/// The leaves in the cells at `door`, in order.
fn beside(cells: &Cells, door: &Door) -> Vec<usize> {
    let [a, b] = door.ends;
    let ends = [0, 1].map(|i| [a[i].min(b[i]), a[i].max(b[i])]);
    let mut near: Vec<usize> = cells_of(ends, DEEP + OFF)
        .filter_map(|cell| cells.get(&cell))
        .flatten()
        .copied()
        .collect();
    near.sort_unstable();
    near.dedup();
    near
}

/// The share of `door` that the leaves that are `near` cover, the decibels
/// they take, and which of them do.
fn cover(
    door: &Door,
    slab: [f32; 2],
    leaves: &[Leaf],
    near: &[usize],
) -> Option<(f32, [f32; 3], Vec<usize>)> {
    if !door.low.is_finite() {
        return None;
    }
    let (across, _, span) = line(door);
    let high = door.high.min(door.low + TALL);
    let tall = (high - door.low - ENDS).max(0.05);
    let mut parts: Vec<([f32; 2], f32)> = Vec::new();
    let mut leaf_loss = [0.0f32; 3];
    let mut by = Vec::new();
    for &id in near {
        let leaf = &leaves[id];
        let [bottom, top] = leaf.ends(1);
        let share = (top.min(high) - bottom.max(door.low)) / tall;
        let Some(along) = leaf.along(2 * across, slab) else {
            continue;
        };
        let along = [along[0].max(span[0]), along[1].min(span[1])];
        if share > LEAST && along[0] < along[1] {
            parts.push((along, share.min(1.0)));
            leaf_loss = [0, 1, 2].map(|i| leaf_loss[i].max(leaf.loss[i]));
            by.push(id);
        }
    }
    // Where two overlap the higher one counts.
    let mut stops: Vec<f32> = parts.iter().flat_map(|(along, _)| *along).collect();
    stops.sort_by(f32::total_cmp);
    let covered: f32 = stops
        .windows(2)
        .map(|stop| {
            let middle = (stop[0] + stop[1]) * 0.5;
            let over = parts
                .iter()
                .filter(|(along, _)| (along[0]..=along[1]).contains(&middle));
            (stop[1] - stop[0]) * over.fold(0.0f32, |most, (_, share)| most.max(*share))
        })
        .sum();
    let share = (covered / (span[1] - span[0] - SIDES).max(0.1)).min(1.0);
    (!by.is_empty()).then_some((share, leaf_loss, by))
}

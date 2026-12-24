//! Openings that something stands in: a door, a gate, a shutter.
//!
//! The space is not cut again for them. What moves is compared with the
//! openings around it, and one that is covered lets less through, down to
//! what comes through the leaf and the gaps around it. A door that swings or
//! slides is heard to close bit by bit.

use std::collections::HashMap;

use crate::map::{Door, Map, cells_of};
use crate::stuff::Stuff;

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

/// What is shut of a [`Map`]'s openings.
#[derive(Clone, Debug, Default)]
pub struct Shut {
    doors: HashMap<u32, Covered>,
    leaves: Vec<Leaf>,
}

fn power(loss: f32) -> f32 {
    10f32.powf(-loss / 10.0)
}

fn size(v: [f32; 3]) -> f32 {
    v.iter().map(|v| v * v).sum::<f32>().sqrt()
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
        self.doors.is_empty()
    }

    /// Openings that are at least partly shut, to report.
    pub fn len(&self) -> usize {
        self.doors.len()
    }

    /// Whether sound would find nothing new after the change from `other`,
    /// of the same map.
    pub fn is_like(&self, other: &Self) -> bool {
        let near = |a: &Self, b: &Self| {
            let mut doors = a.doors.iter();
            doors.all(|(id, door)| (door.loss[1] - b.loss(*id)[1]).abs() < STEP)
        };
        near(self, other) && near(other, self)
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
        let mut cells: HashMap<[i32; 2], Vec<usize>> = HashMap::new();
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
        let mut near = Vec::new();
        for (from, room) in self.rooms.iter().enumerate() {
            for id in room.doors.0..room.doors.1 {
                let door = &self.doors[id as usize];
                let [a, b] = door.ends;
                near.clear();
                for cell in cells_of([0, 1].map(|i| [a[i].min(b[i]), a[i].max(b[i])]), DEEP + OFF) {
                    near.extend(cells.get(&cell).into_iter().flatten());
                }
                if near.is_empty() {
                    continue;
                }
                near.sort_unstable();
                near.dedup();
                if let Some(slab) = self.slab(from as u32, door)
                    && let Some(covered) = cover(door, slab, &leaves, &near, &mut used)
                {
                    shut.doors.insert(id, covered);
                }
            }
        }
        let leaves = leaves.into_iter().zip(used);
        shut.leaves = leaves
            .filter_map(|(leaf, used)| used.then_some(leaf))
            .collect();
        shut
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

/// How much of `door` the leaves that are `near` cover. Those that do are
/// `used`.
fn cover(
    door: &Door,
    slab: [f32; 2],
    leaves: &[Leaf],
    near: &[usize],
    used: &mut [bool],
) -> Option<Covered> {
    if !door.low.is_finite() {
        return None;
    }
    let (across, _, span) = line(door);
    let high = door.high.min(door.low + TALL);
    let tall = (high - door.low - ENDS).max(0.05);
    let mut parts: Vec<([f32; 2], f32)> = Vec::new();
    let mut leaf_loss = [0.0f32; 3];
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
            used[id] = true;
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
    (share > LEAST).then(|| Covered {
        share,
        loss: leaf_loss.map(|loss| -10.0 * (1.0 - share + share * power(loss)).log10()),
    })
}

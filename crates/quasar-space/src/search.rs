//! The search from the listener, and what it says of each sound.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

use crate::loss;
use crate::map::{Door, Map};
use crate::shut::Shut;

type Plan = [f32; 2];

const NONE: u32 = u32::MAX;
/// Corners a sound goes around at most: after that it is not heard.
const MOST_BENDS: u32 = 64;
/// Beams at most. The closest corners come first, so what is left out is far
/// away and around many of them.
const MOST_BEAMS: usize = 100_000;
/// A bend less than this, in radians, is none.
const STRAIGHT: f32 = 0.01;
/// How many ways from one corner to what is seen through an opening are
/// followed: over what is in between, and under it.
const SAME: usize = 2;
/// Metres that a decibel lost in a shut door counts for as sound looks for
/// its way: it goes around by another door if that is not much further.
const DETOUR: f32 = 1.0;
/// The ways to a sound that are measured to the end, the shortest in plan.
const TRIED: usize = 4;

fn sub(a: Plan, b: Plan) -> Plan {
    [a[0] - b[0], a[1] - b[1]]
}

/// Positive when `b` is to the left of `a`.
fn cross(a: Plan, b: Plan) -> f32 {
    a[0] * b[1] - a[1] * b[0]
}

fn dot(a: Plan, b: Plan) -> f32 {
    a[0] * b[0] + a[1] * b[1]
}

fn length(a: Plan) -> f32 {
    a[0].hypot(a[1])
}

fn between(a: Plan, b: Plan, t: f32) -> Plan {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
}

/// Where sound spreads from: the listener, or a corner it goes around. The
/// search runs from the listener to the sounds; sound goes the same way back.
#[derive(Clone, Copy, Debug)]
struct Root {
    at: Plan,
    /// How high sound passes it.
    height: f32,
    /// Metres from the listener.
    far: f32,
    /// Metres that the shut doors before it count for.
    shut: f32,
    /// The beam whose end it is at; `NONE` for the listener.
    beam: u32,
    bends: u32,
}

/// What a root sees of a room through the openings before it.
#[derive(Clone, Copy, Debug)]
struct Beam {
    root: u32,
    room: u32,
    /// The opening it came through, and the beam before that; `NONE` where
    /// the root is.
    door: u32,
    from: u32,
    /// Its right and left side. `None`: all around.
    sides: Option<[Plan; 2]>,
    /// Whether every opening since its root is open at the root's height: its
    /// lengths in plan are then all there is.
    level: bool,
    /// Metres that the shut doors up to it count for, all the way from the
    /// listener.
    shut: f32,
}

/// The shortest ways to an opening so far, to places spread evenly along it.
#[derive(Clone, Copy, Debug)]
struct Reached {
    /// The height they are at.
    height: f32,
    far: [f32; 5],
}

impl Reached {
    const NOT: Self = Self {
        height: f32::NAN,
        far: [f32::INFINITY; 5],
    };

    fn places(ends: &[Plan; 2]) -> [Plan; 5] {
        [0.0, 0.25, 0.5, 0.75, 1.0].map(|t| between(ends[0], ends[1], t))
    }

    /// Whether all that `root` sees of an opening is reached in a shorter way:
    /// to one of the places known, and along the opening from there.
    /// `far` is what `root` is from the listener, shut doors counted.
    fn is_shorter(&self, root: &Root, far: f32, ends: &[Plan; 2], part: &[Plan; 2]) -> bool {
        if self.height.is_nan() {
            return false;
        }
        let climb = (self.height - root.height).abs();
        let known = Self::places(ends);
        [part[0], between(part[0], part[1], 0.5), part[1]]
            .iter()
            .all(|to| {
                let far = far + length(sub(*to, root.at));
                let mut ways = self.far.iter().zip(&known);
                ways.any(|(known, at)| known + length(sub(*to, *at)) + climb < far - 1e-3)
            })
    }

    fn add(&mut self, root: &Root, far: f32, ends: &[Plan; 2], part: &[Plan; 2]) {
        if self.height.is_nan() {
            self.height = root.height;
        }
        let climb = (self.height - root.height).abs();
        let line = sub(ends[1], ends[0]);
        let along = |at: Plan| dot(sub(at, ends[0]), line) / dot(line, line).max(1e-9);
        let [from, to] = part.map(along);
        for (i, at) in Self::places(ends).into_iter().enumerate() {
            let t = i as f32 / 4.0;
            if from - 1e-4 <= t && t <= to + 1e-4 {
                self.far[i] = self.far[i].min(far + length(sub(at, root.at)) + climb);
            }
        }
    }
}

/// A corner to go on from.
struct Next {
    /// From the listener, shut doors counted.
    far: f32,
    corner: Corner,
    root: Root,
    room: u32,
    sides: Option<[Plan; 2]>,
}

impl PartialEq for Next {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Next {}
impl PartialOrd for Next {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Next {
    /// The closest is the greatest.
    fn cmp(&self, other: &Self) -> Ordering {
        other.far.total_cmp(&self.far)
    }
}

/// A corner in a room, and the side it is gone around on.
type Corner = ([i32; 2], u32, Side);

/// Which way a sound turns at a corner.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Side {
    /// Around the right end of an opening.
    Right,
    Left,
    /// Over or under the edge of a floor: any way.
    Any,
}

/// How a sound reaches the listener.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Arrival {
    /// Where it comes from: the last corner it goes around, or the sound
    /// itself when nothing is in between.
    pub from: [f64; 3],
    /// Metres it goes before that place. The rest is the straight line from
    /// there to the listener, wherever they have moved to.
    pub before: f64,
    /// Decibels its corners and shut doors take, by band ([`crate::BANDS`]).
    pub loss: [f32; 3],
    /// Corners it goes around.
    pub bends: u32,
}

/// What the listener hears of a sound: the way around what is in between and
/// the way through it, as one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Heard {
    /// Where it seems to come from: see [`Arrival::from`].
    pub from: [f64; 3],
    pub before: f64,
    /// Decibels less than with nothing in between, by band.
    pub loss: [f32; 3],
    /// How much of what it echoes the listener's place echoes, as an
    /// amplitude: all, 1, for a sound that is not in another place
    /// ([`Beyond`](crate::Beyond)).
    pub echo: f32,
}

impl Heard {
    /// With nothing in between.
    pub fn clear(place: [f64; 3]) -> Self {
        Self {
            from: place,
            before: 0.0,
            loss: [0.0; 3],
            echo: 1.0,
        }
    }

    /// Both ways at once, as one: their powers add up, and each pulls the
    /// place the sound seems to come from to itself.
    pub fn and(&self, other: &Self, listener: [f64; 3]) -> Self {
        let away = |way: &Self| [0, 1, 2].map(|i| (way.from[i] - listener[i]) as f32);
        let near = [self, other].map(|way| distance(away(way), [0.0; 3]));
        let whole = [0, 1].map(|i| near[i] + [self, other][i].before as f32);
        let power = |loss: f32, length: f32| 10f32.powf(-loss / 10.0) / length.max(1.0).powi(2);
        let powers = |band: usize| {
            [
                power(self.loss[band], whole[0]),
                power(other.loss[band], whole[1]),
            ]
        };
        let [one, two] = powers(1);
        let share = one / (one + two).max(f32::MIN_POSITIVE);
        let mix = |[one, two]: [f32; 2]| one * share + two * (1.0 - share);
        let echo = mix([self.echo.powi(2), other.echo.powi(2)]).sqrt();
        let length = mix(whole);
        let from = if share > 0.99 {
            self.from
        } else if share < 0.01 {
            other.from
        } else {
            let [one, two] = [0, 1].map(|i| {
                let way = away([self, other][i]);
                way.map(|v| v / near[i].max(1e-3))
            });
            let blend = [0, 1, 2].map(|i| mix([one[i], two[i]]));
            let size = distance(blend, [0.0; 3]).max(1e-3);
            [0, 1, 2].map(|i| listener[i] + f64::from(blend[i] / size * mix(near)))
        };
        let to_it = distance([0, 1, 2].map(|i| (from[i] - listener[i]) as f32), [0.0; 3]);
        Self {
            from,
            before: f64::from((length - to_it).max(0.0)),
            loss: [0, 1, 2].map(|band| {
                let both: f32 = powers(band).iter().sum();
                (-10.0 * (both * length.max(1.0).powi(2)).log10()).max(0.0)
            }),
            echo,
        }
    }
}

/// What a search has reached, to go on only where it is shorter.
struct Known {
    corners: HashMap<Corner, f32>,
    doors: Vec<Reached>,
    /// The beams through each door, of the last root that saw it.
    beams: Vec<Vec<u32>>,
}

/// Every way sound comes to one place.
pub struct Search {
    shut: Shut,
    listener: [f32; 3],
    reach: f32,
    roots: Vec<Root>,
    beams: Vec<Beam>,
    /// The beams in each room, as ranges of `order`.
    rooms: Vec<(u32, u32)>,
    order: Vec<u32>,
}

/// A height sound has to pass at a distance along its way.
#[derive(Clone, Copy, Debug)]
struct Gate {
    along: f32,
    low: f32,
    high: f32,
    /// Whether there is a ceiling on either side.
    indoors: bool,
}

impl Search {
    /// From `listener`, for sounds up to `reach` metres of way.
    pub fn new(map: &Map, shut: Shut, listener: [f64; 3], reach: f32) -> Self {
        let mut search = Self {
            shut,
            listener: map.local(listener),
            reach,
            roots: Vec::new(),
            beams: Vec::new(),
            rooms: vec![(0, 0); map.rooms.len()],
            order: Vec::new(),
        };
        let Some((room, place)) = map.room_at(search.listener) else {
            return search;
        };
        search.listener = place;
        let root = Root {
            at: [place[0], place[2]],
            height: place[1],
            far: 0.0,
            shut: 0.0,
            beam: NONE,
            bends: 0,
        };
        let mut next = BinaryHeap::new();
        let mut known = Known {
            corners: HashMap::new(),
            doors: vec![Reached::NOT; map.doors.len()],
            beams: vec![Vec::new(); map.doors.len()],
        };
        search.spread(map, root, room, None, &mut known, &mut next);
        while let Some(Next {
            far,
            corner,
            root,
            room,
            sides,
        }) = next.pop()
        {
            if known.corners.get(&corner).is_some_and(|best| *best < far) {
                continue;
            }
            search.spread(map, root, room, sides, &mut known, &mut next);
        }
        search.sort_beams();
        search
    }

    /// What was shut.
    pub fn shut(&self) -> &Shut {
        &self.shut
    }

    /// Where it goes out from, in the map's frame.
    pub(crate) fn listener(&self) -> [f32; 3] {
        self.listener
    }

    /// Corners and beams, to report.
    pub fn size(&self) -> (usize, usize) {
        (self.roots.len(), self.beams.len())
    }

    /// Everything `root` sees from `room`, and the corners at its edges.
    fn spread(
        &mut self,
        map: &Map,
        root: Root,
        room: u32,
        sides: Option<[Plan; 2]>,
        known: &mut Known,
        next: &mut BinaryHeap<Next>,
    ) {
        let id = self.roots.len() as u32;
        self.roots.push(root);
        let mut at = self.beams.len();
        self.beams.push(Beam {
            root: id,
            room,
            door: NONE,
            from: NONE,
            sides,
            level: true,
            shut: root.shut,
        });
        while at < self.beams.len() && self.beams.len() < MOST_BEAMS {
            let beam = self.beams[at];
            // The room before, also where a root is just inside an opening.
            let through = if beam.from == NONE {
                root.beam
            } else {
                at as u32
            };
            let came_from = match through {
                NONE => NONE,
                beam => self.beams[self.beams[beam as usize].from as usize].room,
            };
            let (first, end) = map.rooms[beam.room as usize].doors;
            for door_id in first..end {
                let door = &map.doors[door_id as usize];
                if door.into == came_from {
                    continue;
                }
                let Some(seen) = pass(root.at, beam.sides, door) else {
                    continue;
                };
                if root.far + length(sub(nearest(root.at, &door.ends), root.at)) > self.reach {
                    continue;
                }
                let middle = between(seen.part[0], seen.part[1], 0.5);
                let taken = self.shut.loss(door_id)[1] + self.across(map, &beam, middle)[1];
                let shut = beam.shut + taken * DETOUR;
                let far = root.far + shut;
                let reached = &mut known.doors[door_id as usize];
                if reached.is_shorter(&root, far, &door.ends, &seen.part) {
                    continue;
                }
                let level = beam.level && (door.low..=door.high).contains(&root.height);
                // Rooms give a little, so one can reach over another, and a
                // way could lead around through both for ever.
                let before = &mut known.beams[door_id as usize];
                before.retain(|beam| self.beams[*beam as usize].root == id);
                let sees_all = |sides| seen.sides.iter().all(|side| is_between(sides, *side));
                let as_good = before.iter().filter(|beam| {
                    let beam = &self.beams[**beam as usize];
                    beam.sides.is_none_or(sees_all) && beam.level >= level && beam.shut <= shut
                });
                if as_good.count() >= if level { 1 } else { SAME } {
                    continue;
                }
                before.push(self.beams.len() as u32);
                if level {
                    reached.add(&root, far, &door.ends, &seen.part);
                }
                let through = self.beams.len() as u32;
                self.beams.push(Beam {
                    root: id,
                    room: door.into,
                    door: door_id,
                    from: at as u32,
                    sides: Some(seen.sides),
                    level,
                    shut,
                });
                if root.bends >= MOST_BENDS {
                    continue;
                }
                for (end, side) in [(0, Side::Right), (1, Side::Left)] {
                    if seen.ends[end] && door.corner[end] {
                        self.turn(map, through, door.ends[end], side, known, next);
                    }
                }
                if door.fold {
                    // Where the edge is closest.
                    let at = nearest(root.at, &seen.part);
                    self.turn(map, through, at, Side::Any, known, next);
                }
            }
            at += 1;
        }
    }

    /// Go on around `at`, in the opening `beam` came through.
    fn turn(
        &self,
        map: &Map,
        beam: u32,
        at: Plan,
        side: Side,
        known: &mut Known,
        next: &mut BinaryHeap<Next>,
    ) {
        let entered = self.beams[beam as usize];
        let door = &map.doors[entered.door as usize];
        let old = self.roots[entered.root as usize];
        let ahead = sub(at, old.at);
        let plan = length(ahead);
        if plan < 1e-3 && side != Side::Any {
            return;
        }
        let edge = Gate {
            along: 0.0,
            low: door.low,
            high: door.high,
            indoors: false,
        };
        let way = self.way(map, beam, at, edge);
        let far = way.length;
        if far > self.reach {
            return;
        }
        // Into the shadow: from straight on to nearly back, on the side of
        // the corner.
        let back = |turned: f32| [-ahead[0] - turned * ahead[1], -ahead[1] + turned * ahead[0]];
        let sides = match side {
            Side::Right => Some([back(-1e-3), ahead]),
            Side::Left => Some([ahead, back(1e-3)]),
            Side::Any => None,
        };
        let root = Root {
            at,
            height: way.points[way.points.len() - 1][1],
            far,
            shut: entered.shut,
            beam,
            bends: old.bends + 1,
        };
        let far = far + entered.shut;
        let corner = (at.map(|v| (v * 16.0).round() as i32), entered.room, side);
        let best = known.corners.entry(corner).or_insert(f32::INFINITY);
        if far < *best - 1e-3 {
            *best = far;
            next.push(Next {
                far,
                corner,
                root,
                room: entered.room,
                sides,
            });
        }
    }

    fn sort_beams(&mut self) {
        let mut order: Vec<u32> = (0..self.beams.len() as u32).collect();
        order.sort_unstable_by_key(|beam| self.beams[*beam as usize].room);
        let mut at = 0;
        while at < order.len() {
            let room = self.beams[order[at] as usize].room;
            let count = order[at..].partition_point(|beam| self.beams[*beam as usize].room == room);
            self.rooms[room as usize] = (at as u32, (at + count) as u32);
            at += count;
        }
        self.order = order;
    }

    /// How a sound at `place` arrives. `None`: no way is open to it within
    /// the search's reach.
    pub fn arrival(&self, map: &Map, place: [f64; 3]) -> Option<Arrival> {
        let (room, inside) = map.room_at(map.local(place))?;
        let plan = [inside[0], inside[2]];
        let mut tried: [(f32, u32); TRIED] = [(f32::INFINITY, NONE); TRIED];
        let (first, end) = self.rooms[room as usize];
        for id in &self.order[first as usize..end as usize] {
            let beam = &self.beams[*id as usize];
            let root = &self.roots[beam.root as usize];
            let to = sub(plan, root.at);
            let is_seen = beam.sides.is_none_or(|sides| is_between(sides, to));
            let far = root.far + length(to);
            let mut way = (far + beam.shut, *id);
            if is_seen {
                way.0 += self.across(map, beam, plan)[1] * DETOUR;
            }
            if is_seen && far <= self.reach {
                for best in &mut tried {
                    if way.0 < best.0 {
                        std::mem::swap(best, &mut way);
                    }
                }
            }
        }
        let height = Gate {
            along: 0.0,
            low: inside[1],
            high: inside[1],
            indoors: false,
        };
        let ways = tried.iter().filter(|(_, beam)| *beam != NONE);
        let best = ways
            .map(|(_, beam)| self.way(map, *beam, plan, height))
            .filter(|way| way.length <= self.reach)
            .min_by(|a, b| a.counted().total_cmp(&b.counted()))?;
        Some(best.arrival(map, place))
    }

    /// The share of its reach within which a search knows what is heard.
    /// Further away it guesses, by the straight line.
    pub const KNOWN: f32 = 0.75;

    /// What is heard of a sound at `place`, however far away it is.
    pub fn hear(&self, map: &Map, place: [f64; 3]) -> Heard {
        let clear = Heard::clear(place);
        let there = map.local(place);
        let away = [0, 1, 2].map(|i| there[i] - self.listener[i]);
        let far = away[0].hypot(away[2]);
        // What is further than the search went arrives as it would from where
        // the straight line to it leaves the part that is known.
        let edge = self.reach * Self::KNOWN;
        let inside = (edge / far.max(1e-3)).min(1.0);
        let near = [0, 1, 2].map(|i| self.listener[i] + away[i] * inside);
        let rest = f64::from(distance(near, there));
        let between = map.between(self.listener, near);
        if between.is_clear() && self.shut.is_empty() {
            return clear;
        }
        let walls = between.loss();
        let doors = self.shut.between(self.listener, near);
        let through = [0, 1, 2].map(|band| walls[band] + doors[band]);
        let Some(around) = self.arrival(map, map.world(near)) else {
            return Heard {
                loss: through,
                ..clear
            };
        };
        if around.is_direct() {
            // It passes what is too thin for its length to count, and doors.
            return Heard {
                loss: around.loss,
                ..clear
            };
        }
        let around = Heard {
            from: around.from,
            before: around.before + rest,
            loss: around.loss,
            echo: 1.0,
        };
        let through = Heard {
            loss: through,
            ..clear
        };
        around.and(&through, map.world(self.listener))
    }

    /// Decibels that what stands across the box of `beam` takes on the
    /// straight way from its root to `exit`, in or at the edge of that box.
    fn across(&self, map: &Map, beam: &Beam, exit: Plan) -> [f32; 3] {
        if !self.shut.has_screens() {
            return [0.0; 3];
        }
        let root = self.roots[beam.root as usize].at;
        let entry = match beam.door {
            NONE => root,
            door => between(
                exit,
                root,
                crossing(exit, root, &map.doors[door as usize].ends),
            ),
        };
        self.shut.across(beam.room, entry, exit)
    }

    /// The way from the listener along `beam` to `end`, taut: the openings
    /// and corners before it in order, unrolled onto one plane so that only
    /// heights are left to find.
    fn way(&self, map: &Map, beam: u32, end: Plan, height: Gate) -> Way {
        // Back to front.
        let mut gates = vec![height];
        let mut corners = vec![(0.0, end)];
        let (mut at, mut target, mut along) = (beam, end, 0.0);
        let mut shut = [0.0f32; 3];
        while at != NONE {
            let root = self.roots[self.beams[at as usize].root as usize];
            let line = sub(root.at, target);
            let plan = length(line);
            let mut last = at;
            // Where it leaves each box.
            let mut exit = target;
            while last != NONE {
                let beam = &self.beams[last as usize];
                let across = self.across(map, beam, exit);
                shut = [0, 1, 2].map(|band| shut[band] + across[band]);
                if beam.door != NONE {
                    let door = &map.doors[beam.door as usize];
                    let taken = self.shut.loss(beam.door);
                    shut = [0, 1, 2].map(|band| shut[band] + taken[band]);
                    let t = crossing(target, root.at, &door.ends);
                    exit = between(target, root.at, t);
                    gates.push(Gate {
                        along: along + t * plan,
                        low: door.low,
                        high: door.high,
                        indoors: [door.into, self.beams[beam.from as usize].room]
                            .iter()
                            .any(|room| map.rooms[*room as usize].high.is_finite()),
                    });
                }
                last = beam.from;
            }
            along += plan;
            corners.push((along, root.at));
            (target, at) = (root.at, root.beam);
        }
        gates.reverse();
        corners.reverse();
        for gate in &mut gates {
            gate.along = along - gate.along;
        }
        for corner in &mut corners {
            corner.0 = along - corner.0;
        }
        Way {
            shut,
            ..Way::taut(self.listener[1], &gates, corners)
        }
    }
}

/// How far from `a` towards `b` the line of an opening is.
fn crossing(a: Plan, b: Plan, ends: &[Plan; 2]) -> f32 {
    // An opening lies along x or z.
    let axis = usize::from(ends[0][0] != ends[1][0]);
    let along = b[axis] - a[axis];
    if along.abs() < 1e-6 {
        0.5
    } else {
        ((ends[0][axis] - a[axis]) / along).clamp(0.0, 1.0)
    }
}

/// The place of an opening closest to `from`.
fn nearest(from: Plan, ends: &[Plan; 2]) -> Plan {
    let line = sub(ends[1], ends[0]);
    let t = dot(sub(from, ends[0]), line) / dot(line, line).max(1e-9);
    between(ends[0], ends[1], t.clamp(0.0, 1.0))
}

/// What is seen through an opening.
struct Seen {
    /// The sides beyond it.
    sides: [Plan; 2],
    /// The part of it in sight.
    part: [Plan; 2],
    /// Whether each of its ends is.
    ends: [bool; 2],
}

/// What is seen from `from`, between `sides`, through `door`.
fn pass(from: Plan, sides: Option<[Plan; 2]>, door: &Door) -> Option<Seen> {
    const EDGE: f32 = 1e-4;
    let [right, left] = door.ends.map(|end| sub(end, from));
    let ahead = cross(right, left);
    let width = length(sub(left, right));
    if ahead < -EDGE * width {
        // It is passed the other way.
        return None;
    }
    if ahead < EDGE * width {
        // On its line. One beside it goes along the wall to its near end.
        let line = sub(left, right);
        let t = -dot(right, line) / dot(line, line).max(1e-9);
        let slack = 1e-3 / width;
        if !(-slack..=1.0 + slack).contains(&t) {
            let near = usize::from(t > 1.0);
            let to = [right, left][near];
            let is_seen = sides.is_none_or(|sides| is_between(sides, to));
            return is_seen.then(|| Seen {
                sides: [to; 2],
                part: [door.ends[near]; 2],
                ends: [near == 0, near == 1],
            });
        }
        // One in it sees all beyond.
        let to_left = line.map(|v| v / width);
        let to_right = to_left.map(|v| -v);
        let normal = [to_left[1], -to_left[0]];
        let [mut r, mut l] = sides.unwrap_or([to_right, to_left]);
        if dot(normal, r) < 0.0 {
            r = to_right;
        }
        if dot(normal, l) < 0.0 {
            l = to_left;
        }
        let ends = [right, left]
            .map(|to| length(to) > 1e-3 && sides.is_none_or(|sides| is_between(sides, to)));
        return (sides.is_none() || cross(r, l) > 1e-6).then_some(Seen {
            sides: [r, l],
            part: [from; 2],
            ends,
        });
    }
    let mut seen = Seen {
        sides: [right, left],
        part: door.ends,
        ends: [true; 2],
    };
    let Some([r, l]) = sides else {
        return Some(seen);
    };
    // The part of the door between the sides.
    let (mut from_t, mut to_t) = (0.0f32, 1.0f32);
    for (at_right, at_left) in [
        (cross(r, right), cross(r, left)),
        (cross(right, l), cross(left, l)),
    ] {
        let edge = EDGE * width.max(1.0);
        if at_right < -edge && at_left < -edge {
            return None;
        }
        if at_right < -edge {
            from_t = from_t.max(at_right / (at_right - at_left));
            seen.ends[0] = false;
        } else if at_left < -edge {
            to_t = to_t.min(at_right / (at_right - at_left));
            seen.ends[1] = false;
        }
    }
    if to_t - from_t < 1e-4 {
        return None;
    }
    seen.sides = [from_t, to_t].map(|t| between(right, left, t));
    seen.part = [from_t, to_t].map(|t| between(door.ends[0], door.ends[1], t));
    Some(seen)
}

/// Whether `to` is between two sides, or a little beyond them: what is on the
/// edge between two beams is in one of them.
fn is_between([right, left]: [Plan; 2], to: Plan) -> bool {
    let edge = |side: Plan| -(1e-3 * length(to) + 1e-4) * length(side);
    cross(right, to) >= edge(right) && cross(to, left) >= edge(left)
}

/// A way sound takes, from the listener to its end.
struct Way {
    length: f32,
    /// Every place it bends at, the listener first and its end last.
    points: Vec<[f32; 3]>,
    /// Whether each is indoors.
    indoors: Vec<bool>,
    /// Decibels its shut doors take.
    shut: [f32; 3],
}

impl Arrival {
    pub fn is_direct(&self) -> bool {
        self.bends == 0
    }
}

impl Way {
    /// A string from the height `start` through `gates`, pulled tight.
    /// `corners` are the places it turns at in plan, by how far along they
    /// are, both ends among them.
    fn taut(start: f32, gates: &[Gate], corners: Vec<(f32, Plan)>) -> Self {
        // Where it changes its slope: over sills and under lintels.
        let mut heights = vec![(0.0f32, start)];
        let mut next = 0;
        while next < gates.len() {
            let (from, y) = heights[heights.len() - 1];
            // The slopes that pass every gate so far, and what limits them.
            let mut low = (f32::NEG_INFINITY, 0.0, 0.0, next);
            let mut high = (f32::INFINITY, 0.0, 0.0, next);
            let mut bent = None;
            for (i, gate) in gates.iter().enumerate().skip(next) {
                let ahead = (gate.along - from).max(1e-4);
                let up = (gate.high - y) / ahead;
                let down = (gate.low - y) / ahead;
                if up < low.0 {
                    bent = Some(low);
                    break;
                }
                if down > high.0 {
                    bent = Some(high);
                    break;
                }
                if down > low.0 {
                    low = (down, gate.along, gate.low, i);
                }
                if up < high.0 {
                    high = (up, gate.along, gate.high, i);
                }
            }
            let Some((_, along, height, i)) = bent else {
                let end = gates[gates.len() - 1].along;
                let slope = 0.0f32.clamp(low.0, high.0);
                heights.push((end, y + slope * (end - from)));
                break;
            };
            heights.push((along, height));
            next = i + 1;
        }
        let end = heights[heights.len() - 1].0;
        let plan = |along: f32| {
            let after = corners.partition_point(|(there, _)| *there <= along);
            let (a, b) = (
                corners[after.saturating_sub(1)],
                corners[after.min(corners.len() - 1)],
            );
            let t = (along - a.0) / (b.0 - a.0).max(1e-6);
            between(a.1, b.1, t.clamp(0.0, 1.0))
        };
        // Everywhere it bends, one way or the other. The edge of a floor is
        // two heights at one place.
        let mut stops: Vec<(f32, f32)> = heights.clone();
        for (along, _) in &corners {
            let along = along.min(end);
            if !heights.iter().any(|stop| (stop.0 - along).abs() < 1e-3) {
                let after = heights.partition_point(|(there, _)| *there <= along);
                let (a, b) = (heights[after - 1], heights[after]);
                let y = a.1 + (b.1 - a.1) * (along - a.0) / (b.0 - a.0);
                stops.push((along, y));
            }
        }
        // It keeps the order of the heights at one place.
        stops.sort_by(|a, b| a.0.total_cmp(&b.0));
        let points: Vec<[f32; 3]> = stops
            .iter()
            .map(|(along, y)| {
                let [x, z] = plan(*along);
                [x, *y, z]
            })
            .collect();
        let length = points.windows(2).map(|p| distance(p[0], p[1])).sum();
        // What a point is at is the opening closest to it along the way.
        let near = |(along, _): &(f32, f32)| {
            let off = |gate: &&Gate| (gate.along - along).abs();
            let gate = gates.iter().min_by(|a, b| off(a).total_cmp(&off(b)));
            gate.is_some_and(|gate| gate.indoors)
        };
        let indoors = stops.iter().map(near).collect();
        Self {
            length,
            points,
            indoors,
            shut: [0.0; 3],
        }
    }

    /// Its length, shut doors counted.
    fn counted(&self) -> f32 {
        self.length + self.shut[1] * DETOUR
    }

    /// `end` is where it ends: the place of the sound itself.
    fn arrival(&self, map: &Map, end: [f64; 3]) -> Arrival {
        let mut arrival = Arrival {
            from: end,
            before: 0.0,
            loss: self.shut,
            bends: 0,
        };
        // The legs between bends.
        let mut corners: Vec<(usize, f32)> = Vec::new();
        for (i, points) in self.points.windows(3).enumerate() {
            let angle = bend(points[0], points[1], points[2]);
            if angle > STRAIGHT {
                corners.push((i + 1, angle));
            }
        }
        let leg = |from: usize, to: usize| -> f32 {
            let points = self.points[from..=to].windows(2);
            points.map(|p| distance(p[0], p[1])).sum()
        };
        for (n, (at, angle)) in corners.iter().enumerate() {
            let before = n.checked_sub(1).map_or(0, |n| corners[n].0);
            let after = corners.get(n + 1).map_or(self.points.len() - 1, |c| c.0);
            let taken = loss::around(*angle, leg(before, *at), leg(*at, after), self.indoors[*at]);
            for (sum, taken) in arrival.loss.iter_mut().zip(taken) {
                *sum += taken;
            }
        }
        if let Some((first, _)) = corners.first() {
            arrival.from = map.world(self.points[*first]);
            arrival.before = f64::from(leg(*first, self.points.len() - 1));
            arrival.bends = corners.len() as u32;
        }
        arrival
    }
}

fn distance(a: [f32; 3], b: [f32; 3]) -> f32 {
    [0, 1, 2]
        .map(|i| (b[i] - a[i]).powi(2))
        .iter()
        .sum::<f32>()
        .sqrt()
}

/// The angle a way turns by at `b`.
pub(crate) fn bend(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> f32 {
    let (u, v) = (
        [0, 1, 2].map(|i| b[i] - a[i]),
        [0, 1, 2].map(|i| c[i] - b[i]),
    );
    let along: f32 = (0..3).map(|i| u[i] * v[i]).sum();
    let across = [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ];
    across
        .iter()
        .map(|v| v * v)
        .sum::<f32>()
        .sqrt()
        .atan2(along)
}

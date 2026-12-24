//! Levels made of blocks, and the exact shortest way through them to compare
//! with.
#![allow(dead_code)]

use std::sync::Arc;

use quasar_space::{COLUMN, COLUMNS, Map, Panel, Solid, Stuff, TILE, Tile};

pub struct Random(pub u64);

impl Random {
    pub fn next(&mut self, low: f64, high: f64) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        low + (high - low) * (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// A solid block.
#[derive(Clone, Copy, Debug)]
pub struct Block {
    pub min: [f64; 3],
    pub max: [f64; 3],
}

pub fn block(min: [f64; 3], max: [f64; 3]) -> Block {
    Block { min, max }
}

/// The open space around `blocks`, on ground at 0 and under `ceiling`, over
/// the tiles from 0 to `tiles` along x and z.
pub fn map(blocks: &[Block], ceiling: f64, tiles: i32) -> Map {
    let places = (0..tiles).flat_map(|z| (0..tiles).map(move |x| [x, z]));
    Map::new(places.map(|place| (place, Arc::new(tile(blocks, ceiling, place)))))
}

pub fn tile(blocks: &[Block], ceiling: f64, place: [i32; 2]) -> Tile {
    let corner = place.map(|v| f64::from(v) * TILE);
    let near: Vec<&Block> = blocks
        .iter()
        .filter(|b| (0..2).all(|i| b.max[i * 2] > corner[i] && b.min[i * 2] < corner[i] + TILE))
        .collect();
    Tile::new(|column| {
        for z in 0..COLUMNS {
            for x in 0..COLUMNS {
                let at = [
                    corner[0] + (x as f64 + 0.5) * COLUMN,
                    corner[1] + (z as f64 + 0.5) * COLUMN,
                ];
                let over =
                    |b: &&&Block| (0..2).all(|i| b.min[i * 2] < at[i] && at[i] < b.max[i * 2]);
                let mut solid: Vec<[f64; 2]> = near
                    .iter()
                    .filter(over)
                    .map(|b| [b.min[1], b.max[1]])
                    .collect();
                solid.sort_by(|a, b| a[0].total_cmp(&b[0]));
                let (mut open, mut floor) = (Vec::new(), 0.0f64);
                for [low, high] in solid {
                    if low > floor {
                        open.push([floor, low]);
                    }
                    floor = floor.max(high);
                }
                if floor < ceiling {
                    open.push([floor, ceiling]);
                }
                column(&open);
            }
        }
    })
}

const TILES: i32 = 3;
/// The ceiling of `map_of`, and the height of ears there.
pub const HIGH: f64 = 3.0;
pub const EARS: f64 = 1.5;

/// Ground at 0 and a ceiling, all of `stuff`, with what `solid` adds at an x
/// and z, and `panels`.
pub fn map_of(
    stuff: Stuff,
    solid: impl Fn(f64, f64) -> Option<Stuff>,
    panels: impl IntoIterator<Item = Panel>,
) -> Map {
    let panels: Vec<Panel> = panels.into_iter().collect();
    let places = (0..TILES).flat_map(|z| (0..TILES).map(move |x| [x, z]));
    Map::new(places.map(|place| {
        let columns = |column: &mut dyn FnMut(&[Solid])| {
            for index in 0..COLUMNS * COLUMNS {
                let at = [index % COLUMNS, index / COLUMNS];
                let [x, z] =
                    [0, 1].map(|i| f64::from(place[i]) * TILE + (at[i] as f64 + 0.5) * COLUMN);
                let piece = |low, high, stuff| Solid { low, high, stuff };
                let mut solids = vec![piece(f64::NEG_INFINITY, 0.0, stuff)];
                solids.extend(solid(x, z).map(|stuff| piece(0.0, HIGH, stuff)));
                solids.push(piece(HIGH, f64::INFINITY, stuff));
                column(&solids);
            }
        };
        (place, Arc::new(Tile::of(place, columns, panels.clone())))
    }))
}

/// A wall from one place in plan to another, from the ground up.
pub fn panel(a: [f64; 2], b: [f64; 2], high: f64, metres: f32, stuff: Stuff) -> Panel {
    let corner = |[x, z]: [f64; 2], y| [x, y, z];
    Panel {
        corners: [
            corner(a, 0.0),
            corner(b, 0.0),
            corner(b, high),
            corner(a, high),
        ],
        metres,
        stuff,
    }
}

/// `count` by `count` rooms 8 m wide, with walls half a metre thick and a door
/// in most of them.
pub fn rooms(count: usize, seed: u64) -> Vec<Block> {
    const ROOM: f64 = 8.0;
    let mut random = Random(seed * 7919 + 1);
    let mut walls = Vec::new();
    let size = count as f64 * ROOM;
    let mut wall = |a: [f64; 2], b: [f64; 2]| {
        walls.push(block(
            [a[0] - 0.25, 0.0, a[1] - 0.25],
            [b[0] + 0.25, 4.0, b[1] + 0.25],
        ));
    };
    for line in 0..=count {
        let at = line as f64 * ROOM;
        for room in 0..count {
            let (from, to) = (room as f64 * ROOM, (room + 1) as f64 * ROOM);
            let outside = line == 0 || line == count;
            for along_x in [true, false] {
                let place = |v: f64| if along_x { [v, at] } else { [at, v] };
                if outside || random.next(0.0, 1.0) < 0.25 {
                    wall(place(from), place(to));
                } else {
                    let width = random.next(1.0, 2.5);
                    let door = random.next(from + 1.0, to - 1.0 - width);
                    wall(place(from), place(door - 0.25));
                    wall(place(door + width + 0.25), place(to));
                }
            }
        }
    }
    let _ = size;
    walls
}

fn crosses(b: &Block, p: [f64; 2], q: [f64; 2]) -> bool {
    let (mut from, mut to) = (0.0f64, 1.0f64);
    for i in 0..2 {
        let (low, high) = (b.min[i * 2] + 1e-6, b.max[i * 2] - 1e-6);
        let along = q[i] - p[i];
        if along.abs() < 1e-12 {
            if p[i] <= low || p[i] >= high {
                return false;
            }
        } else {
            let (a, b) = ((low - p[i]) / along, (high - p[i]) / along);
            from = from.max(a.min(b));
            to = to.min(a.max(b));
        }
    }
    from < to
}

/// From `listener` to each of `ends` in plan: how long the shortest way is,
/// and the first place it bends at (or its end).
pub fn exact(blocks: &[Block], listener: [f64; 2], ends: &[[f64; 2]]) -> Vec<(f64, [f64; 2])> {
    let sees = |p, q| !blocks.iter().any(|b| crosses(b, p, q));
    let far = |a: [f64; 2], b: [f64; 2]| (a[0] - b[0]).hypot(a[1] - b[1]);
    let mut points = vec![listener];
    for b in blocks {
        for (x, z) in [
            (b.min[0], b.min[2]),
            (b.max[0], b.min[2]),
            (b.min[0], b.max[2]),
            (b.max[0], b.max[2]),
        ] {
            points.push([x, z]);
        }
    }
    let inside = |p: &[f64; 2]| {
        let within =
            |b: &Block| (0..2).all(|i| b.min[i * 2] + 1e-6 < p[i] && p[i] < b.max[i * 2] - 1e-6);
        !blocks.iter().any(within)
    };
    points.retain(inside);
    let mut best = vec![(f64::INFINITY, [0.0; 2]); points.len()];
    let mut done = vec![false; points.len()];
    best[0].0 = 0.0;
    while let Some(at) = (0..points.len())
        .filter(|i| !done[*i] && best[*i].0.is_finite())
        .min_by(|a, b| best[*a].0.total_cmp(&best[*b].0))
    {
        done[at] = true;
        for to in 0..points.len() {
            let length = best[at].0 + far(points[at], points[to]);
            if !done[to] && length < best[to].0 && sees(points[at], points[to]) {
                best[to] = (length, if at == 0 { points[to] } else { best[at].1 });
            }
        }
    }
    let to_end = |end: &[f64; 2]| {
        let mut least = (f64::INFINITY, [0.0; 2]);
        for (i, point) in points.iter().enumerate() {
            let length = best[i].0 + far(*point, *end);
            if length < least.0 && sees(*point, *end) {
                least = (length, if i == 0 { *end } else { best[i].1 });
            }
        }
        least
    };
    ends.iter().map(to_end).collect()
}

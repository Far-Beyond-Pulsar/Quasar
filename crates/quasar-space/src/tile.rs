//! A square of the level cut into boxes of open space.

use crate::stuff::{Between, Stuff};

/// The width of a tile.
pub const TILE: f64 = 16.0;
/// Columns along each side of a tile.
pub const COLUMNS: usize = 128;
/// The width of a column. A wall that is thinner may stand between two: it is
/// a [`Panel`].
pub const COLUMN: f64 = TILE / COLUMNS as f64;

/// Open space lower than this is a crack.
const LOWEST: f32 = 0.1;

/// Columns across what sound does not notice: 1.25 m, the length of its waves
/// at 275 Hz.
const POST: usize = 10;

/// Boxes a tile of rooms or hills has at most. One with more is a cave, whose
/// curved walls are followed in steps of `COARSE` columns.
const PLAIN: usize = 128;
const COARSE: usize = 4;

pub(crate) const NONE: u32 = u32::MAX;

/// The tile that holds a point.
pub fn tile_at(x: f64, z: f64) -> [i32; 2] {
    [x, z].map(|v| (v / TILE).floor() as i32)
}

/// Open space: a rectangle of columns, in columns of the tile, and heights.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Open {
    pub min: [u32; 2],
    pub max: [u32; 2],
    pub low: f32,
    /// Infinity under the sky.
    pub high: f32,
}

/// An open stretch of one column, and the box it is part of.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Span {
    pub low: f32,
    pub high: f32,
    pub open: u32,
}

/// A solid stretch of a column.
#[derive(Clone, Copy, Debug)]
pub struct Solid {
    pub low: f64,
    pub high: f64,
    pub stuff: Stuff,
}

/// Something flat that stands upright and is thinner than a column is wide: a
/// pane, a fence, a curtain, or a part of one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Panel {
    /// Around its middle, in the world's frame. A triangle has one twice.
    pub corners: [[f64; 3]; 4],
    /// How thick it is.
    pub metres: f32,
    pub stuff: Stuff,
}

/// A solid stretch of a column, by the number of what it is made of.
#[derive(Clone, Copy, Debug)]
struct Piece {
    low: f32,
    high: f32,
    stuff: u32,
}

/// Where a panel stands in a column.
#[derive(Clone, Copy, Debug)]
struct Stand {
    column: u32,
    low: f32,
    high: f32,
    stuff: u32,
}

/// What is in each column, lowest first.
#[derive(Clone, Debug)]
struct Columns<T> {
    all: Vec<T>,
    /// Where each column's start, x fastest, and the end.
    starts: Vec<u32>,
}

impl<T> Default for Columns<T> {
    fn default() -> Self {
        Self {
            all: Vec::new(),
            starts: Vec::new(),
        }
    }
}

impl<T: Copy> Columns<T> {
    /// Those of the next column follow.
    fn next(&mut self) {
        self.starts.push(self.all.len() as u32);
    }

    /// After the last one.
    fn end(&mut self) {
        self.starts
            .resize(COLUMNS * COLUMNS + 1, self.all.len() as u32);
    }

    fn of(&self, column: usize) -> &[T] {
        &self.all[self.starts[column] as usize..self.starts[column + 1] as usize]
    }

    /// Each column as column `instead` of it was.
    fn swap(&mut self, instead: &[u32]) {
        let old = std::mem::take(self);
        for from in instead {
            self.next();
            self.all.extend_from_slice(old.of(*from as usize));
        }
        self.end();
    }
}

/// A tile's boxes.
#[derive(Clone, Debug, Default)]
pub struct Tile {
    pub(crate) boxes: Vec<Open>,
    spans: Columns<Span>,
    /// What is solid, but for the panels.
    pieces: Columns<Piece>,
    /// The panels in the tile, also in part.
    pub(crate) panels: Vec<Panel>,
    /// By column, lowest first.
    stands: Vec<Stand>,
    /// All that anything here is made of, and what a metre of it weighs.
    stuffs: Vec<(Stuff, [f32; 3])>,
}

/// How much two stretches of open space may differ in height and be one box.
/// What is higher takes coarser steps: a kerb matters under a table and not
/// under the sky.
pub(crate) fn give(low: f32, high: f32) -> f32 {
    ((high - low) * 0.15).clamp(0.3, 2.0)
}

/// Heights within `give` of each other, or without end on the same side.
fn near(a: f32, b: f32, give: f32) -> bool {
    a == b || (a - b).abs() <= give
}

impl Tile {
    /// `columns` gives the open height intervals of every column, lowest
    /// first, x fastest: `COLUMNS * COLUMNS` of them. What is around them is
    /// solid.
    pub fn new(columns: impl FnOnce(&mut dyn FnMut(&[[f64; 2]]))) -> Self {
        let mut tile = Self::default();
        let mut solids = Vec::new();
        columns(&mut |open| {
            solids.clear();
            let mut low = f64::NEG_INFINITY;
            let ends = open.iter().copied().chain([[f64::INFINITY; 2]]);
            for [from, to] in ends {
                solids.push(Solid {
                    low,
                    high: from,
                    stuff: Stuff::UNKNOWN,
                });
                low = to;
            }
            tile.add(open, &solids);
        });
        tile.finish();
        tile
    }

    /// The tile at `place`. `columns` gives what is solid in every column,
    /// lowest first and none over another, x fastest: `COLUMNS * COLUMNS` of
    /// them. What is over the lowest and not solid is open. A column with
    /// nothing in it is open all the way: a level that still loads, or past
    /// its end.
    pub fn of(
        place: [i32; 2],
        columns: impl FnOnce(&mut dyn FnMut(&[Solid])),
        panels: Vec<Panel>,
    ) -> Self {
        let mut tile = Self::default();
        let mut open = Vec::new();
        columns(&mut |solids| {
            open.clear();
            let mut low = f64::NEG_INFINITY;
            for (i, solid) in solids.iter().enumerate() {
                if i > 0 && solid.low > low {
                    open.push([low, solid.low]);
                }
                low = solid.high;
            }
            if low < f64::INFINITY {
                open.push([low, f64::INFINITY]);
            }
            tile.add(&open, solids);
        });
        tile.spans.end();
        tile.pieces.end();
        tile.stand(place, panels);
        tile.finish();
        tile
    }

    /// The next column.
    fn add(&mut self, open: &[[f64; 2]], solids: &[Solid]) {
        self.spans.next();
        let spans = open.iter().map(|[low, high]| Span {
            low: *low as f32,
            high: *high as f32,
            open: NONE,
        });
        self.spans
            .all
            .extend(spans.filter(|span| span.high - span.low > LOWEST));
        self.pieces.next();
        for solid in solids.iter().filter(|solid| solid.low < solid.high) {
            let stuff = self.number(&solid.stuff);
            self.pieces.all.push(Piece {
                low: solid.low as f32,
                high: solid.high as f32,
                stuff,
            });
        }
    }

    fn number(&mut self, stuff: &Stuff) -> u32 {
        let known = self.stuffs.iter().rposition(|(known, _)| known == stuff);
        let number = known.unwrap_or_else(|| {
            self.stuffs.push((*stuff, stuff.weight()));
            self.stuffs.len() - 1
        });
        number as u32
    }

    fn finish(&mut self) {
        self.spans.end();
        self.pieces.end();
        self.drop_posts();
        self.cut();
        if self.boxes.len() > PLAIN {
            self.coarsen();
            self.cut();
        }
    }

    /// Put `panels` where they stand: the columns their middle goes through
    /// are shut there. Those of the columns that met the panel themselves have
    /// it no more: it counts once, and as thick as it is.
    fn stand(&mut self, place: [i32; 2], panels: Vec<Panel>) {
        for panel in panels {
            let stuff = self.number(&panel.stuff);
            let before = self.stands.len();
            panel.columns(place, |column, [low, high]| {
                self.stands.push(Stand {
                    column: column as u32,
                    low,
                    high,
                    stuff,
                });
            });
            if self.stands.len() > before {
                self.panels.push(panel);
            }
        }
        if self.stands.is_empty() {
            return;
        }
        let order = |a: &Stand, b: &Stand| a.column.cmp(&b.column).then(a.low.total_cmp(&b.low));
        self.stands.sort_unstable_by(order);
        let (mut spans, mut pieces) = (Columns::default(), Columns::default());
        for column in 0..COLUMNS * COLUMNS {
            spans.next();
            pieces.next();
            let stands = self.stands_of(column);
            for piece in self.pieces.of(column) {
                let mut low = piece.low;
                let same = stands.iter().filter(|stand| stand.stuff == piece.stuff);
                let ends = same.map(|stand| (stand.low, stand.high));
                for (from, to) in ends.chain([(piece.high, piece.high)]) {
                    let high = from.min(piece.high);
                    if low < high {
                        pieces.all.push(Piece {
                            low,
                            high,
                            ..*piece
                        });
                    }
                    low = low.max(to);
                }
            }
            for span in self.spans.of(column) {
                let mut low = span.low;
                let ends = stands.iter().map(|stand| (stand.low, stand.high));
                for (from, to) in ends.chain([(span.high, span.high)]) {
                    let high = from.min(span.high);
                    if high - low > LOWEST {
                        spans.all.push(Span { low, high, ..*span });
                    }
                    low = low.max(to);
                }
            }
        }
        spans.end();
        pieces.end();
        (self.spans, self.pieces) = (spans, pieces);
    }

    fn stands_of(&self, column: usize) -> &[Stand] {
        let column = column as u32;
        let first = self.stands.partition_point(|stand| stand.column < column);
        let count = self.stands[first..].partition_point(|stand| stand.column == column);
        &self.stands[first..first + count]
    }

    /// What is solid at the height `y` of a column.
    pub(crate) fn stuff_at(&self, x: usize, z: usize, y: f32) -> Option<&Stuff> {
        let column = x + z * COLUMNS;
        let mut stands = self.stands_of(column).iter();
        let stand = stands.find(|stand| stand.low <= y && y <= stand.high);
        let piece = || {
            let mut pieces = self.pieces.of(column).iter();
            pieces.find(|piece| piece.low <= y && y <= piece.high)
        };
        let stuff = stand.map(|stand| stand.stuff);
        let stuff = stuff.or_else(|| piece().map(|piece| piece.stuff));
        stuff.map(|stuff| &self.stuffs[stuff as usize].0)
    }

    /// Add what is solid along a line of `metres` that goes from one height
    /// of a column to another. Its panels are not counted.
    pub(crate) fn between(
        &self,
        [x, z]: [usize; 2],
        [from, to]: [f32; 2],
        metres: f32,
        sum: &mut Between,
    ) {
        let (low, high) = (from.min(to), from.max(to));
        for piece in self.pieces.of(x + z * COLUMNS) {
            let share = if high - low < 1e-6 {
                f32::from(piece.low <= low && low <= piece.high)
            } else {
                (piece.high.min(high) - piece.low.max(low)) / (high - low)
            };
            if share > 0.0 {
                sum.add_weight(&self.stuffs[piece.stuff as usize].1, share * metres);
            }
        }
    }

    /// Everything open above the height `ground`.
    pub fn open(ground: f64) -> Self {
        Self::new(|column| (0..COLUMNS * COLUMNS).for_each(|_| column(&[[ground, f64::INFINITY]])))
    }

    pub(crate) fn column(&self, x: usize, z: usize) -> &[Span] {
        self.spans_of(x + z * COLUMNS)
    }

    /// The box at the height `y` of a column, or the one closest to it.
    pub(crate) fn at(&self, x: usize, z: usize, y: f32) -> Option<(u32, f32)> {
        let off = |span: &Span| (span.low - y).max(y - span.high).max(0.0);
        let spans = self.column(x, z).iter();
        spans
            .map(|span| (span.open, off(span)))
            .min_by(|a, b| a.1.total_cmp(&b.1))
    }

    /// Take out what stands free and is no wider than `POST`: tree trunks,
    /// lamp posts, table legs. Sound goes around them as if they were not
    /// there, and a forest of them would be thousands of openings.
    fn drop_posts(&mut self) {
        // The columns that are alike and together are one patch.
        let mut patch = vec![NONE; COLUMNS * COLUMNS];
        let mut posts = Vec::new();
        let mut members: Vec<usize> = Vec::new();
        for first in 0..patch.len() {
            if patch[first] != NONE {
                continue;
            }
            let id = first as u32;
            patch[first] = id;
            members.clear();
            members.push(first);
            let mut min = [first % COLUMNS, first / COLUMNS];
            let mut max = min;
            let mut at = 0;
            while at < members.len() {
                let here = members[at];
                let place = [here % COLUMNS, here / COLUMNS];
                min = [0, 1].map(|i| min[i].min(place[i]));
                max = [0, 1].map(|i| max[i].max(place[i]));
                for next in beside(here).into_iter().flatten() {
                    if patch[next] == NONE && self.is_alike(here, next) {
                        patch[next] = id;
                        members.push(next);
                    }
                }
                at += 1;
            }
            let is_inside = (0..2).all(|i| min[i] > 0 && max[i] < COLUMNS - 1);
            let is_small = (0..2).all(|i| max[i] - min[i] < POST);
            if is_inside && is_small {
                posts.push((id, members.clone()));
            }
        }
        // What each is replaced by: a column of the one patch around it.
        let mut instead: Vec<u32> = Vec::new();
        for (id, columns) in posts {
            let around = columns.iter().flat_map(|column| beside(*column)).flatten();
            let mut around = around.filter(|column| patch[*column] != id);
            let Some(outside) = around.next() else {
                continue;
            };
            let is_free = around.all(|column| patch[column] == patch[outside]);
            // Its own hole in a floor is no post.
            let is_open = self.metres_open(columns[0]) > self.metres_open(outside);
            if is_free && !is_open {
                if instead.is_empty() {
                    instead = (0..patch.len() as u32).collect();
                }
                for column in columns {
                    instead[column] = outside as u32;
                }
            }
        }
        if instead.is_empty() {
            return;
        }
        self.spans.swap(&instead);
        self.pieces.swap(&instead);
    }

    /// Give each square of columns what is open in all of them. Walls stay,
    /// however thin, and so does what is wide enough to walk through.
    fn coarsen(&mut self) {
        let squares = COLUMNS / COARSE;
        let mut open: Vec<Vec<Span>> = Vec::with_capacity(squares * squares);
        for square in 0..squares * squares {
            let first = (square % squares + square / squares * COLUMNS) * COARSE;
            let mut both = self.spans_of(first).to_vec();
            for i in 1..COARSE * COARSE {
                let column = first + i % COARSE + i / COARSE * COLUMNS;
                let mut next = Vec::with_capacity(both.len());
                for a in &both {
                    for b in self.spans_of(column) {
                        let (low, high) = (a.low.max(b.low), a.high.min(b.high));
                        if high - low > LOWEST {
                            let open = NONE;
                            next.push(Span { low, high, open });
                        }
                    }
                }
                both = next;
            }
            open.push(both);
        }
        self.boxes.clear();
        self.spans = Columns::default();
        for column in 0..COLUMNS * COLUMNS {
            let (x, z) = (column % COLUMNS / COARSE, column / COLUMNS / COARSE);
            self.spans.next();
            self.spans.all.extend_from_slice(&open[x + z * squares]);
        }
        self.spans.end();
    }

    fn spans_of(&self, column: usize) -> &[Span] {
        self.spans.of(column)
    }

    fn metres_open(&self, column: usize) -> f32 {
        // Under the sky the lower ground is the more open.
        let top = |span: &Span| span.high.min(1e4);
        self.spans_of(column).iter().map(|s| top(s) - s.low).sum()
    }

    fn is_alike(&self, a: usize, b: usize) -> bool {
        let (a, b) = (self.spans_of(a), self.spans_of(b));
        a.len() == b.len()
            && a.iter().zip(b).all(|(a, b)| {
                let give = give(a.low, a.high);
                near(a.low, b.low, give) && near(a.high, b.high, give)
            })
    }

    /// Give every span to a box: the longest run along x from the first that
    /// is free, and as many like it along z as there are.
    fn cut(&mut self) {
        for z in 0..COLUMNS {
            for x in 0..COLUMNS {
                let at = x + z * COLUMNS;
                for span in self.spans.starts[at]..self.spans.starts[at + 1] {
                    if self.spans.all[span as usize].open == NONE {
                        self.grow(x, z, span as usize);
                    }
                }
            }
        }
    }

    fn grow(&mut self, x: usize, z: usize, first: usize) {
        let first = self.spans.all[first];
        let give = give(first.low, first.high);
        let like = |tile: &Self, x: usize, z: usize| {
            let at = x + z * COLUMNS;
            let spans = &tile.spans;
            (spans.starts[at] as usize..spans.starts[at + 1] as usize).find(|span| {
                let span = &spans.all[*span];
                span.open == NONE
                    && near(span.low, first.low, give)
                    && near(span.high, first.high, give)
            })
        };
        let mut end_x = x + 1;
        while end_x < COLUMNS && like(self, end_x, z).is_some() {
            end_x += 1;
        }
        let mut end_z = z + 1;
        while end_z < COLUMNS && (x..end_x).all(|x| like(self, x, end_z).is_some()) {
            end_z += 1;
        }
        let mut open = Open {
            min: [x as u32, z as u32],
            max: [end_x as u32, end_z as u32],
            low: first.low,
            high: first.high,
        };
        let id = self.boxes.len() as u32;
        for z in z..end_z {
            for x in x..end_x {
                if let Some(span) = like(self, x, z) {
                    let span = &mut self.spans.all[span];
                    span.open = id;
                    open.low = open.low.min(span.low);
                    open.high = open.high.max(span.high);
                }
            }
        }
        self.boxes.push(open);
    }
}

impl Panel {
    /// The columns of the tile at `place` that its middle goes through, side
    /// by side without a gap, and from where to where it reaches there.
    fn columns(&self, place: [i32; 2], mut visit: impl FnMut(usize, [f32; 2])) {
        let corners = self.corners.map(|corner| {
            let to = |i: usize| (corner[i] - f64::from(place[i / 2]) * TILE) / COLUMN;
            [to(0), corner[1], to(2)]
        });
        let ends = |i: usize| {
            let along = corners.map(|corner| corner[i]);
            let pick = |f: fn(f64, f64) -> f64| along.into_iter().reduce(f).unwrap_or(0.0);
            [pick(f64::min), pick(f64::max)]
        };
        // It is followed along the direction it is longer in.
        let (xs, zs) = (ends(0), ends(2));
        let is_along_x = xs[1] - xs[0] >= zs[1] - zs[0];
        let (u, v) = if is_along_x { (0, 2) } else { (2, 0) };
        let [from, to] = ends(u);
        let (first, last) = if from <= to {
            let corner = |end: f64| corners.iter().find(|corner| corner[u] == end);
            (corner(from), corner(to))
        } else {
            (None, None)
        };
        let (Some(first), Some(last)) = (first, last) else {
            return;
        };
        let slope = (last[v] - first[v]) / (to - from).max(1e-9);
        let side = COLUMNS as f64;
        let begin = (from - 0.5).ceil().clamp(0.0, side) as usize;
        let end = ((to - 0.5).floor() + 1.0).clamp(0.0, side) as usize;
        for along in begin..end {
            let middle = along as f64 + 0.5;
            // Where it is cut across: how high, and how far over.
            let (mut heights, mut over) = ([f64::INFINITY, f64::NEG_INFINITY], [0.0; 2]);
            for (i, a) in corners.iter().enumerate() {
                let b = &corners[(i + 1) % 4];
                let (low, high) = (a[u].min(b[u]), a[u].max(b[u]));
                if !(low..=high).contains(&middle) {
                    continue;
                }
                let t = if high > low {
                    (middle - a[u]) / (b[u] - a[u])
                } else {
                    0.0
                };
                let y = a[1] + (b[1] - a[1]) * t;
                heights = [heights[0].min(y), heights[1].max(y)];
                over = [over[0] + a[v] + (b[v] - a[v]) * t, over[1] + 1.0];
            }
            if heights[0] >= heights[1] {
                continue;
            }
            let over = over[0] / over[1];
            let half = [(from - middle).max(-0.5), (to - middle).min(0.5)];
            let across = half.map(|off| (over + slope * off).floor());
            let [low, high] = [across[0].min(across[1]), across[0].max(across[1])];
            for across in low.max(0.0) as usize..(high + 1.0).clamp(0.0, side) as usize {
                let column = if is_along_x {
                    along + across * COLUMNS
                } else {
                    across + along * COLUMNS
                };
                visit(column, heights.map(|y| y as f32));
            }
        }
    }

    /// The metres of it that a straight line goes through: 0 when it passes.
    /// The line is in the frame of `origin`, x and z.
    pub(crate) fn crossed(&self, a: [f32; 3], b: [f32; 3], origin: [f64; 2]) -> f32 {
        let sub = |a: [f64; 3], b: [f64; 3]| [0, 1, 2].map(|i| a[i] - b[i]);
        let dot = |a: [f64; 3], b: [f64; 3]| -> f64 { (0..3).map(|i| a[i] * b[i]).sum() };
        let cross = |a: [f64; 3], b: [f64; 3]| {
            [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ]
        };
        let [a, b] = [a, b].map(|v| {
            let v = v.map(f64::from);
            [v[0] + origin[0], v[1], v[2] + origin[1]]
        });
        // The diagonals, so that a corner given twice does no harm.
        let c = self.corners;
        let normal = cross(sub(c[2], c[0]), sub(c[3], c[1]));
        let size = dot(normal, normal).sqrt();
        let line = sub(b, a);
        let through = dot(normal, line);
        if size < 1e-12 || through.abs() < 1e-9 * size {
            return 0.0;
        }
        let t = dot(normal, sub(c[0], a)) / through;
        if !(0.0..=1.0).contains(&t) {
            return 0.0;
        }
        let at = [0, 1, 2].map(|i| a[i] + line[i] * t);
        let is_inside = (0..4).all(|i| {
            let edge = sub(c[(i + 1) % 4], c[i]);
            dot(normal, cross(edge, sub(at, c[i]))) >= -1e-9 * size
        });
        if !is_inside {
            return 0.0;
        }
        // One that is grazed is not endless.
        let slant = (through.abs() / (size * dot(line, line).sqrt())).max(0.05);
        self.metres / slant as f32
    }
}

/// The four columns beside one.
fn beside(column: usize) -> [Option<usize>; 4] {
    let (x, z) = (column % COLUMNS, column / COLUMNS);
    [
        (x > 0).then(|| column - 1),
        (x + 1 < COLUMNS).then(|| column + 1),
        (z > 0).then(|| column - COLUMNS),
        (z + 1 < COLUMNS).then(|| column + COLUMNS),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_empty_tile_is_one_box_and_a_wall_makes_more() {
        assert_eq!(Tile::open(2.0).boxes.len(), 1);
        // Not even a floor: a level that still loads, or past its end.
        let nothing = Tile::open(f64::NEG_INFINITY);
        assert_eq!(nothing.boxes.len(), 1);
        assert_eq!(nothing.at(64, 64, 1.0), Some((0, 0.0)));
        // A wall along z with a door, under a ceiling.
        let tile = Tile::new(|column| {
            for z in 0..COLUMNS {
                for x in 0..COLUMNS {
                    let wall = x == 64;
                    let door = (60..68).contains(&z);
                    match (wall, door) {
                        (true, true) => column(&[[0.0, 2.1]]),
                        (true, false) => column(&[]),
                        _ => column(&[[0.0, 3.0]]),
                    }
                }
            }
        });
        let sizes: Vec<_> = tile.boxes.iter().map(|b| (b.min, b.max, b.high)).collect();
        assert_eq!(
            sizes,
            [
                ([0, 0], [64, 128], 3.0),
                ([65, 0], [128, 128], 3.0),
                ([64, 60], [65, 68], 2.1)
            ]
        );
        assert_eq!(tile.at(64, 64, 1.0), Some((2, 0.0)));
        assert_eq!(tile.at(64, 0, 1.0), None);
        assert_eq!(tile.at(0, 0, 4.0), Some((0, 1.0)));
    }

    #[test]
    fn floors_of_two_storeys_are_two_boxes() {
        let tile = Tile::new(|column| {
            (0..COLUMNS * COLUMNS).for_each(|_| column(&[[0.0, 3.0], [3.2, 6.0]]));
        });
        assert_eq!(tile.boxes.len(), 2);
        assert_eq!(tile.at(5, 5, 4.0), Some((1, 0.0)));
    }

    #[test]
    fn a_post_is_not_there_and_a_hole_is() {
        let tile = |inside: &'static [[f64; 2]], outside: &'static [[f64; 2]]| {
            Tile::new(move |column| {
                for z in 0..COLUMNS {
                    for x in 0..COLUMNS {
                        let is_in = (60..66).contains(&x) && (60..69).contains(&z);
                        column(if is_in { inside } else { outside });
                    }
                }
            })
        };
        assert_eq!(tile(&[], &[[0.0, 3.0]]).boxes.len(), 1);
        assert_eq!(
            tile(&[[0.0, 6.0]], &[[0.0, 3.0], [3.2, 6.0]])
                .column(62, 62)
                .len(),
            1
        );
    }
}

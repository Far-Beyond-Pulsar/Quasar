//! What cutting the open space, a search and a sound cost, on a grid of rooms.
//!
//! `cargo run --release -p quasar-space --example cost`

use std::sync::Arc;
use std::time::Instant;

use quasar_space::{
    Beyond, COLUMN, COLUMNS, Map, Mover, Opening, Panel, Passage, Search, Shut, Solid, Stuff, TILE,
    Tile,
};

/// Rooms 8 m wide with a doorway in every wall, under a ceiling.
fn open_at([x, z]: [f64; 2]) -> &'static [[f64; 2]] {
    let [across, along] = [x, z].map(|v| v.rem_euclid(8.0));
    let is_wall = |across: f64, along: f64| across < 0.25 && !(3.0..4.5).contains(&along);
    if is_wall(across, along) || is_wall(along, across) {
        &[]
    } else {
        &[[0.0, 3.0]]
    }
}

fn main() {
    const TILES: i32 = 10;
    let began = Instant::now();
    let places = (0..TILES).flat_map(|z| (0..TILES).map(move |x| [x, z]));
    let tiles: Vec<_> = places
        .map(|place| {
            let tile = Tile::new(|column| {
                for index in 0..COLUMNS * COLUMNS {
                    let at = [index % COLUMNS, index / COLUMNS];
                    column(open_at([0, 1].map(|i| {
                        f64::from(place[i]) * TILE + (at[i] as f64 + 0.5) * COLUMN
                    })));
                }
            });
            (place, Arc::new(tile))
        })
        .collect();
    let ms = |began: Instant| began.elapsed().as_secs_f64() * 1e3;
    println!("a tile: {:.2} ms", ms(began) / f64::from(TILES * TILES));
    // The same rooms with walls 5 cm thick, as panels.
    let wall = |along_x: bool, line: i32, from: f64, to: f64| {
        let at = f64::from(line) * 8.0 + 0.03;
        let corner = |along: f64, y: f64| {
            if along_x {
                [along, y, at]
            } else {
                [at, y, along]
            }
        };
        Panel {
            corners: [
                corner(from, 0.0),
                corner(to, 0.0),
                corner(to, 3.0),
                corner(from, 3.0),
            ],
            metres: 0.05,
            stuff: Stuff::WOOD,
        }
    };
    let mut panels = Vec::new();
    for line in 0..TILES * 2 {
        for room in 0..TILES * 2 {
            let from = f64::from(room) * 8.0;
            for along_x in [true, false] {
                panels.push(wall(along_x, line, from, from + 3.0));
                panels.push(wall(along_x, line, from + 4.5, from + 8.0));
            }
        }
    }
    let floor = [(f64::NEG_INFINITY, 0.0), (3.0, f64::INFINITY)].map(|(low, high)| Solid {
        low,
        high,
        stuff: Stuff::CONCRETE,
    });
    let began = Instant::now();
    let places = (0..TILES).flat_map(|z| (0..TILES).map(move |x| [x, z]));
    let thin: Vec<_> = places
        .map(|place| {
            let near = |panel: &&Panel| {
                (0..2).all(|i| {
                    let low = f64::from(place[i]) * TILE;
                    let along = panel.corners.map(|corner| corner[i * 2]);
                    along.iter().any(|v| *v >= low - 1.0) && along.iter().any(|v| *v <= low + 17.0)
                })
            };
            let near = panels.iter().filter(near).copied().collect();
            let columns = |column: &mut dyn FnMut(&[Solid])| {
                (0..COLUMNS * COLUMNS).for_each(|_| column(&floor));
            };
            (place, Arc::new(Tile::of(place, columns, near)))
        })
        .collect();
    println!(
        "one with thin walls: {:.2} ms",
        ms(began) / f64::from(TILES * TILES)
    );
    let began = Instant::now();
    let map = Map::new(tiles);
    let (boxes, openings) = map.size();
    println!(
        "a map of {boxes} boxes and {openings} openings: {:.1} ms",
        ms(began)
    );
    let middle = f64::from(TILES) * TILE / 2.0 + 2.0;
    let mut search = Search::new(&map, Shut::default(), [middle, 1.6, middle], 64.0);
    let began = Instant::now();
    for step in 0..20 {
        let x = middle + f64::from(step) * 0.1;
        search = Search::new(&map, Shut::default(), [x, 1.6, middle], 64.0);
    }
    let (corners, beams) = search.size();
    println!(
        "a search of {corners} corners and {beams} beams: {:.1} ms",
        ms(began) / 20.0
    );
    // A door in every other doorway, half open, and things that lie around.
    let things = (0..4000).map(|n| {
        let [i, j] = [n % 63, n / 63].map(f64::from);
        let wide = if n % 2 == 0 { 0.35 } else { 0.03 };
        Mover {
            stuff: Stuff::UNKNOWN,
            centre: [i * 8.0 / 3.0 + 0.1, 1.0, j * 8.0 / 3.0 + 1.0],
            half: [[wide, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.35]],
        }
    });
    let things: Vec<Mover> = things.collect();
    let began = Instant::now();
    let shut = map.shut(things.iter().copied());
    println!(
        "4000 things that move, {} openings partly shut: {:.2} ms",
        shut.len(),
        ms(began)
    );
    hear(&map, &search, middle, "a sound");
    // What someone may hear, by how far it carries.
    for reach in [15.0, 30.0, 48.0] {
        let far = reach / f64::from(Search::KNOWN);
        let began = Instant::now();
        let search = Search::new(&map, Shut::default(), [middle, 0.5, middle], far as f32);
        let found = ms(began);
        let began = Instant::now();
        for n in 0..1000 {
            let (turn, away) = (f64::from(n) * 2.4, reach * (f64::from(n) / 1000.0).sqrt());
            let ears = [middle + away * turn.cos(), 1.6, middle + away * turn.sin()];
            std::hint::black_box(search.hear(&map, ears));
        }
        println!(
            "a noise that carries {reach} m: {found:.2} ms, and {:.1} us for each who listens",
            ms(began)
        );
    }
    // A portal 6 m away that leads 40 m further.
    let opening = |x: f64, out: f64| Opening {
        centre: [x, 1.5, middle],
        axes: [[0.0, 0.0, -out], [0.0, 1.0, 0.0], [out, 0.0, 0.0]],
        half: [1.0, 1.3],
    };
    let passage = Passage {
        entry: opening(middle + 6.0, -1.0),
        exit: opening(middle + 46.0, 1.0),
    };
    let began = Instant::now();
    let beyond = Beyond::new(&map, Shut::default(), passage, 32.0);
    println!("a search from where a portal leads: {:.1} ms", ms(began));
    let listener = [middle, 1.6, middle];
    let way = search.hear(&map, passage.entry.front());
    let began = Instant::now();
    for n in 0..1000 {
        let off = f64::from(n % 32);
        let place = [middle + 47.0 + off * 0.5, 1.5, middle + off - 16.0];
        std::hint::black_box(beyond.hear(&map, listener, &way, place));
    }
    println!("a sound through it, on top: {:.1} us", ms(began));
    let thin = Map::new(thin);
    let began = Instant::now();
    let search = Search::new(&thin, Shut::default(), [middle, 1.6, middle], 64.0);
    println!("a search between thin walls: {:.1} ms", ms(began));
    hear(&thin, &search, middle, "a sound between them");
    let began = Instant::now();
    let places = (0..100).map(|n| {
        thin.place(
            &Shut::default(),
            [middle + f64::from(n) * 0.01, 1.6, middle],
        )
    });
    let known = places.flatten().count();
    println!(
        "the place of the listener: {:.3} ms ({known})",
        ms(began) / 100.0
    );
}

fn hear(map: &Map, search: &Search, middle: f64, what: &str) {
    let began = Instant::now();
    let mut bent = 0;
    for sound in 0..1000 {
        let away = |n: i32| f64::from((sound * n) % 80 - 40);
        let place = [middle + away(7), 1.6, middle + away(11)];
        bent += usize::from(search.hear(map, place).before > 0.0);
    }
    let us = began.elapsed().as_secs_f64() * 1e3;
    println!("{what}: {us:.1} us ({bent} of 1000 around a corner)");
    let began = Instant::now();
    let mut walls = 0;
    for sound in 0..1000 {
        let away = |n: i32| f64::from((sound * n) % 40 - 20) * 0.2;
        let place = [middle + away(7), 1.2, middle + away(11)];
        walls += search.bounces(map, place).len();
    }
    let us = began.elapsed().as_secs_f64() * 1e3;
    println!("  what walls throw back of one: {us:.1} us ({walls} for 1000)");
}
